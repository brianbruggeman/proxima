//! Causal selection over complete key pools in logical cache order.
use super::*;

/// A key budget measured in tokens, excluding the incomplete tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyPool {
    width: usize,
    budget: usize,
    recent: bool,
}

impl KeyPool {
    /// Selection must retain whole pools and leave room for a partial tail.
    pub fn new(budget: usize, width: usize) -> Option<Self> {
        if width <= 1 || budget == 0 || !budget.is_multiple_of(width) {
            return None;
        }
        budget.checked_add(width - 1)?;
        Some(Self { width, budget, recent: false })
    }

    /// Reserve whole pools covering a short recent window within the
    /// existing budget. Opt in only when changing the learned mask is allowed.
    #[must_use]
    pub const fn with_recent_window(mut self) -> Self {
        self.recent = true;
        self
    }

    // Use the logical end, never tile length or speculative acceptance.
    // Odd lengths protect two positions. Each additional power of two
    // dividing the length extends protection by one, up to six positions.
    fn recent_pools(self, visible: usize) -> usize {
        const MIN: usize = 2;
        const MAX: usize = 6;
        if !self.recent { return 0; }
        let positions = (MIN + visible.trailing_zeros() as usize).min(MAX);
        positions.saturating_sub(visible % self.width).div_ceil(self.width).min(self.keep(visible))
    }

    /// Number of tokens represented by one complete key.
    #[must_use]
    pub const fn width(self) -> usize {
        self.width
    }

    /// Last visible length for which every causal key is selected.
    #[must_use]
    pub fn dense_limit(self) -> usize {
        self.budget + (self.width - 1)
    }

    /// Number of entries to select from the complete-pool score vector.
    #[must_use]
    pub fn keep(self, visible: usize) -> usize {
        visible.min(self.budget) / self.width
    }

    /// Expand selected complete pools in cache order and retain every tail cell.
    /// Only query the predicate for complete pools in this visible prefix.
    pub fn cells(
        self,
        visible: usize,
        mut selected: impl FnMut(usize) -> bool,
    ) -> impl Iterator<Item = usize> {
        let complete = visible / self.width;
        (0..complete)
            .filter(move |&pool| visible <= self.dense_limit() || selected(pool))
            .flat_map(move |pool| {
                let start = pool * self.width;
                start..start + self.width
            })
            .chain(complete * self.width..visible)
    }

    /// Average raw index keys [pool, member, channel] before normalization
    /// and rotation at the first position of each pool. Member extent is width.
    pub fn mean(self, program: &mut Vec<Op>, raw: NodeId) -> Result<NodeId, TensorError> {
        let sum = reduce_like(
            program,
            ScalarOp::Add,
            ReduceInit::Zero,
            raw,
            "pmd->pmd",
            "pd->pmd",
        )?;
        self.scale_sum(program, sum)
    }

    fn scale_sum(self, program: &mut Vec<Op>, sum: NodeId) -> Result<NodeId, TensorError> {
        let scale = scalar_constant_like(program, 1.0 / self.width as op::ConstantLiteral, sum)?;
        elementwise_like(
            program,
            sum,
            ScalarOp::Multiply,
            &[(sum, "pd->pd"), (scale, "->pd")],
        )
    }
}

/// Rank complete visible pools for one query. Keys [pool, channel] and
/// queries [head, channel] are already normalized and rotated. The pool
/// axis is symbol zero. Supply inverse sqrt of head width and the scalar
/// pool count from [`KeyPool::keep`]. Rectify each head before summing.
pub fn pooled_key_mask(
    program: &mut Vec<Op>,
    keys: NodeId,
    queries: NodeId,
    scale: NodeId,
    keep: NodeId,
) -> Result<NodeId, TensorError> {
    pooled_mask_at(program, keys, queries, scale, keep, Extent::Symbolic(0), 0)
}

fn pooled_mask_at(
    program: &mut Vec<Op>,
    keys: NodeId,
    queries: NodeId,
    scale: NodeId,
    keep: NodeId,
    extent: Extent,
    recent: usize,
) -> Result<NodeId, TensorError> {
    let products = elementwise_like(
        program,
        keys,
        ScalarOp::Multiply,
        &[(keys, "pd->phd"), (queries, "hd->phd")],
    )?;
    let dots = reduce_like(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        products,
        "phd->phd",
        "ph->phd",
    )?;
    let zero = scalar_constant_like(program, 0.0, dots)?;
    let positive = elementwise_like(
        program,
        dots,
        ScalarOp::Maximum,
        &[(dots, "ph->ph"), (zero, "->ph")],
    )?;
    let scaled = elementwise_like(
        program,
        positive,
        ScalarOp::Multiply,
        &[(positive, "ph->ph"), (scale, "->ph")],
    )?;
    let scores = reduce_like(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        scaled,
        "ph->ph",
        "p->ph",
    )?;
    // Prioritize the newest complete pools before ranking. Union after
    // top-k would overflow the fixed address table and drop tail entries.
    let scores = if recent > 0 && let Extent::Static(count) = extent {
        let axis = op::append(program, Op::Iota {
            dtype: primitives::produced_dtype_or_binary32(program, scores), extent,
        });
        let boundary = scalar_constant_like(program, (count as usize - recent) as op::ConstantLiteral, scores)?;
        let older = elementwise_like(program, scores, ScalarOp::Greater, &[(boundary, "->p"), (axis, "p->p")])?;
        let priority = scalar_constant_like(program, op::ConstantLiteral::INFINITY, scores)?;
        elementwise_like(program, scores, ScalarOp::Select, &[(older, "p->p"), (scores, "p->p"), (priority, "->p")])?
    } else {
        scores
    };
    primitives::top_fraction_mask_at(program, scores, keep, None, extent)
}

/// Inputs to a learned index projection. Position tables use the first
/// member's position for keys and the query position for every query head.
/// Unrotated channels use identity coefficients.
#[derive(Clone, Copy)]
pub struct IndexProjection {
    /// Key weights [channel, input] or query weights [head, channel, input].
    pub weight: NodeId,
    /// Effective RMS scale per channel.
    pub gamma: NodeId,
    /// Scalar channel count.
    pub dimension: NodeId,
    /// RMS stabilization term.
    pub epsilon: NodeId,
    /// Rotary partner channel for each channel.
    pub partner: NodeId,
    /// Cosine coefficients [row, channel].
    pub cosine: NodeId,
    /// Sine coefficients with the rotation sign folded in.
    pub signed_sine: NodeId,
}

impl IndexProjection {
    fn finish(self, program: &mut Vec<Op>, rows: NodeId) -> Result<NodeId, TensorError> {
        let x = rmsnorm(program, rows, self.gamma, self.dimension, self.epsilon)?;
        let mut base = map::projection(2, &[0, 1]);
        base.axes[1] = AxisIndex::default();
        let dtype = primitives::produced_dtype_or_binary32(program, x);
        let partner = gather_computed(
            program,
            x,
            self.partner,
            map::projection(2, &[1]),
            base,
            1,
            dtype,
        );
        let mut term = |value, coefficient| {
            elementwise_like(
                program,
                x,
                ScalarOp::Multiply,
                &[(value, "sd->sd"), (coefficient, "sd->sd")],
            )
        };
        let same = term(x, self.cosine)?;
        let cross = term(partner, self.signed_sine)?;
        elementwise_like(
            program,
            x,
            ScalarOp::Add,
            &[(same, "sd->sd"), (cross, "sd->sd")],
        )
    }

    /// Project one hidden vector into normalized, rotated query heads.
    pub fn query(self, program: &mut Vec<Op>, hidden: NodeId) -> Result<NodeId, TensorError> {
        let product = elementwise_like(
            program,
            hidden,
            ScalarOp::Multiply,
            &[(hidden, "i->hdi"), (self.weight, "hdi->hdi")],
        )?;
        let rows = reduce_like(
            program,
            ScalarOp::Add,
            ReduceInit::Zero,
            product,
            "hdi->hdi",
            "hd->hdi",
        )?;
        self.finish(program, rows)
    }

    /// Project only newly completed pools [pool, member, input]. Pool raw
    /// channels before RMS normalization so past keys can be reused verbatim.
    pub fn keys(
        self,
        program: &mut Vec<Op>,
        pool: KeyPool,
        hidden: NodeId,
    ) -> Result<NodeId, TensorError> {
        let product = elementwise_like(
            program,
            hidden,
            ScalarOp::Multiply,
            &[(hidden, "pmi->pmdi"), (self.weight, "di->pmdi")],
        )?;
        let raw = reduce_like(
            program,
            ScalarOp::Add,
            ReduceInit::Zero,
            product,
            "pmdi->pmdi",
            "pmd->pmdi",
        )?;
        let rows = pool.mean(program, raw)?;
        self.finish(program, rows)
    }
}

/// Every boundary root is a normalized key. All other
/// roots are inclusive sums of the open pool, never averages of averages.
pub struct IndexUpdates<const ROWS: usize> {
    roots: [NodeId; ROWS],
    past: usize,
    width: usize,
    boundary: usize,
}

/// Cache writes for a delivered prefix. A completed pool clears the old sum.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IndexCommit {
    /// Append this key to the complete-pool cache, if present.
    pub key: Option<NodeId>,
    /// Replace the partial sum with this row, or clear it at a boundary.
    pub sum: Option<NodeId>,
}

type AcceptedKeys<'a> = core::iter::Copied<core::iter::StepBy<core::iter::Skip<core::slice::Iter<'a, NodeId>>>>;

struct IndexStream<'a, const ROWS: usize>(&'a IndexUpdates<ROWS>);

impl<'a, const ROWS: usize> proxima_primitives::pipe::Pipe for IndexStream<'a, ROWS> {
    type In = usize;
    type Out = (AcceptedKeys<'a>, Option<NodeId>);
    type Err = TensorError;

    async fn call(&self, delivered: usize) -> Result<Self::Out, Self::Err> {
        self.0.accepted(delivered)
    }
}

impl<const ROWS: usize> IndexUpdates<ROWS> {
    /// Stream all accepted boundary roots without allocating a commit list.
    pub fn stream(&self) -> impl proxima_primitives::pipe::Pipe<
        In = usize, Out = (impl Iterator<Item = NodeId> + '_, Option<NodeId>), Err = TensorError,
    > + '_ {
        IndexStream(self)
    }

    /// Borrow all accepted keys in order and the last partial sum, if any.
    /// No root in the rejected suffix can be returned.
    pub fn accepted(
        &self,
        delivered: usize,
    ) -> Result<(AcceptedKeys<'_>, Option<NodeId>), TensorError> {
        let accepted = self.roots.get(..delivered).ok_or(TensorError::UnsupportedInBuilder {
            builder: "IndexUpdates",
            feature: "delivered rows exceed the staged segment",
        })?;
        let keys = accepted.iter().skip(self.boundary - 1).step_by(self.width).copied();
        let sum = accepted.last().copied().filter(|_| !(self.past + delivered).is_multiple_of(self.width));
        Ok((keys, sum))
    }

    /// Prefix position and pooling width used to lower this segment.
    #[must_use]
    pub const fn origin(&self) -> (usize, usize) {
        (self.past, self.width)
    }

    /// Evaluate these roots once before verification. The cache only needs
    /// the roots selected by the subsequent commit.
    pub fn roots(&self) -> &[NodeId; ROWS] {
        &self.roots
    }
}

impl<const ROWS: usize> proxima_primitives::pipe::Pipe for IndexUpdates<ROWS> {
    type In = usize;
    type Out = Option<IndexCommit>;
    type Err = TensorError;

    /// Zero delivered rows leave both the partial sum and key cache intact.
    async fn call(&self, delivered: usize) -> Result<Self::Out, Self::Err> {
        let (mut keys, sum) = self.accepted(delivered)?;
        let key = keys.next();
        if keys.next().is_some() {
            return Err(TensorError::UnsupportedInBuilder {
                builder: "IndexUpdates",
                feature: "use accepted for multiple completed pools",
            });
        }
        Ok((delivered != 0).then_some(IndexCommit { key, sum }))
    }
}

impl IndexProjection {
    /// Lower one batched `[row, input]` projection. The graph depends only on
    /// the position within the pool. Bind the completed pool's first rotary
    /// position at execution, and supply a previous sum only for an open pool.
    pub fn stage<const ROWS: usize>(
        self,
        program: &mut Vec<Op>,
        pool: KeyPool,
        past: usize,
        hidden: NodeId,
        previous: Option<NodeId>,
    ) -> Result<IndexUpdates<ROWS>, TensorError> {
        self.stage_span(program, pool, past, hidden, previous, &[])
    }

    /// Subsequent pools take rotation from their first token, using the
    /// same rotary basis as the index queries. Keep key weights and norm.
    pub fn stage_span<const ROWS: usize>(
        self,
        program: &mut Vec<Op>,
        pool: KeyPool,
        past: usize,
        hidden: NodeId,
        mut previous: Option<NodeId>,
        positions: &[IndexProjection],
    ) -> Result<IndexUpdates<ROWS>, TensorError> {
        let offset = past % pool.width;
        if ROWS == 0
            || (ROWS > pool.width && positions.len() != ROWS)
            || ROWS > u32::MAX as usize
            || past.checked_add(ROWS).is_none()
            || previous.is_some() != (offset != 0)
        {
            return Err(TensorError::UnsupportedInBuilder {
                builder: "IndexProjection",
                feature: "invalid key pool segment or incomplete history",
            });
        }
        let product = elementwise_like(
            program,
            hidden,
            ScalarOp::Multiply,
            &[(hidden, "si->sdi"), (self.weight, "di->sdi")],
        )?;
        let raw = reduce_like(
            program,
            ScalarOp::Add,
            ReduceInit::Zero,
            product,
            "sdi->sdi",
            "sd->sdi",
        )?;
        let boundary = pool.width - offset;
        let mut roots = [raw; ROWS];
        for (index, root) in roots.iter_mut().enumerate() {
            let row = slice_rows(program, raw, index as u32, 1)?;
            let sum = match previous {
                Some(prior) => elementwise_like(
                    program,
                    row,
                    ScalarOp::Add,
                    &[(prior, "sd->sd"), (row, "sd->sd")],
                )?,
                None => row,
            };
            if (offset + index + 1).is_multiple_of(pool.width) {
                let mean = pool.scale_sum(program, sum)?;
                let key = if index + 1 == boundary {
                    self
                } else {
                    let start = positions[index + 1 - pool.width];
                    Self {
                        // Query coefficients are repeated per head. The pooled
                        // key has one head, even when its query has several.
                        cosine: slice_rows(program, start.cosine, 0, 1)?,
                        signed_sine: slice_rows(program, start.signed_sine, 0, 1)?,
                        ..self
                    }
                };
                *root = key.finish(program, mean)?;
                previous = None;
            } else {
                *root = sum;
                previous = Some(sum);
            }
        }
        Ok(IndexUpdates { roots, boundary, past, width: pool.width })
    }
}

impl KeyPool {
    /// Compact a complete-pool mask into a single query's cache addresses
    /// on the target. Supply exactly `keep(visible)` winners. Integer slots
    /// must be exact in the selector's arithmetic and division by the pool
    /// width must be exact, including at the first incomplete slot.
    pub fn row_map(
        self,
        p: &mut Vec<Op>,
        visible: usize,
        mask: NodeId,
    ) -> Result<NodeId, TensorError> {
        self.expand_mask(p, visible, mask, None)
    }

    // A tile supplies one mask per query and its own offset for the
    // incomplete pool. Search all rows at the same lifting depth together.
    fn expand_mask(
        self,
        p: &mut Vec<Op>,
        visible: usize,
        mask: NodeId,
        tile: Option<(u32, NodeId)>,
    ) -> Result<NodeId, TensorError> {
        let invalid = || TensorError::UnsupportedInBuilder {
            builder: "KeyPool::row_map",
            feature: "device map requires a nonempty exact index range and power-of-two blocks",
        };
        let block = self.width;
        if visible == 0
            || visible > 1 << op::ConstantLiteral::MANTISSA_DIGITS
            || !block.is_power_of_two()
            || block > u32::MAX as usize
        {
            return Err(invalid());
        }
        let winners = self.keep(visible) as u32;
        let visible = visible as u32;
        let block = block as u32;
        let blocks = visible / block;
        let retained = winners * block;
        let slots = retained + visible % block;
        let f = primitives::produced_dtype_or_binary32(p, mask);
        let axis = op::append(
            p,
            Op::Iota {
                dtype: f,
                extent: Extent::Static(slots),
            },
        );
        let singleton = op::append(p, Op::Iota {
            dtype: f, extent: Extent::Static(tile.map_or(1, |(rows, _)| rows)),
        });
        let singleton = if tile.is_some() {
            let zero = scalar_constant_like(p, 0., mask)?;
            elementwise(p, f, ScalarOp::Multiply, &[(singleton, "s->s"), (zero, "->s")])?
        } else {
            singleton
        };
        let slot = elementwise(
            p, f, ScalarOp::Add, &[(singleton, "s->st"), (axis, "t->st")],
        )?;
        if winners == blocks {
            return Ok(slot);
        }
        let scan_map = if tile.is_some() { map::projection(2, &[0, 1]) } else { map::projection(1, &[0]) };
        let prefix = op::append(
            p,
            Op::Reduce(Reduce {
                dtype: f,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: mask,
                in_map: IndexMap::Affine(scan_map.clone()),
                out_map: IndexMap::Affine(scan_map),
                keep: Keep::Scan,
                name: None,
            }),
        );
        let scalar = |p: &mut Vec<Op>, body, x, value| {
            let c = scalar_constant(p, value);
            elementwise(p, f, body, &[(x, "st->st"), (c, "->st")])
        };
        // All cells in one retained pool have the same displacement.
        // Search the prefix once per pool, then broadcast the displacement
        // to its cells. The incomplete tail never participates in ranking.
        let ranks = op::append(p, Op::Iota {
            dtype: f,
            extent: Extent::Static(winners),
        });
        let rank = elementwise(
            p, f, ScalarOp::Add, &[(singleton, "s->st"), (ranks, "t->st")],
        )?;
        let wanted = scalar(p, ScalarOp::Add, rank, 1.)?;
        let mut first = scalar(p, ScalarOp::Multiply, rank, 0.)?;
        // Binary lifting finds the number of leading blocks whose
        // inclusive count is smaller than the requested one-based rank.
        // Clamping probes to the final (winning) count prevents overshoot.
        let mut step = 1u32 << blocks.ilog2();
        while step != 0 {
            let probe = scalar(p, ScalarOp::Add, first, (step - 1) as op::ConstantLiteral)?;
            let probe = scalar(
                p,
                ScalarOp::Minimum,
                probe,
                (blocks - 1) as op::ConstantLiteral,
            )?;
            let axis = usize::from(tile.is_some());
            let mut base = if tile.is_some() { map::projection(2, &[0, 1]) } else { map::projection(2, &[1]) };
            base.axes[axis] = AxisIndex::default();
            let count = gather_computed(p, prefix, probe, map::projection(2, &[0, 1]), base, axis as u16, f);
            let advance = elementwise(
                p,
                f,
                ScalarOp::Greater,
                &[(wanted, "st->st"), (count, "st->st")],
            )?;
            let delta = scalar(p, ScalarOp::Multiply, advance, step as op::ConstantLiteral)?;
            first = elementwise(p, f, ScalarOp::Add, &[(first, "st->st"), (delta, "st->st")])?;
            step >>= 1;
        }
        let skipped = elementwise(
            p,
            f,
            ScalarOp::Subtract,
            &[(first, "st->st"), (rank, "st->st")],
        )?;
        let shift = scalar(p, ScalarOp::Multiply, skipped, block as op::ConstantLiteral)?;
        let divided = scalar(p, ScalarOp::Multiply, slot, 1. / block as op::ConstantLiteral)?;
        let pool = elementwise(p, f, ScalarOp::Floor, &[(divided, "st->st")])?;
        // The select below can evaluate both arms. Keep its gather in
        // bounds even for slots whose final address comes from the tail.
        let pool = if slots == retained {
            pool
        } else {
            scalar(p, ScalarOp::Minimum, pool, (winners - 1) as op::ConstantLiteral)?
        };
        let mut base = map::projection(2, &[0, 1]);
        base.axes[1] = AxisIndex::default();
        let shift = gather_computed(p, shift, pool, map::projection(2, &[0, 1]), base, 1, f);
        let selected = elementwise(p, f, ScalarOp::Add, &[(slot, "st->st"), (shift, "st->st")])?;
        if slots == retained {
            return Ok(selected);
        }
        let tail = if let Some((_, offset)) = tile {
            elementwise(p, f, ScalarOp::Add, &[(slot, "st->st"), (offset, "s->st")])?
        } else {
            scalar(p, ScalarOp::Add, slot, ((blocks - winners) * block) as op::ConstantLiteral)?
        };
        let partial = scalar(
            p,
            ScalarOp::Greater,
            slot,
            (retained - 1) as op::ConstantLiteral,
        )?;
        elementwise(
            p,
            f,
            ScalarOp::Select,
            &[(partial, "st->st"), (tail, "st->st"), (selected, "st->st")],
        )
    }
}

impl KeyPool {
    /// Lower the cache read for a single new query. The index keys cover
    /// complete pools including a pool just closed by the current row.
    /// The attention mixer reads that row separately from the prefix.
    ///
    /// # Errors
    /// Refuses a zero visible length or an unrepresentable address map.
    pub fn decode_history(
        self,
        program: &mut Vec<Op>,
        visible: usize,
        cached_len: NodeId,
        keys: NodeId,
        queries: NodeId,
        scale: NodeId,
    ) -> Result<AttentionHistory, TensorError> {
        let Some(prefix) = visible.checked_sub(1) else {
            return Err(TensorError::UnsupportedInBuilder {
                builder: "KeyPool::decode_history",
                feature: "a query must have a visible row",
            });
        };
        if visible <= self.dense_limit() {
            return Ok(cached_len.into());
        }
        let keep = scalar_constant_like(program, self.keep(visible) as op::ConstantLiteral, keys)?;
        let blocks = u32::try_from(visible / self.width).map_err(|_| TensorError::UnsupportedInBuilder {
            builder: "KeyPool::decode_history",
            feature: "pool count exceeds the address range",
        })?;
        let mask = pooled_mask_at(program, keys, queries, scale, keep, Extent::Static(blocks), self.recent_pools(visible))?;
        if !visible.is_multiple_of(self.width) {
            // A partial tail is always visible. Its final row is the query.
            return Ok(AttentionHistory::Selected {
                cached: AttentionSelection {
                    rows: self.row_map(program, prefix, mask)?,
                    padding: None,
                },
                exclude_current: None,
            });
        }
        // At a boundary the newest pool can lose. When it wins, the
        // final address belongs to the new range. Redirect that lane to a
        // valid cache address and mask it out before either reduction.
        let addresses = self.row_map(program, visible, mask)?;
        let last = scalar_constant_like(program, (prefix - 1) as op::ConstantLiteral, addresses)?;
        let operands = [(addresses, "st->st"), (last, "->st")];
        let padding = elementwise_like(program, addresses, ScalarOp::Greater, &operands)?;
        let rows = elementwise_like(program, addresses, ScalarOp::Minimum, &operands)?;
        let excluded = scalar_constant_like(program, op::ConstantLiteral::NEG_INFINITY, padding)?;
        let present = reduce_like(
            program, ScalarOp::Add, ReduceInit::Zero, padding, "st->st", "s->st",
        )?;
        let one = scalar_constant_like(program, 1., present)?;
        let absent = elementwise_like(
            program, present, ScalarOp::Subtract, &[(one, "->s"), (present, "s->s")],
        )?;
        // A one-row verifier uses [query, new position] for its mask.
        let exclude_current = elementwise_like(
            program, absent, ScalarOp::Multiply, &[(absent, "s->sw"), (absent, "w->sw")],
        )?;
        Ok(AttentionHistory::Selected {
            cached: AttentionSelection { rows, padding: Some((padding, excluded)) },
            exclude_current: Some(exclude_current),
        })
    }
}

impl KeyPool {
    /// Build per-query attention for one verifier segment. Supply complete
    /// pooled keys through the segment end and one rotated query per row.
    /// The speculative keys remain candidates until the IndexUpdates pipe commits a prefix.
    ///
    /// # Errors
    /// Refuses empty segments, missing sparse prefixes, or inexact addresses.
    pub fn verify_history<const ROWS: usize>(
        self,
        p: &mut Vec<Op>,
        past: usize,
        cached_len: NodeId,
        keys: NodeId,
        queries: [NodeId; ROWS],
        scale: NodeId,
    ) -> Result<AttentionHistory, TensorError> {
        let invalid = || TensorError::UnsupportedInBuilder {
            builder: "KeyPool::verify_history",
            feature: "expected a nonempty addressable segment with sparse prefix",
        };
        let end = past.checked_add(ROWS).ok_or_else(invalid)?;
        if ROWS == 0 || end > 1 << op::ConstantLiteral::MANTISSA_DIGITS {
            return Err(invalid());
        }
        if end <= self.dense_limit() {
            return Ok(cached_len.into());
        }
        if past == 0 {
            return Err(invalid());
        }
        if ROWS > self.width {
            return self.wide_history(p, past, keys, queries, scale);
        }
        if ROWS == 1 {
            return self.decode_history(p, end, cached_len, keys, queries[0], scale);
        }
        let offset = past % self.width;
        let until_close = self.width - offset;
        let closes = ROWS >= until_close;
        let prior = if closes && until_close > 1 && past > self.dense_limit() {
            slice_rows(p, keys, 0, (past / self.width) as u32)?
        } else {
            keys
        };
        let keep = scalar_constant_like(p, self.keep(end) as op::ConstantLiteral, keys)?;
        let mut columns = queries;
        for (index, (column, query)) in columns.iter_mut().zip(queries).enumerate() {
            let closed = index + 1 >= until_close;
            // Preserve a fixed slot count across the boundary. The extra
            // tail slots point beyond the prefix and are masked below.
            let span = if closed { past.checked_add(self.width).ok_or_else(invalid)? } else { past };
            let mask = if span <= self.dense_limit() {
                // row_map only needs a dtype for an unfiltered range.
                keep
            } else {
                let blocks = u32::try_from(span / self.width).map_err(|_| invalid())?;
                pooled_mask_at(p, if closed { keys } else { prior }, query, scale, keep, Extent::Static(blocks), self.recent_pools(past + index + 1))?
            };
            let row = self.row_map(p, span, mask)?;
            *column = reduce_like(p, ScalarOp::Add, ReduceInit::Zero, row, "st->st", "t->st")?;
        }
        let stacked = gqa_layer_routed::stack_selected_routes(p, &columns)?;
        let addresses = elementwise_like(p, stacked, ScalarOp::Identity, &[(stacked, "ts->st")])?;
        if !closes {
            return Ok(AttentionHistory::Selected {
                cached: AttentionSelection { rows: addresses, padding: None },
                exclude_current: None,
            });
        }
        let last = scalar_constant_like(p, (past - 1) as op::ConstantLiteral, addresses)?;
        let operands = [(addresses, "st->st"), (last, "->st")];
        let padding = elementwise_like(p, addresses, ScalarOp::Greater, &operands)?;
        let rows = elementwise_like(p, addresses, ScalarOp::Minimum, &operands)?;
        let excluded = scalar_constant_like(p, op::ConstantLiteral::NEG_INFINITY, padding)?;
        let count = reduce_like(p, ScalarOp::Add, ReduceInit::Zero, padding, "st->st", "s->st")?;
        // A winning pool includes until_close uncommitted addresses in
        // addition to the offset padding. A losing pool has only padding.
        let tail = scalar_constant_like(p, offset as op::ConstantLiteral, count)?;
        let lost = elementwise_like(p, count, ScalarOp::Equal, &[(count, "s->s"), (tail, "->s")])?;
        let index = op::append(p, Op::Iota {
            dtype: primitives::produced_dtype_or_binary32(p, count),
            extent: Extent::Static(ROWS as u32),
        });
        let split = scalar_constant_like(p, until_close as op::ConstantLiteral, count)?;
        let in_pool = elementwise_like(p, index, ScalarOp::Greater, &[(split, "->s"), (index, "s->s")])?;
        // At an aligned start, zero padding also describes all earlier
        // queries. Only the final query can have rejected a completed pool.
        let lost = if offset == 0 {
            let end = scalar_constant_like(p, (ROWS - 1) as op::ConstantLiteral, count)?;
            let final_row = elementwise_like(p, index, ScalarOp::Equal, &[(index, "s->s"), (end, "->s")])?;
            elementwise_like(p, lost, ScalarOp::Multiply, &[(lost, "s->s"), (final_row, "s->s")])?
        } else {
            lost
        };
        let exclusion = elementwise_like(p, lost, ScalarOp::Multiply, &[(lost, "s->sw"), (in_pool, "w->sw")])?;
        Ok(AttentionHistory::Selected {
            cached: AttentionSelection { rows, padding: Some((padding, excluded)) },
            exclude_current: Some(exclusion),
        })
    }
}

/// Per-layer graph inputs for a proposed segment. The completed key cache
/// excludes the open pool. The partial sum includes only delivered rows.
pub struct PooledIndex<const ROWS: usize> {
    /// Normalized, rotated keys for the complete prefix pools.
    pub completed: NodeId,
    /// Raw running sum, present only for a partial pool.
    pub partial: Option<NodeId>,
    /// Position coefficients refer to the start of the open pool.
    pub key: IndexProjection,
    /// Per-query coefficients refer to the actual token positions.
    pub queries: [IndexProjection; ROWS],
    /// Inverse square root of the index head dimension.
    pub scale: NodeId,
}

impl<const ROWS: usize> PooledIndex<ROWS> {
    /// Lower projections, tentative cache updates and attention selection
    /// together. Only the returned commit pipe can promote tentative rows.
    ///
    /// # Errors
    /// Refuses invalid segments, missing partial sums or malformed projections.
    pub fn lower(
        self,
        p: &mut Vec<Op>,
        pool: KeyPool,
        past: usize,
        cached_len: NodeId,
        hidden: NodeId,
    ) -> Result<(AttentionHistory, IndexUpdates<ROWS>), TensorError> {
        let updates = self.key.stage_span::<ROWS>(p, pool, past, hidden, self.partial, &self.queries)?;
        if past + ROWS <= pool.dense_limit() {
            return Ok((cached_len.into(), updates));
        }
        let keys = if updates.boundary <= ROWS {
            let count = past / pool.width;
            let added = (past + ROWS) / pool.width - count;
            let staged = if added == 1 {
                updates.roots[updates.boundary - 1]
            } else {
                let mut columns = [hidden; ROWS];
                for (column, &root) in columns.iter_mut().zip(updates.roots.iter().skip(updates.boundary - 1).step_by(pool.width)) {
                    *column = reduce_like(p, ScalarOp::Add, ReduceInit::Zero, root, "sd->sd", "d->sd")?;
                }
                stack_rows(p, &columns[..added])?
            };
            if count == 0 {
                staged
            } else {
                let extent = u32::try_from(count + added).map_err(|_| TensorError::UnsupportedInBuilder {
                    builder: "PooledIndex::lower",
                    feature: "index cache exceeds the address range",
                })?;
                let axis = op::append(p, Op::Iota {
                    dtype: primitives::produced_dtype_or_binary32(p, self.completed),
                    extent: Extent::Static(extent),
                });
                let limit = scalar_constant_like(p, count as op::ConstantLiteral, axis)?;
                let last = scalar_constant_like(p, (count - 1) as op::ConstantLiteral, axis)?;
                let zero = scalar_constant_like(p, 0., axis)?;
                let prior = elementwise_like(p, axis, ScalarOp::Minimum, &[(axis, "t->t"), (last, "->t")])?;
                let relative = elementwise_like(p, axis, ScalarOp::Subtract, &[(axis, "t->t"), (limit, "->t")])?;
                let fresh = elementwise_like(p, axis, ScalarOp::Maximum, &[(relative, "t->t"), (zero, "->t")])?;
                let cached = elementwise_like(p, axis, ScalarOp::Greater, &[(limit, "->t"), (axis, "t->t")])?;
                concat_rows(p, self.completed, staged, prior, fresh, cached, "d")?
            }
        } else {
            self.completed
        };
        let mut queries = [hidden; ROWS];
        for (i, projection) in self.queries.into_iter().enumerate() {
            let row = slice_rows(p, hidden, i as u32, 1)?;
            let vector = reduce_like(p, ScalarOp::Add, ReduceInit::Zero, row, "si->si", "i->si")?;
            queries[i] = projection.query(p, vector)?;
        }
        Ok((pool.verify_history(p, past, cached_len, keys, queries, self.scale)?, updates))
    }
}

fn stack_rows(p: &mut Vec<Op>, columns: &[NodeId]) -> Result<NodeId, TensorError> {
    let stacked = gqa_layer_routed::stack_selected_routes(p, columns)?;
    elementwise_like(p, stacked, ScalarOp::Identity, &[(stacked, "ts->st")])
}

impl KeyPool {
    // Rank only complete pools visible at each query. Cached slots and
    // current rows use the same mask, even when several new pools win.
    fn wide_history<const ROWS: usize>(
        self,
        p: &mut Vec<Op>,
        past: usize,
        keys: NodeId,
        queries: [NodeId; ROWS],
        scale: NodeId,
    ) -> Result<AttentionHistory, TensorError> {
        let end = past + ROWS;
        let dtype = primitives::produced_dtype_or_binary32(p, keys);
        let token = op::append(p, Op::Iota { dtype, extent: Extent::Static(ROWS as u32) });
        let start = scalar_constant_like(p, past as op::ConstantLiteral, keys)?;
        let absolute = elementwise_like(p, token, ScalarOp::Add, &[(token, "s->s"), (start, "->s")])?;
        let inverse = scalar_constant_like(p, 1. / self.width as op::ConstantLiteral, keys)?;
        let scaled = elementwise_like(p, token, ScalarOp::Multiply, &[(absolute, "s->s"), (inverse, "->s")])?;
        let group = elementwise_like(p, token, ScalarOp::Floor, &[(scaled, "s->s")])?;
        let zero = scalar_constant_like(p, 0., keys)?;
        let clear = elementwise_like(p, token, ScalarOp::Multiply, &[(token, "s->s"), (zero, "->s")])?;
        let keep = scalar_constant_like(p, self.keep(end) as op::ConstantLiteral, keys)?;
        // Above the dense limit every query retains the same number of
        // pools. Extend shorter masks only after ranking their visible keys.
        // Repeating the last bit cannot move any of the first keep winners.
        let shared = past >= self.dense_limit();
        let pool_axis = shared.then(|| op::append(p, Op::Iota {
            dtype, extent: Extent::Static((end / self.width) as u32),
        }));
        let mut columns = queries;
        let mut exclusions = [clear; ROWS];
        let mut visible = keys;
        for (i, query) in queries.into_iter().enumerate() {
            let length = past + i + 1;
            let blocks = length / self.width;
            let row = if length <= self.dense_limit() {
                self.row_map(p, past, keep)?
            } else {
                if i == 0 || length.is_multiple_of(self.width) {
                    visible = if blocks == end / self.width { keys }
                        else { slice_rows(p, keys, 0, blocks as u32)? };
                }
                let mask = pooled_mask_at(p, visible, query, scale, keep, Extent::Static(blocks as u32), self.recent_pools(length))?;
                let last = scalar_constant_like(p, (blocks - 1) as op::ConstantLiteral, keys)?;
                let probe = elementwise_like(p, group, ScalarOp::Minimum, &[(group, "s->s"), (last, "->s")])?;
                let mut base = map::projection(1, &[0]);
                base.axes[0] = AxisIndex::default();
                let selected = gather_computed(p, mask, probe, map::projection(1, &[0]), base, 0, dtype);
                let lost = elementwise_like(p, selected, ScalarOp::Equal, &[(selected, "s->s"), (zero, "->s")])?;
                let limit = scalar_constant_like(p, blocks as op::ConstantLiteral, keys)?;
                let closed = elementwise_like(p, group, ScalarOp::Greater, &[(limit, "->s"), (group, "s->s")])?;
                exclusions[i] = elementwise_like(p, lost, ScalarOp::Multiply, &[(lost, "s->s"), (closed, "s->s")])?;
                if let Some(axis) = pool_axis {
                    let index = elementwise_like(p, axis, ScalarOp::Minimum, &[(axis, "t->t"), (last, "->t")])?;
                    let mut base = map::projection(1, &[0]);
                    base.axes[0] = AxisIndex::default();
                    columns[i] = gather_computed(p, mask, index, map::projection(1, &[0]), base, 0, dtype);
                    continue;
                }
                // After the prefix pool closes, all trailing slots are
                // speculative. Preserve the original slot count for stacking.
                let span = blocks * self.width + past % self.width;
                let addresses = self.row_map(p, span, mask)?;
                if past < self.budget {
                    let transposed = elementwise_like(p, addresses, ScalarOp::Identity, &[(addresses, "st->ts")])?;
                    let prefix = slice_rows(p, transposed, 0, past as u32)?;
                    elementwise_like(p, prefix, ScalarOp::Identity, &[(prefix, "ts->st")])?
                } else {
                    addresses
                }
            };
            columns[i] = reduce_like(p, ScalarOp::Add, ReduceInit::Zero, row, "st->st", "t->st")?;
        }
        let addresses = if shared {
            let masks = stack_rows(p, &columns)?;
            // A partial prefix remains readable until its pool closes.
            let one = scalar_constant_like(p, 1., keys)?;
            let length = elementwise_like(p, token, ScalarOp::Add, &[(absolute, "s->s"), (one, "->s")])?;
            let scaled = elementwise_like(p, token, ScalarOp::Multiply, &[(length, "s->s"), (inverse, "->s")])?;
            let closed = elementwise_like(p, token, ScalarOp::Floor, &[(scaled, "s->s")])?;
            let skipped = elementwise_like(p, token, ScalarOp::Subtract, &[(closed, "s->s"), (keep, "->s")])?;
            let width = scalar_constant_like(p, self.width as op::ConstantLiteral, keys)?;
            let offset = elementwise_like(p, token, ScalarOp::Multiply, &[(skipped, "s->s"), (width, "->s")])?;
            self.expand_mask(p, end / self.width * self.width + past % self.width, masks, Some((ROWS as u32, offset)))?
        } else {
            stack_rows(p, &columns)?
        };
        let last = scalar_constant_like(p, (past - 1) as op::ConstantLiteral, addresses)?;
        let operands = [(addresses, "st->st"), (last, "->st")];
        let padding = elementwise_like(p, addresses, ScalarOp::Greater, &operands)?;
        let rows = elementwise_like(p, addresses, ScalarOp::Minimum, &operands)?;
        let excluded = scalar_constant_like(p, op::ConstantLiteral::NEG_INFINITY, padding)?;
        Ok(AttentionHistory::Selected {
            cached: AttentionSelection { rows, padding: Some((padding, excluded)) },
            exclude_current: Some(stack_rows(p, &exclusions)?),
        })
    }
}
