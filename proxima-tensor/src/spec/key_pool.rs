//! Causal selection over complete key pools in logical cache order.
use super::*;

/// A key budget measured in tokens, excluding the incomplete tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyPool {
    width: usize,
    budget: usize,
}

impl KeyPool {
    /// Selection must retain whole pools and leave room for a partial tail.
    pub fn new(budget: usize, width: usize) -> Option<Self> {
        if width <= 1 || budget == 0 || !budget.is_multiple_of(width) {
            return None;
        }
        budget.checked_add(width - 1)?;
        Some(Self { width, budget })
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
    pooled_mask_at(program, keys, queries, scale, keep, Extent::Symbolic(0))
}

fn pooled_mask_at(
    program: &mut Vec<Op>,
    keys: NodeId,
    queries: NodeId,
    scale: NodeId,
    keep: NodeId,
    extent: Extent,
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

/// Candidate roots for one verification segment. A segment spans at most
/// one pool boundary, so only one row can be a normalized key. All other
/// roots are inclusive sums of the open pool, never averages of averages.
pub struct IndexUpdates<const ROWS: usize> {
    roots: [NodeId; ROWS],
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

impl<const ROWS: usize> IndexUpdates<ROWS> {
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
        if delivered > ROWS {
            return Err(TensorError::UnsupportedInBuilder {
                builder: "IndexUpdates",
                feature: "delivered rows exceed the staged segment",
            });
        }
        Ok((delivered != 0).then(|| IndexCommit {
            key: (delivered >= self.boundary).then(|| self.roots[self.boundary - 1]),
            sum: (delivered != self.boundary).then(|| self.roots[delivered - 1]),
        }))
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
        mut previous: Option<NodeId>,
    ) -> Result<IndexUpdates<ROWS>, TensorError> {
        let offset = past % pool.width;
        if ROWS == 0
            || ROWS > pool.width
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
            if index + 1 == boundary {
                let mean = pool.scale_sum(program, sum)?;
                *root = self.finish(program, mean)?;
                previous = None;
            } else {
                *root = sum;
                previous = Some(sum);
            }
        }
        Ok(IndexUpdates { roots, boundary })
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
        let singleton = op::append(
            p,
            Op::Iota {
                dtype: f,
                extent: Extent::Static(1),
            },
        );
        let slot = elementwise(
            p,
            f,
            ScalarOp::Add,
            &[(singleton, "s->st"), (axis, "t->st")],
        )?;
        if winners == blocks {
            return Ok(slot);
        }
        let prefix = op::append(
            p,
            Op::Reduce(Reduce {
                dtype: f,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: mask,
                in_map: IndexMap::Affine(map::projection(1, &[0])),
                out_map: IndexMap::Affine(map::projection(1, &[0])),
                keep: Keep::Scan,
                name: None,
            }),
        );
        let scalar = |p: &mut Vec<Op>, body, x, value| {
            let c = scalar_constant(p, value);
            elementwise(p, f, body, &[(x, "st->st"), (c, "->st")])
        };
        let divided = scalar(
            p,
            ScalarOp::Multiply,
            slot,
            1. / block as op::ConstantLiteral,
        )?;
        let rank = elementwise(p, f, ScalarOp::Floor, &[(divided, "st->st")])?;
        let wanted = scalar(p, ScalarOp::Add, rank, 1.)?;
        let wanted = scalar(p, ScalarOp::Minimum, wanted, winners as op::ConstantLiteral)?;
        let mut first = scalar(p, ScalarOp::Multiply, slot, 0.)?;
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
            let mut base = map::projection(2, &[1]);
            base.axes[0] = AxisIndex::default();
            let count = gather_computed(p, prefix, probe, map::projection(2, &[0, 1]), base, 0, f);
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
        let selected = elementwise(p, f, ScalarOp::Add, &[(slot, "st->st"), (shift, "st->st")])?;
        if slots == retained {
            return Ok(selected);
        }
        let tail = scalar(
            p,
            ScalarOp::Add,
            slot,
            ((blocks - winners) * block) as op::ConstantLiteral,
        )?;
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
        let mask = pooled_mask_at(program, keys, queries, scale, keep, Extent::Static(blocks))?;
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
