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
    top_fraction_mask(program, scores, keep, None)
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
