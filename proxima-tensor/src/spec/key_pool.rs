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
