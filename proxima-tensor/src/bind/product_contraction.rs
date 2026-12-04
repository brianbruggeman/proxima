use super::*;

/// What every backend needs to know about a `weight * activation` sum before
/// choosing a kernel: which output positions the weight owns, which the
/// activation owns, and how much work each side carries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProductContraction {
    pub feature_positions: Vec<usize>,
    /// Every output position the activation owns or the expert route moves along.
    pub token_positions: Vec<usize>,
    /// The subset of `token_positions` the gathered weight's expert route moves
    /// along, whether or not the activation strides them too: the routed token
    /// axes. Empty for a dense weight.
    pub routed_positions: Vec<usize>,
    /// Output positions both operands stride, or neither strides over an extent of one:
    /// the attention heads of `non_causal_attention_heads`. Always empty for a
    /// [`product_contraction`]; filled by [`axis_ownership`].
    pub batch_positions: Vec<usize>,
    /// Output positions no operand strides over an extent above one: every coordinate along
    /// them repeats the same reduction. [`axis_ownership`] fills it; [`ProductContraction::plain_roles`]
    /// is the reading that declines it.
    pub replicated_positions: Vec<usize>,
    /// The subset of `feature_positions` the expert route also moves along: the weight owns the
    /// row, and the route picks the slab it is read from. [`ProductContraction::plain_roles`]
    /// declines it.
    pub routed_feature_positions: Vec<usize>,
    /// Reduced axes the expert route strides: the selected-expert axis of a down projection
    /// folded with its combine. Each coordinate picks its own expert slab and the per-slab results
    /// add into one output row. Empty for a dense weight.
    pub selection_axes: Vec<u16>,
    pub token_total: u64,
    pub reduction_extent: u64,
    pub gathered_operands: usize,
    /// Whether the weight operand is the one that reads through a gather.
    pub weight_gathered: bool,
    /// Experts the gathered weight's route picks among: the gathered axis's extent, `1` for a
    /// weight read without a gather. `32` for a 32-expert mixture-of-experts stack.
    pub expert_count: u64,
    /// Whether the op is a [`BoundOpKind::RoundBatchedReduce`] read as its per-round fold: the
    /// round axis rides the z axis a tiled or grouped body would also take, so
    /// [`contraction_form`] declines it unless [`Form::RoundBatchedContraction`] is granted.
    pub round_batched: bool,
    /// The format the weight operand reads: `Some` only for a packed leaf, `None` for an unpacked
    /// weight. [`contraction_form`] reads it against [`Executes::tiled_gemm_disables`].
    pub weight_format: Option<NumericFormat>,
}

impl ProductContraction {
    /// The reading a GPU kernel serves: `None` when the op carries a selection axis, a replicated
    /// position or a routed feature position, the three roles only the CPU evaluator executes.
    #[must_use]
    pub fn plain_roles(self) -> Option<Self> {
        (self.selection_axes.is_empty()
            && self.replicated_positions.is_empty()
            && self.routed_feature_positions.is_empty())
        .then_some(self)
    }

    /// Token rows one expert's weight is read against when the route spreads `token_total` rows
    /// evenly over `expert_count` experts, rounded up: a decode step's 8 routed rows over 32
    /// experts is 1, a 1000-token prefill with 8 slots each is 250. A dense weight is its own one
    /// expert, so this is `token_total`.
    #[must_use]
    pub fn expected_tokens_per_expert(&self) -> u64 {
        self.token_total.div_ceil(self.expert_count.max(1))
    }

    /// The one feature position a tiled matmul walks: the last position the weight owns.
    #[must_use]
    pub fn tile_feature(&self) -> Option<usize> {
        self.feature_positions.last().copied()
    }

    /// The one token position a tiled matmul walks: the first position the activation owns.
    #[must_use]
    pub fn tile_token(&self) -> Option<usize> {
        self.token_positions.first().copied()
    }

    /// The output axes the activation moves along over more than one coordinate: the token
    /// positions and batch positions it strides, in `output_axes` order. A routed position the
    /// activation does not stride is the expert route's, not the activation's, so it is left out.
    #[must_use]
    pub fn activation_varying_axes(
        &self,
        extents: &[u64],
        output_axes: &[u16],
        activation: &Layout,
    ) -> Vec<u16> {
        let mut positions: Vec<usize> = self
            .token_positions
            .iter()
            .chain(&self.batch_positions)
            .copied()
            .collect();
        positions.sort_unstable();
        positions
            .into_iter()
            .map(|position| output_axes[position])
            .filter(|&axis| activation.stride(axis) != 0 && extents[usize::from(axis)] != 1)
            .collect()
    }

    /// The positions a tiled matmul runs one matrix over: every batch position, every feature
    /// position but the tile's, and every token position but the tile's, in `output_axes` order.
    #[must_use]
    pub fn depth_positions(&self, output_axes: &[u16]) -> Vec<usize> {
        let feature = self.tile_feature();
        let token = self.tile_token();
        let mut depth = self.batch_positions.clone();
        depth.extend(
            self.feature_positions
                .iter()
                .copied()
                .filter(|&position| Some(position) != feature),
        );
        depth.extend(
            self.token_positions
                .iter()
                .copied()
                .filter(|&position| Some(position) != token),
        );
        depth.sort_unstable_by_key(|&position| output_axes[position]);
        depth
    }
}

/// Whether `body` is exactly one multiply of operands `first` and `second`, in either order.
#[must_use]
pub fn is_product_of(body: &ComposedBody, first: u16, second: u16) -> bool {
    let [only] = body.steps.as_slice() else {
        return false;
    };
    let (first, second) = (StepArg::Operand(first), StepArg::Operand(second));
    only.op == ScalarOp::Multiply && (only.args == [first, second] || only.args == [second, first])
}

/// How many of the op's operands read through a gather.
#[must_use]
pub fn gathered_operand_count(bound: &BoundOp) -> usize {
    bound
        .operands()
        .iter()
        .filter(|(_, _, gather, _)| gather.is_some())
        .count()
}

fn is_plain_product(body: &ComposedBody) -> bool {
    is_product_of(body, 0, 1)
}

struct AxisSplit {
    feature_positions: Vec<usize>,
    token_positions: Vec<usize>,
    routed_positions: Vec<usize>,
    batch_positions: Vec<usize>,
    replicated_positions: Vec<usize>,
    routed_feature_positions: Vec<usize>,
    selection_axes: Vec<u16>,
    token_total: u64,
    reduction_extent: u64,
}

fn route_stride(route: Option<&Layout>, axis: u16) -> i64 {
    route.map_or(0, |layout| layout.stride(axis))
}

/// A position the route moves along is a routed token position; an axis neither operand strides but the route does is a token position too.
/// A route that moves along a feature position or a reduced axis names several experts for one
/// token: those are the routed feature and selection roles, which [`ProductContraction::plain_roles`] declines.
fn split_axes(
    extents: &[u64],
    output_axes: &[u16],
    weight_layout: &Layout,
    activation_layout: &Layout,
    route: Option<&Layout>,
) -> Option<AxisSplit> {
    let mut feature_positions = Vec::new();
    let mut token_positions = Vec::new();
    let mut routed_positions = Vec::new();
    let mut batch_positions = Vec::new();
    let mut replicated_positions = Vec::new();
    let mut routed_feature_positions = Vec::new();
    for (position, &axis) in output_axes.iter().enumerate() {
        let routed = route_stride(route, axis) != 0;
        match (
            weight_layout.stride(axis) != 0,
            activation_layout.stride(axis) != 0,
            routed,
        ) {
            (true, false, false) => feature_positions.push(position),
            (true, false, true) => {
                feature_positions.push(position);
                routed_feature_positions.push(position);
            }
            (false, true, _) => {
                token_positions.push(position);
                if routed {
                    routed_positions.push(position);
                }
            }
            (false, false, true) => {
                token_positions.push(position);
                routed_positions.push(position);
            }
            (true, true, false) => batch_positions.push(position),
            (false, false, false) if extents[axis as usize] == 1 => batch_positions.push(position),
            (false, false, false) => replicated_positions.push(position),
            _ => return None,
        }
    }
    let token_axes: Vec<u16> = token_positions
        .iter()
        .map(|&position| output_axes[position])
        .collect();
    let selection_axes: Vec<u16> = (0..extents.len() as u16)
        .filter(|axis| !output_axes.contains(axis) && route_stride(route, *axis) != 0)
        .collect();
    let token_total = token_axes
        .iter()
        .map(|&axis| extents[axis as usize])
        .product();
    let reduction_extent = (0..extents.len() as u16)
        .filter(|dim| !output_axes.contains(dim))
        .map(|dim| extents[dim as usize])
        .product();
    Some(AxisSplit {
        feature_positions,
        token_positions,
        routed_positions,
        batch_positions,
        replicated_positions,
        routed_feature_positions,
        selection_axes,
        token_total,
        reduction_extent,
    })
}

/// `Some` for a `Keep::Reduce` add-from-zero whose body is one multiply of
/// operands 0 and 1, with every output position owned by exactly one of the
/// two operands: the weight (`weight` is its operand index) makes it a
/// feature position, the other operand makes it a token position. A batch
/// position refuses it; [`dense_batched_contraction`] is the batch-aware reading.
#[must_use]
pub fn product_contraction(bound: &BoundOp, weight: usize) -> Option<ProductContraction> {
    product_facts(bound, weight).filter(|facts| facts.batch_positions.is_empty())
}

/// [`product_contraction`] that also accepts output positions neither operand strides over an
/// extent of one (a leading unit batch such as conv1's `[1, ..]`): they contribute coordinate 0
/// and change no tile, so a backend's tiled body serves them as it serves the plain product.
#[must_use]
pub fn unit_batched_product_contraction(
    bound: &BoundOp,
    weight: usize,
) -> Option<ProductContraction> {
    let (BoundOpKind::Reduce { output_axes, .. }
    | BoundOpKind::RoundBatchedReduce { output_axes, .. }) = &bound.kind
    else {
        return None;
    };
    product_facts(bound, weight).filter(|facts| {
        facts
            .batch_positions
            .iter()
            .all(|&position| bound.extents[output_axes[position] as usize] == 1)
    })
}

/// The batch-aware reading of a dense two-operand product: the weight operand
/// index, and the true roles of [`axis_ownership`] for it. The weight is the
/// operand owning the last exclusively owned output position. The roles are
/// not rewritten: a backend whose dense batched matmul walks one tile reads it
/// through [`ProductContraction::tile_feature`], [`ProductContraction::tile_token`]
/// and [`ProductContraction::depth_positions`]. `None` when no position is
/// exclusively owned by each operand, or an axis neither operand strides has
/// an extent above one.
///
/// This is the shape a backend's dense batched matmul takes, for example the
/// output of `non_causal_attention_heads`.
#[must_use]
pub fn dense_batched_contraction(bound: &BoundOp) -> Option<(usize, ProductContraction)> {
    let (BoundOpKind::Reduce {
        output_axes,
        operands,
        ..
    }
    | BoundOpKind::RoundBatchedReduce {
        output_axes,
        operands,
        ..
    }) = &bound.kind
    else {
        return None;
    };
    let [first, second] = operands.as_slice() else {
        return None;
    };
    let weight = output_axes.iter().rev().find_map(|&axis| {
        match (first.1.stride(axis) != 0, second.1.stride(axis) != 0) {
            (true, false) => Some(0),
            (false, true) => Some(1),
            _ => None,
        }
    })?;
    let facts = product_facts(bound, weight)?;
    facts.tile_feature()?;
    facts.tile_token()?;
    Some((weight, facts))
}

fn product_facts(bound: &BoundOp, weight: usize) -> Option<ProductContraction> {
    let (BoundOpKind::Reduce {
        reduce_op: ScalarOp::Add,
        init: ReduceInit::Zero,
        ..
    }
    | BoundOpKind::RoundBatchedReduce {
        reduce_op: ScalarOp::Add,
        init: ReduceInit::Zero,
        ..
    }) = &bound.kind
    else {
        return None;
    };
    if !is_plain_product(bound.element_body()) {
        return None;
    }
    axis_ownership(bound, weight)?.plain_roles()
}

/// The one axis-role reading every backend and the CPU derive from: a
/// `Keep::Reduce` op over two operands, with `weight` naming the operand that
/// owns the feature positions. Each output position is a feature position (only
/// the weight strides it), a token position (only the activation or the expert
/// route moves along it), or a batch position (both stride it, or neither does
/// over an extent of one), plus the two roles only the CPU evaluator executes: a selection axis (a
/// reduced axis the expert route strides) and a replicated position (an output position no operand
/// strides over an extent above one). No reduce-op, init or body check: a caller that needs
/// a plain product applies that gate itself, as [`product_contraction`] does.
#[must_use]
pub fn axis_ownership(bound: &BoundOp, weight: usize) -> Option<ProductContraction> {
    let (BoundOpKind::Reduce {
        keep: Keep::Reduce,
        output_axes,
        operands,
        ..
    }
    | BoundOpKind::RoundBatchedReduce {
        keep: Keep::Reduce,
        output_axes,
        operands,
        ..
    }) = &bound.kind
    else {
        return None;
    };
    let [first, second] = operands.as_slice() else {
        return None;
    };
    if weight > 1 {
        return None;
    }
    let (weight_operand, activation_operand) = if weight == 0 {
        (first, second)
    } else {
        (second, first)
    };
    let route = weight_operand.2.as_ref().map(|lookup| &lookup.index_layout);
    let split = split_axes(
        &bound.extents,
        output_axes,
        &weight_operand.1,
        &activation_operand.1,
        route,
    )?;
    Some(ProductContraction {
        feature_positions: split.feature_positions,
        token_positions: split.token_positions,
        routed_positions: split.routed_positions,
        batch_positions: split.batch_positions,
        replicated_positions: split.replicated_positions,
        routed_feature_positions: split.routed_feature_positions,
        selection_axes: split.selection_axes,
        token_total: split.token_total,
        reduction_extent: split.reduction_extent,
        gathered_operands: gathered_operand_count(bound),
        weight_gathered: weight_operand.2.is_some(),
        expert_count: weight_operand
            .2
            .as_ref()
            .map_or(1, |lookup| lookup.extent.max(1)),
        round_batched: matches!(bound.kind, BoundOpKind::RoundBatchedReduce { .. }),
        weight_format: bound.operand_formats().nth(weight).flatten(),
    })
}

/// How a backend executes one product contraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContractionForm {
    /// One tiled kernel over a dense weight shared by several token rows.
    Tiled,
    /// One tiled kernel per expert over the tokens routed to it.
    Grouped,
    /// Neither: each output row is reduced on its own.
    Rowwise,
}

const NO_WEIGHT_SLOT: &str = "no weight slot: not a two-operand product";
const NO_CONTRACTION_LIMITS: &str = "device states no contraction limits";
const TILED_NOT_GRANTED: &str = "tiled form not granted";
const GROUPED_NOT_GRANTED: &str = "grouped form not granted";
const BELOW_TILED_MINIMUM: &str = "token total below the tiled minimum";
const BELOW_GROUPED_MINIMUM: &str = "expected tokens per expert below the grouped minimum";
const MULTIPLE_GATHERED_OPERANDS: &str = "more than one gathered operand";
const WEIGHT_NOT_GATHERED: &str = "the weight is not the gathered operand";
const UNSAFE_EXPERT_SOURCES: &str = "device runs the unsafe expert sources";
const TILED_GEMM_DISABLED_FOR_FORMAT: &str = "device keeps the weight's format off the tiled gemm";
const ROUND_BATCHED_NOT_GRANTED: &str = "round-batched contraction form not granted";

/// The one choice between tiled, grouped and row-wise execution: a gathered
/// weight, the only gathered operand, whose route follows the token axes takes the grouped form, a dense weight the
/// tiled one, each only when `executes` grants the form and the token rows
/// reach its minimum.
#[must_use]
pub fn contraction_form(facts: &ProductContraction, executes: &Executes) -> ContractionForm {
    contraction_outcome(facts, executes).unwrap_or(ContractionForm::Rowwise)
}

/// Why [`contraction_form`] is row-wise: `None` when it is tiled or grouped. `facts` is `None`
/// for an op with no weight slot, which has no form to decide. The same decision as
/// [`contraction_form`], read for its cause.
#[must_use]
pub fn contraction_form_cause(
    facts: Option<&ProductContraction>,
    executes: &Executes,
) -> Option<&'static str> {
    match facts {
        Some(facts) => contraction_outcome(facts, executes).err(),
        None => Some(NO_WEIGHT_SLOT),
    }
}

fn contraction_outcome(
    facts: &ProductContraction,
    executes: &Executes,
) -> Result<ContractionForm, &'static str> {
    let limits = executes.contraction.ok_or(NO_CONTRACTION_LIMITS)?;
    if executes.unsafe_expert_sources {
        return Err(UNSAFE_EXPERT_SOURCES);
    }
    if facts
        .weight_format
        .is_some_and(|format| executes.tiled_gemm_disables(&format))
    {
        return Err(TILED_GEMM_DISABLED_FOR_FORMAT);
    }
    if facts.round_batched && !executes.forms.contains(Form::RoundBatchedContraction) {
        return Err(ROUND_BATCHED_NOT_GRANTED);
    }
    if facts.gathered_operands > 0 {
        if facts.gathered_operands != 1 {
            return Err(MULTIPLE_GATHERED_OPERANDS);
        }
        if !facts.weight_gathered {
            return Err(WEIGHT_NOT_GATHERED);
        }
        if !executes.forms.contains(Form::GroupedContraction) {
            return Err(GROUPED_NOT_GRANTED);
        }
        return if facts.expected_tokens_per_expert() >= limits.grouped_min_tokens {
            Ok(ContractionForm::Grouped)
        } else {
            Err(BELOW_GROUPED_MINIMUM)
        };
    }
    if !executes.forms.contains(Form::TiledContraction) {
        return Err(TILED_NOT_GRANTED);
    }
    if facts.token_total >= limits.tiled_min_tokens_for(facts.weight_format.as_ref()) {
        Ok(ContractionForm::Tiled)
    } else {
        Err(BELOW_TILED_MINIMUM)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::op::{Extent, append};
    use proxima_numeric::{DType, Numerics};

    fn layout(strides: &[i64]) -> Layout {
        Layout {
            base: 0,
            strides: strides.iter().copied().collect(),
        }
    }

    fn dense_split(
        extents: &[u64],
        weight_strides: &[i64],
        activation_strides: &[i64],
    ) -> Option<(Vec<usize>, Vec<usize>, u64, u64)> {
        split_axes(
            extents,
            &[0, 1],
            &layout(weight_strides),
            &layout(activation_strides),
            None,
        )
        .map(|split| {
            (
                split.feature_positions,
                split.token_positions,
                split.token_total,
                split.reduction_extent,
            )
        })
    }

    #[test]
    fn a_route_moving_along_a_token_axis_reports_it_routed() {
        let route = layout(&[0, 1, 0]);
        let split = split_axes(
            &[8, 4, 32],
            &[0, 1],
            &layout(&[32, 0, 1]),
            &layout(&[0, 0, 1]),
            Some(&route),
        )
        .expect("routed");
        assert_eq!(split.feature_positions, vec![0]);
        assert_eq!(split.token_positions, vec![1]);
        assert_eq!(split.routed_positions, vec![1]);
        assert_eq!(split.token_total, 4);
    }

    #[test]
    fn a_route_moving_along_a_feature_axis_is_a_routed_feature_position_the_gpu_reading_declines() {
        let route = layout(&[1, 1, 0]);
        let split = split_axes(
            &[8, 4, 32],
            &[0, 1],
            &layout(&[32, 0, 1]),
            &layout(&[0, 0, 1]),
            Some(&route),
        )
        .expect("routed feature");
        assert_eq!(split.feature_positions, vec![0]);
        assert_eq!(split.routed_feature_positions, vec![0]);
        assert!(split.routed_positions.contains(&1));
    }

    #[test]
    fn a_route_moving_along_the_reduction_axis_is_a_selection_axis_the_gpu_reading_declines() {
        let route = layout(&[0, 1, 1]);
        let split = split_axes(
            &[8, 4, 32],
            &[0, 1],
            &layout(&[32, 0, 1]),
            &layout(&[0, 0, 1]),
            Some(&route),
        )
        .expect("selection");
        assert_eq!(split.selection_axes, vec![2]);
        assert_eq!(split.token_positions, vec![1]);
    }

    #[test]
    fn a_dense_product_splits_feature_and_token_axes_and_totals_both_extents() {
        let (features, tokens, token_total, reduction) =
            dense_split(&[8, 4, 32], &[32, 0, 1], &[0, 32, 1]).expect("dense");
        assert_eq!(features, vec![0]);
        assert_eq!(tokens, vec![1]);
        assert_eq!(token_total, 4);
        assert_eq!(reduction, 32);
    }

    #[test]
    fn a_single_token_product_has_a_token_total_of_one() {
        let (_, tokens, token_total, _) =
            dense_split(&[8, 1, 32], &[32, 0, 1], &[0, 32, 1]).expect("single token");
        assert_eq!(tokens, vec![1]);
        assert_eq!(token_total, 1);
    }

    #[test]
    fn swapping_which_operand_is_the_weight_swaps_feature_and_token_positions() {
        let (features, tokens, token_total, _) =
            dense_split(&[8, 4, 32], &[0, 32, 1], &[32, 0, 1]).expect("swapped");
        assert_eq!(features, vec![1]);
        assert_eq!(tokens, vec![0]);
        assert_eq!(token_total, 8);
    }

    #[test]
    fn an_output_axis_both_operands_stride_is_a_batch_position() {
        let split = split_axes(
            &[8, 4, 32],
            &[0, 1],
            &layout(&[32, 32, 1]),
            &layout(&[0, 32, 1]),
            None,
        )
        .expect("batched");
        assert_eq!(split.feature_positions, vec![0]);
        assert!(split.token_positions.is_empty());
        assert_eq!(split.batch_positions, vec![1]);
    }

    #[test]
    fn an_axis_neither_operand_strides_is_a_batch_position_only_at_extent_one() {
        let weight = layout(&[32, 0, 1]);
        let activation = layout(&[0, 0, 1]);
        let broadcast = split_axes(&[8, 1, 32], &[0, 1], &weight, &activation, None)
            .expect("an extent of one broadcasts");
        assert_eq!(broadcast.batch_positions, vec![1]);
        let replicated = split_axes(&[8, 4, 32], &[0, 1], &weight, &activation, None)
            .expect("an unowned axis above one is replicated");
        assert_eq!(replicated.replicated_positions, vec![1]);
        assert!(replicated.batch_positions.is_empty());
    }

    #[test]
    fn a_dense_product_has_no_batch_positions_and_a_batched_one_is_not_a_product_contraction() {
        let bound = bound_contraction(&contraction_program(4));
        assert!(
            product_contraction(&bound, 1)
                .expect("a dense product")
                .batch_positions
                .is_empty()
        );
        let batched = batched_contractions(&attention_program(3, 5, 2));
        assert!(!batched.is_empty());
        for (bound, weight, _) in &batched {
            assert_eq!(product_contraction(bound, *weight), None);
        }
    }

    #[test]
    fn a_multiply_of_either_operand_order_is_a_plain_product() {
        let swapped = ComposedBody {
            steps: vec![BodyStep {
                op: ScalarOp::Multiply,
                args: vec![StepArg::Operand(1), StepArg::Operand(0)],
            }],
        };
        assert!(is_plain_product(&ComposedBody::leaf(ScalarOp::Multiply)));
        assert!(is_plain_product(&swapped));
    }

    #[test]
    fn a_non_product_body_is_refused() {
        assert!(!is_plain_product(&ComposedBody::leaf(ScalarOp::Add)));
    }
    fn activation_dtype() -> DType {
        Numerics::default()
            .activation
            .to_dtype()
            .expect("the reference activation is a scalar format")
    }

    fn contraction_program(tokens: u32) -> Vec<Op> {
        let dtype = activation_dtype();
        let mut program = Vec::new();
        let activation = append(
            &mut program,
            Op::Input {
                dtype,
                shape: alloc::vec![Extent::Static(tokens), Extent::Static(16)],
                name: None,
            },
        );
        let weight = append(
            &mut program,
            Op::Input {
                dtype,
                shape: alloc::vec![Extent::Static(16), Extent::Static(8)],
                name: None,
            },
        );
        let product = append(
            &mut program,
            Op::Elementwise {
                dtype,
                body: ScalarOp::Multiply,
                operands: alloc::vec![
                    (activation, IndexMap::Affine(map::projection(3, &[0, 2]))),
                    (weight, IndexMap::Affine(map::projection(3, &[2, 1]))),
                ],
                name: None,
            },
        );
        append(
            &mut program,
            Op::Reduce(Reduce {
                dtype,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: product,
                in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
                out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        program
    }

    fn bound_contraction(program: &[Op]) -> BoundOp {
        let shapes = shape::infer(program, &[]).expect("the program infers");
        let output = NodeId((program.len() - 1) as u32);
        let mut built = bind(program, &shapes, &[output], NumericPolicy::bit_exact())
            .expect("the program binds");
        assert_eq!(built.len(), 1, "the product fuses into its reduce");
        built.remove(0)
    }

    #[test]
    fn a_bound_dense_product_reports_its_feature_and_token_split() {
        let bound = bound_contraction(&contraction_program(4));
        let contraction = product_contraction(&bound, 1).expect("a dense product");
        assert_eq!(contraction.feature_positions, vec![1]);
        assert_eq!(contraction.token_positions, vec![0]);
        assert_eq!(contraction.token_total, 4);
        assert_eq!(contraction.reduction_extent, 16);
        assert_eq!(contraction.gathered_operands, 0);
    }

    #[test]
    fn a_projection_reads_features_from_the_weight_and_tokens_from_the_activation_with_no_batch() {
        let bound = bound_contraction(&contraction_program(4));
        let (weight, facts) = dense_batched_contraction(&bound).expect("a projection");
        assert!(
            bound.operands()[weight].1.stride(1) != 0,
            "the weight strides the out axis"
        );
        assert_eq!(facts.feature_positions, vec![1]);
        assert_eq!(facts.token_positions, vec![0]);
        assert!(facts.batch_positions.is_empty());
        assert_eq!(facts.token_total, 4);
        assert_eq!(facts.reduction_extent, 16);
    }

    const ATTENTION_HEADS: u32 = 3;

    fn attention_program(queries: u32, keys: u32, head_dim: u32) -> Vec<Op> {
        let dtype = activation_dtype();
        let leaf = |program: &mut Vec<Op>, name: &str, shape: &[u32]| {
            let extents = shape.iter().map(|&size| Extent::Static(size)).collect();
            crate::spec::input_leaf(program, dtype, extents, name)
        };
        let mut program = Vec::new();
        let query = leaf(&mut program, "q", &[queries, ATTENTION_HEADS, head_dim]);
        let key = leaf(&mut program, "k", &[keys, ATTENTION_HEADS, head_dim]);
        let value = leaf(&mut program, "v", &[keys, ATTENTION_HEADS, head_dim]);
        let inv_sqrt =
            crate::spec::scalar_constant_like(&mut program, 0.5, query).expect("scale builds");
        crate::spec::non_causal_attention_heads(
            &mut program,
            &[(query, key)],
            value,
            inv_sqrt,
            "u",
            "i",
            "d",
        )
        .expect("attention builds");
        program
    }

    fn batched_contractions(program: &[Op]) -> Vec<(BoundOp, usize, ProductContraction)> {
        let shapes = shape::infer(program, &[]).expect("the attention infers");
        let output = NodeId((program.len() - 1) as u32);
        bind(program, &shapes, &[output], NumericPolicy::bit_exact())
            .expect("the attention binds")
            .into_iter()
            .filter_map(|bound| {
                dense_batched_contraction(&bound).map(|(weight, facts)| (bound, weight, facts))
            })
            .collect()
    }

    #[test]
    fn attention_scores_and_values_are_batched_over_heads_with_query_rows_as_tokens() {
        let (queries, keys, head_dim) = (3, 5, 2);
        let batched = batched_contractions(&attention_program(queries, keys, head_dim));
        assert_eq!(
            batched.len(),
            2,
            "the score product and the value product are the dense batched contractions"
        );
        for (_, _, facts) in &batched {
            assert_eq!(
                facts.batch_positions,
                vec![0],
                "the head axis leads the output"
            );
            assert_eq!(
                facts.token_positions,
                vec![1],
                "the query axis is the token position"
            );
            assert_eq!(facts.feature_positions, vec![2]);
            assert_eq!(facts.token_total, u64::from(queries));
        }
        let mut reductions: Vec<u64> = batched
            .iter()
            .map(|(_, _, facts)| facts.reduction_extent)
            .collect();
        reductions.sort_unstable();
        assert_eq!(reductions, vec![u64::from(head_dim), u64::from(keys)]);
    }

    #[test]
    fn a_decode_shaped_attention_keeps_the_head_axis_batched_not_a_token() {
        let batched = batched_contractions(&attention_program(1, 5, 2));
        assert_eq!(batched.len(), 2);
        for (_, _, facts) in &batched {
            assert_eq!(facts.batch_positions, vec![0]);
            assert_eq!(facts.token_total, 1);
        }
    }

    #[test]
    fn a_bound_single_token_product_has_a_token_total_of_one() {
        let bound = bound_contraction(&contraction_program(1));
        assert_eq!(
            product_contraction(&bound, 1)
                .expect("a decode product")
                .token_total,
            1
        );
    }

    fn gathered_program() -> Vec<Op> {
        let dtype = activation_dtype();
        let mut program = Vec::new();
        let stack = append(
            &mut program,
            Op::Input {
                dtype,
                shape: alloc::vec![Extent::Static(3), Extent::Static(16), Extent::Static(8)],
                name: None,
            },
        );
        let route = append(
            &mut program,
            Op::Input {
                dtype,
                shape: alloc::vec![Extent::Static(2)],
                name: None,
            },
        );
        let activation = append(
            &mut program,
            Op::Input {
                dtype,
                shape: alloc::vec![Extent::Static(2), Extent::Static(16)],
                name: None,
            },
        );
        let product = crate::spec::gathered_expert_product(&mut program, stack, route, activation);
        append(
            &mut program,
            Op::Reduce(Reduce {
                dtype,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: product,
                in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
                out_map: IndexMap::Affine(map::projection(3, &[0, 2])),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        program
    }

    #[test]
    fn a_bound_gathered_weight_counts_one_gathered_operand() {
        let bound = bound_contraction(&gathered_program());
        assert_eq!(gathered_operand_count(&bound), 1);
        assert_eq!(
            product_contraction(&bound, 0)
                .expect("a gathered product")
                .gathered_operands,
            1
        );
    }

    fn contraction_executes(min_tokens: u64) -> Executes {
        Executes::BASE
            .with(Form::TiledContraction)
            .with(Form::GroupedContraction)
            .with_contraction(ContractionLimits::new(min_tokens, min_tokens))
    }

    fn facts_of(program: &[Op], weight: usize) -> ProductContraction {
        product_contraction(&bound_contraction(program), weight).expect("a product contraction")
    }

    #[test]
    fn a_gathered_weight_with_routed_token_axes_is_grouped_under_a_granting_executor() {
        let facts = facts_of(&gathered_program(), 0);
        assert_eq!(facts.routed_positions, vec![0]);
        assert_eq!(
            contraction_form(&facts, &contraction_executes(1)),
            ContractionForm::Grouped
        );
    }

    #[test]
    fn a_gathered_weight_reads_its_expert_count_from_the_gathered_axis() {
        let facts = facts_of(&gathered_program(), 0);
        assert_eq!(facts.expert_count, 3);
        assert_eq!(facts.token_total, 2);
        assert_eq!(facts.expected_tokens_per_expert(), 1);
        assert_eq!(facts_of(&contraction_program(5), 1).expert_count, 1);
    }

    #[test]
    fn expected_tokens_per_expert_rounds_up_and_a_dense_weight_is_its_own_expert() {
        let decode = ProductContraction {
            token_total: 8,
            expert_count: 32,
            ..facts_of(&gathered_program(), 0)
        };
        let prefill = ProductContraction {
            token_total: 8000,
            expert_count: 32,
            ..facts_of(&gathered_program(), 0)
        };
        let dense = facts_of(&contraction_program(5), 1);
        assert_eq!(decode.expected_tokens_per_expert(), 1);
        assert_eq!(prefill.expected_tokens_per_expert(), 250);
        assert_eq!(dense.expected_tokens_per_expert(), dense.token_total);
    }

    #[test]
    fn a_decode_step_over_many_experts_is_rowwise_though_its_routed_total_reaches_the_minimum() {
        let decode = ProductContraction {
            token_total: 8,
            expert_count: 32,
            ..facts_of(&gathered_program(), 0)
        };
        let executes = contraction_executes(2);
        assert_eq!(
            contraction_form(&decode, &executes),
            ContractionForm::Rowwise
        );
        assert_eq!(
            contraction_form_cause(Some(&decode), &executes),
            Some(BELOW_GROUPED_MINIMUM)
        );
        let wide = ProductContraction {
            token_total: 64,
            ..decode
        };
        assert_eq!(contraction_form(&wide, &executes), ContractionForm::Grouped);
    }

    #[test]
    fn a_gathered_weight_is_rowwise_under_an_executor_that_grants_neither_form() {
        let facts = facts_of(&gathered_program(), 0);
        assert_eq!(
            contraction_form(&facts, &Executes::BASE),
            ContractionForm::Rowwise
        );
        let tiled_only = Executes::BASE
            .with(Form::TiledContraction)
            .with_contraction(ContractionLimits::tiled_only(1));
        assert_eq!(
            contraction_form(&facts, &tiled_only),
            ContractionForm::Rowwise
        );
    }

    #[test]
    fn a_gathered_weight_is_flagged_and_a_second_gathered_operand_is_rowwise() {
        let facts = facts_of(&gathered_program(), 0);
        assert!(facts.weight_gathered);
        let two = ProductContraction {
            gathered_operands: 2,
            ..facts
        };
        assert_eq!(
            contraction_form(&two, &contraction_executes(2)),
            ContractionForm::Rowwise
        );
    }

    #[test]
    fn a_gathered_activation_with_a_dense_weight_is_rowwise() {
        let facts = facts_of(&gathered_program(), 0);
        let activation_gathered = ProductContraction {
            weight_gathered: false,
            ..facts
        };
        assert_eq!(
            contraction_form(&activation_gathered, &contraction_executes(2)),
            ContractionForm::Rowwise
        );
    }

    #[test]
    fn a_gathered_weight_below_the_grouped_minimum_is_rowwise() {
        let facts = facts_of(&gathered_program(), 0);
        assert_eq!(
            contraction_form(&facts, &contraction_executes(2)),
            ContractionForm::Rowwise
        );
    }

    #[test]
    fn a_dense_product_below_the_tiled_minimum_is_rowwise_and_at_it_is_tiled() {
        let executes = contraction_executes(4);
        let below = facts_of(&contraction_program(3), 1);
        let at = facts_of(&contraction_program(4), 1);
        assert_eq!(
            contraction_form(&below, &executes),
            ContractionForm::Rowwise
        );
        assert_eq!(contraction_form(&at, &executes), ContractionForm::Tiled);
    }

    #[test]
    fn an_early_tiled_format_tiles_below_the_shared_minimum_and_other_formats_do_not() {
        let [early, other] = [NumericFormat::ALL[0], NumericFormat::ALL[1]];
        let executes = Executes::BASE
            .with(Form::TiledContraction)
            .with_contraction(ContractionLimits::new(4, 4).with_early_tiled(&[early], 2));
        let facts = |format| ProductContraction {
            weight_format: Some(format),
            ..facts_of(&contraction_program(2), 1)
        };

        assert_eq!(
            contraction_form(&facts(early), &executes),
            ContractionForm::Tiled
        );
        assert_eq!(
            contraction_form(&facts(other), &executes),
            ContractionForm::Rowwise
        );
        assert_eq!(
            contraction_form_cause(Some(&facts(other)), &executes),
            Some(BELOW_TILED_MINIMUM)
        );
    }

    #[test]
    fn an_early_tiled_format_still_waits_for_its_own_early_minimum() {
        let early = NumericFormat::ALL[0];
        let executes = Executes::BASE
            .with(Form::TiledContraction)
            .with_contraction(ContractionLimits::new(8, 8).with_early_tiled(&[early], 3));
        let facts = |tokens| ProductContraction {
            weight_format: Some(early),
            ..facts_of(&contraction_program(tokens), 1)
        };

        assert_eq!(
            contraction_form(&facts(2), &executes),
            ContractionForm::Rowwise
        );
        assert_eq!(
            contraction_form(&facts(3), &executes),
            ContractionForm::Tiled
        );
    }

    #[test]
    fn intersecting_limits_keeps_an_early_format_only_when_both_name_it() {
        let [first, second] = [NumericFormat::ALL[0], NumericFormat::ALL[1]];
        let left = ContractionLimits::new(8, 8).with_early_tiled(&[first, second], 2);
        let right = ContractionLimits::new(4, 4).with_early_tiled(&[first], 3);
        let both = left.intersect(right);

        assert_eq!(both.tiled_min_tokens_for(Some(&first)), 3);
        assert_eq!(both.tiled_min_tokens_for(Some(&second)), 8);
        assert_eq!(both.tiled_min_tokens_for(None), 8);
    }

    #[test]
    fn a_dense_product_is_rowwise_without_the_tiled_grant() {
        let facts = facts_of(&contraction_program(4), 1);
        assert_eq!(
            contraction_form(&facts, &Executes::BASE),
            ContractionForm::Rowwise
        );
        let limits_only = Executes::BASE.with_contraction(ContractionLimits::tiled_only(1));
        assert_eq!(
            contraction_form(&facts, &limits_only),
            ContractionForm::Rowwise
        );
    }

    #[test]
    fn each_rowwise_form_states_its_own_cause() {
        let gathered = facts_of(&gathered_program(), 0);
        let dense = facts_of(&contraction_program(3), 1);
        let two = ProductContraction {
            gathered_operands: 2,
            ..gathered.clone()
        };
        let grouped_ungranted = Executes::BASE
            .with(Form::TiledContraction)
            .with_contraction(ContractionLimits::tiled_only(1));
        let activation_gathered = ProductContraction {
            weight_gathered: false,
            ..gathered.clone()
        };
        let cases = [
            (Some(&dense), Executes::BASE, NO_CONTRACTION_LIMITS),
            (
                Some(&dense),
                Executes::BASE.with_contraction(ContractionLimits::tiled_only(1)),
                TILED_NOT_GRANTED,
            ),
            (Some(&dense), contraction_executes(4), BELOW_TILED_MINIMUM),
            (
                Some(&two),
                contraction_executes(2),
                MULTIPLE_GATHERED_OPERANDS,
            ),
            (
                Some(&activation_gathered),
                contraction_executes(2),
                WEIGHT_NOT_GATHERED,
            ),
            (Some(&gathered), grouped_ungranted, GROUPED_NOT_GRANTED),
            (
                Some(&gathered),
                contraction_executes(u64::MAX),
                BELOW_GROUPED_MINIMUM,
            ),
            (None, contraction_executes(2), NO_WEIGHT_SLOT),
        ];
        let causes: Vec<&str> = cases
            .iter()
            .map(|(facts, executes, _)| {
                contraction_form_cause(*facts, executes).expect("each case is rowwise")
            })
            .collect();
        for ((_, _, expected), cause) in cases.iter().zip(&causes) {
            assert_eq!(cause, expected);
        }
        let mut distinct = causes.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), cases.len());
    }

    #[test]
    fn unsafe_expert_sources_refuse_the_tiled_and_grouped_forms_with_their_cause() {
        let executes = contraction_executes(2).with_unsafe_expert_sources(true);
        for facts in [
            facts_of(&contraction_program(4), 1),
            facts_of(&gathered_program(), 0),
        ] {
            assert_eq!(
                contraction_form(&facts, &executes),
                ContractionForm::Rowwise
            );
            assert_eq!(
                contraction_form_cause(Some(&facts), &executes),
                Some(UNSAFE_EXPERT_SOURCES)
            );
        }
    }

    #[test]
    fn a_disabled_weight_format_refuses_the_tiled_and_grouped_forms_with_its_cause() {
        for format in NumericFormat::ALL {
            let executes = contraction_executes(2).with_tiled_gemm_disabled(&[format]);
            for facts in [
                facts_of(&contraction_program(4), 1),
                facts_of(&gathered_program(), 0),
            ] {
                let facts = ProductContraction {
                    weight_format: Some(format),
                    ..facts
                };
                assert_eq!(
                    contraction_form(&facts, &executes),
                    ContractionForm::Rowwise
                );
                assert_eq!(
                    contraction_form_cause(Some(&facts), &executes),
                    Some(TILED_GEMM_DISABLED_FOR_FORMAT)
                );
            }
        }
    }

    #[test]
    fn an_enabled_weight_format_is_tiled_or_grouped_at_and_above_the_minimum() {
        let disabled = NumericFormat::ALL[0];
        let executes = contraction_executes(4).with_tiled_gemm_disabled(&[disabled]);
        let enabled = NumericFormat::ALL
            .iter()
            .copied()
            .filter(|format| !executes.tiled_gemm_disables(format));
        let mut checked = 0;
        for format in enabled {
            let dense = ProductContraction {
                weight_format: Some(format),
                ..facts_of(&contraction_program(5), 1)
            };
            let gathered = ProductContraction {
                weight_format: Some(format),
                token_total: 4,
                expert_count: 1,
                ..facts_of(&gathered_program(), 0)
            };
            assert_eq!(contraction_form(&dense, &executes), ContractionForm::Tiled);
            assert_eq!(
                contraction_form(&gathered, &executes),
                ContractionForm::Grouped
            );
            checked += 1;
        }
        assert!(checked > 0);
    }

    #[test]
    fn a_granted_form_at_its_minimum_has_no_rowwise_cause() {
        let dense = facts_of(&contraction_program(4), 1);
        assert_eq!(
            contraction_form_cause(Some(&dense), &contraction_executes(4)),
            None
        );
    }

    #[test]
    fn a_bound_max_reduce_is_not_a_product_contraction() {
        let mut program = contraction_program(4);
        let Some(Op::Reduce(reduce)) = program.last_mut() else {
            panic!("the fixture ends in a reduce");
        };
        reduce.body = ScalarOp::Maximum;
        assert_eq!(product_contraction(&bound_contraction(&program), 1), None);
    }

    #[test]
    fn axis_ownership_reads_the_roles_of_a_max_reduce_the_product_gate_refuses() {
        let mut program = contraction_program(4);
        let Some(Op::Reduce(reduce)) = program.last_mut() else {
            panic!("the fixture ends in a reduce");
        };
        reduce.body = ScalarOp::Maximum;
        let bound = bound_contraction(&program);
        let owned = axis_ownership(&bound, 1).expect("ownership needs no product body");
        assert_eq!(owned.feature_positions, vec![1]);
        assert_eq!(owned.token_positions, vec![0]);
        assert_eq!(axis_ownership(&bound, 2), None);
    }

    #[test]
    fn axis_ownership_keeps_the_batch_positions_the_product_contraction_refuses() {
        let batched = batched_contractions(&attention_program(3, 5, 2));
        for (bound, weight, _) in &batched {
            let owned = axis_ownership(bound, *weight).expect("attention has ownership");
            assert_eq!(owned.batch_positions, vec![0]);
        }
    }
}
