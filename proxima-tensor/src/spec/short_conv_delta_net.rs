use core::num::NonZeroU32;

use super::*;

/// A fixed-width causal depthwise convolution (`l_cache` taps, one weight per
/// channel per tap, no cross-channel mixing), built from the existing
/// `Input`/`Elementwise`/`Reduce`/`Iota`/`Constant` vocabulary with no new
/// `Op` -- the pipe question this crate's own rule forces before any new
/// type, answered by writing the expression below rather than by arguing for
/// one.
///
/// `specs/conv2d.toml`'s own doc already proved the naive route is closed:
/// windowing `x` directly with a negative-offset `Affine` map
/// (`s-(l_cache-1)+l`) fails `shape::bounds_check` globally, because an
/// iteration axis always starts at 0 and the check is over the *whole*
/// symbolic extent, not per element -- at `s=0, l=0` the window reaches
/// index `-(l_cache-1)`, unconditionally out of bounds regardless of how
/// large the buffer is. `conv2d.toml` closes that gap by pre-padding its
/// input's own data; this crate's op set has no concat/pad primitive to build
/// that padding for an internal (not caller-supplied) tensor, so this
/// function takes a different, still-existing-primitives route: it never
/// forms the negative index at all.
///
/// `raw_position = s + l - (l_cache - 1)` is computed as data (two `Iota`s
/// plus a `Constant` offset, exactly [`causal_mask`]'s own `is_future`
/// composition), `clamped_position = max(raw_position, 0)` (always inside
/// `[0, s_max]`, since `raw_position`'s own maximum, reached at
/// `l = l_cache - 1`, is exactly `s`), and `clamped_position` addresses `x`
/// through [`IndexMap::Computed`] -- the same gather
/// [`gathered_expert_product`] already uses to read a data-dependent row.
/// Taps whose *unclamped* position is negative (real left-padding) are zeroed
/// post-gather via `Select`, mirroring how [`causal_mask`] masks attention
/// scores rather than ever reading an invalid position.
pub fn causal_conv1d(
    program: &mut Vec<Op>,
    x: NodeId,
    weight: NodeId,
    l_cache: u32,
) -> Result<NodeId, TensorError> {
    causal_conv1d_with_history(program, x, weight, l_cache, 1, None, &[1])
}

/// `tap * dilation` as data, except at dilation 1 where the identity keeps an
/// existing program byte-identical.
fn dilated_tap_index(
    program: &mut Vec<Op>,
    tap_index: NodeId,
    dilation: u32,
) -> Result<NodeId, TensorError> {
    if dilation == 1 {
        return Ok(tap_index);
    }
    let dilation_constant = scalar_constant_like(program, dilation as _, tap_index)?;
    elementwise_like(
        program,
        tap_index,
        ScalarOp::Multiply,
        &[(tap_index, "l->l"), (dilation_constant, "->l")],
    )
}

/// Iteration letters for x's trailing channel axes; `l` and `s` already name
/// the tap and sequence axes.
const CHANNEL_AXIS_LETTERS: &str = "de";

/// [`causal_conv1d`] with an explicit dilation: tap `l` reads
/// `s - (l_cache - 1 - l) * dilation`, and `history` must hold
/// `(l_cache - 1) * dilation` positions.
///
/// `x` is `[tokens, c0, c1, ...]`: its channels may span one or two trailing
/// axes, whose extents `channel_extents` gives outermost first. The weight
/// and the history stay flat over the product of those axes -- one weight
/// per flat channel per tap -- addressed as `e1*c0 + c1`. A single channel
/// axis needs no extent (`&[1]`): the operand's own width already sizes it.
pub(super) fn causal_conv1d_with_history(
    program: &mut Vec<Op>,
    x: NodeId,
    weight: NodeId,
    l_cache: u32,
    dilation: u32,
    history: Option<NodeId>,
    channel_extents: &[u32],
) -> Result<NodeId, TensorError> {
    check_conv_config(l_cache, dilation, channel_extents)?;
    let spaces = conv_spaces(channel_extents);

    let positions = window_positions(program, l_cache, dilation)?;
    let windowed = gathered_x_window(program, x, &positions, &spaces, channel_extents);
    let missing_tap = history_missing_tap(program, history, weight, &positions, &spaces, l_cache)?;
    let missing_map = missing_tap_map(history.is_some() && l_cache > 1, &spaces);
    mask_and_sum(
        program,
        windowed,
        weight,
        missing_tap,
        &missing_map,
        &positions,
        &spaces,
    )
}

/// The iteration-space strings and channel addressing shared by the
/// convolution's gathers.
struct ConvSpaces {
    iter_rank: u16,
    space: String,
    identity: String,
    out_space: String,
    valid_space: String,
    weight_map: String,
    channel_axis: AxisIndex,
}

/// The window addresses and masks the convolution's gathers read.
struct WindowPositions {
    clamped_position: NodeId,
    sequence_plus_tap: NodeId,
    is_valid: NodeId,
    zero: NodeId,
}

fn check_conv_config(
    l_cache: u32,
    dilation: u32,
    channel_extents: &[u32],
) -> Result<(), TensorError> {
    if l_cache == 0 {
        return Err(TensorError::InvalidConvConfig { l_cache });
    }
    if dilation == 0 {
        return Err(TensorError::InvalidConvDilation { dilation });
    }
    if channel_extents.is_empty() || channel_extents.len() > CHANNEL_AXIS_LETTERS.len() {
        return Err(TensorError::InvalidConvChannelAxes {
            axes: channel_extents.len(),
        });
    }
    Ok(())
}

fn conv_spaces(channel_extents: &[u32]) -> ConvSpaces {
    let letters = &CHANNEL_AXIS_LETTERS[..channel_extents.len()];
    let iter_rank = 2 + channel_extents.len() as u16;
    let space = alloc::format!("sl{letters}");
    let identity = alloc::format!("{space}->{space}");
    let out_space = alloc::format!("s{letters}->{space}");
    let valid_space = alloc::format!("sl->{space}");
    let strides = row_major_strides(channel_extents);
    let weight_map = alloc::format!("{},l->{space}", channel_expression(letters, &strides));
    let channel_axis = affine_channel_axis(&strides, channel_extents);
    ConvSpaces {
        iter_rank,
        space,
        identity,
        out_space,
        valid_space,
        weight_map,
        channel_axis,
    }
}

fn row_major_strides(channel_extents: &[u32]) -> Vec<i32> {
    let mut strides = alloc::vec![1i32; channel_extents.len()];
    for position in (0..channel_extents.len().saturating_sub(1)).rev() {
        strides[position] = strides[position + 1] * channel_extents[position + 1] as i32;
    }
    strides
}

fn channel_expression(letters: &str, strides: &[i32]) -> String {
    let mut channel_expression = alloc::string::String::new();
    for (letter, stride) in letters.chars().zip(strides.iter()) {
        if !channel_expression.is_empty() {
            channel_expression.push('+');
        }
        if *stride != 1 {
            channel_expression.push_str(&alloc::format!("{stride}*"));
        }
        channel_expression.push(letter);
    }
    channel_expression
}

fn affine_channel_axis(strides: &[i32], channel_extents: &[u32]) -> AxisIndex {
    // one affine axis sums x's trailing channel axes; its declared length
    // sizes the innermost, and the split sizes the outer one from the flat
    // operand's width. the single-axis case is a plain projection.
    AxisIndex {
        terms: strides
            .iter()
            .enumerate()
            .map(|(position, stride)| AxisTerm::scaled(2 + position as u16, *stride))
            .collect(),
        offset: 0,
        len: (channel_extents.len() > 1)
            .then(|| Extent::Static(channel_extents.last().copied().unwrap_or(1))),
    }
}

fn window_positions(
    program: &mut Vec<Op>,
    l_cache: u32,
    dilation: u32,
) -> Result<WindowPositions, TensorError> {
    let (sequence_index, dilated_tap) = sequence_and_tap_iotas(program, l_cache, dilation)?;
    let (sequence_plus_tap, raw_position) =
        raw_window_position(program, sequence_index, dilated_tap, l_cache, dilation)?;
    let (clamped_position, zero) = clamped_window_position(program, raw_position, l_cache)?;
    let is_valid = valid_window_mask(program, raw_position)?;
    Ok(WindowPositions {
        clamped_position,
        sequence_plus_tap,
        is_valid,
        zero,
    })
}

fn iota(program: &mut Vec<Op>, extent: Extent) -> NodeId {
    op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent,
        },
    )
}

fn sequence_and_tap_iotas(
    program: &mut Vec<Op>,
    l_cache: u32,
    dilation: u32,
) -> Result<(NodeId, NodeId), TensorError> {
    let sequence_index = iota(program, Extent::Symbolic(0));
    let tap_index = iota(program, Extent::Static(l_cache));
    let dilated_tap = dilated_tap_index(program, tap_index, dilation)?;
    Ok((sequence_index, dilated_tap))
}

fn raw_window_position(
    program: &mut Vec<Op>,
    sequence_index: NodeId,
    dilated_tap: NodeId,
    l_cache: u32,
    dilation: u32,
) -> Result<(NodeId, NodeId), TensorError> {
    let window_offset = scalar_constant(program, -(((l_cache - 1) * dilation) as f32));
    let sequence_plus_tap = sequence_plus_tap(program, sequence_index, dilated_tap)?;
    let raw_position = offset_position(program, sequence_plus_tap, window_offset)?;
    Ok((sequence_plus_tap, raw_position))
}

fn sequence_plus_tap(
    program: &mut Vec<Op>,
    sequence_index: NodeId,
    dilated_tap: NodeId,
) -> Result<NodeId, TensorError> {
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(sequence_index, "s->sl"), (dilated_tap, "l->sl")],
    )
}

fn offset_position(
    program: &mut Vec<Op>,
    sequence_plus_tap: NodeId,
    window_offset: NodeId,
) -> Result<NodeId, TensorError> {
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(sequence_plus_tap, "sl->sl"), (window_offset, "->sl")],
    )
}

fn clamped_window_position(
    program: &mut Vec<Op>,
    raw_position: NodeId,
    l_cache: u32,
) -> Result<(NodeId, NodeId), TensorError> {
    let candidate_axis = iota(program, Extent::Static(2));
    let zero = scalar_constant(program, 0.0);
    let zero_wide = zero_wide_constant(program, l_cache);
    let is_raw_slot = raw_slot_selector(program, candidate_axis, zero_wide)?;
    let candidate = raw_or_zero_candidate(program, is_raw_slot, raw_position, zero)?;
    let clamped_position = maximum_over_candidates(program, candidate)?;
    Ok((clamped_position, zero))
}

fn maximum_over_candidates(
    program: &mut Vec<Op>,
    candidate: NodeId,
) -> Result<NodeId, TensorError> {
    // `clamped_position` must be an `Op::Reduce`, not a plain `Elementwise`,
    // even though the fold itself is trivial (`max` over a synthetic 2-wide
    // axis holding `[raw_position, 0]`): `bind::BoundOpBuilder::push`'s
    // `Op::Elementwise` arm only forces materialization for nodes it finds in
    // its own `operands` list, and a `Computed` gather's `indices` reference
    // lives on a *different* node's operand entry -- a lone `Elementwise`
    // referenced only that way can sit `held` (fusion-deferred) past the
    // point a later gather needs its buffer, surfacing as
    // `TensorError::NotLowerable`'s "operand buffer missing at evaluation
    // time" (confirmed empirically: a first version of this function used
    // exactly that shape and hit precisely this). `Op::Reduce`'s own arm
    // always `push_ready`s immediately (`bind.rs`'s `push`, the
    // `Op::Reduce(reduce)` match arm), which is why every existing gather
    // index in this crate (`route` in [`gathered_expert_product`]) is already
    // a `Reduce`, never a bare `Elementwise` -- this mirrors that, rather
    // than being a new exception.
    reduce(
        program,
        DType::INT32,
        ScalarOp::Maximum,
        ReduceInit::NegativeInfinity,
        candidate,
        "slc->slc",
        "sl->slc",
    )
}

fn zero_wide_constant(program: &mut Vec<Op>, l_cache: u32) -> NodeId {
    // `zero_wide`, not the rank-0 `zero` in `clamped_window_position`, is `is_raw_slot`'s second
    // operand: a rank-0 operand contributes no extent to any axis, so
    // `candidate_axis` alone (which only addresses `c`) would leave `s` and
    // `l` unconstrained on this node and `shape::infer` rejects that
    // (`TensorError::UnconstrainedDim`) -- every other broadcast pair in this
    // crate (e.g. `neg_infinity`/`is_future` in [`causal_mask`]'s callers)
    // always has a same-call sibling operand of the full iteration rank for
    // exactly this reason; `zero_wide`'s declared `[Symbolic(0), l_cache]`
    // shape is that sibling here, still comparing against literal `0.0`.
    op::append(
        program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Symbolic(0), Extent::Static(l_cache)],
            value: 0.0,
        },
    )
}

fn raw_slot_selector(
    program: &mut Vec<Op>,
    candidate_axis: NodeId,
    zero_wide: NodeId,
) -> Result<NodeId, TensorError> {
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Equal,
        &[(candidate_axis, "c->slc"), (zero_wide, "sl->slc")],
    )
}

fn raw_or_zero_candidate(
    program: &mut Vec<Op>,
    is_raw_slot: NodeId,
    raw_position: NodeId,
    zero: NodeId,
) -> Result<NodeId, TensorError> {
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Select,
        &[
            (is_raw_slot, "slc->slc"),
            (raw_position, "sl->slc"),
            (zero, "->slc"),
        ],
    )
}

fn valid_window_mask(program: &mut Vec<Op>, raw_position: NodeId) -> Result<NodeId, TensorError> {
    let negative_one = scalar_constant(program, -1.0);
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Greater,
        &[(raw_position, "sl->sl"), (negative_one, "->sl")],
    )
}

fn gathered_x_window(
    program: &mut Vec<Op>,
    x: NodeId,
    positions: &WindowPositions,
    spaces: &ConvSpaces,
    channel_extents: &[u32],
) -> NodeId {
    let gathered_map = gathered_window_map(positions.clamped_position, spaces, channel_extents);
    op::append(
        program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Identity,
            operands: alloc::vec![(x, gathered_map)],
            name: None,
        },
    )
}

fn gathered_window_map(
    clamped_position: NodeId,
    spaces: &ConvSpaces,
    channel_extents: &[u32],
) -> IndexMap {
    IndexMap::Computed {
        indices: clamped_position,
        index_map: map::projection(spaces.iter_rank, &[0, 1]),
        base: IndexPattern {
            iter_rank: spaces.iter_rank,
            axes: gathered_window_axes(channel_extents),
        },
        gathered_dim: 0,
    }
}

fn gathered_window_axes(channel_extents: &[u32]) -> Vec<AxisIndex> {
    core::iter::once(AxisIndex::default())
        .chain((0..channel_extents.len()).map(|position| AxisIndex {
            terms: core::iter::once(AxisTerm::projection(2 + position as u16)).collect(),
            offset: 0,
            len: None,
        }))
        .collect()
}

fn history_tap(
    program: &mut Vec<Op>,
    history: NodeId,
    weight: NodeId,
    positions: &WindowPositions,
    spaces: &ConvSpaces,
) -> Result<NodeId, TensorError> {
    let selected = history_tap_select(program, positions)?;
    let index = history_gather_position(program, selected)?;
    let window = history_window(program, history, index, spaces);
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (window, spaces.identity.as_str()),
            (weight, spaces.weight_map.as_str()),
        ],
    )
}

fn history_tap_select(
    program: &mut Vec<Op>,
    positions: &WindowPositions,
) -> Result<NodeId, TensorError> {
    // negative positions address the persisted oldest-to-newest window;
    // the other taps gather row zero so both select operands stay in bounds.
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Select,
        &[
            (positions.is_valid, "sl->sl"),
            (positions.zero, "->sl"),
            (positions.sequence_plus_tap, "sl->sl"),
        ],
    )
}

fn history_gather_position(program: &mut Vec<Op>, selected: NodeId) -> Result<NodeId, TensorError> {
    reduce(
        program,
        DType::INT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        selected,
        "sl->sl",
        "sl->sl",
    )
}

fn history_window(
    program: &mut Vec<Op>,
    history: NodeId,
    index: NodeId,
    spaces: &ConvSpaces,
) -> NodeId {
    let history_map = history_window_map(index, spaces);
    op::append(
        program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Identity,
            operands: alloc::vec![(history, history_map)],
            name: None,
        },
    )
}

fn history_window_map(index: NodeId, spaces: &ConvSpaces) -> IndexMap {
    IndexMap::Computed {
        indices: index,
        index_map: map::projection(spaces.iter_rank, &[0, 1]),
        base: IndexPattern {
            iter_rank: spaces.iter_rank,
            axes: alloc::vec![AxisIndex::default(), spaces.channel_axis.clone()],
        },
        gathered_dim: 0,
    }
}

fn missing_tap_map(has_history_tap: bool, spaces: &ConvSpaces) -> String {
    if has_history_tap {
        spaces.identity.clone()
    } else {
        alloc::format!("->{}", spaces.space)
    }
}

fn history_missing_tap(
    program: &mut Vec<Op>,
    history: Option<NodeId>,
    weight: NodeId,
    positions: &WindowPositions,
    spaces: &ConvSpaces,
    l_cache: u32,
) -> Result<NodeId, TensorError> {
    let Some(history) = history.filter(|_| l_cache > 1) else {
        let zero = scalar_constant(program, 0.0);
        return Ok(zero);
    };
    history_tap(program, history, weight, positions, spaces)
}

fn mask_and_sum(
    program: &mut Vec<Op>,
    windowed: NodeId,
    weight: NodeId,
    missing_tap: NodeId,
    missing_map: &str,
    positions: &WindowPositions,
    spaces: &ConvSpaces,
) -> Result<NodeId, TensorError> {
    let product = tap_product(program, windowed, weight, spaces)?;
    let masked = masked_tap(
        program,
        product,
        missing_tap,
        missing_map,
        positions,
        spaces,
    )?;
    sum_over_taps(program, masked, spaces)
}

fn sum_over_taps(
    program: &mut Vec<Op>,
    masked: NodeId,
    spaces: &ConvSpaces,
) -> Result<NodeId, TensorError> {
    reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        masked,
        spaces.identity.as_str(),
        spaces.out_space.as_str(),
    )
}

fn tap_product(
    program: &mut Vec<Op>,
    windowed: NodeId,
    weight: NodeId,
    spaces: &ConvSpaces,
) -> Result<NodeId, TensorError> {
    // `weight`'s own declared shape is `[channels, l_cache]` (channel axis
    // first/outer, `l` axis last/fastest) -- `...,l->...`, not `l,...->...` --
    // matching `row_major_strides`'s (`bind.rs`) own last-axis-fastest
    // convention against the REAL on-disk tensor's physical layout: GGUF's
    // own `ne[0] = l_cache` is ggml's fastest axis (confirmed against
    // `llama.cpp`'s own `create_tensor(.., {n_shortconv_l_cache, n_embd},
    // ..)`), so `l_cache` -- not `embedding` -- is genuinely contiguous per
    // channel on disk. Every caller of this function must declare `weight`'s
    // `Op::Input` shape the same way.
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (windowed, spaces.identity.as_str()),
            (weight, spaces.weight_map.as_str()),
        ],
    )
}

fn masked_tap(
    program: &mut Vec<Op>,
    product: NodeId,
    missing_tap: NodeId,
    missing_map: &str,
    positions: &WindowPositions,
    spaces: &ConvSpaces,
) -> Result<NodeId, TensorError> {
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Select,
        &[
            (positions.is_valid, spaces.valid_space.as_str()),
            (product, spaces.identity.as_str()),
            (missing_tap, missing_map),
        ],
    )
}

/// Applies one position-indexed short-convolution transition.
/// `cache_position` is clamped to the inclusive range `[0, l_cache - 1]` after
/// rolling the state, as in the pinned LFM2 non-CUDA fallback. Call this
/// cached transition only when
/// `cache_position > 0`; position zero selects the upstream prefill branch.
/// `roll_indices` is the caller-owned permutation `(1..L, 0)` so the cache
/// remains explicit input/output state.
#[expect(
    clippy::too_many_arguments,
    reason = "operand node ids are the builder's positional signature; each call site names every one"
)]
pub fn causal_conv1d_step(
    program: &mut Vec<Op>,
    state_in: NodeId,
    gated_input: NodeId,
    weight: NodeId,
    cache_position: NodeId,
    roll_indices: NodeId,
    l_cache: u32,
    bias: Option<NodeId>,
) -> Result<(NodeId, NodeId), TensorError> {
    if l_cache == 0 {
        return Err(TensorError::InvalidConvConfig { l_cache });
    }

    let zero = scalar_constant(program, 0.0);
    let last_slot = scalar_constant(program, (l_cache - 1) as f32);
    let lower_clamped = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Maximum,
        &[(cache_position, "->"), (zero, "->")],
    )?;
    let write_slot = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Minimum,
        &[(lower_clamped, "->"), (last_slot, "->")],
    )?;

    let rolled_state = gather_computed(
        program,
        state_in,
        roll_indices,
        map::projection(2, &[1]),
        IndexPattern {
            iter_rank: 2,
            axes: alloc::vec![
                AxisIndex {
                    terms: core::iter::once(AxisTerm::projection(0)).collect(),
                    offset: 0,
                    len: None,
                },
                AxisIndex::default(),
            ],
        },
        1,
        DType::FLOAT32,
    );

    let tap_index = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(l_cache),
        },
    );
    let true_mask = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Equal,
        &[(zero, "->"), (zero, "->")],
    )?;
    let zero_wide = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Select,
        &[(true_mask, "->dl"), (zero, "->dl"), (state_in, "dl->dl")],
    )?;
    let tap_index_wide = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(tap_index, "l->dl"), (zero_wide, "dl->dl")],
    )?;
    let is_write_slot = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Equal,
        &[(tap_index_wide, "dl->dl"), (write_slot, "->dl")],
    )?;
    let state_out = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Select,
        &[
            (is_write_slot, "dl->dl"),
            (gated_input, "d->dl"),
            (rolled_state, "dl->dl"),
        ],
    )?;
    let tap_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(state_out, "dl->dl"), (weight, "dl->dl")],
    )?;
    let mut conv_out = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        tap_product,
        "dl->dl",
        "d->dl",
    )?;
    if let Some(bias_node) = bias {
        conv_out = elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::Add,
            &[(conv_out, "d->d"), (bias_node, "d->d")],
        )?;
    }

    Ok((conv_out, state_out))
}

/// Extracts the final `l_cache` gated-input rows for a caller-owned
/// short-convolution cache, left-padding with zeros when prefill is shorter.
/// `prefill_len` is the graph's static sequence width and `gated_input` has
/// shape `[prefill_len, channels]`.
pub fn causal_conv1d_prefill_state(
    program: &mut Vec<Op>,
    gated_input: NodeId,
    prefill_len: NonZeroU32,
    l_cache: u32,
) -> Result<NodeId, TensorError> {
    if l_cache == 0 {
        return Err(TensorError::InvalidConvConfig { l_cache });
    }

    let sequence_position = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(l_cache),
        },
    );
    let start_position = scalar_constant(program, prefill_len.get() as f32 - l_cache as f32);
    let raw_position = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(sequence_position, "l->l"), (start_position, "->l")],
    )?;

    let candidate_position = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(2),
        },
    );
    let zero = scalar_constant(program, 0.0);
    let zero_candidates = op::append(
        program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(l_cache), Extent::Static(2)],
            value: 0.0,
        },
    );
    let is_raw_candidate = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Equal,
        &[(candidate_position, "c->lc"), (zero_candidates, "lc->lc")],
    )?;
    let candidate = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Select,
        &[
            (is_raw_candidate, "lc->lc"),
            (raw_position, "l->lc"),
            (zero, "->lc"),
        ],
    )?;
    let gather_position = reduce(
        program,
        DType::INT32,
        ScalarOp::Maximum,
        ReduceInit::NegativeInfinity,
        candidate,
        "lc->lc",
        "l->lc",
    )?;

    let negative_one = scalar_constant(program, -1.0);
    let has_prefill_value = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Greater,
        &[(raw_position, "l->l"), (negative_one, "->l")],
    )?;
    let gathered_state = gather_computed(
        program,
        gated_input,
        gather_position,
        map::projection(2, &[1]),
        IndexPattern {
            iter_rank: 2,
            axes: alloc::vec![
                AxisIndex::default(),
                AxisIndex {
                    terms: core::iter::once(AxisTerm::projection(0)).collect(),
                    offset: 0,
                    len: None,
                },
            ],
        },
        0,
        DType::FLOAT32,
    );

    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Select,
        &[
            (has_prefill_value, "l->dl"),
            (gathered_state, "dl->dl"),
            (zero, "->dl"),
        ],
    )
}

/// the short-conv family's gated short-convolution mixer, [`append_gqa_layer`]'s
/// attention-block counterpart for a `LayerKind::ShortConv` block: three
/// separate `embedding x embedding` projections (`b_proj`/`c_proj`/`x_proj`)
/// stand in for the real checkpoint's single fused `blk.N.shortconv.in_proj.weight`
/// (`[embedding, 3*embedding]`, one matmul producing three same-width
/// branches) -- **not** a shape this function chose for its own sake. A
/// single reduce over the fused weight followed by three static-offset
/// slices back out was the first version of this function, and it does not
/// type-check: `shape::unify_iteration_space` (`shape.rs:195-212`) resolves a
/// pure single-term axis's extent from the *sliced operand's own buffer
/// width* regardless of its offset (confirmed empirically --
/// `TensorError::ExtentMismatch` at the first later consumer that expects
/// `embedding`, not `3*embedding`), so an offset-only slice of a fused
/// `[s, 3*embedding]` tensor can never narrow to `[s, embedding]` inside this
/// algebra's current `Affine` grammar -- only a *strided* axis (coefficient
/// != 1, [`append_attention_mixer`]'s own `2*i` RoPE pattern) escapes that
/// branch, and a contiguous 2048-wide slice is not a stride. Splitting into
/// three independently-shaped `Input`s sidesteps the gap entirely, at the
/// cost of pushing the fused-to-three-tensor split to whichever binder loads
/// the real checkpoint (unimplemented this session, same as
/// [`append_gqa_layer`]'s own `wq`/`wk`/`wv` already being separate
/// `Input`s despite some checkpoints fusing QKV on disk).
///
/// `b_proj` gates the ungated `x_proj` branch, [`causal_conv1d`] convolves
/// the gated result causally over `l_cache` taps, `c_proj` gates the
/// convolved result, and `out_proj` projects back to `embedding` width --
/// LiquidAI's published short-convolution block, `y = out_proj(C ⊙
/// conv(B ⊙ x))`, no activation function inside the block itself, unlike the
/// SwiGLU FFN every layer still runs after it. This branch assignment and
/// tap direction are read from the retained pinned LFM2 source
/// (`proxima-tensor/specs/small-model-architecture-matrix/fixtures/upstream-source/f399fa2a111dac8c7fc07b2717abb10ee3e82468851321f45553ebb10fbd28b1.py.gz`,
/// lines 486-512): `BCx = in_proj(x).transpose(-1,-2)` then `B, C, x =
/// BCx.chunk(3, dim=-2)` -- `B` first, `C` second, ungated `x` third along
/// the packed axis, exactly `b_proj`/`c_proj`/`x_proj`'s declared order
/// below -- `Bx = B * x`, `conv_out = self.conv(Bx)` (an `nn.Conv1d` with
/// `padding = l_cache - 1`, left-only), `y = C * conv_out`,
/// `out_proj(y)`. [`causal_conv1d`]'s own tap convention (`l = l_cache - 1`
/// is the current position, `l = 0` the furthest lookback) matches
/// `nn.Conv1d`'s left-padded-causal convolution exactly: with `K - 1` zeros
/// prepended, `output[t] = sum_k weight[k] * padded_input[t + k]`, so
/// `weight[K-1]` always pairs with `input[t]` and `weight[0]` with
/// `input[t - (K-1)]`, the same pairing this function's own weight map
/// (`ld->sld`) uses.
#[expect(
    clippy::too_many_arguments,
    reason = "operand node ids are the builder's positional signature; each call site names every one"
)]
pub fn append_short_conv_mixer(
    program: &mut Vec<Op>,
    x: NodeId,
    inv_dim: NodeId,
    eps: NodeId,
    norm_weight: NodeId,
    b_proj: NodeId,
    c_proj: NodeId,
    x_proj: NodeId,
    conv_weight: NodeId,
    out_proj: NodeId,
    l_cache: u32,
) -> Result<NodeId, TensorError> {
    if l_cache == 0 {
        return Err(TensorError::InvalidConvConfig { l_cache });
    }

    append_short_conv_mixer_with_gated_input(
        program,
        x,
        inv_dim,
        eps,
        norm_weight,
        b_proj,
        c_proj,
        x_proj,
        conv_weight,
        out_proj,
        l_cache,
    )
    .map(|(residual, _)| residual)
}

/// returns the prefill residual and caller-owned convolution history.
#[expect(
    clippy::too_many_arguments,
    reason = "operand node ids are the builder's positional signature; each call site names every one"
)]
pub fn append_short_conv_prefill_mixer(
    program: &mut Vec<Op>,
    x: NodeId,
    inv_dim: NodeId,
    eps: NodeId,
    norm_weight: NodeId,
    b_proj: NodeId,
    c_proj: NodeId,
    x_proj: NodeId,
    conv_weight: NodeId,
    out_proj: NodeId,
    prefill_len: NonZeroU32,
    l_cache: u32,
) -> Result<(NodeId, NodeId), TensorError> {
    if l_cache == 0 {
        return Err(TensorError::InvalidConvConfig { l_cache });
    }

    let (residual, gated_input) = append_short_conv_mixer_with_gated_input(
        program,
        x,
        inv_dim,
        eps,
        norm_weight,
        b_proj,
        c_proj,
        x_proj,
        conv_weight,
        out_proj,
        l_cache,
    )?;
    let state_out = causal_conv1d_prefill_state(program, gated_input, prefill_len, l_cache)?;
    Ok((residual, state_out))
}

#[expect(
    clippy::too_many_arguments,
    reason = "operand node ids are the builder's positional signature; each call site names every one"
)]
fn append_short_conv_mixer_with_gated_input(
    program: &mut Vec<Op>,
    x: NodeId,
    inv_dim: NodeId,
    eps: NodeId,
    norm_weight: NodeId,
    b_proj: NodeId,
    c_proj: NodeId,
    x_proj: NodeId,
    conv_weight: NodeId,
    out_proj: NodeId,
    l_cache: u32,
) -> Result<(NodeId, NodeId), TensorError> {
    let normed = rmsnorm(program, x, norm_weight, inv_dim, eps)?;

    let branch_b_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(normed, "sd->sdg"), (b_proj, "dg->sdg")],
    )?;
    let branch_b = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        branch_b_product,
        "sdg->sdg",
        "sg->sdg",
    )?;

    let branch_x_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(normed, "sd->sdg"), (x_proj, "dg->sdg")],
    )?;
    let branch_x = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        branch_x_product,
        "sdg->sdg",
        "sg->sdg",
    )?;

    let branch_c_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(normed, "sd->sdg"), (c_proj, "dg->sdg")],
    )?;
    let branch_c = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        branch_c_product,
        "sdg->sdg",
        "sg->sdg",
    )?;

    let gated_input = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(branch_b, "sg->sg"), (branch_x, "sg->sg")],
    )?;
    let convolved = causal_conv1d(program, gated_input, conv_weight, l_cache)?;
    let gated_output = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(convolved, "sg->sg"), (branch_c, "sg->sg")],
    )?;

    let out_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(gated_output, "sd->sdo"), (out_proj, "do->sdo")],
    )?;
    let mixer_out = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        out_product,
        "sdo->sdo",
        "so->sdo",
    )?;

    let residual = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(mixer_out, "sd->sd"), (x, "sd->sd")],
    )?;
    Ok((residual, gated_input))
}

/// Builds one short-convolution decode transition over a one-token input.
/// The prompt path uses [`append_short_conv_prefill_mixer`] when history must
/// be carried into decode; this path consumes caller-owned history and returns
/// updated state alongside the residual activation. `cache_position` is the
/// absolute token position and is clamped to `[0, l_cache - 1]`; call this
/// cached path only for `cache_position > 0`, because position zero selects the
/// upstream prefill branch. `roll_indices` is `(1..l_cache, 0)`.
#[expect(
    clippy::too_many_arguments,
    reason = "operand node ids are the builder's positional signature; each call site names every one"
)]
pub fn append_short_conv_cached_mixer_step(
    program: &mut Vec<Op>,
    x: NodeId,
    inv_dim: NodeId,
    eps: NodeId,
    norm_weight: NodeId,
    b_proj: NodeId,
    c_proj: NodeId,
    x_proj: NodeId,
    conv_weight: NodeId,
    out_proj: NodeId,
    state_in: NodeId,
    cache_position: NodeId,
    roll_indices: NodeId,
    l_cache: u32,
) -> Result<(NodeId, NodeId), TensorError> {
    if l_cache == 0 {
        return Err(TensorError::InvalidConvConfig { l_cache });
    }

    let normed = rmsnorm(program, x, norm_weight, inv_dim, eps)?;
    let branch_b = project_short_conv_branch(program, normed, b_proj)?;
    let branch_c = project_short_conv_branch(program, normed, c_proj)?;
    let branch_x = project_short_conv_branch(program, normed, x_proj)?;
    let branch_b = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        branch_b,
        "sg->sg",
        "g->sg",
    )?;
    let branch_c = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        branch_c,
        "sg->sg",
        "g->sg",
    )?;
    let branch_x = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        branch_x,
        "sg->sg",
        "g->sg",
    )?;
    let gated_input = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(branch_b, "g->g"), (branch_x, "g->g")],
    )?;
    let (convolved, state_out) = causal_conv1d_step(
        program,
        state_in,
        gated_input,
        conv_weight,
        cache_position,
        roll_indices,
        l_cache,
        None,
    )?;
    let gated_output = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(convolved, "g->g"), (branch_c, "g->g")],
    )?;
    let out_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(gated_output, "g->gd"), (out_proj, "gd->gd")],
    )?;
    let mixer_out = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        out_product,
        "gd->gd",
        "d->gd",
    )?;
    let post_mixer = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(mixer_out, "d->sd"), (x, "sd->sd")],
    )?;

    Ok((post_mixer, state_out))
}

fn project_short_conv_branch(
    program: &mut Vec<Op>,
    normed: NodeId,
    projection: NodeId,
) -> Result<NodeId, TensorError> {
    let product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(normed, "sd->sdg"), (projection, "dg->sdg")],
    )?;
    reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        "sdg->sdg",
        "sg->sdg",
    )
}

/// Splits the checkpoint's fused `blk.N.shortconv.in_proj.weight` into the
/// `B`, `C` and `x` projections [`append_short_conv_mixer`] and its cached
/// siblings contract against, in the checkpoint's own order (`B` first, `C`
/// second, `x` third along the output axis).
///
/// `in_proj` is declared `[3 * embedding, embedding]` and bound as stored:
/// row `output` holds the weights that produce channel `output`, column
/// `input` multiplies input channel `input`. The mixer contracts the FIRST
/// axis of a projection (`dg->sdg` reduces `d`), so each returned view is the
/// transpose of its row band: `view[input][output] =
/// in_proj[offset + output][input]`. Reading the band untransposed contracts
/// the output axis against the activations instead and every logit the model
/// produces is wrong from the first token.
pub(super) fn fused_short_conv_projections(
    program: &mut Vec<Op>,
    in_proj: NodeId,
    embedding: u32,
) -> Result<(NodeId, NodeId, NodeId), TensorError> {
    let band = |program: &mut Vec<Op>, offset: u32| {
        let map = alloc::format!("g+{offset}@{embedding},d->dg");
        elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::Identity,
            &[(in_proj, map.as_str())],
        )
    };
    let b_proj = band(program, 0)?;
    let c_proj = band(program, embedding)?;
    let x_proj = band(program, embedding * 2)?;
    Ok((b_proj, c_proj, x_proj))
}

/// One token's worth of the gated-DeltaNet recurrence Qwen3.5's linear
/// attention (SSM) layers run -- llama.cpp's own reference,
/// `llm_build_delta_net_base::build_delta_net_autoregressive`
/// (`src/models/delta-net-base.cpp`, the `n_tokens == 1` path
/// `llm_build_delta_net_base::build_delta_net` dispatches to), transcribed
/// op-for-op onto this crate's existing `Elementwise`/`Reduce` vocabulary --
/// no new [`Op`] variant, per this crate's own reuse-first rule: a
/// state-carrying IIR recurrence over a caller-owned `[key_dim, value_dim,
/// head]` matrix is exactly what an `Input`/`Output` pair already expresses
/// for [`append_gqa_cached_layer`]'s own KV cache, so the persistent
/// state here is a caller-provided `state_in` node returned again as
/// `state_out`, not a new stateful primitive.
///
/// Per head `h`, key axis `i`, value axis `j` (`state[i,j,h]`, `q`/`k`
/// share `i`, `v` shares `j` with `state`'s second axis): `state = state *
/// exp(gate)` (`decay`), `v_pred[j] = sum_i state[i,j] * k[i]`
/// (`llama.cpp:305-306`, `sk = sum_rows(state * k)`), `delta[j] = beta *
/// (v[j] - v_pred[j])` (`:309-311`), `state[i,j] += k[i] * delta[j]`
/// (`:313-317`, the outer-product update), `out[j] = sum_i state[i,j] *
/// q_scaled[i]` (`:322-323`, read-out uses the UPDATED state) -- `q_scaled
/// = q / sqrt(key_dim)` is applied by the caller (`llama.cpp:295`,
/// `q = ggml_scale(ctx0, q, scale)`), matching every other pre-scaled `q`
/// this crate's own attention mixers already take.
///
/// `gate` and `beta` arrive already reduced to one scalar per head per
/// token (`llama.cpp`'s own `softplus(alpha + dt_bias) * ssm_a` and
/// `sigmoid(beta_proj)` respectively) -- this function only runs the
/// recurrence, never the projections that produce its inputs.
///
/// `head` is a format-interpolated run of letters, not a single character,
/// the same widening [`rmsnorm_per_head`] already makes: [`repeat_kv_heads`]'s
/// own doc proves this algebra cannot merge a `u,g` (kv-head, group) split
/// back into one physical head axis, so [`append_delta_net_mixer`] calls
/// this with `head = "ug"` and every map below (`i{head}`, `{head}`,
/// `ij{head}`) carries both letters through unchanged -- the recurrence
/// itself is per-head and never mixes heads, so nothing in its math depends
/// on the head space being one physical axis.
#[allow(clippy::too_many_arguments)]
pub fn append_delta_net_step(
    program: &mut Vec<Op>,
    query: NodeId,
    key: NodeId,
    value: NodeId,
    gate: NodeId,
    beta: NodeId,
    state_in: NodeId,
    inv_sqrt_key_dim: NodeId,
    head: &str,
) -> Result<(NodeId, NodeId), TensorError> {
    let i_head = alloc::format!("i{head}->i{head}");
    let i_head_bcast = alloc::format!("->i{head}");
    let head_head = alloc::format!("{head}->{head}");
    let ij_head = alloc::format!("ij{head}->ij{head}");
    let head_to_ij_head = alloc::format!("{head}->ij{head}");
    let j_head = alloc::format!("j{head}->j{head}");
    let head_to_j_head = alloc::format!("{head}->j{head}");
    let i_head_to_ij_head = alloc::format!("i{head}->ij{head}");
    let j_head_to_ij_head = alloc::format!("j{head}->ij{head}");
    let ij_head_reduce_in = alloc::format!("ij{head}->ij{head}");
    let ij_head_reduce_out = alloc::format!("j{head}->ij{head}");

    let query_scaled = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (query, i_head.as_str()),
            (inv_sqrt_key_dim, i_head_bcast.as_str()),
        ],
    )?;
    let decay = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Exponential,
        &[(gate, head_head.as_str())],
    )?;
    let state_decayed = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (state_in, ij_head.as_str()),
            (decay, head_to_ij_head.as_str()),
        ],
    )?;
    // `state_decayed` feeds both the value prediction and the state write.
    // Keep the prediction's shared value, but give the state write its own
    // equivalent producer so chain fusion can inline this multiply into the
    // 2 MiB state update instead of materializing and rereading that buffer.
    let state_decayed_for_update = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (state_in, ij_head.as_str()),
            (decay, head_to_ij_head.as_str()),
        ],
    )?;

    let value_pred_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (state_decayed, ij_head.as_str()),
            (key, i_head_to_ij_head.as_str()),
        ],
    )?;
    let value_pred = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        value_pred_product,
        ij_head_reduce_in.as_str(),
        ij_head_reduce_out.as_str(),
    )?;

    let residual = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Subtract,
        &[(value, j_head.as_str()), (value_pred, j_head.as_str())],
    )?;
    let delta = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(residual, j_head.as_str()), (beta, head_to_j_head.as_str())],
    )?;

    let update = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (key, i_head_to_ij_head.as_str()),
            (delta, j_head_to_ij_head.as_str()),
        ],
    )?;
    let state_out = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[
            (state_decayed_for_update, ij_head.as_str()),
            (update, ij_head.as_str()),
        ],
    )?;

    let out_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (state_out, ij_head.as_str()),
            (query_scaled, i_head_to_ij_head.as_str()),
        ],
    )?;
    let out = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        out_product,
        ij_head_reduce_in.as_str(),
        ij_head_reduce_out.as_str(),
    )?;

    Ok((out, state_out))
}

/// `log(1 + exp(x))`, Qwen3.5's own `alpha_softplus` gate input
/// (`llama.cpp:370`, `ggml_softplus`) -- not a [`ScalarOp`] primitive, so
/// composed from the two that are: [`ScalarOp::Exponential`] then
/// [`ScalarOp::Add`] against a `one` constant then [`ScalarOp::Logarithm`],
/// the same compose-not-mint move [`ExpertGatingFunc::Sigmoid`]'s own
/// `neg -> exp -> +1 -> reciprocal` chain already makes for a activation this
/// crate has no dedicated variant for.
pub fn softplus(
    program: &mut Vec<Op>,
    x: NodeId,
    one: NodeId,
    map: &str,
) -> Result<NodeId, TensorError> {
    let target = map.rsplit("->").next().unwrap_or(map);
    let one_map = alloc::format!("->{target}");
    let exp_x = elementwise(program, DType::FLOAT32, ScalarOp::Exponential, &[(x, map)])?;
    let one_plus_exp = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(exp_x, map), (one, one_map.as_str())],
    )?;
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Logarithm,
        &[(one_plus_exp, map)],
    )
}

/// The delta-net q/k L2 normalize exactly as llama.cpp builds it for its
/// gated-delta-net families: `build_gdn_l2_norm` is
/// `ggml_scale(ggml_rms_norm(x, eps / n), 1 / sqrtf(n))` (`src/models/models.h:14-17`,
/// called from `src/models/qwen35.cpp:429-430`), not `ggml_l2_norm`. So the
/// sum of squares is a [`mean_of_squares`] over the `width` normalized
/// elements, `eps` is divided by `width` in f32, and the normalized row is
/// scaled by `1 / sqrtf(width)`. `map`/`sum_map` follow [`rmsnorm_per_head`]'s
/// per-axis convention.
pub fn l2norm(
    program: &mut Vec<Op>,
    x: NodeId,
    eps: NodeId,
    width: u32,
    map: &str,
    sum_map: &str,
) -> Result<NodeId, TensorError> {
    let reduced = sum_map.split("->").next().unwrap_or(sum_map);
    let reduced_map = alloc::format!("{reduced}->{reduced}");
    l2norm_with_eps_map(program, x, eps, width, map, sum_map, reduced_map.as_str())
}

pub(super) fn l2norm_with_eps_map(
    program: &mut Vec<Op>,
    x: NodeId,
    eps: NodeId,
    width: u32,
    map: &str,
    sum_map: &str,
    eps_map: &str,
) -> Result<NodeId, TensorError> {
    let reduced = sum_map.split("->").next().unwrap_or(sum_map);
    let reduced_map = alloc::format!("{reduced}->{reduced}");
    let scalar_map = alloc::format!("->{reduced}");
    let count = count_constant(program, width);
    let width_f32 = scalar_constant(program, width as f32);
    let mean_square = mean_of_squares(program, x, count, map, sum_map, &reduced_map, &scalar_map)?;
    let eps_space = eps_map.split("->").next().unwrap_or(eps_map);
    let eps_identity = alloc::format!("{eps_space}->{eps_space}");
    let eps_scalar = alloc::format!("->{eps_space}");
    let eps_per_element = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Divide,
        &[
            (eps, eps_identity.as_str()),
            (width_f32, eps_scalar.as_str()),
        ],
    )?;
    let mean_square_eps = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[
            (mean_square, reduced_map.as_str()),
            (eps_per_element, eps_map),
        ],
    )?;
    let rms = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::SquareRoot,
        &[(mean_square_eps, reduced_map.as_str())],
    )?;
    let inv_rms = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Reciprocal,
        &[(rms, reduced_map.as_str())],
    )?;
    let normed = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(x, map), (inv_rms, sum_map)],
    )?;
    let unit_scale = scalar_constant(program, 1.0 / libm::sqrtf(width as f32));
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(normed, map), (unit_scale, scalar_map_for(map).as_str())],
    )
}

fn scalar_map_for(map: &str) -> String {
    let full = map.split("->").next().unwrap_or(map);
    alloc::format!("->{full}")
}

/// `x * sigmoid(x)`, `ggml_silu`'s own contract (llama.cpp's hybrid-model source, lines 391-392, run on
/// `conv_output_proper` before the q/k/v split) -- composed from
/// [`ScalarOp::Negate`]/[`ScalarOp::Exponential`]/[`ScalarOp::Add`]/[`ScalarOp::Reciprocal`], the same
/// `1/(1+e^-x)` chain [`ExpertGatingFunc::Sigmoid`] already builds, then one
/// more [`ScalarOp::Multiply`] against the un-gated input. No dedicated
/// `Sigmoid`/`Silu` [`ScalarOp`] exists, matching that chain's own precedent
/// for an activation this crate composes rather than mints.
pub fn silu(
    program: &mut Vec<Op>,
    x: NodeId,
    one: NodeId,
    map: &str,
) -> Result<NodeId, TensorError> {
    let target = map.rsplit("->").next().unwrap_or(map);
    let one_map = alloc::format!("->{target}");
    let neg_x = elementwise(program, DType::FLOAT32, ScalarOp::Negate, &[(x, map)])?;
    let exp_neg_x = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Exponential,
        &[(neg_x, map)],
    )?;
    let one_plus_exp = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(exp_neg_x, map), (one, one_map.as_str())],
    )?;
    let gate = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Reciprocal,
        &[(one_plus_exp, map)],
    )?;
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(x, map), (gate, map)],
    )
}

/// Reads `width` contiguous channels of `x` (`[s, total_channels]`) starting
/// at `offset`, as a fresh `[s, width]` node -- the piece
/// [`append_delta_net_conv_branch`] needs three times (`q`/`k`/`v` out of one
/// fused conv output) that a plain offset [`AxisIndex`] slice cannot give it:
/// [`append_short_conv_mixer`]'s own doc already proves a *nonzero*-offset
/// slice of a wider operand needs a same-width "donor" operand to escape
/// `shape::unify_iteration_space`'s pure-projection extent rule, and
/// `shape.rs`'s own
/// `an_offset_zero_slice_narrower_than_its_operand_is_still_ambiguous` test
/// proves the donor trick still fails at *zero* offset (`q`'s own case here,
/// `qkv_dim`'s first channel) -- there is no bit in `AxisIndex` that
/// disambiguates "the whole axis" from "a same-origin narrower window".
///
/// The declared-extent form now expresses this directly: one affine identity
/// read (`d+offset@width`) narrows the source axis without constructing a
/// one-hot mask, multiply, and reduction. The `@width` is the extent fact;
/// the offset remains the address fact, so shape inference bounds-checks the
/// window against `total_channels` while the backend can emit a plain view.
pub fn channel_slice(
    program: &mut Vec<Op>,
    x: NodeId,
    total_channels: u32,
    offset: u32,
    width: u32,
) -> Result<NodeId, TensorError> {
    let _ = total_channels;
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Identity,
        &[(x, alloc::format!("s,w+{offset}@{width}->sw").as_str())],
    )
}

/// [`channel_slice`]'s own technique, generalized over a leading per-head
/// axis: `x` is `[s, heads, total_channels]` (`heads` contiguous blocks of
/// `total_channels`, e.g. a fused dense-attention `q`/`gate` chunk pair
/// repeated per head, `qwen3_next`'s own `q_proj(x).view(..., heads,
/// 2 * head_dim)` before its `torch.chunk(2, dim=-1)`), and this reads
/// `width` channels at `offset` within every head's own block
/// independently -- `channel_slice`'s single `(s, d)` mask can only carve
/// one contiguous window out of ONE flat channel axis, which is wrong here
/// because each head's window sits at a different flat offset (`head *
/// total_channels + offset`); the extra `Iota` over `heads` folds that
/// per-head stride into the same `target` the mask compares against, one
/// mask covering every head's window in a single select-then-reduce pass.
pub fn per_head_channel_slice(
    program: &mut Vec<Op>,
    x: NodeId,
    heads: u32,
    total_channels: u32,
    offset: u32,
    width: u32,
) -> Result<NodeId, TensorError> {
    let channel_index = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(heads * total_channels),
        },
    );
    let within_index = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(width),
        },
    );
    let head_index = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(heads),
        },
    );
    let period_const = scalar_constant(program, total_channels as f32);
    let offset_const = scalar_constant(program, offset as f32);
    let head_base = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(head_index, "h->h"), (period_const, "->h")],
    )?;
    let head_start = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(head_base, "h->h"), (offset_const, "->h")],
    )?;
    let target = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(head_start, "h->hw"), (within_index, "w->hw")],
    )?;
    let mask = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Equal,
        &[(channel_index, "d->dhw"), (target, "hw->dhw")],
    )?;
    let selected = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(x, "sd->sdhw"), (mask, "dhw->sdhw")],
    )?;
    reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        selected,
        "sdhw->sdhw",
        "shw->sdhw",
    )
}

/// [`channel_slice`]'s own select-then-reduce technique, generalized over an
/// ALREADY-split leading per-head axis: `x` is `[s, head, total_channels]`
/// (a head axis of its own, not [`per_head_channel_slice`]'s flat
/// `heads*total_channels` an activation like [`append_gated_attention_layer`]'s
/// own `q`/`k` never has after `rmsnorm_per_head`), and this reads `width`
/// channels at the SAME `offset` uniformly across every head (unlike
/// [`per_head_channel_slice`]'s per-head-varying stride, there needed only
/// because the input axis was still flat). A plain affine projection
/// (`"s,h,i+64->shi"`) cannot express this narrowing on its own -- shape
/// inference unifies every operand touching iteration letter `i` to the
/// SAME extent, so a bare projection off `x`'s own `total_channels`-wide
/// axis pins `i` at `total_channels`, not `width`; only the mask-then-reduce
/// route can produce a genuinely narrower output.
pub fn per_head_channel_range(
    program: &mut Vec<Op>,
    x: NodeId,
    head: &str,
    total_channels: u32,
    offset: u32,
    width: u32,
) -> Result<NodeId, TensorError> {
    let channel_index = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(total_channels),
        },
    );
    let within_index = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(width),
        },
    );
    let offset_const = scalar_constant(program, offset as f32);
    let target = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(within_index, "w->w"), (offset_const, "->w")],
    )?;
    let mask = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Equal,
        &[(channel_index, "d->dw"), (target, "w->dw")],
    )?;
    let x_map = alloc::format!("s{head}d->s{head}dw");
    let mask_map = alloc::format!("dw->s{head}dw");
    let selected = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(x, x_map.as_str()), (mask, mask_map.as_str())],
    )?;
    let in_map = alloc::format!("s{head}dw->s{head}dw");
    let out_map = alloc::format!("s{head}w->s{head}dw");
    reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        selected,
        in_map.as_str(),
        out_map.as_str(),
    )
}

/// Qwen3.5's `q|k|v` conv branch -- llama.cpp's own
/// `build_layer_attn_linear` (llama.cpp's hybrid-model source, lines 385-431): `causal_conv1d` over
/// the fused `qkv_mixed` (`conv_input`, `:385`), [`silu`] (`:391-392`), a
/// three-way [`channel_slice`] split at `qkv_dim = 2*key_dim + value_dim`
/// (`q` at offset `0`, `k` at `key_dim`, `v` at `2*key_dim` --
/// `q_conv`/`k_conv`/`v_conv`'s own `ggml_view_4d` offsets, `:399-419`),
/// then [`l2norm`] on `q`/`k` only (`:428-429`, `v` is never normalized).
/// The GQA head repeat (`:437-440`) is a separate, independently-testable
/// step -- see [`repeat_kv_heads`].
// unwired: this one specifically, not the whole mixer -- `causal_conv1d`
// windows a whole in-graph sequence with zero-boundary padding, which fits
// a prefill call but not a decode step against a persisted history cache,
// so `append_delta_net_mixer` reimplements this function's own
// silu/channel_slice/l2norm body against the additive cached-conv split its
// own doc describes, rather than calling this. A prefill-only recurrent-interval
// program (mirroring `scheduled_forward_program_with_experts`'s own prefill-only
// scope) is this function's real caller, not built this session.
#[allow(dead_code, clippy::too_many_arguments)]
pub fn append_delta_net_conv_branch(
    program: &mut Vec<Op>,
    qkv_mixed: NodeId,
    conv_weight: NodeId,
    eps: NodeId,
    one: NodeId,
    key_dim: u32,
    value_dim: u32,
    l_cache: u32,
) -> Result<(NodeId, NodeId, NodeId), TensorError> {
    let (q_raw, k_raw, v_conv) = append_delta_net_conv_raw(
        program,
        qkv_mixed,
        conv_weight,
        one,
        key_dim,
        value_dim,
        l_cache,
        None,
    )?;

    let q_conv = l2norm(program, q_raw, eps, key_dim, "sw->sw", "s->sw")?;
    let k_conv = l2norm(program, k_raw, eps, key_dim, "sw->sw", "s->sw")?;

    Ok((q_conv, k_conv, v_conv))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn append_delta_net_conv_raw(
    program: &mut Vec<Op>,
    qkv_mixed: NodeId,
    conv_weight: NodeId,
    one: NodeId,
    key_dim: u32,
    value_dim: u32,
    l_cache: u32,
    history: Option<NodeId>,
) -> Result<(NodeId, NodeId, NodeId), TensorError> {
    let qkv_dim = 2 * key_dim + value_dim;
    let convolved =
        causal_conv1d_with_history(program, qkv_mixed, conv_weight, l_cache, 1, history, &[1])?;
    let activated = silu(program, convolved, one, "sd->sd")?;
    split_qkv_channels(program, activated, qkv_dim, key_dim, value_dim)
}

/// The `q|k|v` split of the activated convolution at
/// `qkv_dim = 2 * key_dim + value_dim`.
fn split_qkv_channels(
    program: &mut Vec<Op>,
    activated: NodeId,
    qkv_dim: u32,
    key_dim: u32,
    value_dim: u32,
) -> Result<(NodeId, NodeId, NodeId), TensorError> {
    let q_raw = channel_slice(program, activated, qkv_dim, 0, key_dim)?;
    let k_raw = channel_slice(program, activated, qkv_dim, key_dim, key_dim)?;
    let v_conv = channel_slice(program, activated, qkv_dim, 2 * key_dim, value_dim)?;
    Ok((q_raw, k_raw, v_conv))
}

/// The GQA head repeat `q_conv`/`k_conv` need before
/// [`append_delta_net_step`] (llama.cpp's hybrid-model source, lines 437-440,
/// `ggml_repeat_4d(.., num_v_heads, ..)`): `num_k_heads` (16) real kv heads
/// broadcast to `num_v_heads` (48) query/value heads, 3-wide groups.
///
/// [`append_attention_mixer`]'s own `group_map`/`group_ones` pair already
/// proves the technique this reuses: reading an operand's real axis while a
/// *new* iteration letter is simply absent from that operand's own map
/// broadcasts across it for free (`rotated_k`'s `"tui->stugi"` there never
/// mentions `g`), and multiplying against an all-ones donor of the new
/// letters' shape (`group_ones`, `"ug->sugi"`) is what makes
/// `shape::unify_iteration_space` resolve `g`'s extent at all -- `x` alone
/// (real axis `u`, no `g` term) leaves `g` unconstrained.
///
/// This never merges `u`/`g` back into one physical `h = group*u+g` axis:
/// `shape::project_output_shape` rejects any `Reduce` `out_map` axis that
/// is not a pure single-term projection ("reduce output maps must be pure
/// projections in v1"), and a plain [`Op::Elementwise`]'s output shape *is*
/// its iteration space, so two loop letters cannot collapse into one output
/// letter in this algebra's current grammar -- the same reason
/// [`append_attention_mixer`] itself never merges them either, keeping every
/// downstream op split as `u,g` through to its own final output. A
/// genuinely single-axis repeat would need a scatter with a data-computed
/// `h = group*u+g` destination (the same [`IndexMap::Computed`] shape
/// [`causal_conv1d`]'s own `clamped_position` gather already uses for a
/// data-computed *source*); not built this session.
pub fn repeat_kv_heads(
    program: &mut Vec<Op>,
    x: NodeId,
    kv_heads: u32,
    group: u32,
) -> Result<NodeId, TensorError> {
    let group_ones = op::append(
        program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(kv_heads), Extent::Static(group)],
            value: 1.0,
        },
    );
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(x, "sud->sugd"), (group_ones, "ug->sugd")],
    )
}

/// `1/(1+e^-x)` -- the exact `negate -> exp -> +1 -> reciprocal` chain
/// [`ExpertGatingFunc::Sigmoid`] already composes inline, factored out once
/// [`append_delta_net_mixer`] needs it twice (`beta`, the attention gate),
/// the same "worth naming at two callers" threshold [`silu`]/[`softplus`]
/// already crossed for their own chains.
pub fn sigmoid(
    program: &mut Vec<Op>,
    x: NodeId,
    one: NodeId,
    map: &str,
) -> Result<NodeId, TensorError> {
    let target = map.rsplit("->").next().unwrap_or(map);
    let one_map = alloc::format!("->{target}");
    let neg_x = elementwise_like(program, x, ScalarOp::Negate, &[(x, map)])?;
    let exp_neg_x = elementwise_like(program, neg_x, ScalarOp::Exponential, &[(neg_x, map)])?;
    let one_plus_exp = elementwise_like(
        program,
        exp_neg_x,
        ScalarOp::Add,
        &[(exp_neg_x, map), (one, one_map.as_str())],
    )?;
    elementwise_like(
        program,
        one_plus_exp,
        ScalarOp::Reciprocal,
        &[(one_plus_exp, map)],
    )
}

/// Qwen3.5's gated-DeltaNet mixer, one decode step (`n_tokens == 1`, the same
/// scope [`append_delta_net_step`]'s own doc already commits to) --
/// llama.cpp's own `build_layer_attn_linear` (llama.cpp's hybrid-model source, lines 335-466) run
/// op-for-op: `build_qkvz` (`:353-356`, `qkv_mixed`/`z`), `beta`/`gate`
/// (`:358-376`, `sigmoid(ssm_beta @ x)` / `ssm_a * softplus(ssm_alpha @ x +
/// ssm_dt)`), the causal conv + [`silu`] + channel split + [`l2norm`]
/// ([`append_delta_net_conv_branch`]'s own body, `:391-429`, reproduced here
/// against a persisted history window instead of [`causal_conv1d`]'s own
/// zero-boundary window -- see the conv step below), the GQA repeat
/// ([`repeat_kv_heads`], `:437-440`), the recurrence itself
/// ([`append_delta_net_step`], `build_delta_net_autoregressive`,
/// `delta-net-base.cpp:289-370`), gated RMSNorm (`build_norm_gated`,
/// llama.cpp's hybrid-model source, lines 243-250: `rmsnorm(out) * silu(z)`), and the output
/// projection + residual (`:456-464`, folded into the block-level
/// `ggml_add(cur, inpSA)` at `:180`) -- the pre-mixer `rmsnorm` and the
/// post-mixer residual add both happen INSIDE this function, the same
/// choice [`append_short_conv_mixer`] already makes for its own block.
///
/// The `u,g` seam: [`repeat_kv_heads`]'s own doc proves this algebra can
/// never merge a `u` (kv-head)/`g` (group) split back into one physical head
/// axis -- `shape::project_output_shape` rejects any `Reduce` `out_map`
/// axis that is not a pure single-term projection, and a plain
/// `Elementwise`'s output shape IS its iteration space, so two loop letters
/// cannot collapse into one output letter. [`append_delta_net_step`]'s
/// own maps are all per-head (nothing in the recurrence mixes heads), so
/// widening its `head` parameter from one letter to `"ug"` costs nothing but
/// string interpolation -- verified by reading its maps before relying on
/// it, not assumed. `value`/`gate`/`beta` all decompose from their real flat
/// `num_v_heads` axis via the identical `group*u+g` computed read
/// [`append_attention_mixer`]'s own `group_map` already proves; `value`
/// folds the within-head axis `j` into the same expression
/// (`(group*head_v_dim)*u + head_v_dim*g + j`, still one `Affine` axis
/// expression -- `parse_axis_expr` sums an arbitrary run of `+`-joined
/// terms, not just two, confirmed by reading it before relying on it).
///
/// State threading mirrors [`append_gqa_cached_layer`]: both caches
/// (`state_in`/`state_out`, [`append_delta_net_step`]'s own contract,
/// and `conv_history_in`, the `l_cache - 1` previous raw `qkv_mixed` rows)
/// are caller-persisted [`Op::Input`]s/return values, never concatenated
/// in-graph -- [`causal_conv1d`]'s own doc already establishes this op set
/// has no concat primitive. Instead of windowing (which would need a real
/// concat), the cached conv is a plain additive split: `conv_out = sum_w
/// weight[.., w] * history[w] + weight[.., l_cache - 1] * qkv_mixed_new`,
/// the same disjoint-source blend [`append_gqa_cached_layer`]'s own
/// `score_cached` + `score_new` split already uses for attention, minus the
/// online-softmax combine step (a linear conv sum splits for free; attention
/// only splits after `Maximum`/`Add` recombine it). The caller is
/// responsible for trimming/appending `qkv_mixed` (this function's second
/// return) into its own persisted history buffer, exactly as
/// [`append_gqa_cached_layer`]'s own [`CachedLayerRoots`] callers manage
/// their KV cache outside the graph -- shift-and-trim lives on the host, not
/// in the graph.
///
/// Which nonlinearity gates [`append_delta_net_mixer`]'s output norm --
/// `rmsnorm(delta_out) * activation(z)` (reference: PR 27742 line 2896-2899,
/// `build_norm_gated`, whose own comment names this "the one numerical
/// difference from Qwen3.5's GDN: sigmoid output gate, not silu"). Qwen3.5's
/// own checkpoint keeps [`GdnOutputGate::Silu`]; qwen4exp's GDN layers pass
/// [`GdnOutputGate::Sigmoid`] -- a layer-kind flag on the shared builder
/// rather than a duplicated function, since every other line of the mixer
/// (fused QKVZ, causal conv, delta-rule recurrence) is identical between the
/// two checkpoints.
/// [`append_delta_net_mixer`]'s output-gate selector -- see
/// [`recurrent_interval_forward_program`] for the worked example reading
/// [`ModelDescriptor::recurrent_output_gate`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
pub enum GdnOutputGate {
    /// `recurrent_interval_forward_program`'s own GDN layers (llama.cpp's hybrid-model source, lines 243-250).
    #[default]
    Silu,
    /// qwen4exp's GDN layers (reference: PR 27742 line 2895-2897) -- no
    /// production call site in this crate (that forward-program assembly is
    /// model-specific and lives in its own consuming crate); exercised
    /// today by `qwen35_ssm_mixer_sigmoid_gate_moves_the_output_away_from_silu`.
    Sigmoid,
}

/// [`append_delta_net_mixer_with_taps`]'s own return shape: every
/// intermediate a caller needs to bisect the mixer's tail against an
/// independent reference, in the order the builder computes them
/// (`spec.rs:6608-6928`). `qkv_mixed` is the fused `wqkv` projection
/// (Q/K/V still concatenated, pre-conv). `query`/`key`/`value`/`gate`/
/// `beta` are the sequence-axis-free inputs to
/// [`append_delta_net_step`]; exposing those existing roots gives an
/// executor a typed cut at which it can batch the projections and then drive
/// the matrix-state recurrence position by position. `state_out` is the
/// delta-net recurrence's carried state; `delta_out` is the delta-net read-out
/// (`jug` layout, pre-norm); `z` is the raw output-gate projection
/// BEFORE [`GdnOutputGate`]'s silu/sigmoid split, so a caller can apply
/// either nonlinearity independently of which one this program's own
/// `output_gate` argument baked in; `gated_rmsnorm_out` is the per-head
/// RMSNorm output after its own `ssm_norm_weight` scale (before the `z`
/// gate multiplies in); `gated_value` is that result after the `z` gate
/// multiplies in (still per-head, pre-projection); `ssm_out_result` is
/// the `ssm_out` projection's reduce, before the residual add that
/// produces `mixer_out`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsmMixerTaps {
    /// Every unrolled position's own recurrence `state_out`, in position
    /// order (`per_position_state_out[0]` is position 0's carried state) --
    /// the M=1 branch below fills this with its own single `state_out` so
    /// callers never need to special-case decode vs. prefill width.
    pub per_position_state_out: Vec<NodeId>,
    pub qkv_mixed: NodeId,
    pub query_sequence: NodeId,
    pub key_sequence: NodeId,
    pub value_sequence: NodeId,
    pub gate_sequence: NodeId,
    pub beta_sequence: NodeId,
    pub z_sequence: NodeId,
    pub query: NodeId,
    pub key: NodeId,
    pub value: NodeId,
    pub gate: NodeId,
    pub beta: NodeId,
    pub state_in: NodeId,
    pub z_head: NodeId,
    pub state_out: NodeId,
    pub delta_out: NodeId,
    pub z: NodeId,
    pub gated_rmsnorm_out: NodeId,
    pub gated_value: NodeId,
    pub ssm_out_result: NodeId,
}

/// Inputs to the sequence-preserving tail of Qwen3.5's GDN mixer.
///
/// The recurrence is deliberately outside this value: a sans-IO executor
/// supplies its caller-owned `[s,j,u,g]` scan output as `delta_out`, while
/// this algebra applies the checkpoint's per-row RMSNorm, output gate,
/// projection, and residual without erasing the sequence axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnSequenceTail {
    pub x: NodeId,
    pub delta_out: NodeId,
    pub z: NodeId,
    pub head_eps: NodeId,
    pub inv_head_v_dim: NodeId,
    pub norm_weight: NodeId,
    pub out_weight: NodeId,
    pub head_v_dim: u32,
    pub kv_heads: u32,
    pub group: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnSequenceTailTaps {
    pub gated_value: NodeId,
    pub projected: NodeId,
    pub output: NodeId,
}

/// Appends the row-preserving algebra after a caller-driven GDN prefill scan.
///
/// This composes the existing elementwise and reduction primitives; it adds
/// no stateful operation. `delta_out` is `[s,j,u,g]`, `z` is `[s,u,g,j]`,
/// and the result is the post-mixer residual `[s,d]` consumed by the MoE
/// router.
pub fn append_delta_net_sequence_tail(
    program: &mut Vec<Op>,
    tail: GdnSequenceTail,
) -> Result<NodeId, TensorError> {
    Ok(append_delta_net_sequence_tail_with_taps(program, tail)?.output)
}

pub fn append_delta_net_sequence_tail_with_taps(
    program: &mut Vec<Op>,
    tail: GdnSequenceTail,
) -> Result<GdnSequenceTailTaps, TensorError> {
    append_delta_net_sequence_tail_projected(program, tail, false, None)
}

/// [`append_delta_net_sequence_tail_with_taps`] with the `ssm_out` projection read in llama.cpp's
/// head-major order, or through a Hadamard fold.
pub fn append_delta_net_sequence_tail_projected(
    program: &mut Vec<Op>,
    tail: GdnSequenceTail,
    ssm_out_head_major: bool,
    fold: Option<&HadamardFold>,
) -> Result<GdnSequenceTailTaps, TensorError> {
    let mean_square = mean_of_squares(
        program,
        tail.delta_out,
        tail.inv_head_v_dim,
        "sjug->sjug",
        "sug->sjug",
        "sug->sug",
        "->sug",
    )?;
    let mean_square_eps = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(mean_square, "sug->sug"), (tail.head_eps, "ug->sug")],
    )?;
    let rms = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::SquareRoot,
        &[(mean_square_eps, "sug->sug")],
    )?;
    let inv_rms = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Reciprocal,
        &[(rms, "sug->sug")],
    )?;
    let normed = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(tail.delta_out, "sjug->sjug"), (inv_rms, "sug->sjug")],
    )?;
    let normed_gamma = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(normed, "sjug->sjug"), (tail.norm_weight, "j->sjug")],
    )?;
    let gated = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(normed_gamma, "sjug->sguj"), (tail.z, "sugj->sguj")],
    )?;
    let projected = match fold {
        Some(fold) => {
            let heads = merge_head_axes(
                program,
                gated,
                "sgud",
                "s",
                tail.kv_heads,
                tail.group,
                fold.gdn_v_grouped(),
            )?;
            let rotated = fold.rotate_heads(
                program,
                heads,
                tail.kv_heads * tail.group,
                tail.head_v_dim,
                "s",
            )?;
            fold.project_folded(program, rotated, tail.out_weight, "s", "d")?
        }
        None => {
            let out_weight_map = if ssm_out_head_major {
                alloc::format!(
                    "{}*g+{}*u+j,d->ugjd",
                    tail.kv_heads * tail.head_v_dim,
                    tail.head_v_dim
                )
            } else {
                alloc::format!(
                    "{}*j+{}*u+g,d->ugjd",
                    tail.kv_heads * tail.group,
                    tail.group
                )
            };
            let value_head_ones = op::append(
                program,
                Op::Constant {
                    dtype: DType::FLOAT32,
                    shape: alloc::vec![
                        Extent::Static(tail.kv_heads),
                        Extent::Static(tail.group),
                        Extent::Static(tail.head_v_dim),
                    ],
                    value: 1.0,
                },
            );
            let out_weight_split = elementwise(
                program,
                DType::FLOAT32,
                ScalarOp::Multiply,
                &[
                    (tail.out_weight, out_weight_map.as_str()),
                    (value_head_ones, "ugj->ugjd"),
                ],
            )?;
            let product = elementwise(
                program,
                DType::FLOAT32,
                ScalarOp::Multiply,
                &[(gated, "sguj->sgujd"), (out_weight_split, "ugjd->sgujd")],
            )?;
            reduce(
                program,
                DType::FLOAT32,
                ScalarOp::Add,
                ReduceInit::Zero,
                product,
                "sgujd->sgujd",
                "sd->sgujd",
            )?
        }
    };
    let output = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(tail.x, "sd->sd"), (projected, "sd->sd")],
    )?;
    Ok(GdnSequenceTailTaps {
        gated_value: gated,
        projected,
        output,
    })
}

/// The GDN (gated delta-net) mixer [`recurrent_interval_forward_program`] calls once
/// per non-attention layer -- see it there for the worked example of
/// wiring this builder's inputs. Returns `(x_next, qkv_mixed, state_out)`.
/// Thin wrapper over [`append_delta_net_mixer_with_taps`] for callers that
/// only need the three roots this signature already returned before taps
/// existed -- byte-identical program, since this only reshapes the return
/// value the shared builder already computed.
#[allow(clippy::too_many_arguments)]
pub fn append_delta_net_mixer(
    program: &mut Vec<Op>,
    x: NodeId,
    inv_dim: NodeId,
    eps: NodeId,
    head_eps: NodeId,
    one: NodeId,
    inv_sqrt_key_dim: NodeId,
    inv_head_v_dim: NodeId,
    attn_norm_weight: Option<NodeId>,
    wqkv: NodeId,
    wqkv_gate: NodeId,
    conv_weight: NodeId,
    conv_history_in: NodeId,
    ssm_beta: NodeId,
    ssm_alpha: NodeId,
    ssm_dt_bias: NodeId,
    ssm_a: NodeId,
    ssm_norm_weight: NodeId,
    ssm_out: NodeId,
    state_in: NodeId,
    key_dim: u32,
    value_dim: u32,
    kv_heads: u32,
    group: u32,
    l_cache: u32,
    output_gate: GdnOutputGate,
) -> Result<(NodeId, NodeId, NodeId), TensorError> {
    // This wrapper's own callers (`attention_forward.rs`'s decode-only
    // forward programs) never build `x` at a known static width -- `s` stays
    // `Extent::Symbolic` end to end -- so there is no width to state here.
    let (mixer_out, taps) = append_delta_net_mixer_with_taps(
        program,
        x,
        inv_dim,
        eps,
        head_eps,
        one,
        inv_sqrt_key_dim,
        inv_head_v_dim,
        attn_norm_weight,
        wqkv,
        wqkv_gate,
        conv_weight,
        conv_history_in,
        ssm_beta,
        ssm_alpha,
        ssm_dt_bias,
        ssm_a,
        ssm_norm_weight,
        ssm_out,
        state_in,
        key_dim,
        value_dim,
        kv_heads,
        group,
        l_cache,
        output_gate,
        None,
    )?;
    Ok((mixer_out, taps.qkv_mixed, taps.state_out))
}

/// [`append_delta_net_mixer`]'s full implementation, returning every
/// [`SsmMixerTaps`] intermediate alongside `mixer_out` for a caller that
/// needs to bisect the tail (per-head gated RMSNorm, output gate, `ssm_out`
/// projection) against an independent reference.
#[allow(clippy::too_many_arguments)]
pub fn append_delta_net_mixer_with_taps(
    program: &mut Vec<Op>,
    x: NodeId,
    inv_dim: NodeId,
    eps: NodeId,
    head_eps: NodeId,
    one: NodeId,
    inv_sqrt_key_dim: NodeId,
    inv_head_v_dim: NodeId,
    attn_norm_weight: Option<NodeId>,
    wqkv: NodeId,
    wqkv_gate: NodeId,
    conv_weight: NodeId,
    conv_history_in: NodeId,
    ssm_beta: NodeId,
    ssm_alpha: NodeId,
    ssm_dt_bias: NodeId,
    ssm_a: NodeId,
    ssm_norm_weight: NodeId,
    ssm_out: NodeId,
    state_in: NodeId,
    key_dim: u32,
    value_dim: u32,
    kv_heads: u32,
    group: u32,
    l_cache: u32,
    output_gate: GdnOutputGate,
    prefill_width: Option<u32>,
) -> Result<(NodeId, SsmMixerTaps), TensorError> {
    append_delta_net_mixer_with_taps_and_layout(
        program,
        x,
        inv_dim,
        eps,
        head_eps,
        one,
        inv_sqrt_key_dim,
        inv_head_v_dim,
        attn_norm_weight,
        GdnInputProjections::Split {
            qkv: wqkv,
            gate: wqkv_gate,
            beta: ssm_beta,
            alpha: ssm_alpha,
        },
        conv_weight,
        conv_history_in,
        ssm_dt_bias,
        ssm_a,
        ssm_norm_weight,
        ssm_out,
        state_in,
        key_dim,
        value_dim,
        kv_heads,
        group,
        l_cache,
        output_gate,
        false,
        false,
        None,
        prefill_width,
    )
}

/// Reads one literal position `p` out of a `[s, ..rest]` sequence-preserving
/// tensor and squeezes the resulting size-1 `s` back off, the same
/// slice-then-sum-of-one technique [`channel_slice`] already uses on a
/// channel axis, applied here to the leading position axis instead: a
/// caller-known-at-build-time `p` (this exists only inside the M>1 branch
/// [`append_delta_net_mixer_with_taps_and_layout`] unrolls, never on the
/// symbolic architecture-level graph), so it is a plain affine offset, not a
/// gather.
pub(super) fn delta_net_sequence_position(
    program: &mut Vec<Op>,
    node: NodeId,
    rest_letters: &str,
    position: u32,
) -> Result<NodeId, TensorError> {
    let rest_terms = rest_letters
        .chars()
        .map(|letter| letter.to_string())
        .collect::<alloc::vec::Vec<_>>()
        .join(",");
    let iteration = alloc::format!("s{rest_letters}");
    let sliced = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Identity,
        &[(
            node,
            alloc::format!("s+{position}@1,{rest_terms}->{iteration}").as_str(),
        )],
    )?;
    reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        sliced,
        alloc::format!("{iteration}->{iteration}").as_str(),
        alloc::format!("{rest_letters}->{iteration}").as_str(),
    )
}

/// One position's outputs from the M>1 branch
/// [`append_delta_net_mixer_with_taps_and_layout`] unrolls -- grouped so the
/// state-threading loop and the stacked-`delta_out` accumulation share one
/// call per position instead of two.
pub(super) struct GdnRecurrenceStep {
    pub(super) query: NodeId,
    pub(super) key: NodeId,
    pub(super) value: NodeId,
    pub(super) beta: NodeId,
    pub(super) gate: NodeId,
    pub(super) z_head: NodeId,
    pub(super) delta_out: NodeId,
    pub(super) state_out: NodeId,
}

/// Slices position `p` out of every sequence-preserving tap and runs one
/// [`append_delta_net_step`] against the caller-threaded `state_in`,
/// the per-position body [`append_delta_net_mixer_with_taps_and_layout`]'s
/// M>1 branch calls once per prompt position, threading `state_out` into the
/// next call's `state_in` the same way the decode path threads it call to
/// call.
#[allow(clippy::too_many_arguments)]
pub(super) fn delta_net_recurrence_step(
    program: &mut Vec<Op>,
    query_sequence: NodeId,
    key_sequence: NodeId,
    value_sequence: NodeId,
    beta_split: NodeId,
    gate_split: NodeId,
    z_split: NodeId,
    state_in: NodeId,
    inv_sqrt_key_dim: NodeId,
    position: u32,
) -> Result<GdnRecurrenceStep, TensorError> {
    let query = delta_net_sequence_position(program, query_sequence, "dug", position)?;
    let key = delta_net_sequence_position(program, key_sequence, "dug", position)?;
    let value = delta_net_sequence_position(program, value_sequence, "jug", position)?;
    let beta = delta_net_sequence_position(program, beta_split, "ug", position)?;
    let gate = delta_net_sequence_position(program, gate_split, "ug", position)?;
    let z_head = delta_net_sequence_position(program, z_split, "ugj", position)?;
    let (delta_out, state_out) = append_delta_net_step(
        program,
        query,
        key,
        value,
        gate,
        beta,
        state_in,
        inv_sqrt_key_dim,
        "ug",
    )?;
    Ok(GdnRecurrenceStep {
        query,
        key,
        value,
        beta,
        gate,
        z_head,
        delta_out,
        state_out,
    })
}

/// Writes one position's `[j,u,g]` step output into its own row of the
/// stacked `[s,j,u,g]` sequence, everywhere else zero -- [`stack_selected_routes`]'s
/// own Iota-`Equal`-mask-then-`Add` technique, applied to this function's own
/// `s`/`jug` axes instead of `stack_selected_routes`'s `s`/`k`.
pub(super) fn delta_net_place_position(
    program: &mut Vec<Op>,
    delta_out_at_position: NodeId,
    position_axis: NodeId,
    position: u32,
) -> Result<NodeId, TensorError> {
    let position_value = op::append(
        program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: alloc::vec::Vec::new(),
            value: position as f32,
        },
    );
    let position_mask = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Equal,
        &[(position_axis, "s->s"), (position_value, "->s")],
    )?;
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (delta_out_at_position, "jug->sjug"),
            (position_mask, "s->sjug"),
        ],
    )
}

/// The recurrent mixer's input projections.
///
/// `Split` is today's four leaves: q/k/v, the output gate, beta and alpha.
/// `Fused` is two: one matrix holding the q/k/v columns then the output-gate
/// columns, and one holding the beta columns then the alpha columns.
#[derive(Debug, Clone, Copy)]
pub enum GdnInputProjections {
    /// Four separate leaves.
    Split {
        qkv: NodeId,
        gate: NodeId,
        beta: NodeId,
        alpha: NodeId,
    },
    /// One qkv-and-gate matrix and one beta-and-alpha matrix.
    Fused {
        qkv_gate: NodeId,
        beta_alpha: NodeId,
    },
}

/// The einsum sides of one flat projection whose free output axis is `free`:
/// activation, weight, reduce input, reduce output.
fn flat_projection_sides(free: &str) -> [String; 4] {
    [
        alloc::format!("si->si{free}"),
        alloc::format!("i{free}->si{free}"),
        alloc::format!("si{free}->si{free}"),
        alloc::format!("s{free}->si{free}"),
    ]
}

/// The elementwise product of `normed` and one flat weight on axis `free`.
fn flat_projection_product(
    program: &mut Vec<Op>,
    normed: NodeId,
    weight: NodeId,
    free: &str,
) -> Result<NodeId, TensorError> {
    let [activation, weight_side, ..] = flat_projection_sides(free);
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (normed, activation.as_str()),
            (weight, weight_side.as_str()),
        ],
    )
}

/// Contracts `normed` against one flat weight, naming the free output axis
/// `free` -- the plain (unfolded) form of [`HadamardFold::project_folded`].
fn flat_projection(
    program: &mut Vec<Op>,
    normed: NodeId,
    weight: NodeId,
    free: &str,
) -> Result<NodeId, TensorError> {
    let product = flat_projection_product(program, normed, weight, free)?;
    let [.., reduce_input, reduce_output] = flat_projection_sides(free);
    reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        reduce_input.as_str(),
        reduce_output.as_str(),
    )
}

/// Cuts a fused `[s, first + second]` projection into its leading `first`
/// columns and its trailing `second` columns.
fn split_fused_projection(
    program: &mut Vec<Op>,
    wide: NodeId,
    first: u32,
    second: u32,
) -> Result<(NodeId, NodeId), TensorError> {
    let leading = channel_slice(program, wide, first + second, 0, first)?;
    let trailing = channel_slice(program, wide, first + second, first, second)?;
    Ok((leading, trailing))
}

/// The mixer's `qkv_mixed` and `z` reads from the plain (unfolded) path.
fn gdn_qkv_projection_flat(
    program: &mut Vec<Op>,
    normed: NodeId,
    projections: GdnInputProjections,
    qkv_dim: u32,
    value_dim: u32,
) -> Result<(NodeId, NodeId), TensorError> {
    match projections {
        GdnInputProjections::Split { qkv, gate, .. } => Ok((
            flat_projection(program, normed, qkv, "q")?,
            flat_projection(program, normed, gate, "z")?,
        )),
        GdnInputProjections::Fused { qkv_gate, .. } => {
            let wide = flat_projection(program, normed, qkv_gate, "o")?;
            split_fused_projection(program, wide, qkv_dim, value_dim)
        }
    }
}

/// The folded Split reads: qkv on axis `q`, the output gate on axis `z`.
fn gdn_qkv_split_folded(
    program: &mut Vec<Op>,
    rotated: NodeId,
    fold: &HadamardFold,
    qkv: NodeId,
    gate: NodeId,
) -> Result<(NodeId, NodeId), TensorError> {
    Ok((
        fold.project_folded(program, rotated, qkv, "s", "q")?,
        fold.project_folded(program, rotated, gate, "s", "z")?,
    ))
}

/// [`gdn_qkv_projection_flat`] over a Hadamard-rotated activation.
fn gdn_qkv_projection_folded(
    program: &mut Vec<Op>,
    rotated: NodeId,
    fold: &HadamardFold,
    projections: GdnInputProjections,
    qkv_dim: u32,
    value_dim: u32,
) -> Result<(NodeId, NodeId), TensorError> {
    match projections {
        GdnInputProjections::Split { qkv, gate, .. } => {
            gdn_qkv_split_folded(program, rotated, fold, qkv, gate)
        }
        GdnInputProjections::Fused { qkv_gate, .. } => {
            let wide = fold.project_folded(program, rotated, qkv_gate, "s", "o")?;
            split_fused_projection(program, wide, qkv_dim, value_dim)
        }
    }
}

/// The mixer's flat `beta` sigmoid and `alpha` read; `heads` is the split
/// leaves' beta/alpha width (the engine's `ssm_time_step_rank`).
fn gdn_beta_alpha_projection(
    program: &mut Vec<Op>,
    normed: NodeId,
    one: NodeId,
    projections: GdnInputProjections,
    heads: u32,
) -> Result<(NodeId, NodeId), TensorError> {
    match projections {
        GdnInputProjections::Split { beta, alpha, .. } => {
            let beta_flat = flat_projection(program, normed, beta, "n")?;
            let beta_sigmoid = sigmoid(program, beta_flat, one, "sn->sn")?;
            let alpha_flat = flat_projection(program, normed, alpha, "n")?;
            Ok((beta_sigmoid, alpha_flat))
        }
        GdnInputProjections::Fused { beta_alpha, .. } => {
            let wide = flat_projection(program, normed, beta_alpha, "n")?;
            let (beta_flat, alpha_flat) = split_fused_projection(program, wide, heads, heads)?;
            let beta_sigmoid = sigmoid(program, beta_flat, one, "sn->sn")?;
            Ok((beta_sigmoid, alpha_flat))
        }
    }
}

/// Builds the Qwen3.5 SSM mixer while selecting the checkpoint's V-head order.
#[allow(clippy::too_many_arguments)]
pub fn append_delta_net_mixer_with_taps_and_layout(
    program: &mut Vec<Op>,
    x: NodeId,
    inv_dim: NodeId,
    eps: NodeId,
    head_eps: NodeId,
    one: NodeId,
    inv_sqrt_key_dim: NodeId,
    inv_head_v_dim: NodeId,
    attn_norm_weight: Option<NodeId>,
    projections: GdnInputProjections,
    conv_weight: NodeId,
    conv_history_in: NodeId,
    ssm_dt_bias: NodeId,
    ssm_a: NodeId,
    ssm_norm_weight: NodeId,
    ssm_out: NodeId,
    state_in: NodeId,
    key_dim: u32,
    value_dim: u32,
    kv_heads: u32,
    group: u32,
    l_cache: u32,
    output_gate: GdnOutputGate,
    v_head_reordered: bool,
    ssm_out_head_major: bool,
    fold: Option<&HadamardFold>,
    prefill_width: Option<u32>,
) -> Result<(NodeId, SsmMixerTaps), TensorError> {
    // `prefill_width` is the caller's own already-known leading (`s`) extent
    // of `x` -- `None` for the ordinary decode program, where the
    // architecture-level spec leaves `s` as `Extent::Symbolic` (see
    // `proxima-model-interop::bind_symbols`), `Some(width)` for a
    // per-request bound graph (or a synthetic test) built with `x`'s leading
    // axis pinned to a literal `Extent::Static(width)`. Every caller already
    // has this value -- it is the same `width`/`positions` argument the
    // caller used to choose `x`'s own declared shape -- so the caller states
    // it rather than this function re-deriving it from `x`'s op kind (only
    // works when `x` is a literal `Input`/`Constant`, which it almost never
    // is: `x` is a computed embedding-lookup/residual chain) or from shape
    // inference over `x`'s dependency closure (fails whenever that closure
    // includes an internal helper's own `Extent::Symbolic(0)` leaf, e.g.
    // [`causal_conv1d`]'s `sequence_index`/`zero_wide`, which legitimately
    // resolves through the real `symbols` table at evaluation time but has
    // no shape to offer a symbol-free probe). A width of `0` can never feed
    // the recurrence below, so it still rejects here rather than let the
    // loop underflow.
    if prefill_width == Some(0) {
        return Err(TensorError::SingleTokenStepOnly {
            op: "delta_net_mixer",
            s: 0,
        });
    }

    let head_k_dim = key_dim / kv_heads;
    let num_v_heads = kv_heads * group;
    let head_v_dim = value_dim / num_v_heads;
    let qkv_dim = 2 * key_dim + value_dim;

    let normed = match attn_norm_weight {
        Some(weight) => rmsnorm(program, x, weight, inv_dim, eps)?,
        None => x,
    };

    let rotated_input = match fold {
        Some(fold) => Some(fold.rotate_flat(program, normed, fold.embedding(), "s")?),
        None => None,
    };
    let (qkv_mixed, z) = match (fold, rotated_input) {
        (Some(fold), Some(rotated)) => {
            gdn_qkv_projection_folded(program, rotated, fold, projections, qkv_dim, value_dim)?
        }
        _ => gdn_qkv_projection_flat(program, normed, projections, qkv_dim, value_dim)?,
    };
    let z_gated = match output_gate {
        GdnOutputGate::Silu => silu(program, z, one, "sz->sz")?,
        GdnOutputGate::Sigmoid => sigmoid(program, z, one, "sz->sz")?,
    };

    let (beta_sigmoid, alpha_flat) =
        gdn_beta_alpha_projection(program, normed, one, projections, num_v_heads)?;

    let alpha_biased = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(alpha_flat, "sn->sn"), (ssm_dt_bias, "n->sn")],
    )?;
    let alpha_softplus = softplus(program, alpha_biased, one, "sn->sn")?;
    let gate_flat = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(alpha_softplus, "sn->sn"), (ssm_a, "n->sn")],
    )?;

    // cached causal conv: `weight`'s declared `[q, l_cache]` layout matches
    // `causal_conv1d`'s own (`l_cache` fastest/contiguous per channel) --
    // history (real axis `w`, no `s`) and this call's own new token (real
    // axis `s`) blend additively, no concat.
    let weight_history = channel_slice(program, conv_weight, l_cache, 0, l_cache - 1)?;
    let weight_new_wide = channel_slice(program, conv_weight, l_cache, l_cache - 1, 1)?;
    let weight_new = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        weight_new_wide,
        "qw->qw",
        "q->qw",
    )?;

    let history_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(conv_history_in, "wq->wq"), (weight_history, "qw->wq")],
    )?;
    let history_term = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        history_product,
        "wq->wq",
        "q->wq",
    )?;

    let new_product = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(qkv_mixed, "sq->sq"), (weight_new, "q->sq")],
    )?;
    let conv_raw = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(new_product, "sq->sq"), (history_term, "q->sq")],
    )?;

    let activated = silu(program, conv_raw, one, "sq->sq")?;
    let q_raw = channel_slice(program, activated, qkv_dim, 0, key_dim)?;
    let k_raw = channel_slice(program, activated, qkv_dim, key_dim, key_dim)?;
    let v_conv = channel_slice(program, activated, qkv_dim, 2 * key_dim, value_dim)?;

    // A read-side multi-term decomposition (`{coeff}*u+i`) constrains the
    // COMBINED axis, never `u`/`i` individually -- `shape::infer` cannot
    // solve one affine equation for two unknown extents, exactly the reason
    // [`repeat_kv_heads`]'s own `group_ones`/`ug->sugd` donor exists. Each
    // decomposition below pairs with the identical all-ones-donor technique,
    // scoped to whichever letters that decomposition introduces.
    let key_head_ones = op::append(
        program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(kv_heads), Extent::Static(head_k_dim)],
            value: 1.0,
        },
    );
    let q_split_map = alloc::format!("s,{head_k_dim}*u+i->sui");
    let q_split_raw = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(q_raw, q_split_map.as_str()), (key_head_ones, "ui->sui")],
    )?;
    let k_split_raw = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(k_raw, q_split_map.as_str()), (key_head_ones, "ui->sui")],
    )?;
    let q_split = l2norm_with_eps_map(
        program,
        q_split_raw,
        eps,
        head_k_dim,
        "sui->sui",
        "su->sui",
        "s->su",
    )?;
    let k_split = l2norm_with_eps_map(
        program,
        k_split_raw,
        eps,
        head_k_dim,
        "sui->sui",
        "su->sui",
        "s->su",
    )?;

    let q_repeated = repeat_kv_heads(program, q_split, kv_heads, group)?;
    let k_repeated = repeat_kv_heads(program, k_split, kv_heads, group)?;

    let value_head_ones = op::append(
        program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: alloc::vec![
                Extent::Static(kv_heads),
                Extent::Static(group),
                Extent::Static(head_v_dim)
            ],
            value: 1.0,
        },
    );
    let v_split_map = if v_head_reordered {
        alloc::format!("s,{}*g+{}*u+j->sugj", kv_heads * head_v_dim, head_v_dim)
    } else {
        alloc::format!("s,{}*u+{}*g+j->sugj", group * head_v_dim, head_v_dim)
    };
    let v_split = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (v_conv, v_split_map.as_str()),
            (value_head_ones, "ugj->sugj"),
        ],
    )?;

    let group_ones = op::append(
        program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(kv_heads), Extent::Static(group)],
            value: 1.0,
        },
    );
    let head_split_map = if v_head_reordered {
        alloc::format!("s,{kv_heads}*g+u->sug")
    } else {
        alloc::format!("s,{group}*u+g->sug")
    };
    let beta_split = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (beta_sigmoid, head_split_map.as_str()),
            (group_ones, "ug->sug"),
        ],
    )?;
    let gate_split = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (gate_flat, head_split_map.as_str()),
            (group_ones, "ug->sug"),
        ],
    )?;
    let z_split = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (z_gated, v_split_map.as_str()),
            (value_head_ones, "ugj->sugj"),
        ],
    )?;

    // verification starts after an existing prefix, so negative positions
    // must read its convolution history before the first new row.
    let (query_prefill_raw, key_prefill_raw, value_prefill) = append_delta_net_conv_raw(
        program,
        qkv_mixed,
        conv_weight,
        one,
        key_dim,
        value_dim,
        l_cache,
        Some(conv_history_in),
    )?;
    let query_prefill_split = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (query_prefill_raw, q_split_map.as_str()),
            (key_head_ones, "ui->sui"),
        ],
    )?;
    let key_prefill_split = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (key_prefill_raw, q_split_map.as_str()),
            (key_head_ones, "ui->sui"),
        ],
    )?;
    let query_prefill = l2norm_with_eps_map(
        program,
        query_prefill_split,
        eps,
        head_k_dim,
        "sui->sui",
        "su->sui",
        "s->su",
    )?;
    let key_prefill = l2norm_with_eps_map(
        program,
        key_prefill_split,
        eps,
        head_k_dim,
        "sui->sui",
        "su->sui",
        "s->su",
    )?;
    let query_prefill_repeated = repeat_kv_heads(program, query_prefill, kv_heads, group)?;
    let key_prefill_repeated = repeat_kv_heads(program, key_prefill, kv_heads, group)?;
    let value_prefill_split = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (value_prefill, v_split_map.as_str()),
            (value_head_ones, "ugj->sugj"),
        ],
    )?;
    let query_sequence = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        query_prefill_repeated,
        "sugd->sugd",
        "sdug->sugd",
    )?;
    let key_sequence = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        key_prefill_repeated,
        "sugd->sugd",
        "sdug->sugd",
    )?;
    let value_sequence = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        value_prefill_split,
        "sugj->sugj",
        "sjug->sugj",
    )?;

    let (mixer_out, taps) = if let Some(width) = prefill_width
        && width > 1
    {
        // A prefill-width recurrence: elementwise/reduce cannot express the
        // state-dependent scan over `s` in one vectorized pass (each
        // position's state depends on every earlier position's decayed
        // state), so this Rust loop unrolls it -- legitimate because `width`
        // is a plain build-time `u32` here, never the symbolic `s` the
        // architecture-level spec carries (see the `prefill_width` guard
        // above). Each iteration threads `state_out` into the next
        // `state_in` exactly as the decode path threads it call to call.
        let position_axis = op::append(
            program,
            Op::Iota {
                dtype: DType::FLOAT32,
                extent: Extent::Static(width),
            },
        );

        let mut last_step = delta_net_recurrence_step(
            program,
            query_sequence,
            key_sequence,
            value_sequence,
            beta_split,
            gate_split,
            z_split,
            state_in,
            inv_sqrt_key_dim,
            0,
        )?;
        let mut delta_out_stacked =
            delta_net_place_position(program, last_step.delta_out, position_axis, 0)?;
        let mut per_position_state_out = alloc::vec![last_step.state_out];

        for position in 1..width {
            let step = delta_net_recurrence_step(
                program,
                query_sequence,
                key_sequence,
                value_sequence,
                beta_split,
                gate_split,
                z_split,
                last_step.state_out,
                inv_sqrt_key_dim,
                position,
            )?;
            let placed =
                delta_net_place_position(program, step.delta_out, position_axis, position)?;
            delta_out_stacked = elementwise(
                program,
                DType::FLOAT32,
                ScalarOp::Add,
                &[(delta_out_stacked, "sjug->sjug"), (placed, "sjug->sjug")],
            )?;
            per_position_state_out.push(step.state_out);
            last_step = step;
        }

        let delta_out = delta_out_stacked;
        let state_out = last_step.state_out;

        // `append_delta_net_sequence_tail_with_taps` is the same
        // RMSNorm-gate-out-proj-residual tail the M=1 branch below computes
        // inline: reused rather than duplicated, per its own doc ("a
        // sans-IO executor supplies its caller-owned `[s,j,u,g]` scan
        // output as `delta_out`") -- this recurrence is exactly that
        // caller.
        let tail = append_delta_net_sequence_tail_projected(
            program,
            GdnSequenceTail {
                x,
                delta_out,
                z: z_split,
                head_eps,
                inv_head_v_dim,
                norm_weight: ssm_norm_weight,
                out_weight: ssm_out,
                head_v_dim,
                kv_heads,
                group,
            },
            ssm_out_head_major,
            fold,
        )?;

        let taps = SsmMixerTaps {
            per_position_state_out,
            qkv_mixed,
            query_sequence,
            key_sequence,
            value_sequence,
            gate_sequence: gate_split,
            beta_sequence: beta_split,
            z_sequence: z_split,
            query: last_step.query,
            key: last_step.key,
            value: last_step.value,
            gate: last_step.gate,
            beta: last_step.beta,
            state_in,
            z_head: last_step.z_head,
            state_out,
            delta_out: last_step.delta_out,
            z,
            gated_rmsnorm_out: tail.gated_value,
            gated_value: tail.gated_value,
            ssm_out_result: tail.projected,
        };
        (tail.output, taps)
    } else {
        // squeeze the size-1 decode-step `s` axis away -- `append_delta_net_step`
        // has no `s` letter at all (a single already-selected token per its own
        // doc), and reordering the surviving letters here (`dug`, not `ugd`)
        // doubles as the transpose `append_delta_net_step`'s own
        // `i{head}`/`j{head}` maps expect.
        let query = reduce(
            program,
            DType::FLOAT32,
            ScalarOp::Add,
            ReduceInit::Zero,
            q_repeated,
            "sugd->sugd",
            "dug->sugd",
        )?;
        let key = reduce(
            program,
            DType::FLOAT32,
            ScalarOp::Add,
            ReduceInit::Zero,
            k_repeated,
            "sugd->sugd",
            "dug->sugd",
        )?;
        let value = reduce(
            program,
            DType::FLOAT32,
            ScalarOp::Add,
            ReduceInit::Zero,
            v_split,
            "sugj->sugj",
            "jug->sugj",
        )?;
        let beta = reduce(
            program,
            DType::FLOAT32,
            ScalarOp::Add,
            ReduceInit::Zero,
            beta_split,
            "sug->sug",
            "ug->sug",
        )?;
        let gate = reduce(
            program,
            DType::FLOAT32,
            ScalarOp::Add,
            ReduceInit::Zero,
            gate_split,
            "sug->sug",
            "ug->sug",
        )?;
        let z_head = reduce(
            program,
            DType::FLOAT32,
            ScalarOp::Add,
            ReduceInit::Zero,
            z_split,
            "sugj->sugj",
            "ugj->sugj",
        )?;

        let (delta_out, state_out) = append_delta_net_step(
            program,
            query,
            key,
            value,
            gate,
            beta,
            state_in,
            inv_sqrt_key_dim,
            "ug",
        )?;

        // gated RMSNorm over the per-head value axis `j`, `head_eps`/`inv_head_v_dim`
        // matched to the surviving `u,g` head space -- `build_norm_gated`
        // (llama.cpp's hybrid-model source, lines 243-250): `rmsnorm(out, weight) * output_gate(z)`,
        // `output_gate` per [`GdnOutputGate`] (silu for recurrent-interval, sigmoid for
        // qwen4exp, reference: PR 27742 line 2896-2899).
        let mean_square = mean_of_squares(
            program,
            delta_out,
            inv_head_v_dim,
            "jug->jug",
            "ug->jug",
            "ug->ug",
            "->ug",
        )?;
        let mean_square_eps = elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::Add,
            &[(mean_square, "ug->ug"), (head_eps, "ug->ug")],
        )?;
        let rms = elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::SquareRoot,
            &[(mean_square_eps, "ug->ug")],
        )?;
        let inv_rms = elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::Reciprocal,
            &[(rms, "ug->ug")],
        )?;
        let normed_out = elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::Multiply,
            &[(delta_out, "jug->jug"), (inv_rms, "ug->jug")],
        )?;
        let normed_out_gamma = elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::Multiply,
            &[(normed_out, "jug->jug"), (ssm_norm_weight, "j->jug")],
        )?;
        let gated_out_map = if v_head_reordered {
            "jug->guj"
        } else {
            "jug->jug"
        };
        let gated_gate_map = if v_head_reordered {
            "ugj->guj"
        } else {
            "ugj->jug"
        };
        let gated_product_map = if v_head_reordered {
            "guj->gujd"
        } else {
            "jug->gujd"
        };
        let gated_out = elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::Multiply,
            &[(normed_out_gamma, gated_out_map), (z_head, gated_gate_map)],
        )?;

        // output projection: `ssm_out`'s declared `[value_dim, n_embd]` layout decomposed the same
        // read-side way `q_split_map`/`v_split_map` decompose a flat checkpoint axis -- never a write-side
        // merge. The nesting that `ssm_out_head_major` selects follows the V-head order, not the
        // converter: on the qwen3.6:35b-a3b blob (header `v_head_reordered = true`) head-major reads
        // " Paris, a city renowned ..." (793-l5-q36-fix.json) where the grouped order reads
        // " Équipements跟 cviiere..." (793-l5-q36-base.json), and its 1-token layer diff on
        // `linear_attn_out-0` is 2.878e-6 against -3.912 (793-l2-inner.txt, 793-l1-inner.txt).
        // `ssm_out_head_major` is llama.cpp's own graph order: the projection reads
        // `[head_v_dim, n_v_heads]` flattened, value dim innermost, heads tiled as
        // `g * kv_heads + u` -- the order a checkpoint converted with its V heads
        // reordered carries.
        let cur = match fold {
            Some(fold) => {
                let gated_axes = if v_head_reordered { "gud" } else { "dug" };
                let heads = merge_head_axes(
                    program,
                    gated_out,
                    gated_axes,
                    "",
                    kv_heads,
                    group,
                    fold.gdn_v_grouped(),
                )?;
                let rotated =
                    fold.rotate_heads(program, heads, kv_heads * group, head_v_dim, "")?;
                fold.project_folded(program, rotated, ssm_out, "", "d")?
            }
            None => {
                let out_weight_split_map = if ssm_out_head_major {
                    alloc::format!("{}*g+{head_v_dim}*u+j,d->ugjd", kv_heads * head_v_dim)
                } else {
                    alloc::format!("{}*j+{group}*u+g,d->ugjd", kv_heads * group)
                };
                let ssm_out_split = elementwise(
                    program,
                    DType::FLOAT32,
                    ScalarOp::Multiply,
                    &[
                        (ssm_out, out_weight_split_map.as_str()),
                        (value_head_ones, "ugj->ugjd"),
                    ],
                )?;
                let cur_product = elementwise(
                    program,
                    DType::FLOAT32,
                    ScalarOp::Multiply,
                    &[
                        (gated_out, gated_product_map),
                        (ssm_out_split, "ugjd->gujd"),
                    ],
                )?;
                reduce(
                    program,
                    DType::FLOAT32,
                    ScalarOp::Add,
                    ReduceInit::Zero,
                    cur_product,
                    "gujd->gujd",
                    "d->gujd",
                )?
            }
        };

        let mixer_out = elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::Add,
            &[(x, "sd->sd"), (cur, "d->sd")],
        )?;

        let taps = SsmMixerTaps {
            per_position_state_out: alloc::vec![state_out],
            qkv_mixed,
            query_sequence,
            key_sequence,
            value_sequence,
            gate_sequence: gate_split,
            beta_sequence: beta_split,
            z_sequence: z_split,
            query,
            key,
            value,
            gate,
            beta,
            state_in,
            z_head,
            state_out,
            delta_out,
            z,
            gated_rmsnorm_out: normed_out_gamma,
            gated_value: gated_out,
            ssm_out_result: cur,
        };
        (mixer_out, taps)
    };
    Ok((mixer_out, taps))
}
