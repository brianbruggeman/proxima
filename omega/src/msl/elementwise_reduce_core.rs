#[cfg(not(feature = "metal-q4k-mask-fma"))]
use super::dialect::Msl;
use super::*;
use crate::render::HardwareScalar;
#[cfg(not(feature = "metal-q4k-mask-fma"))]
use crate::render;

pub(super) fn render_elementwise(
    resolved: &BoundOp,
    entry: &str,
    quantized: &[Option<Codec>],
    knobs: &EmitKnobs,
) -> Result<String, EmitError> {
    let rank = resolved.extents.len();
    let rank_len = rank.max(1);
    let operand_count = resolved.operands().len();
    let gather_count = gather_count(resolved);
    let gather_slots = gather_slots(resolved);
    let element_type = type_token(resolved.node, resolved.dtype)?;
    let operand_types = elementwise_operand_types(resolved, knobs)?;
    let coordinate_dims = elementwise_coordinate_dims(resolved, gather_count);

    let mut source = String::new();
    preamble(&mut source);
    push_scaled_float_decoders(&mut source, quantized);

    source.push_str("struct Uniforms {\n");
    source.push_str("    long total_elements;\n");
    source.push_str(&format!("    long extents[{rank_len}];\n"));
    source.push_str(&format!("    long operand_base[{operand_count}];\n"));
    source.push_str(&format!(
        "    long operand_strides[{operand_count}][{rank_len}];\n"
    ));
    push_gather_uniform_fields(&mut source, gather_count, rank_len);
    source.push_str("};\n\n");

    let reciprocal = elementwise_reciprocal_decomposition(resolved, &coordinate_dims);
    if reciprocal {
        source.push_str(RECIPROCAL_DIVMOD_FUNCTION);
    }
    let twin_body = match &resolved.kind {
        BoundOpKind::ElementwiseTwin { twin_body, .. } => Some(twin_body),
        _ => None,
    };
    kernel_signature_with_extra_outputs(
        &mut source,
        quantized,
        0,
        gather_count,
        entry,
        SignatureTypes {
            element_type,
            operand_types: &operand_types,
        },
        usize::from(twin_body.is_some()),
    );
    source.push_str("    if ((long)gid >= u.total_elements) { return; }\n");

    if !coordinate_dims.is_empty() {
        let coordinate_type = elementwise_coordinate_type(resolved);
        source.push_str(&format!("    {coordinate_type} coord[{rank_len}];\n"));
        source.push_str(&format!(
            "    {coordinate_type} remaining = ({coordinate_type})gid;\n"
        ));
        if reciprocal {
            push_reciprocal_decomposition(&mut source, resolved, &coordinate_dims);
        } else {
            push_coordinate_decomposition(&mut source, resolved, &coordinate_dims, coordinate_type);
        }
    }

    for (index, gather_slot) in gather_slots.iter().enumerate() {
        let dense_operand = dense_layout(&resolved.operands()[index].1, &resolved.extents);
        if dense_operand {
            source.push_str(&format!(
                "    long off{index} = u.operand_base[{index}] + (long)gid;\n"
            ));
        } else {
            source.push_str(&format!("    long off{index} = u.operand_base[{index}];\n"));
            for &dim in &coordinate_dims {
                source.push_str(&format!(
                    "    off{index} += (long)coord[{dim}] * u.operand_strides[{index}][{dim}];\n"
                ));
            }
        }
        if let Some(slot) = gather_slot {
            push_gather_fetch(
                &mut source,
                index,
                *slot,
                rank,
                "coord",
                &format!("off{index}"),
            );
        }
    }

    source.push_str(&format!(
        "    {element_type} scratch[{}];\n",
        operand_count.max(1)
    ));
    for (index, &codec) in quantized.iter().enumerate() {
        let read = operand_read(quantized, index, &format!("off{index}"), codec);
        // a plain operand of another float width converts explicitly: half(float) rounds to nearest even
        let read = if codec.is_none() && operand_types[index] != element_type {
            format!("({element_type}){read}")
        } else {
            read
        };
        source.push_str(&format!("    scratch[{index}] = {read};\n"));
    }

    let result = push_body_steps(&mut source, resolved.element_body(), "    ", element_type);
    source.push_str(&format!("    out[gid] = {result};\n"));
    if let Some(twin_body) = twin_body {
        source.push_str("    {\n");
        let twin_result = push_body_steps(&mut source, twin_body, "        ", element_type);
        source.push_str(&format!("        extra_out0[gid] = {twin_result};\n"));
        source.push_str("    }\n");
    }
    source.push_str("}\n");
    Ok(source)
}

/// True when every dim below `dim` has extent 1, so the quotient left after
/// dividing out the dims above it is already below `extents[dim]` and its
/// modulo is the identity. The emitted source differs on this fact, so
/// [`elementwise_addressing_cache_token`] folds it into the pipeline key.
fn dimension_is_outermost(resolved: &BoundOp, dim: usize) -> bool {
    resolved.extents[..dim].iter().all(|&extent| extent == 1)
}

/// Unflattens `gid` into `coord[dim]` for exactly the dims in
/// `coordinate_dims`. Apple GPUs have no integer divider (a runtime `%` or `/`
/// is an emulated multi-instruction sequence, measured 1.3 us for the four a
/// `[1, 1536]` norm apply paid), so a divide is emitted only where a later
/// dim still reads `remaining`, and a dim whose lower dims all have extent 1
/// takes `remaining` as is (it is already below that dim's extent).
fn push_coordinate_decomposition(
    source: &mut String,
    resolved: &BoundOp,
    coordinate_dims: &[usize],
    coordinate_type: &str,
) {
    let lowest_needed = coordinate_dims.iter().copied().min().unwrap_or(0);
    for dim in (lowest_needed..resolved.extents.len()).rev() {
        if coordinate_dims.contains(&dim) {
            let value = if dimension_is_outermost(resolved, dim) {
                "remaining".to_string()
            } else {
                format!("remaining % ({coordinate_type})u.extents[{dim}]")
            };
            source.push_str(&format!("    coord[{dim}] = {value};\n"));
        }
        if dim > lowest_needed {
            source.push_str(&format!(
                "    remaining /= ({coordinate_type})u.extents[{dim}];\n"
            ));
        }
    }
}

/// The [`push_coordinate_decomposition`] walk with every runtime `%` and `/` replaced by one
/// [`RECIPROCAL_DIVMOD_FUNCTION`] call that yields both the coordinate and the quotient the
/// next axis consumes. Same axes decoded, same outermost-axis elision, same values.
fn push_reciprocal_decomposition(
    source: &mut String,
    resolved: &BoundOp,
    coordinate_dims: &[usize],
) {
    let lowest_needed = coordinate_dims.iter().copied().min().unwrap_or(0);
    source.push_str("    uint discarded;\n");
    for dim in (lowest_needed..resolved.extents.len()).rev() {
        let extent = format!("(uint)u.extents[{dim}]");
        let wanted = coordinate_dims.contains(&dim);
        let more_below = dim > lowest_needed;
        if wanted && dimension_is_outermost(resolved, dim) {
            source.push_str(&format!("    coord[{dim}] = remaining;\n"));
            if more_below {
                source.push_str(&format!("    remaining /= {extent};\n"));
            }
        } else if wanted && more_below {
            source.push_str(&format!(
                "    remaining = divmod_reciprocal(remaining, {extent}, coord[{dim}]);\n"
            ));
        } else if wanted {
            source.push_str(&format!(
                "    (void)divmod_reciprocal(remaining, {extent}, coord[{dim}]);\n"
            ));
        } else {
            source.push_str(&format!(
                "    remaining = divmod_reciprocal(remaining, {extent}, discarded);\n"
            ));
        }
    }
}

pub(super) fn elementwise_coordinate_dims(resolved: &BoundOp, gather_count: usize) -> Vec<usize> {
    let rank = resolved.extents.len();
    let mut coordinate_dims: Vec<usize> = if gather_count > 0 {
        (0..rank).collect()
    } else {
        resolved
            .operands()
            .iter()
            .filter(|(_, layout, _, _)| !dense_layout(layout, &resolved.extents))
            .flat_map(|(_, layout, _, _)| {
                layout
                    .strides
                    .iter()
                    .enumerate()
                    .filter_map(|(dimension, stride)| (*stride != 0).then_some(dimension))
            })
            .filter(|&dimension| resolved.extents.get(dimension) != Some(&1))
            .collect()
    };
    coordinate_dims.sort_unstable();
    coordinate_dims.dedup();
    coordinate_dims
}

/// Largest element count the float-reciprocal decode is exact for. A float32 holds every
/// integer up to 2^24; the quotient estimate `n * (1/e)` carries at most one half unit of
/// error per rounding while `n` stays under 2^22, so one signed correction step always
/// lands on the true quotient. A hardware fact, not a policy knob.
pub(super) const RECIPROCAL_DECOMPOSITION_MAX_ELEMENTS: u64 = 1 << 22;

/// True when `resolved`'s kernel decodes its thread index with [`RECIPROCAL_DIVMOD_FUNCTION`]
/// instead of a runtime `%` and `/` per axis: there is something to decode and the grid sits
/// in `[ELEMENTWISE_RECIPROCAL_MIN_ELEMENTS, RECIPROCAL_DECOMPOSITION_MAX_ELEMENTS]`.
/// Decided from the op's structure so [`elementwise_addressing_cache_token`] can key on it.
pub(super) fn elementwise_reciprocal_decomposition(
    resolved: &BoundOp,
    coordinate_dims: &[usize],
) -> bool {
    let total: u64 = resolved.extents.iter().product();
    !coordinate_dims.is_empty()
        && (crate::sized::ELEMENTWISE_RECIPROCAL_MIN_ELEMENTS
            ..=RECIPROCAL_DECOMPOSITION_MAX_ELEMENTS)
            .contains(&total)
}

/// `n / e` and `n % e` for the grids [`elementwise_reciprocal_decomposition`] admits, without
/// an integer divide: a precise float reciprocal, a truncating multiply, and one signed
/// correction for the estimate landing a unit high or low. Bit-identical to `/` and `%`.
const RECIPROCAL_DIVMOD_FUNCTION: &str =
    "inline uint divmod_reciprocal(uint numerator, uint divisor, thread uint& remainder) {
    float reciprocal = metal::precise::divide(1.0f, (float)divisor);
    int quotient = (int)((float)numerator * reciprocal);
    int residue = (int)numerator - quotient * (int)divisor;
    quotient += int(residue >= (int)divisor) - int(residue < 0);
    remainder = numerator - (uint)quotient * divisor;
    return (uint)quotient;
}

";

pub(super) fn elementwise_coordinate_type(resolved: &BoundOp) -> &'static str {
    if resolved.extents.iter().product::<u64>() <= u32::MAX as u64 {
        "uint"
    } else {
        "ulong"
    }
}

/// The exact stride-layout decisions [`render_elementwise`] bakes into MSL:
/// coordinate integer width, which axes it decodes, and which operands take
/// the dense `base + gid` path. Concrete stride values remain uniforms.
pub(super) fn elementwise_addressing_cache_token(
    resolved: &BoundOp,
    knobs: &EmitKnobs,
) -> Option<String> {
    if !matches!(
        resolved.kind,
        BoundOpKind::Elementwise { .. } | BoundOpKind::ElementwiseTwin { .. }
    ) {
        return None;
    }

    let coordinate_dims = elementwise_coordinate_dims(resolved, gather_count(resolved));
    let mut token = String::from("_ea");
    token.push(if coordinate_dims.is_empty() {
        'n'
    } else if elementwise_reciprocal_decomposition(resolved, &coordinate_dims) {
        'r'
    } else if elementwise_coordinate_type(resolved) == "uint" {
        '4'
    } else {
        '8'
    });
    token.push('c');
    for dimension in coordinate_dims {
        token.push('_');
        token.push_str(&dimension.to_string());
        if dimension_is_outermost(resolved, dimension) {
            token.push('o');
        }
    }
    token.push_str("_d");
    for (_, layout, _, _) in resolved.operands() {
        token.push(if dense_layout(layout, &resolved.extents) {
            '1'
        } else {
            '0'
        });
    }
    // an operand read in another width than the op computes in renders a different signature and read
    let own = type_token(resolved.node, resolved.dtype).ok()?;
    let operand_types = elementwise_operand_types(resolved, knobs).ok()?;
    if operand_types.iter().any(|&operand| operand != own) {
        token.push_str("_od");
        for operand in operand_types {
            token.push(if operand == "half" { 'h' } else { 'f' });
        }
    }
    Some(token)
}

pub(super) fn dense_layout(layout: &Layout, extents: &[u64]) -> bool {
    if layout.base < 0 || layout.strides.len() != extents.len() {
        return false;
    }
    let mut expected_stride = 1_i64;
    for (extent, stride) in extents.iter().zip(layout.strides.iter()).rev() {
        if *stride != expected_stride {
            return false;
        }
        expected_stride = expected_stride.saturating_mul(*extent as i64);
    }
    true
}

pub(super) fn render_reduce(
    resolved: &BoundOp,
    entry: &str,
    quantized: &[Option<Codec>],
    numeric_policy: NumericPolicy,
    knobs: &EmitKnobs,
    expert_source_mode: bool,
    metal: &MetalOnlyExtras,
) -> Result<String, EmitError> {
    let BoundOpKind::Reduce {
        reduce_op,
        init,
        output_axes,
        epilogue_body,
        epilogue_operands,
        epilogue_broadcast_axes,
        ..
    } = &resolved.kind
    else {
        return Err(EmitError::RenderKindMismatch {
            node: resolved.node,
            expected: "keep::reduce fold",
            found: resolved.kind.name(),
        });
    };
    let rank = resolved.extents.len();
    let rank_len = rank.max(1);
    let operand_count = resolved.operands().len();
    let output_rank = output_axes.len();
    let output_rank_len = output_rank.max(1);
    let reduce_dims = reduction_dims(resolved, output_axes);
    let reduce_rank = reduce_dims.len();
    let reduce_rank_len = reduce_rank.max(1);
    // `push_reduce_epilogue_write`'s own doc: `epilogue_operand_strides` is
    // declared over `output_rank` (`output_axes`'s own smaller space) for the
    // pre-existing PLAIN epilogue shape. A non-empty `epilogue_broadcast_axes`
    // (`bind::BoundOpKind::Reduce::epilogue_broadcast_axes`'s own doc: the
    // RMSNorm-shaped `x * inv_rms` "broadcast-reduce" epilogue) needs the
    // WIDER full-rank space instead -- `push_cooperative_reduce_tail` is the
    // only renderer that walks it (see its own doc), so anything else
    // rejects: a mismatched axis set (this bind-time invariant is proven at
    // `bind::epilogue_broadcast_axes_for`, but a stray value here would
    // otherwise silently read/write the wrong element count), a non-
    // cooperative reduce (`push_serial_reduce_body` has no broadcast write),
    // or a tiled-GEMM/row-blocked packed match (`push_tiled_gemm_body`/
    // `push_packed_row_blocked_body` each own their write tail entirely and
    // neither has one).
    let is_broadcast_epilogue = !epilogue_broadcast_axes.is_empty();
    if is_broadcast_epilogue {
        let matches_reduce_dims = epilogue_broadcast_axes.len() == reduce_dims.len()
            && epilogue_broadcast_axes
                .iter()
                .all(|axis| reduce_dims.contains(axis));
        if !matches_reduce_dims
            || !reduce_is_cooperative_dispatch(
                resolved,
                quantized,
                numeric_policy,
                expert_source_mode,
                knobs,
            )
            || tiled_gemm_block(resolved, quantized, *reduce_op, *init, output_axes, knobs)
                .is_some()
            || packed_row_block(resolved, quantized, knobs).is_some()
        {
            return Err(EmitError::EpilogueNotSupported {
                node: resolved.node,
                reason: "the broadcast-reduce epilogue only has a Metal renderer for the plain cooperative-reduce path",
            });
        }
    }
    let gather_count = gather_count(resolved);
    let element_type = type_token(resolved.node, resolved.dtype)?;
    let epilogue_operand_count = epilogue_operands.len();
    // The tiled `simdgroup_matrix` GEMM path (`push_tiled_gemm_body`) now
    // funnels its own per-tile write through `push_reduce_epilogue_write`
    // too (see that call site's doc), so a plain (non-broadcast) fused
    // epilogue renders identically regardless of which reduce body produced
    // the accumulator. The one shape it still cannot express -- a
    // broadcast-reduce epilogue -- is declined at admission time by
    // `classify_tiled_gemm`'s own `BroadcastEpilogueNotSupported` gate, so
    // `tiled_gemm_block` never returns `Some` for that shape and there is
    // nothing left to reject here.

    let mut source = String::new();
    preamble(&mut source);
    push_scaled_float_decoders(&mut source, quantized);
    push_tiled_decode(
        &mut source,
        tiled_decode_codec_of(resolved, quantized, *reduce_op, *init, output_axes, knobs),
        knobs.grouped_gemm_formats().dequant_out,
    );

    source.push_str("struct Uniforms {\n");
    source.push_str("    long output_total;\n");
    source.push_str("    long reduction_total;\n");
    source.push_str(&format!("    long output_extents[{output_rank_len}];\n"));
    source.push_str(&format!("    long reduction_extents[{reduce_rank_len}];\n"));
    source.push_str(&format!("    long operand_base[{operand_count}];\n"));
    source.push_str(&format!(
        "    long operand_strides[{operand_count}][{rank_len}];\n"
    ));
    source.push_str("    long out_base;\n");
    source.push_str(&format!("    long out_strides[{rank_len}];\n"));
    // Broadcast case: `epilogue_operand_strides` widens from `output_rank_len`
    // to `rank_len` (`x`/`gamma` are read at the FULL `(s, d)` coordinate,
    // `push_cooperative_reduce_tail`'s own broadcast-write loop's doc), and
    // a fresh `broadcast_out_strides` row carries the CONTIGUOUS full-extents
    // layout the materialized output buffer is allocated with -- `out_strides`
    // above stays `out_layout`'s own compact, stride-0-on-broadcast-axes
    // addressing (still needed to locate the fold's own scalar), a genuinely
    // different address space from the widened write.
    let epilogue_stride_rank_len = if is_broadcast_epilogue {
        rank_len
    } else {
        output_rank_len
    };
    if epilogue_operand_count > 0 {
        source.push_str(&format!(
            "    long epilogue_operand_base[{epilogue_operand_count}];\n"
        ));
        source.push_str(&format!(
            "    long epilogue_operand_strides[{epilogue_operand_count}][{epilogue_stride_rank_len}];\n"
        ));
    }
    if is_broadcast_epilogue {
        source.push_str(&format!("    long broadcast_out_strides[{rank_len}];\n"));
    }
    push_gather_uniform_fields(&mut source, gather_count, rank_len);
    source.push_str("};\n\n");

    let mut operand_types = [element_type; 2];
    if let Some(slot) = crate::bind_plan::routed_product_activation(resolved) {
        let layout = metal.grouped_gemm_formats.activation_source;
        let activation = layout_render::hardware_stage_type(&layout)
            .ok_or(EmitError::UnsupportedDType {
                node: resolved.operands()[slot].0,
                dtype: DType::Layout(layout),
                backend: "metal",
            })?;
        operand_types[slot] = activation.scalar;
    }
    let signature = SignatureTypes { element_type, operand_types: &operand_types };
    kernel_signature_with_threadgroup_threads(
        &mut source,
        quantized,
        epilogue_operand_count,
        gather_count,
        entry,
        signature,
        packed_row_level_stage_words(resolved, quantized, knobs).is_some(),
    );

    if reduce_is_cooperative_dispatch(
        resolved,
        quantized,
        numeric_policy,
        expert_source_mode,
        knobs,
    ) {
        push_cooperative_reduce_body(
            &mut source,
            resolved,
            *reduce_op,
            *init,
            output_axes,
            &reduce_dims,
            rank,
            quantized,
            numeric_policy,
            element_type,
            epilogue_body,
            epilogue_operands,
            is_broadcast_epilogue,
            knobs,
            expert_source_mode,
            metal,
        )?;
    } else {
        push_serial_reduce_body(
            &mut source,
            resolved,
            output_axes,
            rank,
            rank_len,
            output_rank,
            output_rank_len,
            quantized,
            element_type,
            epilogue_body,
            epilogue_operands,
            metal,
        )?;
    }
    source.push_str("}\n");
    if !expert_source_mode {
        push_grouped_route_prepass_if_compacted(&mut source, resolved, quantized, entry, knobs)?;
    }
    Ok(source)
}

/// Shared write tail for every reduce renderer -- [`push_serial_reduce_body`],
/// [`push_cooperative_reduce_tail`], and [`push_packed_row_combine_and_write`]
/// -- so a fused [`BoundOpKind::Reduce::epilogue_body`] renders identically
/// regardless of which fold produced the value being written. `coord` gives
/// the OUTPUT-axis-order coordinate expression for axis `dim` (an
/// `output_coord[dim]`-style array read, or a plain `"0"` for a rank-0
/// output where no such array exists) -- [`BoundOpKind::Reduce::
/// epilogue_operands`]'s own doc is why that space, not `full_coord`'s full
/// iteration rank, is what `epilogue_operand_strides` is declared over.
/// When the epilogue is the untouched identity default
/// ([`reduce_epilogue_is_identity`]), this emits exactly the one-line
/// `out[...] = accumulator;` every caller emitted before epilogue fusion
/// existed -- byte-for-byte, so a program with no fused epilogue anywhere
/// renders the same kernel source it always did.
#[allow(clippy::too_many_arguments)]
pub(super) fn push_reduce_epilogue_write(
    source: &mut String,
    epilogue_body: &ComposedBody,
    epilogue_operands: &[BoundOperand],
    output_rank: usize,
    element_type: &str,
    indent: &str,
    coord: impl Fn(usize) -> String,
    accumulator_expr: &str,
    out_offset_expr: &str,
) {
    let value = push_reduce_epilogue_value(
        source,
        epilogue_body,
        epilogue_operands,
        output_rank,
        element_type,
        indent,
        coord,
        accumulator_expr,
    );
    source.push_str(&format!("{indent}out[{out_offset_expr}] = {value};\n"));
}

/// The value half of [`push_reduce_epilogue_write`]: emits the operand reads
/// and body steps and returns the expression holding the element to store, so
/// a caller that packs several elements into one vector store runs the same
/// epilogue arithmetic per element.
#[allow(clippy::too_many_arguments)]
pub(super) fn push_reduce_epilogue_value(
    source: &mut String,
    epilogue_body: &ComposedBody,
    epilogue_operands: &[BoundOperand],
    output_rank: usize,
    element_type: &str,
    indent: &str,
    coord: impl Fn(usize) -> String,
    accumulator_expr: &str,
) -> String {
    if reduce_epilogue_is_identity(epilogue_body, epilogue_operands) {
        return accumulator_expr.to_string();
    }
    let epilogue_operand_count = epilogue_operands.len();
    source.push_str(&format!(
        "{indent}{element_type} epi_scratch[{}];\n",
        epilogue_operand_count + 1
    ));
    push_epilogue_operand_reads(
        source,
        0..epilogue_operand_count,
        &operand_aliases(epilogue_operands),
        output_rank,
        indent,
        &coord,
    );
    source.push_str(&format!(
        "{indent}epi_scratch[{epilogue_operand_count}] = {accumulator_expr};\n"
    ));
    push_epilogue_body_steps(source, epilogue_body, indent, element_type)
}

/// The per-element epilogue-operand read loop [`push_reduce_epilogue_write`]
/// and the hoisted broadcast write ([`push_broadcast_epilogue_write`]) both
/// need verbatim: read each epilogue operand (`gamma[d]`, `x[s,d]`, ...) at
/// the current coordinate into `epi_scratch`. Pulled out once the hoist
/// (ROW 370) needed to run it from inside a loop whose invariant steps are
/// declared outside that same loop -- keeping one copy is what stops the two
/// call sites drifting on the offset arithmetic. A slot that
/// [`operand_aliases`] maps to an earlier slot copies that slot's value
/// instead of loading the same address again, so `operand_indices` must visit
/// an aliased slot's first mention before it.
pub(super) fn push_epilogue_operand_reads(
    source: &mut String,
    operand_indices: impl Iterator<Item = usize>,
    aliases: &[usize],
    output_rank: usize,
    indent: &str,
    coord: impl Fn(usize) -> String,
) {
    for index in operand_indices {
        if aliases[index] != index {
            source.push_str(&format!(
                "{indent}epi_scratch[{index}] = epi_scratch[{}];\n",
                aliases[index]
            ));
            continue;
        }
        source.push_str(&format!(
            "{indent}long epi_off{index} = u.epilogue_operand_base[{index}];\n"
        ));
        for dim in 0..output_rank {
            source.push_str(&format!(
                "{indent}epi_off{index} += {} * u.epilogue_operand_strides[{index}][{dim}];\n",
                coord(dim)
            ));
        }
        source.push_str(&format!(
            "{indent}epi_scratch[{index}] = epi{index}[epi_off{index}];\n"
        ));
    }
}

/// True when `epilogue_operands[operand_index]`'s own [`Layout`] never
/// varies along any of `reduce_dims` -- a genuine broadcast operand
/// (`inv_dim`, `eps` in an rmsnorm chain: rank-0, every stride 0) whose
/// value is the same on every pass of [`push_broadcast_epilogue_write`]'s
/// per-lane loop, as opposed to a per-element operand (`x[s,d]`, `gamma[d]`)
/// whose stride along the loop's own axis is nonzero. A gathered operand
/// (`Lookup` present) is never treated as invariant: its effective address
/// depends on an index buffer this analysis does not follow.
pub(super) fn epilogue_operand_is_loop_invariant(
    epilogue_operands: &[BoundOperand],
    reduce_dims: &[u16],
    operand_index: usize,
) -> bool {
    epilogue_operands.get(operand_index).is_some_and(|operand| {
        crate::epilogue::epilogue_operand_is_loop_invariant(operand, reduce_dims)
    })
}

/// [`push_body_steps`]'s counterpart for [`BoundOpKind::Reduce::
/// epilogue_body`]: identical step-emission shape over the same
/// [`scalar_op_expr`] table, reading `epi_scratch[i]`/`epi_step{k}` instead
/// of `push_body_steps`'s `scratch[i]`/`step{k}` -- the epilogue's operand
/// table is a SEPARATE array from the fold's own per-step `scratch`
/// (`push_reduce_epilogue_write`'s own doc), so the two never share a slot
/// even when a real operand index collides.
pub(super) fn push_epilogue_body_steps(
    source: &mut String,
    body: &ComposedBody,
    indent: &str,
    element_type: &str,
) -> String {
    crate::epilogue::declare_steps(
        source,
        body,
        "epi_scratch",
        "epi_step",
        scalar_op_expr,
        |source, index, expr| {
            source.push_str(&format!(
                "{indent}{element_type} epi_step{index} = {expr};\n"
            ));
        },
    )
}

/// One divmod step of the serial body's flat-index unflatten: `target`
/// receives `remaining % extent`, `remaining` becomes `remaining / extent`.
/// `narrow` runs the pair in `uint` -- Apple GPUs emulate integer divide, and
/// the 64-bit sequence is the longer one -- which is exact only when
/// [`serial_reduce_index32_fits`] bounded the iteration space.
fn serial_decode_step(
    indent: &str,
    remaining: &str,
    target: &str,
    extent: &str,
    narrow: bool,
) -> String {
    if narrow {
        format!(
            "{indent}{target} = (long)((uint){remaining} % (uint){extent}); \
             {remaining} = (long)((uint){remaining} / (uint){extent});\n"
        )
    } else {
        format!("{indent}{target} = {remaining} % {extent}; {remaining} /= {extent};\n")
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn push_serial_reduce_body(
    source: &mut String,
    resolved: &BoundOp,
    output_axes: &[u16],
    rank: usize,
    rank_len: usize,
    output_rank: usize,
    output_rank_len: usize,
    quantized: &[Option<Codec>],
    element_type: &str,
    epilogue_body: &ComposedBody,
    epilogue_operands: &[BoundOperand],
    metal: &MetalOnlyExtras,
) -> Result<(), EmitError> {
    let narrow = metal.coord_index32;
    let literals = metal.serial_fold_extents.as_deref();
    source.push_str("    if ((long)gid >= u.output_total) { return; }\n");

    source.push_str(&format!("    long full_coord[{rank_len}];\n"));
    for dim in 0..rank {
        source.push_str(&format!("    full_coord[{dim}] = 0;\n"));
    }

    if output_rank > 0 {
        source.push_str(&format!("    long output_coord[{output_rank_len}];\n"));
        source.push_str("    long remaining = (long)gid;\n");
        for index in (0..output_rank).rev() {
            match literals {
                Some(_) if index == 0 => {
                    source.push_str("    output_coord[0] = remaining;\n");
                }
                Some(extents) => source.push_str(&serial_decode_step(
                    "    ",
                    "remaining",
                    &format!("output_coord[{index}]"),
                    &format!("{}L", extents[index - 1]),
                    narrow,
                )),
                None => source.push_str(&serial_decode_step(
                    "    ",
                    "remaining",
                    &format!("output_coord[{index}]"),
                    &format!("u.output_extents[{index}]"),
                    narrow,
                )),
            }
        }
        for (index, dim) in output_axes.iter().enumerate() {
            source.push_str(&format!("    full_coord[{dim}] = output_coord[{index}];\n"));
        }
    }

    match literals {
        Some(extents) => push_static_reduce_fold(
            source,
            resolved,
            quantized,
            "    ",
            &extents[output_rank.saturating_sub(1)..],
        )?,
        None => push_ordered_reduce_fold(source, resolved, quantized, "    ", narrow)?,
    }

    source.push_str("    long out_offset = u.out_base;\n");
    for dim in 0..rank {
        source.push_str(&format!(
            "    out_offset += full_coord[{dim}] * u.out_strides[{dim}];\n"
        ));
    }
    push_reduce_epilogue_write(
        source,
        epilogue_body,
        epilogue_operands,
        output_rank,
        element_type,
        "    ",
        |dim| {
            if output_rank > 0 {
                format!("output_coord[{dim}]")
            } else {
                "0".to_string()
            }
        },
        "accumulator",
        "out_offset",
    );
    Ok(())
}

/// The reduction walked in index order by one thread: `accumulator` starts at
/// the op's real `ReduceInit` and each element folds in after the previous
/// one, the order [`proxima_tensor::cpu::evaluate`] folds in. The serial
/// renderer runs it per output; a broadcast-epilogue cooperative kernel runs
/// it on lane 0 when the numeric policy withholds
/// [`NumericRewrite::TreeReduce`]. `full_coord` must already hold the output
/// coordinates; this writes the reduction coordinates into it.
pub(super) fn push_ordered_reduce_fold(
    source: &mut String,
    resolved: &BoundOp,
    quantized: &[Option<Codec>],
    indent: &str,
    narrow: bool,
) -> Result<(), EmitError> {
    let BoundOpKind::Reduce {
        reduce_op,
        init,
        output_axes,
        ..
    } = &resolved.kind
    else {
        return Err(EmitError::RenderKindMismatch {
            node: resolved.node,
            expected: "reduce fold",
            found: resolved.kind.name(),
        });
    };
    let rank = resolved.extents.len();
    let reduce_dims = reduction_dims(resolved, output_axes);
    let reduce_rank = reduce_dims.len();
    let reduce_rank_len = reduce_rank.max(1);
    let operand_count = resolved.operands().len();
    let gather_slots = gather_slots(resolved);
    let element_type = type_token(resolved.node, resolved.dtype)?;
    let body_indent = format!("{indent}    ");
    let (init_expr, seeded_init) = fold_init_tokens(*init);
    source.push_str(&format!(
        "{indent}{element_type} accumulator = {init_expr};\n"
    ));
    source.push_str(&format!("{indent}bool seeded = {seeded_init};\n"));

    source.push_str(&format!(
        "{indent}for (long r = 0; r < u.reduction_total; r++) {{\n"
    ));
    if reduce_rank > 0 {
        source.push_str(&format!(
            "{body_indent}long reduction_coord[{reduce_rank_len}];\n"
        ));
        if reduce_rank > 1 {
            source.push_str(&format!("{body_indent}long remaining_r = r;\n"));
        }
        for index in (1..reduce_rank).rev() {
            source.push_str(&serial_decode_step(
                &body_indent,
                "remaining_r",
                &format!("reduction_coord[{index}]"),
                &format!("u.reduction_extents[{index}]"),
                narrow,
            ));
        }
        let outermost = if reduce_rank > 1 { "remaining_r" } else { "r" };
        source.push_str(&format!("{body_indent}reduction_coord[0] = {outermost};\n"));
        for (index, dim) in reduce_dims.iter().enumerate() {
            source.push_str(&format!(
                "{body_indent}full_coord[{dim}] = reduction_coord[{index}];\n"
            ));
        }
    }

    for (index, gather_slot) in gather_slots.iter().enumerate() {
        source.push_str(&format!(
            "{body_indent}long off{index} = u.operand_base[{index}];\n"
        ));
        for dim in 0..rank {
            source.push_str(&format!(
                "{body_indent}off{index} += full_coord[{dim}] * u.operand_strides[{index}][{dim}];\n"
            ));
        }
        if let Some(slot) = gather_slot {
            push_gather_fetch(
                source,
                index,
                *slot,
                rank,
                "full_coord",
                &format!("off{index}"),
            );
        }
    }
    source.push_str(&format!(
        "{body_indent}{element_type} scratch[{}];\n",
        operand_count.max(1)
    ));
    for (index, &codec) in quantized.iter().enumerate() {
        source.push_str(&format!(
            "{body_indent}scratch[{index}] = {};\n",
            operand_read(quantized, index, &format!("off{index}"), codec)
        ));
    }
    let value_expr = push_body_steps(source, resolved.element_body(), &body_indent, element_type);
    source.push_str(&format!(
        "{body_indent}{element_type} value = {value_expr};\n"
    ));
    let combine_expr = scalar_op_expr(*reduce_op, &["accumulator", "value"]);
    source.push_str(&format!(
        "{body_indent}accumulator = seeded ? {combine_expr} : value;\n"
    ));
    source.push_str(&format!("{body_indent}seeded = true;\n"));
    source.push_str(&format!("{indent}}}\n"));
    Ok(())
}

/// [`push_ordered_reduce_fold`] for a fold whose reduced extents are baked as
/// literals (`reduce_extents`, one per reduced dim in index order): one loop
/// per reduced axis with a constant trip count, outermost axis first, which
/// walks the same flat order `r = 0..reduction_total` does. Each operand's
/// offset is computed once from the output coordinate, then advanced by that
/// operand's stride on the loop's own axis -- no per-step recompute over all
/// dims, no coordinate decode. The init is seeded from the start, so the
/// first step combines with it exactly as the runtime body's `seeded` select
/// does after step 0 (`0.0f + -0.0f` is `+0.0f`; assigning the first element
/// would flip that sign, so the combine stays). Ungathered operands only.
pub(super) fn push_static_reduce_fold(
    source: &mut String,
    resolved: &BoundOp,
    quantized: &[Option<Codec>],
    indent: &str,
    reduce_extents: &[u64],
) -> Result<(), EmitError> {
    let BoundOpKind::Reduce {
        reduce_op,
        init,
        output_axes,
        ..
    } = &resolved.kind
    else {
        return Err(EmitError::RenderKindMismatch {
            node: resolved.node,
            expected: "reduce fold",
            found: resolved.kind.name(),
        });
    };
    let reduce_dims = reduction_dims(resolved, output_axes);
    let operand_count = resolved.operands().len();
    let element_type = type_token(resolved.node, resolved.dtype)?;
    let (init_expr, _) = fold_init_tokens(*init);
    let total: u64 = reduce_extents.iter().product();
    let unroll = total < crate::sized::COOPERATIVE_SERIAL_BELOW_LEN;
    source.push_str(&format!(
        "{indent}{element_type} accumulator = {init_expr};\n"
    ));
    for index in 0..operand_count {
        source.push_str(&format!(
            "{indent}long run{index}_0 = u.operand_base[{index}];\n"
        ));
        for dim in output_axes {
            source.push_str(&format!(
                "{indent}run{index}_0 += full_coord[{dim}] * u.operand_strides[{index}][{dim}];\n"
            ));
        }
    }
    let mut level_indent = indent.to_string();
    for (level, extent) in reduce_extents.iter().enumerate() {
        if level > 0 {
            for index in 0..operand_count {
                source.push_str(&format!(
                    "{level_indent}long run{index}_{level} = run{index}_{previous};\n",
                    previous = level - 1
                ));
            }
        }
        if unroll {
            source.push_str(&format!("{level_indent}{FULL_UNROLL}\n"));
        }
        source.push_str(&format!(
            "{level_indent}for (long fold{level} = 0; fold{level} < {extent}L; fold{level}++) {{\n"
        ));
        level_indent.push_str("    ");
    }
    let last = reduce_extents.len().saturating_sub(1);
    for index in 0..operand_count {
        source.push_str(&format!(
            "{level_indent}long off{index} = run{index}_{last};\n"
        ));
    }
    source.push_str(&format!(
        "{level_indent}{element_type} scratch[{}];\n",
        operand_count.max(1)
    ));
    for (index, &codec) in quantized.iter().enumerate() {
        source.push_str(&format!(
            "{level_indent}scratch[{index}] = {};\n",
            operand_read(quantized, index, &format!("off{index}"), codec)
        ));
    }
    let value_expr = push_body_steps(source, resolved.element_body(), &level_indent, element_type);
    source.push_str(&format!(
        "{level_indent}{element_type} value = {value_expr};\n"
    ));
    let combine_expr = scalar_op_expr(*reduce_op, &["accumulator", "value"]);
    source.push_str(&format!("{level_indent}accumulator = {combine_expr};\n"));
    for (level, dim) in reduce_dims.iter().enumerate().rev() {
        level_indent.truncate(level_indent.len() - 4);
        for index in 0..operand_count {
            source.push_str(&format!(
                "{level_indent}    run{index}_{level} += u.operand_strides[{index}][{dim}];\n"
            ));
        }
        source.push_str(&format!("{level_indent}}}\n"));
    }
    Ok(())
}

/// The SIMD-group cooperative fold: `SIMD_WIDTH` lanes split one output
/// element's contraction axis, each striding through `reduction_total` by
/// `SIMD_WIDTH` so every element is visited by exactly one lane, then
/// combine via [`simd_combine_fn`]. Gathered expert products with a route
/// invariant across the reduction use the same fold; their route index is
/// fetched once per simdgroup and broadcast before the strided walk. Only lane 0 writes the result, and only
/// lane 0 seeds from the `BoundOp`'s real `ReduceInit` — every other lane
/// seeds from [`cooperative_identity_token`] so the true seed is folded into
/// the group exactly once (see that function's doc). `gid / SIMD_WIDTH` is a
/// valid output index, and `gid % SIMD_WIDTH` a valid lane-within-group
/// index, because [`GridSpec::threadgroup_width`] always pins the dispatched
/// threadgroup width to a whole multiple of `SIMD_WIDTH` — see
/// `crate::metal::dispatch` — and Metal's `dispatchThreads:
/// threadsPerThreadgroup:` (the API `dispatch` always calls) defines
/// `[[thread_position_in_grid]]` as `threadgroup_position_in_grid *
/// threadgroup_width + thread_position_in_threadgroup` even in the boundary
/// (non-full) threadgroup, so `gid` stays a flat global index unaffected by
/// how many `SIMD_WIDTH`-lane simdgroups the driver packs into one
/// threadgroup. The row-blocked packed path widens this multiple via
/// [`crate::sized::PACKED_ROW_BLOCK_SIMDGROUPS`]; every other cooperative
/// reduce stays at exactly one simdgroup per threadgroup.
/// Gather is out of scope here: [`reduce_is_cooperative_dispatch`] never selects this
/// path when the op gathers, so operand offsets are read straight off
/// `operand_base`/`operand_strides` with no fetch/fault machinery.
/// See [`PackedRowBlock`]. Emits the whole body for the row-blocked packed
/// path; the caller has already emitted `output_index` (a GROUP index here)
/// and `lane`.
///
/// Whether the Q4_K arm below may defer a sub-block's scale/min to ONCE per
/// sub-block instead of once per element. The identity that makes this legal,
/// `sum_j (scale*nibble_j - min)*act_j == scale*sum(nibble_j*act_j) -
/// min*sum(act_j)`, holds only when the reduction is a plain sum of products:
/// `reduce_op == Add` (`Multiply`/`Maximum`/`Minimum` are also legal under
/// [`is_cooperative_reduce_op`] and all break the identity — a `Maximum`
/// reduce cannot be pulled outside a per-element scale at all) AND the fused
/// element body is EXACTLY `scratch[weight] * scratch[other]`, no other
/// steps (a fused body inserts arbitrary extra `ScalarOp`s between the raw
/// product and the reduce, any of which the identity does not survive).
/// Mirrors `ggml-metal.metal:5157-5175`'s `acc1`/`dall` shape
/// (`docs/discipline.md` ROW 106); the other two codecs are untouched — see
/// this function's own Q5_K/Q6_K arms for why.
pub(super) fn is_plain_product_reduce(
    resolved: &BoundOp,
    reduce_op: ScalarOp,
    weight: usize,
    other: usize,
) -> bool {
    if reduce_op != ScalarOp::Add {
        return false;
    }
    is_product_of(resolved.element_body(), weight as u16, other as u16)
}

/// Whether the row-blocked kernel has a rendered body for a level-set codec: the reduce is a plain
/// product, the activations are real f32, and the build selects the ggml-geometry bodies. The one
/// predicate both `classify_packed_row_block` (admission) and `PackedBodySelect::select`
/// (emission) evaluate, so a level codec is admitted exactly where emission renders it; every
/// other level-codec op runs on the cooperative kernel. `expert_source_mode` is not an input here:
/// that mode removes the packed operand before classification (`emit_with_expert_sources_mode`)
/// and the env knob is refused in `packed_row_block_admitted`.
pub(super) const fn level_codec_row_body_rendered(
    plain_product_reduce: bool,
    real_float: bool,
) -> bool {
    plain_product_reduce && real_float && cfg!(feature = "metal")
}

/// The row-blocked Q4_K header decode, one call site feature-gated between
/// `q4k_header_for` (the shift-then-branch original) and `q4k_header_for_bf`
/// (`metal-q4k-mask-fma`'s branch-free port, see [`Q4K_MASK_FMA_MSL`]).
/// Split out of [`push_packed_row_blocked_body`]'s `Codec::Q4K` arm so
/// the two `#[cfg]` bodies stay next to each other rather than interleaved
/// with the surrounding match.
#[cfg(not(feature = "metal-q4k-mask-fma"))]
pub(super) fn push_q4k_header_decode(source: &mut String) {
    source.push_str("            q4k_header hdr = q4k_header_for(blk, slot);\n");
}

#[cfg(feature = "metal-q4k-mask-fma")]
pub(super) fn push_q4k_header_decode(source: &mut String) {
    source.push_str("            q4k_header hdr = q4k_header_for_bf(blk, slot);\n");
}

/// The Q4_K SCALE-DEFERRED matvec body (`docs/discipline.md` ROW 106):
/// accumulate the raw nibble x activation product and the activation sum
/// UNSCALED across the whole sub-block, then apply `hdr.scale`/`hdr.minimum`
/// ONCE at the end instead of once per element — legal because this
/// function is only reached when `is_plain_product_reduce` has already
/// proved `reduce_op` is `Add` and the body is exactly `weight * other`, so
/// `sum_j (scale*nibble_j - min)*act_j == scale*sum(nibble_j*act_j) -
/// min*sum(act_j)`.
///
/// Two bodies behind `metal-q4k-mask-fma`, same shape as
/// [`push_q4k_header_decode`]:
///
/// Without the feature: `q4k_run8`'s shift-then-mask extraction into a
/// `levels[8]` scratch array, then a `dot`-reduce into `raw_acc`/`act_sum` —
/// mirrors `ggml-metal.metal:5157-5175`'s `acc1`/`dall` split at the ALGEBRA
/// level (defer the scale) but not at the EXTRACTION level (ggml never
/// shifts; see `q4k_run8`'s own corrected doc).
///
/// With the feature: extraction and accumulate are ONE fused loop, masked
/// without any shift, ported from ggml's ACTUAL technique
/// (`ggml-metal.metal:5157-5165`) onto this file's one-nibble-per-byte
/// layout (every element in a lane's 32-element sub-block occupies its own
/// byte, unlike ggml's two-nibbles-per-byte interleave across two
/// sub-blocks — see `q4k_run8`'s doc for why that is a different packing,
/// not a narrower ggml). A `ushort` load of one byte pair yields both
/// nibbles this lane wants at two residual scales — 1x/256x for the low
/// nibble half, 16x/4096x for the high half — inlined directly against
/// `element_type` (not through a shared MSL function typed to `float`) so
/// this stays exactly as generic over `half`/`float` as `q4k_run8`'s own
/// callers are. The residual scale is IDENTICAL for all four `c` iterations
/// a lane makes (`within < 32u` cannot change within one lane's 32-element
/// run, `q4k_run8`'s own doc establishes why), so `q4k_corr` is computed
/// ONCE, outside the loop, and folded into `hdr.scale` at the same combine
/// point the deferred-scale algebra above already uses.
#[cfg(not(feature = "metal-q4k-mask-fma"))]
pub(super) fn push_q4k_product_reduce_body(
    source: &mut String,
    sub: usize,
    run: usize,
    element_type: &str,
    row: HardwareScalar,
) {
    source.push_str(&format!("            {element_type} raw_acc = 0;\n"));
    source.push_str(&format!("            {element_type} act_sum = 0;\n"));
    source.push_str(&format!(
        "            for (int c = 0; c < {}; ++c) {{\n",
        sub / run
    ));
    // raw 4-bit levels (0..15) are exact in float regardless of the
    // kernel's element type; q4k_run8 takes `thread float *out`, narrowed
    // to element_type at the multiply below, same as the per-element path.
    source.push_str(&format!("                float levels[{run}];\n"));
    source.push_str(&format!(
        "                q4k_run8(blk, slot + (uint)(c * {run}), levels);\n"
    ));
    let acts = format!("(acts + c * {run})");
    for line in render::dot_tile(&Msl, row, "levels", &acts, run, "raw_acc").lines() {
        source.push_str(&format!("                {line}\n"));
    }
    source.push_str("                act_sum += acts[c * 8 + 0] + acts[c * 8 + 1] + acts[c * 8 + 2] + acts[c * 8 + 3] + acts[c * 8 + 4] + acts[c * 8 + 5] + acts[c * 8 + 6] + acts[c * 8 + 7];\n");
    source.push_str("            }\n");
    source
        .push_str("            sumf[q] = sumf[q] + hdr.scale * raw_acc - hdr.minimum * act_sum;\n");
}

#[cfg(feature = "metal-q4k-mask-fma")]
pub(super) fn push_q4k_product_reduce_body(
    source: &mut String,
    sub: usize,
    run: usize,
    element_type: &str,
    _row: HardwareScalar,
) {
    source.push_str(&format!("            {element_type} raw_acc = 0;\n"));
    source.push_str(&format!("            {element_type} act_sum = 0;\n"));
    source.push_str("            bool q4k_hi = (slot % 64u) >= 32u;\n");
    source.push_str("            ushort q4k_mask_a = q4k_hi ? 0x00F0u : 0x000Fu;\n");
    source.push_str("            ushort q4k_mask_b = q4k_hi ? 0xF000u : 0x0F00u;\n");
    source.push_str("            float q4k_corr = q4k_hi ? (1.0f / 16.0f) : 1.0f;\n");
    source.push_str(&format!(
        "            for (int c = 0; c < {}; ++c) {{\n",
        sub / run
    ));
    source.push_str(&format!(
        "                uint q4k_index = slot + (uint)(c * {run});\n"
    ));
    source.push_str("                uint q4k_group = q4k_index / 64u;\n");
    source.push_str("                uint q4k_within = q4k_index % 64u;\n");
    source.push_str("                uint q4k_byte = q4k_group * 32u + (q4k_within % 32u);\n");
    source.push_str(
        "                device const ushort *q4k_pairs = (device const ushort *)(blk + 16 + q4k_byte);\n",
    );
    source.push_str(&format!(
        "                for (int p = 0; p < {}; ++p) {{\n",
        run / 2
    ));
    source.push_str("                    ushort q4k_word = q4k_pairs[p];\n");
    source.push_str("                    float q4k_level_a = (float)(q4k_word & q4k_mask_a);\n");
    source.push_str(
        "                    float q4k_level_b = (float)(q4k_word & q4k_mask_b) * (1.0f / 256.0f);\n",
    );
    source.push_str(&format!(
        "                    {element_type} act_a = acts[c * {run} + 2 * p];\n"
    ));
    source.push_str(&format!(
        "                    {element_type} act_b = acts[c * {run} + 2 * p + 1];\n"
    ));
    source.push_str(&format!(
        "                    raw_acc += ({element_type})(q4k_level_a * (float)act_a + q4k_level_b * (float)act_b);\n"
    ));
    source.push_str("                    act_sum += act_a + act_b;\n");
    source.push_str("                }\n");
    source.push_str("            }\n");
    source.push_str(
        "            sumf[q] = sumf[q] + hdr.scale * q4k_corr * raw_acc - hdr.minimum * act_sum;\n",
    );
}

/// The row-blocked packed path's tail: combine each simdgroup's per-row
/// `sumf[q]` and write the output. `k_split == 1` is
/// [`push_packed_row_blocked_body`]'s original tail, one simdgroup per
/// row-group, lane 0 writes straight from the SIMD combine.
///
/// Reads `coord_q_cache[q]`, NOT a fresh `flat % / u.output_extents` decode:
/// the preamble above (`push_packed_row_blocked_body`'s own `weight_base`/
/// `other_base` loop) already derives that same coordinate, per `q`, to
/// address the weight/activation operands -- `flat = group_first + q` is
/// identical in both places, so re-running the same division/modulo chain a
/// second time here just to re-derive `coord_q` was paying the ladder-vs-
/// production gap's own named cost twice per thread for zero new
/// information (`docs/bench-campaigns/2026-09-03-gpu-one-risc/design-2026-09-04/kernel-body-diff.md`).
///
/// `k_split` is the number of simdgroups that cooperate on one row group: `1`
/// is the single-simdgroup tail below, `> 1` hands off to
/// [`push_packed_row_split_fold`] with `k_split` as a literal in the kernel
/// text.
#[allow(clippy::too_many_arguments)]
pub(super) fn push_packed_row_combine_and_write(
    source: &mut String,
    node: NodeId,
    reduce_op: ScalarOp,
    rows: usize,
    k_split: usize,
    rank: usize,
    output_axes: &[u16],
    direct_axis: Option<u16>,
    element_type: &str,
    epilogue_body: &ComposedBody,
    epilogue_operands: &[BoundOperand],
) -> Result<(), EmitError> {
    if k_split > 1 {
        return push_packed_row_split_fold(
            source,
            node,
            reduce_op,
            rows,
            k_split,
            rank,
            output_axes,
            element_type,
            epilogue_body,
            epilogue_operands,
        );
    }
    let combine_fn = simd_combine_fn(node, reduce_op)?;
    if rows <= SIMD_WIDTH as usize {
        push_packed_row_lane_parallel_tail(
            source,
            combine_fn,
            rows,
            rank,
            output_axes,
            direct_axis,
            element_type,
            epilogue_body,
            epilogue_operands,
        );
        return Ok(());
    }
    source.push_str(&format!("    for (int q = 0; q < {rows}; ++q) {{\n"));
    source.push_str(&format!(
        "        {element_type} reduced = {combine_fn}(sumf[q]);\n"
    ));
    source.push_str("        long flat = group_first + q;\n");
    source.push_str("        if (lane == 0u && flat < u.output_total) {\n");
    source.push_str("            long out_offset = u.out_base;\n");
    for dim in 0..rank {
        source.push_str(&format!(
            "            out_offset += coord_q_cache[q][{dim}] * u.out_strides[{dim}];\n"
        ));
    }
    push_reduce_epilogue_write(
        source,
        epilogue_body,
        epilogue_operands,
        output_axes.len(),
        element_type,
        "            ",
        |dim| format!("coord_q_cache[q][{}]", output_axes[dim]),
        "reduced",
        "out_offset",
    );
    source.push_str("        }\n");
    source.push_str("    }\n");
    Ok(())
}

/// The row-blocked packed path's split-K tail (`k_split > 1`): combine each
/// simdgroup's per-row `sumf[q]` through threadgroup memory + a barrier and
/// one final fold, over the atomic-accumulate alternative (the output dtype
/// can be `half`, which Metal has no `atomic<half>` for).
///
/// The partials live in `partial_sums[k_split][rows]` (simdgroup-major) and
/// the fold bound is the literal `k_split`; the threadgroup is exactly
/// `k_split` simdgroups wide, so no `split` uniform is read. The fold is
/// `partial_sums` slot 0, 1, 2, ... in order, so the association of the
/// per-simdgroup sums is fixed and no atomics are used.
#[allow(clippy::too_many_arguments)]
fn push_packed_row_split_fold(
    source: &mut String,
    node: NodeId,
    reduce_op: ScalarOp,
    rows: usize,
    k_split: usize,
    rank: usize,
    output_axes: &[u16],
    element_type: &str,
    epilogue_body: &ComposedBody,
    epilogue_operands: &[BoundOperand],
) -> Result<(), EmitError> {
    let combine_fn = simd_combine_fn(node, reduce_op)?;
    let store = "partial_sums[sgitg][q]";
    let first = "partial_sums[0][q]";
    let next = "partial_sums[s][q]";
    let bound = format!("{k_split}u");
    source.push_str(&format!(
        "    threadgroup {element_type} partial_sums[{k_split}][{rows}];\n"
    ));
    source.push_str(&format!("    for (int q = 0; q < {rows}; ++q) {{\n"));
    source.push_str(&format!(
        "        {element_type} reduced = {combine_fn}(sumf[q]);\n"
    ));
    source.push_str(&format!(
        "        if (lane == 0u) {{ {store} = reduced; }}\n"
    ));
    source.push_str("    }\n");
    source.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    source.push_str("    if (sgitg == 0u && lane == 0u) {\n");
    source.push_str(&format!("        for (int q = 0; q < {rows}; ++q) {{\n"));
    source.push_str(&format!("            {element_type} total = {first};\n"));
    source.push_str(&format!(
        "            for (uint s = 1u; s < {bound}; ++s) {{\n"
    ));
    let combine_expr = scalar_op_expr(reduce_op, &["total", next]);
    source.push_str(&format!("                total = {combine_expr};\n"));
    source.push_str("            }\n");
    source.push_str("            long flat = group_first + q;\n");
    source.push_str("            if (flat < u.output_total) {\n");
    source.push_str("                long out_offset = u.out_base;\n");
    for dim in 0..rank {
        source.push_str(&format!(
            "                out_offset += coord_q_cache[q][{dim}] * u.out_strides[{dim}];\n"
        ));
    }
    push_reduce_epilogue_write(
        source,
        epilogue_body,
        epilogue_operands,
        output_axes.len(),
        element_type,
        "                ",
        |dim| format!("coord_q_cache[q][{}]", output_axes[dim]),
        "total",
        "out_offset",
    );
    source.push_str("            }\n");
    source.push_str("        }\n");
    source.push_str("    }\n");
    Ok(())
}

/// [`push_packed_row_blocked_body`]'s `token_total > 1` branch: `s <=
/// crate::sized::PACKED_ROW_ACTIVATION_GROUP` activation ("token") rows
/// folded against ONE streamed weight row per accumulator group --
/// [`grid_threads`]'s own tiling of `token_total` above the cap handles the
/// rest by dispatching more groups, never by truncating `s`. Reuses the
/// fully generic [`operand_read`]/[`push_body_steps`] machinery the plain
/// cooperative/serial reduce paths already use, rather than the
/// `token_total <= 1` branch's hand-tuned per-codec lane-spread -- this
/// path's gate is the s-fold itself (a weight element read from device
/// memory ONCE per `(feature row, reduce-dim element)`, copied into
/// `scratch[weight]` and reused `s` times, never re-read), so every codec
/// and reduce body `packed_row_block` admits is covered by construction.
/// The amortized per-codec header/nibble decode the `token_total <= 1`
/// branch hand-tunes (`q4k_run8`, paired-lane loads) is a follow-up, not
/// folded in here yet -- this body pays one `operand_read` per weight
/// element, same as the generic serial path, just reused across `s` instead
/// of the reduce dim alone.
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub(super) fn push_packed_row_multi_row_body(
    source: &mut String,
    resolved: &BoundOp,
    reduce_op: ScalarOp,
    init: ReduceInit,
    rank: usize,
    quantized: &[Option<Codec>],
    element_type: &str,
    block: &PackedRowBlock,
    epilogue_body: &ComposedBody,
    epilogue_operands: &[BoundOperand],
    knobs: &EmitKnobs,
    expert_source_mode: bool,
    metal: &MetalOnlyExtras,
) -> Result<(), EmitError> {
    let weight = block.weight;
    let other = block.other;
    let reduce_dim = block.reduce_dim;
    let token_axes = &block.token_axes;
    let feature_axes = &block.feature_axes;
    let rank_len = rank.max(1);
    let operand_count = resolved.operands().len();
    let rows = codec_rows_per_simdgroup(block.codec, knobs);
    let cap_token_total = packed_row_block_token_total(block, &resolved.extents);
    let cap = packed_row_activation_cap(cap_token_total) as usize;
    let (init_expr, _) = fold_init_tokens(init);
    let identity = cooperative_identity_token(resolved.node, reduce_op)?;
    let combine_fn = simd_combine_fn(resolved.node, reduce_op)?;
    let gather_slots = gather_slots(resolved);
    let weight_gathered = gather_slots[weight].is_some();
    // zero-init, accumulate, and epilogue all index `sumf[s][q]`; all three
    // must unroll to literals or the array never promotes out of memory.
    let unroll_active = multi_row_unroll_active(resolved, quantized, knobs, expert_source_mode);
    let index32_active = multi_row_index32_active(resolved, quantized, knobs, expert_source_mode);
    let pair_lane_active = fast_q4_0_pair_lane_active(
        resolved,
        quantized,
        block,
        reduce_op,
        knobs,
        expert_source_mode,
    );

    source.push_str("    long feature_total = 1;\n");
    for index in 0..feature_axes.len() {
        source.push_str(&format!(
            "    feature_total *= u.output_extents[{}];\n",
            token_axes.len() + index
        ));
    }
    source.push_str("    long token_total = 1;\n");
    for index in 0..token_axes.len() {
        source.push_str(&format!("    token_total *= u.output_extents[{index}];\n"));
    }
    source.push_str(&format!(
        "    long feature_base = (feature_total + {rows} - 1) / {rows};\n"
    ));
    source.push_str("    long token_group = output_index / feature_base;\n");
    source.push_str("    long feature_group = output_index % feature_base;\n");
    source.push_str(&format!(
        "    long feature_first = feature_group * {rows};\n"
    ));
    source.push_str(&format!("    long token_first = token_group * {cap};\n"));

    source.push_str(&format!("    {element_type} sumf[{cap}][{rows}];\n"));
    if unroll_active {
        // literal indices let the accumulator promote out of private memory.
        for s in 0..cap {
            for q in 0..rows {
                source.push_str(&format!(
                    "    sumf[{s}][{q}] = (lane == 0u) ? ({init_expr}) : ({identity});\n"
                ));
            }
        }
    } else {
        source.push_str(&format!("    for (int s = 0; s < {cap}; ++s) {{\n"));
        source.push_str(&format!("        for (int q = 0; q < {rows}; ++q) {{\n"));
        source.push_str(&format!(
            "            sumf[s][q] = (lane == 0u) ? ({init_expr}) : ({identity});\n"
        ));
        source.push_str("        }\n    }\n");
    }

    // 64-bit div/rem in the k loop is emulated in 32-bit arithmetic.
    let weight_base_type = if index32_active { "uint" } else { "long" };
    if index32_active {
        // fit proof: block-aligned `operand_base` (checked below) splits out
        // of the division unchanged, narrowing only `rel`, which fits `uint`.
        let weight_layout = &resolved.operands()[weight].1;
        let block_elements = codec_block_elements(block.codec);
        if weight_layout.base % (block_elements as i64) != 0 {
            return Err(EmitError::Index32OperandBaseNotBlockAligned {
                node: resolved.node,
                base: weight_layout.base,
                block_elements,
            });
        }
        let block_bytes = codec_block_bytes(block.codec);
        source.push_str(&format!(
            "    long base_blocks = u.operand_base[{weight}] / {block_elements}L;\n"
        ));
        source.push_str(&format!(
            "    device const uchar *wblk0 = in{weight} + (ulong)base_blocks * {block_bytes}UL;\n"
        ));
    }
    source.push_str(&format!("    {weight_base_type} weight_base[{rows}];\n"));
    source.push_str(&format!("    long feature_coord[{rows}][{rank_len}];\n"));
    source.push_str(&format!("    for (int q = 0; q < {rows}; ++q) {{\n"));
    source.push_str("        long flat = feature_first + q;\n");
    source.push_str(
        "        long remaining = (flat < feature_total) ? flat : (feature_total - 1);\n",
    );
    for dim in 0..rank {
        source.push_str(&format!("        feature_coord[q][{dim}] = 0;\n"));
    }
    for (index_from_end, &dim) in feature_axes.iter().enumerate().rev() {
        let full_index = token_axes.len() + index_from_end;
        source.push_str(&format!(
            "        feature_coord[q][{dim}] = remaining % u.output_extents[{full_index}]; remaining /= u.output_extents[{full_index}];\n"
        ));
    }
    source.push_str(&format!(
        "        long wb = {};\n",
        if index32_active {
            "0L".to_string()
        } else {
            format!("u.operand_base[{weight}]")
        }
    ));
    for &dim in feature_axes {
        source.push_str(&format!(
            "        wb += feature_coord[q][{dim}] * u.operand_strides[{weight}][{dim}];\n"
        ));
    }
    source.push_str(&format!(
        "        weight_base[q] = {};\n",
        if index32_active { "(uint)wb" } else { "wb" }
    ));
    source.push_str("    }\n");

    source.push_str(&format!("    long other_base[{cap}];\n"));
    source.push_str(&format!("    long token_coord[{cap}][{rank_len}];\n"));
    source.push_str(&format!("    for (int s = 0; s < {cap}; ++s) {{\n"));
    source.push_str("        long flat = token_first + s;\n");
    source.push_str("        long remaining = (flat < token_total) ? flat : (token_total - 1);\n");
    for dim in 0..rank {
        source.push_str(&format!("        token_coord[s][{dim}] = 0;\n"));
    }
    for (index, &dim) in token_axes.iter().enumerate().rev() {
        source.push_str(&format!(
            "        token_coord[s][{dim}] = remaining % u.output_extents[{index}]; remaining /= u.output_extents[{index}];\n"
        ));
    }
    source.push_str(&format!("        long ob = u.operand_base[{other}];\n"));
    for &dim in token_axes {
        source.push_str(&format!(
            "        ob += token_coord[s][{dim}] * u.operand_strides[{other}][{dim}];\n"
        ));
    }
    source.push_str("        other_base[s] = ob;\n");
    source.push_str("    }\n");

    // A routed expert's weight base depends on WHICH token slot `s` picked
    // it, not on the feature row `q` -- gathered once per token here,
    // alongside the token coordinate `other_base[s]` already decoded above,
    // never re-fetched per `(s, q, k)` triple below. `gather_slots`/
    // `weight_gathered` are hoisted above the `token_group`/`feature_group`
    // emission now -- see that hoist's own doc.
    if weight_gathered {
        source.push_str(&format!("    long weight_expert_base[{cap}];\n"));
        source.push_str(&format!("    for (int s = 0; s < {cap}; ++s) {{\n"));
        source.push_str("        long web = 0;\n");
        if let Some(slot) = gather_slots[weight] {
            push_cooperative_gather_fetch(source, weight, slot, rank, "token_coord[s]", "web");
        }
        source.push_str("        weight_expert_base[s] = web;\n");
        source.push_str("    }\n");
    }

    source.push_str(&format!(
        "    long other_stride = u.operand_strides[{other}][{reduce_dim}];\n"
    ));
    // Q4_K FAST PATH (`docs/discipline.md` ROW 389): the weight block's
    // header/nibble decode is shared across the whole `cap`-token activation
    // group via `q4k_pair_dot_mr` (this file's own multi-row generalization
    // of the M=1 decode path's `q4k_pair_dot`), instead of the per-element
    // `operand_read` below paying that decode once per token. `Q6_K` has its
    // own twin (`fast_q6k` below); `Q3_K`/`Q5_K` keep the generic loop -- they
    // have no multi-row port yet.
    // A gathered weight is excluded here -- `q4k_pair_dot_mr` hoists one
    // decode shared across every token slot, which is only sound when every
    // slot reads the SAME expert row; the generic loop below re-reads per
    // slot instead, which a routed weight requires regardless of codec.
    // Delegates to [`fast_q4k_active`] rather than repeating its structural
    // checks inline -- the SAME function [`multi_row_generic_arm_current`]
    // calls to decide whether THIS op's current body is the pair-dot fast
    // body rather than the generic arm, so the two can never disagree.
    let fast_q4k = fast_q4k_active(resolved, quantized, block, reduce_op, expert_source_mode);
    // `Q4_0` sibling of the `fast_q4k` gate above (`docs/discipline.md`,
    // prefill header-decode hoist): same admission shape (plain product,
    // unquantized activation, un-gathered weight), plus the
    // `PROXIMA_Q4_0_MULTI_ROW_HOIST=1` A/B switch so the unset-env emit stays
    // byte-identical to today's generic loop -- see
    // `push_packed_row_multi_row_q4_0_body`'s own doc for what it changes.
    // Delegates to [`fast_q4_0_active`] for the same reason `fast_q4k` now
    // delegates to [`fast_q4k_active`].
    let fast_q4_0 = fast_q4_0_active(
        resolved,
        quantized,
        block,
        reduce_op,
        knobs,
        expert_source_mode,
    );
    let fast_q6k = fast_q6k_active(resolved, quantized, block, reduce_op, expert_source_mode);
    if fast_q4k {
        push_packed_row_multi_row_q4k_body(
            source,
            weight,
            other,
            rows,
            cap,
            codec_block_bytes(block.codec),
            metal,
        );
    } else if pair_lane_active {
        push_packed_row_multi_row_q4_0_pair_lane_body(
            source,
            other,
            rows,
            cap,
            codec_block_bytes(block.codec),
            metal,
        );
    } else if fast_q4_0 {
        push_packed_row_multi_row_q4_0_body(
            source,
            resolved,
            reduce_op,
            weight,
            other,
            rows,
            cap,
            element_type,
            operand_count,
            metal,
        );
    } else if fast_q6k {
        let other_stride_is_one = resolved.operands()[other].1.stride(reduce_dim as u16) == 1;
        let layout = block
            .codec
            .block_layout()
            .ok_or(EmitError::PackedCodecNotSupported {
                node: resolved.node,
                codec: "no block layout",
            })?;
        let geometry = SubBlockMatvecGeometry::decode_signed_scales(
            rows,
            packed_row_nsg_factor() as usize,
            SIMD_WIDTH as usize,
        );
        let body = assembled_multi_row_matvec_msl(
            &layout,
            &geometry,
            weight,
            other,
            other_stride_is_one,
            &packed_row_reduction_bound_token(metal),
            cap,
        )
        .map_err(|refusal| EmitError::PackedCodecNotSupported {
            node: resolved.node,
            codec: refusal.0,
        })?;
        source.push_str(&body);
    } else if unroll_active && !weight_gathered {
        push_packed_row_multi_row_unroll_body(
            source,
            quantized,
            resolved,
            reduce_op,
            weight,
            other,
            rows,
            cap,
            element_type,
            operand_count,
            quantized[weight],
            quantized[other],
            index32_active,
            metal,
        );
    } else {
        // `k`'s own declared type: `uint` under index32 (composes with the
        // plain generic arm, not only with unroll) so `weight_base[q] + k`
        // -- already `uint` on the `weight_base` side, per this function's
        // own preamble -- is `uint` arithmetic end to end into the weight
        // decode's division. The activation side (`other_base[s] + k *
        // other_stride`) stays whatever type `other_base`/`other_stride`
        // already are (`long`, unchanged) -- it is never divided
        // (`multi_row_index32_active`'s own doc), so converting it buys
        // nothing and is left alone.
        let reduction_bound = packed_row_reduction_bound_token(metal);
        if index32_active {
            source.push_str(&format!(
                "    for (uint k = (uint)lane; k < (uint){reduction_bound}; k += 32u) {{\n"
            ));
        } else {
            source.push_str(&format!(
                "    for (long k = (long)lane; k < {reduction_bound}; k += 32L) {{\n"
            ));
        }
        source.push_str(&format!("        for (int q = 0; q < {rows}; ++q) {{\n"));
        source.push_str(&format!(
            "            {element_type} scratch[{}];\n",
            operand_count.max(1)
        ));
        if !weight_gathered {
            // shared across every token slot -- one read per (feature row,
            // reduce element), reused `cap` times below. Index32: reads from
            // the block-origin pointer `wblk0` with the narrowed relative
            // index, never the raw `in{weight}` + absolute-offset form
            // (`multi_row_index32_active`'s own doc).
            let decode = if index32_active {
                operand_read_from_block_origin(
                    quantized,
                    "wblk0",
                    "(weight_base[q] + k)",
                    block.codec,
                )
            } else {
                operand_read(quantized, weight, "(weight_base[q] + k)", quantized[weight])
            };
            source.push_str(&format!("            scratch[{weight}] = {decode};\n"));
        }
        source.push_str(&format!("            for (int s = 0; s < {cap}; ++s) {{\n"));
        if weight_gathered {
            // each token slot may have routed to a different expert, so the
            // weight read moves inside the slot loop instead of being
            // hoisted above it -- still exactly one read per (slot, feature
            // row, reduce element), never per output element.
            source.push_str(&format!(
                "                scratch[{weight}] = {};\n",
                operand_read(
                    quantized,
                    weight,
                    "(weight_base[q] + weight_expert_base[s] + k)",
                    quantized[weight]
                )
            ));
        }
        source.push_str(&format!(
            "                scratch[{other}] = {};\n",
            operand_read(
                quantized,
                other,
                "(other_base[s] + k * other_stride)",
                quantized[other]
            )
        ));
        let value_expr = push_body_steps(
            source,
            resolved.element_body(),
            "                ",
            element_type,
        );
        source.push_str(&format!(
            "                {element_type} value = {value_expr};\n"
        ));
        let combine_expr = scalar_op_expr(reduce_op, &["sumf[s][q]", "value"]);
        source.push_str(&format!("                sumf[s][q] = {combine_expr};\n"));
        source.push_str("            }\n");
        source.push_str("        }\n");
        source.push_str("    }\n");
    }

    push_multi_row_lane_epilogue(
        source,
        &MultiRowEpilogue {
            element_type,
            identity,
            combine_fn,
            cap,
            rows,
            token_axes,
            feature_axes,
            epilogue_body,
            epilogue_operands,
        },
    );
    Ok(())
}

/// What [`push_multi_row_lane_epilogue`] needs to render the write-back of a
/// `cap`-token by `rows`-row accumulator group.
struct MultiRowEpilogue<'a> {
    element_type: &'a str,
    identity: &'a str,
    combine_fn: &'a str,
    cap: usize,
    rows: usize,
    token_axes: &'a [u16],
    feature_axes: &'a [u16],
    epilogue_body: &'a ComposedBody,
    epilogue_operands: &'a [BoundOperand],
}

/// Renders [`push_packed_row_multi_row_body`]'s write-back: every `(token,
/// row)` accumulator is reduced across the simdgroup (`combine_fn`, which hands
/// the total to every lane), then lane `p` of each 32-wide round writes pair
/// `p`. Writing from lane 0 alone ran the whole fused epilogue -- its operand
/// reads included -- serially once per pair, so a fused `ffn_up` at 8 tokens
/// spent half its time there; one lane per pair runs all of them side by side.
/// The reduced values and the write addressing are the ones the single-lane
/// form used, so the output is unchanged bit for bit.
fn push_multi_row_lane_epilogue(source: &mut String, epilogue: &MultiRowEpilogue<'_>) {
    let MultiRowEpilogue {
        element_type,
        identity,
        combine_fn,
        cap,
        rows,
        token_axes,
        feature_axes,
        epilogue_body,
        epilogue_operands,
    } = epilogue;
    let pair_total = cap * rows;
    for token in 0..*cap {
        for row in 0..*rows {
            source.push_str(&format!(
                "    {element_type} reduced_{token}_{row} = {combine_fn}(sumf[{token}][{row}]);\n"
            ));
        }
    }
    for round_first in (0..pair_total).step_by(SIMD_WIDTH as usize) {
        let round_last = (round_first + SIMD_WIDTH as usize).min(pair_total);
        source.push_str("    {\n");
        source.push_str(&format!(
            "        {element_type} pair_value = {identity};\n"
        ));
        for pair in round_first..round_last {
            source.push_str(&format!(
                "        pair_value = (lane == {}u) ? reduced_{}_{} : pair_value;\n",
                pair - round_first,
                pair / rows,
                pair % rows
            ));
        }
        source.push_str(&format!(
            "        uint pair_index = (uint)lane + {round_first}u;\n"
        ));
        source.push_str(&format!("        if (pair_index < {pair_total}u) {{\n"));
        source.push_str(&format!(
            "            uint token_slot = pair_index / {rows}u;\n"
        ));
        source.push_str(&format!(
            "            uint feature_slot = pair_index % {rows}u;\n"
        ));
        source.push_str("            long token_flat = token_first + (long)token_slot;\n");
        source.push_str("            long feature_flat = feature_first + (long)feature_slot;\n");
        source.push_str(
            "            if (token_flat < token_total && feature_flat < feature_total) {\n",
        );
        source.push_str("                long out_offset = u.out_base;\n");
        for &dim in feature_axes.iter() {
            source.push_str(&format!(
                "                out_offset += feature_coord[feature_slot][{dim}] * u.out_strides[{dim}];\n"
            ));
        }
        for &dim in token_axes.iter() {
            source.push_str(&format!(
                "                out_offset += token_coord[token_slot][{dim}] * u.out_strides[{dim}];\n"
            ));
        }
        let output_rank = token_axes.len() + feature_axes.len();
        push_reduce_epilogue_write(
            source,
            epilogue_body,
            epilogue_operands,
            output_rank,
            element_type,
            "                ",
            |dim| {
                if dim < token_axes.len() {
                    format!("token_coord[token_slot][{}]", token_axes[dim])
                } else {
                    format!(
                        "feature_coord[feature_slot][{}]",
                        feature_axes[dim - token_axes.len()]
                    )
                }
            },
            "pair_value",
            "out_offset",
        );
        source.push_str("            }\n");
        source.push_str("        }\n");
        source.push_str("    }\n");
    }
}

/// Renders [`push_packed_row_multi_row_body`]'s `Q4_K` fast-path reduction
/// loop: the SAME lane split (`ix`/`it`/`iq`/`ir`, `lanes_per_block = 8`) and
/// row-pointer hoist `sub_block_matvec_msl`/the M=1 `plain_product` arm
/// already use, generalized to a `cap`-token activation group. Each weight
/// block's header/nibble words are read ONCE per `(ib, q)` inside
/// `q4k_pair_dot_mr` and folded against every one of the `cap` activation
/// rows -- but the activation gather itself happens ONE token at a time,
/// inside `q4k_pair_dot_mr`'s own `s` loop, off `other_base`/`other_stride`/
/// `other_ib_offset` (all scalars/a `cap`-long array of `long`s, not floats)
/// rather than this function pre-gathering `yl_group[cap][16]`/
/// `yh_group[cap][16]` and handing those arrays in. See `q4k_pair_dot_mr`'s
/// own doc for why that pre-gather (256 live private floats at `cap = 8`)
/// measured SLOWER than the generic body this fast path replaced.
pub(super) fn push_packed_row_multi_row_q4k_body(
    source: &mut String,
    weight: usize,
    other: usize,
    rows: usize,
    cap: usize,
    block_bytes: usize,
    metal: &MetalOnlyExtras,
) {
    let reduction_bound = packed_row_reduction_bound_token(metal);
    source.push_str("    uint ix = (uint)lane / 8u;\n");
    source.push_str("    uint it = (uint)lane % 8u;\n");
    source.push_str("    uint iq = it / 4u;\n    uint ir = it % 4u;\n");
    source.push_str(&format!(
        "    int super_blocks = (int){reduction_bound} / {Q4K_BLOCK_ELEMENTS};\n"
    ));
    source.push_str("    int ib_first = (int)ix;\n    int ib_step = 4;\n");
    source.push_str(&format!(
        "    long blk_step = (long)ib_step * {block_bytes};\n"
    ));
    source.push_str(&format!("    device const uchar *blk_ptr[{rows}];\n"));
    source.push_str(&format!("    for (int q = 0; q < {rows}; ++q) {{\n"));
    source.push_str(&format!(
        "        blk_ptr[q] = in{weight} + ((long)((int)weight_base[q] / {Q4K_BLOCK_ELEMENTS}) + (long)ib_first) * {block_bytes};\n"
    ));
    source.push_str("    }\n");
    source.push_str(&format!(
        "    long y4_step = (long)ib_step * {Q4K_BLOCK_ELEMENTS} * other_stride;\n"
    ));
    source.push_str(&format!(
        "    long other_ib_offset = (long)ib_first * {Q4K_BLOCK_ELEMENTS} * other_stride;\n"
    ));
    source.push_str("    for (int ib = ib_first; ib < super_blocks; ib += ib_step) {\n");
    source.push_str(&format!("        for (int q = 0; q < {rows}; ++q) {{\n"));
    source.push_str(&format!("            float result[{cap}];\n"));
    source.push_str(&format!(
        "            q4k_pair_dot_mr(blk_ptr[q], iq, ir, in{other}, other_base, other_stride, other_ib_offset, {cap}u, result);\n"
    ));
    source.push_str(&format!(
        "            for (int s = 0; s < {cap}; ++s) {{ sumf[s][q] = sumf[s][q] + result[s]; }}\n"
    ));
    source.push_str("        }\n");
    source.push_str(&format!(
        "        for (int q = 0; q < {rows}; ++q) {{ blk_ptr[q] += blk_step; }}\n"
    ));
    source.push_str("        other_ib_offset += y4_step;\n");
    source.push_str("    }\n");
}

/// Renders [`push_packed_row_multi_row_body`]'s `Codec::Q4_0` reduction loop
/// (`PROXIMA_Q4_0_MULTI_ROW_PAIR_LANE`, default on). Eight lanes read one
/// block's 16 packed bytes two at a time (`ushort`), four blocks per step
/// across the 32 lanes, so each lane owns four elements of one block --
/// elements `2m`, `2m + 1` (low nibbles) and `16 + 2m`, `17 + 2m` (high
/// nibbles) of lane pair `m`.
///
/// Each lane decodes its four elements once per row and folds them against
/// every token of the group: the weight work is independent of the token
/// count, where the generic arm's lane-per-element walk pays a header read, a
/// nibble select and a conversion per element. Nibbles are masked in place
/// (`pk & 0x0F00` is `256 * nibble`) and the scale pre-divided by the same
/// power of two, so `fma(level, scale, -8 * d)` is exactly `(nibble - 8) * d`.
/// Activations are read as two adjacent `float2` per token, eight lanes
/// covering a contiguous 64-byte run, so a load touches a few cache lines
/// where a lane-per-block gather touches one per lane.
///
/// `packed_row_block` only admits a reduction extent that is a whole number of
/// 256-element super-blocks, so the four-block step never leaves a tail.
// `q`/`s` are literals so `sumf` keeps promoting out of private memory under
// the unrolled init/epilogue the caller renders.
#[allow(clippy::too_many_arguments)]
pub(super) fn push_packed_row_multi_row_q4_0_pair_lane_body(
    source: &mut String,
    other: usize,
    rows: usize,
    cap: usize,
    block_bytes: usize,
    metal: &MetalOnlyExtras,
) {
    let reduction_bound = packed_row_reduction_bound_token(metal);
    source.push_str("    uint block_slot = (uint)lane / 8u;\n");
    source.push_str("    uint pair = (uint)lane % 8u;\n");
    source.push_str(&format!(
        "    uint block_total = (uint)({reduction_bound}) / {Q4_0_BLOCK_ELEMENTS}u;\n"
    ));
    source.push_str("    uint groups = block_total / 4u;\n");
    for row in 0..rows {
        source.push_str(&format!(
            "    device const uchar *blk{row} = wblk0 + (ulong)(weight_base[{row}] / {Q4_0_BLOCK_ELEMENTS}u + block_slot) * {block_bytes}UL;\n"
        ));
    }
    for token in 0..cap {
        source.push_str(&format!(
            "    device const float *act{token} = in{other} + other_base[{token}] + (long)block_slot * {Q4_0_BLOCK_ELEMENTS} + (long)(2u * pair);\n"
        ));
    }
    source.push_str("    for (uint group = 0u; group < groups; ++group) {\n");
    push_q4_0_pair_lane_step(source, rows, cap, block_bytes);
    source.push_str("    }\n");
}

fn push_q4_0_pair_lane_step(source: &mut String, rows: usize, cap: usize, block_bytes: usize) {
    for token in 0..cap {
        source.push_str(&format!(
            "        float2 act_low{token} = float2(*(device const packed_float2 *)(act{token}));\n"
        ));
        source.push_str(&format!(
            "        float2 act_high{token} = float2(*(device const packed_float2 *)(act{token} + 16));\n"
        ));
        source.push_str(&format!(
            "        act{token} += 4 * {Q4_0_BLOCK_ELEMENTS};\n"
        ));
    }
    for row in 0..rows {
        source.push_str("        {\n");
        source.push_str(&format!(
            "            float scale = (float)(*(device const half *)blk{row});\n"
        ));
        source.push_str("            float offset = -8.0f * scale;\n");
        source.push_str(&format!(
            "            uint packed_pair = (uint)(*(device const ushort *)(blk{row} + 2u + 2u * pair));\n"
        ));
        source.push_str(
            "            float w0 = fma((float)(packed_pair & 0x000Fu), scale, offset);\n",
        );
        source.push_str("            float w1 = fma((float)(packed_pair & 0x0F00u), scale * 0.00390625f, offset);\n");
        source.push_str("            float w2 = fma((float)(packed_pair & 0x00F0u), scale * 0.0625f, offset);\n");
        source.push_str("            float w3 = fma((float)(packed_pair & 0xF000u), scale * 0.000244140625f, offset);\n");
        for token in 0..cap {
            source.push_str(&format!(
                "            sumf[{token}][{row}] = sumf[{token}][{row}] + w0 * act_low{token}.x;\n"
            ));
            source.push_str(&format!(
                "            sumf[{token}][{row}] = sumf[{token}][{row}] + w1 * act_low{token}.y;\n"
            ));
            source.push_str(&format!(
                "            sumf[{token}][{row}] = sumf[{token}][{row}] + w2 * act_high{token}.x;\n"
            ));
            source.push_str(&format!(
                "            sumf[{token}][{row}] = sumf[{token}][{row}] + w3 * act_high{token}.y;\n"
            ));
        }
        source.push_str("        }\n");
        source.push_str(&format!("        blk{row} += 4 * {block_bytes};\n"));
    }
}

/// Renders [`push_packed_row_multi_row_body`]'s `Codec::Q4_0` fast-path
/// reduction loop, gated by `PROXIMA_Q4_0_MULTI_ROW_HOIST=1`
/// (`EmitKnobs::q4_0_multi_row_hoist`). Byte-for-byte the SAME `for k = lane;
/// k < reduction_total; k += 32` walk, `q`/`s` nesting, `scratch`/
/// `push_body_steps`/`sumf[s][q] = sumf[s][q] + value` accumulation and
/// activation-load placement (inside the per-token `s` loop) the generic
/// `else` arm above renders -- `PREFILL_KERNEL_BOUND.md`'s own repair option
/// (a): this changes NEITHER the order of `sumf[s][q] += weight * activation`
/// terms NOR which terms are summed, only how many times the header bytes
/// are read and converted to `d`.
///
/// The ONLY change: at a fixed `k`-loop iteration every lane of the 32-wide
/// simdgroup addresses the SAME 18-byte `Q4_0` block (`weight_base[q]+k`
/// differs only in `k % 32`, i.e. the lane, since `weight_base[q]` is always
/// block-aligned -- every `Q4_0` row starts at a multiple of 32 elements).
/// Today's `q4_0_element` (called once per lane per iteration, unchanged in
/// the generic arm) re-derives the 2-byte header's `d` independently on all
/// 32 lanes even though they read the identical bytes -- the measured 32x
/// redundant header-decode factor. This arm has lane 0 (always active,
/// unmasked, for this grid) do that decode once and shares it to the other
/// 31 lanes via `simd_broadcast_first`, the same cooperative-broadcast
/// primitive `signature_tokens_prelude.rs`'s gathered-weight fetch already
/// uses. Each lane's own nibble extraction stays per-lane -- that byte and
/// bit position differ by lane, nothing to hoist there -- so every
/// `scratch[weight]` value this renders is `(float)(nibble - 8) * d`,
/// byte-identical to what `q4_0_unpack_msl`'s `q4_0_element` computes at
/// the same `(weight_base[q]+k)` offset: same operations on the same bytes,
/// no reassociation, just computed once per block instead of once per lane.
// the argument list mirrors the current generic arm's fixed signature so
// the two bodies stay diffable line-for-line against each other.
#[allow(clippy::too_many_arguments)]
pub(super) fn push_packed_row_multi_row_q4_0_body(
    source: &mut String,
    resolved: &BoundOp,
    reduce_op: ScalarOp,
    weight: usize,
    other: usize,
    rows: usize,
    cap: usize,
    element_type: &str,
    operand_count: usize,
    metal: &MetalOnlyExtras,
) {
    let reduction_bound = packed_row_reduction_bound_token(metal);
    source.push_str(&format!(
        "    for (long k = (long)lane; k < {reduction_bound}; k += 32L) {{\n"
    ));
    source.push_str(&format!("        for (int q = 0; q < {rows}; ++q) {{\n"));
    source.push_str(&format!(
        "            {element_type} scratch[{}];\n",
        operand_count.max(1)
    ));
    source.push_str("            long q4_0_index = weight_base[q] + k;\n");
    source.push_str(&format!(
        "            device const uchar *q4_0_block = in{weight} + (q4_0_index / {Q4_0_BLOCK_ELEMENTS}) * {Q4_0_BLOCK_BYTES};\n"
    ));
    source.push_str(&format!(
        "            uint q4_0_local = (uint)(q4_0_index % {Q4_0_BLOCK_ELEMENTS});\n"
    ));
    // lane 0 always participates unmasked in this grid, so its decode of
    // `q4_0_block[0..2]` is valid for every lane at this iteration -- the
    // block address is shared, only `q4_0_local` (the nibble position)
    // differs per lane.
    source.push_str("            ushort q4_0_d_bits = 0u;\n");
    source.push_str(
        "            if (lane == 0u) { q4_0_d_bits = (ushort)((uint)q4_0_block[0] | ((uint)q4_0_block[1] << 8)); }\n",
    );
    source.push_str("            q4_0_d_bits = simd_broadcast_first(q4_0_d_bits);\n");
    source.push_str("            float q4_0_d = (float)as_type<half>(q4_0_d_bits);\n");
    source.push_str("            uchar q4_0_byte = q4_0_block[2u + (q4_0_local % 16u)];\n");
    source.push_str(
        "            int q4_0_nibble = (q4_0_local < 16u) ? (int)(q4_0_byte & 0x0Fu) : (int)(q4_0_byte >> 4u);\n",
    );
    source.push_str(&format!(
        "            scratch[{weight}] = (float)(q4_0_nibble - 8) * q4_0_d;\n"
    ));
    source.push_str(&format!("            for (int s = 0; s < {cap}; ++s) {{\n"));
    source.push_str(&format!(
        "                scratch[{other}] = {};\n",
        operand_read(&[], other, "(other_base[s] + k * other_stride)", None)
    ));
    let value_expr = push_body_steps(
        source,
        resolved.element_body(),
        "                ",
        element_type,
    );
    source.push_str(&format!(
        "                {element_type} value = {value_expr};\n"
    ));
    let combine_expr = scalar_op_expr(reduce_op, &["sumf[s][q]", "value"]);
    source.push_str(&format!("                sumf[s][q] = {combine_expr};\n"));
    source.push_str("            }\n");
    source.push_str("        }\n");
    source.push_str("    }\n");
}

/// [`push_packed_row_multi_row_body`]'s generic (`else`) arm, gated by
/// `PROXIMA_MULTI_ROW_UNROLL` (`EmitKnobs::multi_row_unroll`, default on):
/// renders the
/// same per-`k` body with `q`/`s` fully unrolled to literal integers instead
/// of loop induction variables, so `sumf`/`weight_base`/`other_base` promote
/// out of private memory. Never reached when the weight is gathered (the
/// caller's `!weight_gathered` guard mirrors [`multi_row_unroll_active`]'s
/// admission, so key and body can never disagree).
#[allow(clippy::too_many_arguments)]
pub(super) fn push_packed_row_multi_row_unroll_body(
    source: &mut String,
    quantized: &[Option<Codec>],
    resolved: &BoundOp,
    reduce_op: ScalarOp,
    weight: usize,
    other: usize,
    rows: usize,
    cap: usize,
    element_type: &str,
    operand_count: usize,
    weight_codec: Option<Codec>,
    other_codec: Option<Codec>,
    index32_active: bool,
    metal: &MetalOnlyExtras,
) {
    // Same `k`-type branch as the generic (non-unrolled) arm --
    // `multi_row_index32_active`'s own doc for why only `k` and
    // `weight_base` change.
    let reduction_bound = packed_row_reduction_bound_token(metal);
    if index32_active {
        source.push_str(&format!(
            "    for (uint k = (uint)lane; k < (uint){reduction_bound}; k += 32u) {{\n"
        ));
    } else {
        source.push_str(&format!(
            "    for (long k = (long)lane; k < {reduction_bound}; k += 32L) {{\n"
        ));
    }
    for q in 0..rows {
        // Each literal `q`/`s` iteration gets its OWN brace scope -- the
        // dynamic-loop generic arm this mirrors gets a fresh block scope
        // per loop iteration for free (`scratch`/`value`/`step0` all
        // re-declared each pass); flattening the unroll into one shared
        // scope would redeclare those same names `rows * cap` times in a
        // row, which Metal's C++-family front end rejects outright.
        source.push_str("        {\n");
        source.push_str(&format!(
            "            {element_type} scratch[{}];\n",
            operand_count.max(1)
        ));
        let weight_decode = match (index32_active, weight_codec) {
            (true, Some(codec)) => operand_read_from_block_origin(
                quantized,
                "wblk0",
                &format!("(weight_base[{q}] + k)"),
                codec,
            ),
            _ => operand_read(
                quantized,
                weight,
                &format!("(weight_base[{q}] + k)"),
                weight_codec,
            ),
        };
        source.push_str(&format!(
            "            scratch[{weight}] = {weight_decode};\n"
        ));
        for s in 0..cap {
            source.push_str("            {\n");
            source.push_str(&format!(
                "                scratch[{other}] = {};\n",
                operand_read(
                    quantized,
                    other,
                    &format!("(other_base[{s}] + k * other_stride)"),
                    other_codec
                )
            ));
            let value_expr = push_body_steps(
                source,
                resolved.element_body(),
                "                ",
                element_type,
            );
            source.push_str(&format!(
                "                {element_type} value = {value_expr};\n"
            ));
            let sumf_expr = format!("sumf[{s}][{q}]");
            let combine_expr = scalar_op_expr(reduce_op, &[sumf_expr.as_str(), "value"]);
            source.push_str(&format!("                {sumf_expr} = {combine_expr};\n"));
            source.push_str("            }\n");
        }
        source.push_str("        }\n");
    }
    source.push_str("    }\n");
}

/// The sole output axis whose bound extent is `> 1`, when every OTHER
/// output axis is degenerate (extent `1`) -- the decode-matvec shape
/// `docs/discipline.md` ROW 350 measured (`output_extents = [1, rows]`).
/// `None` when zero or more than one output axis is non-unit, so the
/// generic N-D coordinate decomposition
/// [`push_packed_row_group_bases`]'s `else` arm renders stays correct for
/// every shape this does not apply to (batched decode, multi-row `M`
/// blocks routed through [`push_packed_row_multi_row_body`] instead, etc).
pub(super) fn packed_row_direct_output_axis(
    resolved: &BoundOp,
    output_axes: &[u16],
) -> Option<u16> {
    let mut found = None;
    for &axis in output_axes {
        if resolved.extents[axis as usize] > 1 {
            if found.is_some() {
                return None;
            }
            found = Some(axis);
        }
    }
    found
}

/// The grouped-expert sibling of [`packed_row_direct_output_axis`]:
/// `docs/discipline.md` ROW 543/544 named the MoE gate/up reduce
/// (`output_extents = [1, selected, out]`) as the case with exactly TWO
/// non-unit output axes that still fell through to the general `%`/`/`
/// decomposition, at 98.7% of the emitted-body gap ROW 350/351 already
/// closed for the single-axis decode matvec. Returns the `(index, axis)`
/// pair for the outer "selected expert" axis and the inner "out" axis, in
/// the SAME `u.output_extents` index space `push_packed_row_group_bases`'s
/// general arm already reads -- found by walking `output_axes` from the
/// innermost entry backward (mirroring that arm's own decomposition order)
/// and skipping every unit-extent axis along the way, so axes interleaved
/// between the two non-unit ones (always extent 1, or this fast path would
/// not apply) contribute nothing to either bound. `None` whenever zero, one,
/// or three-or-more axes are non-unit, so [`packed_row_direct_output_axis`]
/// and the general decomposition both stay the correct answer for every
/// shape this one does not cover.
pub(super) fn packed_row_direct_grouped_axes(
    resolved: &BoundOp,
    output_axes: &[u16],
) -> Option<(usize, u16, usize, u16)> {
    let mut found: Vec<(usize, u16)> = Vec::new();
    for (index, &axis) in output_axes.iter().enumerate().rev() {
        if resolved.extents[axis as usize] > 1 {
            found.push((index, axis));
            if found.len() > 2 {
                return None;
            }
        }
    }
    let [(out_index, out_axis), (selected_index, selected_axis)] = found[..] else {
        return None;
    };
    Some((selected_index, selected_axis, out_index, out_axis))
}

/// Renders `weight_base[q]`/`other_base[q]`/`coord_q_cache[q]` for one
/// row-blocked group -- the ONE place every [`push_packed_row_blocked_body`]
/// body variant (the default/mask-fma arm, [`sub_block_matvec_msl`],
/// the rendered `Q5_K`/`Q6_K` bodies) gets its row addressing from, since all
/// three run this preamble before branching on which reduce body to emit.
/// ROW 350 named the generic `%`/`/` decomposition against
/// `u.output_extents`/`u.operand_strides` as 16 division-class instructions
/// per thread that are a provable no-op whenever [`packed_row_direct_output_axis`]
/// finds exactly one non-unit output axis (the decode matvec, `s=1`) --
/// this is the SAME emit-time specialization pattern the `other_stride_is_one`
/// stride-free arm above already applies, done here for the row-base
/// addresses instead of the activation stride.
pub(super) fn push_packed_row_group_bases(
    source: &mut String,
    resolved: &BoundOp,
    output_axes: &[u16],
    rank: usize,
    rows: usize,
    weight: usize,
    other: usize,
) {
    let gather_slots = gather_slots(resolved);
    if let Some(axis) = packed_row_direct_output_axis(resolved, output_axes) {
        source.push_str(&format!(
            "    long weight_row_stride = u.operand_strides[{weight}][{axis}];\n"
        ));
        source.push_str(&format!(
            "    long other_row_stride = u.operand_strides[{other}][{axis}];\n"
        ));
        source.push_str(&format!("    for (int q = 0; q < {rows}; ++q) {{\n"));
        source.push_str("        long flat = group_first + q;\n");
        source.push_str(&format!(
            "        for (int d = 0; d < {rank}; ++d) {{ coord_q_cache[q][d] = 0; }}\n"
        ));
        source.push_str(&format!("        coord_q_cache[q][{axis}] = flat;\n"));
        source.push_str(&format!(
            "        weight_base[q] = u.operand_base[{weight}] + flat * weight_row_stride;\n"
        ));
        source.push_str(&format!(
            "        other_base[q] = u.operand_base[{other}] + flat * other_row_stride;\n"
        ));
        if let Some(slot) = gather_slots[weight] {
            push_cooperative_gather_fetch(
                source,
                weight,
                slot,
                rank,
                "coord_q_cache[q]",
                "weight_base[q]",
            );
        }
        if let Some(slot) = gather_slots[other] {
            push_cooperative_gather_fetch(
                source,
                other,
                slot,
                rank,
                "coord_q_cache[q]",
                "other_base[q]",
            );
        }
        source.push_str("    }\n");
        return;
    }
    if let Some((_selected_index, selected_axis, out_index, out_axis)) =
        packed_row_direct_grouped_axes(resolved, output_axes)
    {
        // a threadgroup must never straddle two experts: `group_first` is
        // always a multiple of `rows` (`group_first = output_index * rows`),
        // so `out % rows == 0` guarantees every one of this group's `rows`
        // flat indices divides to the SAME `expert_slot` -- computed once
        // here instead of once per `q` the way the general branch's
        // per-thread `%`/`/` chain would.
        if resolved.extents[out_axis as usize].is_multiple_of(rows as u64) {
            source.push_str(&format!(
                "    long weight_selected_stride = u.operand_strides[{weight}][{selected_axis}];\n"
            ));
            source.push_str(&format!(
                "    long weight_out_stride = u.operand_strides[{weight}][{out_axis}];\n"
            ));
            source.push_str(&format!(
                "    long other_selected_stride = u.operand_strides[{other}][{selected_axis}];\n"
            ));
            source.push_str(&format!(
                "    long other_out_stride = u.operand_strides[{other}][{out_axis}];\n"
            ));
            source.push_str(&format!(
                "    long group_out_extent = u.output_extents[{out_index}];\n"
            ));
            source.push_str("    long expert_slot = group_first / group_out_extent;\n");
            source.push_str("    long out_row_base = group_first % group_out_extent;\n");
            source.push_str(&format!("    for (int q = 0; q < {rows}; ++q) {{\n"));
            source.push_str(&format!(
                "        for (int d = 0; d < {rank}; ++d) {{ coord_q_cache[q][d] = 0; }}\n"
            ));
            source.push_str("        long out_row = out_row_base + q;\n");
            source.push_str(&format!(
                "        coord_q_cache[q][{selected_axis}] = expert_slot;\n"
            ));
            source.push_str(&format!(
                "        coord_q_cache[q][{out_axis}] = out_row;\n"
            ));
            source.push_str(&format!(
                "        weight_base[q] = u.operand_base[{weight}] + expert_slot * weight_selected_stride + out_row * weight_out_stride;\n"
            ));
            source.push_str(&format!(
                "        other_base[q] = u.operand_base[{other}] + expert_slot * other_selected_stride + out_row * other_out_stride;\n"
            ));
            if let Some(slot) = gather_slots[weight] {
                push_cooperative_gather_fetch(
                    source,
                    weight,
                    slot,
                    rank,
                    "coord_q_cache[q]",
                    "weight_base[q]",
                );
            }
            if let Some(slot) = gather_slots[other] {
                push_cooperative_gather_fetch(
                    source,
                    other,
                    slot,
                    rank,
                    "coord_q_cache[q]",
                    "other_base[q]",
                );
            }
            source.push_str("    }\n");
            return;
        }
    }
    source.push_str(&format!("    for (int q = 0; q < {rows}; ++q) {{\n"));
    source.push_str("        long flat = group_first + q;\n");
    source.push_str("        long remaining_q = flat;\n");
    source.push_str(&format!(
        "        for (int d = 0; d < {rank}; ++d) {{ coord_q_cache[q][d] = 0; }}\n"
    ));
    for (index, dim) in output_axes.iter().enumerate().rev() {
        source.push_str(&format!(
            "        coord_q_cache[q][{dim}] = remaining_q % u.output_extents[{index}]; remaining_q /= u.output_extents[{index}];\n"
        ));
    }
    source.push_str(&format!("        long wb = u.operand_base[{weight}];\n"));
    source.push_str(&format!("        long ob = u.operand_base[{other}];\n"));
    // Iterate the OUTPUT axes directly rather than `0..rank` minus one
    // excluded dim: `reduce_dim` is now the innermost of possibly SEVERAL
    // folded reduce dims (see `classify_packed_row_block`'s contiguous-fold
    // check), so `output_axes` -- already the exact complement of every
    // reduce dim, however many there are -- is the correct and simpler set
    // to walk here regardless of reduce rank.
    for &dim in output_axes {
        source.push_str(&format!(
            "        wb += coord_q_cache[q][{dim}] * u.operand_strides[{weight}][{dim}];\n"
        ));
        source.push_str(&format!(
            "        ob += coord_q_cache[q][{dim}] * u.operand_strides[{other}][{dim}];\n"
        ));
    }
    source.push_str("        weight_base[q] = wb;\n");
    source.push_str("        other_base[q] = ob;\n");
    if let Some(slot) = gather_slots[weight] {
        push_cooperative_gather_fetch(
            source,
            weight,
            slot,
            rank,
            "coord_q_cache[q]",
            "weight_base[q]",
        );
    }
    if let Some(slot) = gather_slots[other] {
        push_cooperative_gather_fetch(
            source,
            other,
            slot,
            rank,
            "coord_q_cache[q]",
            "other_base[q]",
        );
    }
    source.push_str("    }\n");
}

/// Every source marker a packed-row-blocked body arm below can emit, owned
/// here next to the bodies that emit them so a new arm's marker is added in
/// ONE place. [`crate::metal::classify_kind`] (the profiler's own
/// classifier, source-greps this same emitted text over in `metal.rs`)
/// consults this list instead of restating its own copy -- the restated copy
/// is exactly what went stale: it carried `q4k_pair_dot(blk`/`q4k_run8(blk`/
/// `q5k_pair_dot(blk`/`q5k_value(blk`/`q6k_value(blk`/`acc1_0` but missed
/// `q3k_pair_dot(blk` (this file, the `Q3K if plain_product` arm above),
/// `q3k_element(blk` (the `Q3K` per-element fallback), and `q6k_pair_dot(blk`
/// (the `Q6K if plain_product` arm) -- every Q3_K row-blocked dispatch and
/// every plain-product Q6_K dispatch (the shape the openchat output head
/// actually takes) undercounted into `"reduce-cooperative"`. A fourth gap
/// found by the lowering census test this same landing adds: `metal` selects the
/// rendered K-quant matvec by default, and the rendered `Q6_K` body
/// -- unlike its `Q4_K`/`Q5_K` siblings, which share `acc1_0` -- calls none
/// of the named helpers and has no `acc1_0` accumulator either, so it fell
/// through this same list even after the first three additions. `"sums0"`
/// closes it (unique to that body's own per-thread partial sums).
// sole caller is `crate::metal::classify_kind`, gated on `metal` (macOS-only
// driver) AND `instrument` (diagnostic-only) -- this crate's `msl` module
// itself only needs `alloc`, so a build with neither compiles this table
// with nothing left to call it.
#[cfg_attr(
    not(all(feature = "metal", target_os = "macos", feature = "instrument")),
    allow(
        dead_code,
        reason = "sole caller is the macOS-only, instrument-gated profiler"
    )
)]
pub(crate) const PACKED_ROW_BODY_MARKERS: &[&str] = &[
    "q2k_element(blk",
    "q3k_pair_dot(blk",
    "q3k_element(blk",
    "q4k_pair_dot(blk",
    // `push_packed_row_multi_row_body`'s own Q4_K-specific staged decode
    // (landed on main while this fix was in flight, found again at rebase
    // time by this same list) -- same gap, same fix, one more marker.
    "q4k_pair_dot_mr(blk",
    "q4k_run8(blk",
    "q5k_pair_dot(blk",
    "q5k_value(blk",
    "q6k_pair_dot(blk",
    "q6k_value(blk",
    // unique to `sub_block_matvec_msl`'s Q4_K/Q5_K per-thread accumulator
    // naming -- those bodies call none of the helpers above by name.
    "acc1_0",
    // unique to the rendered Q6_K body's own per-thread partial sums --
    // that body shares neither `acc1_0` nor any named helper call with its
    // Q4_K/Q5_K siblings.
    "sums0",
    // `Q4_0`/`Q8_0` are flat (non-K-quant) codecs but still route through
    // `emit_and_classify`'s packed-row whitelist (`Codec::Q4_0 | Codec::Q8_0`
    // arm) -- this table went stale for them the same way it did for `Q3_K`
    // (see this const's own doc above). `push_packed_row_blocked_body`'s
    // single-row arm (`packed_row_blocked_ggml.rs`) emits
    // `q4_0_super_element(blk`/`q8_0_super_element(blk`; the classifier's
    // `op_profile_kind` count for the E2B checkpoint's ~275 Q4_0 dispatches fell
    // through this gap into `"reduce-cooperative"` before these two markers.
    "q4_0_super_element(blk",
    "q8_0_super_element(blk",
    // `Codec::Q4_0 if is_plain_product_reduce` (`packed_row_blocked_ggml.rs`,
    // perf/q4_0-pair-dot): the batched fast arm added alongside this landing,
    // ported from the K-quant codecs' own `q4k_pair_dot`/`q5k_pair_dot`/
    // `q6k_pair_dot` shape. Same gap this table's own doc above names for
    // `q4_0_super_element(blk`/`q8_0_super_element(blk`: a marker added for
    // the OLD per-element bodies without one for the new batched body
    // silently undercounts every plain-product `Q4_0` dispatch back into
    // `"reduce-cooperative"`.
    "q4_0_pair_dot(blk",
    "packed_pair = (uint)(*(device const ushort *)(blk",
    // `push_packed_row_multi_row_body`'s generic (non-`fast_q4k`) loop reads
    // through `signature_tokens_prelude::operand_read` instead of the
    // single-row body's named helpers -- for `Q4_0`/`Q8_0` that renders
    // `q4_0_element(in`/`q8_0_element(in` (no `blk` local, unlike the
    // single-row arm above), so it needs its own, distinct marker text.
    "q4_0_element(in",
    "q8_0_element(in",
    "q2k_element(in",
    "scaled_e3m2_super_element(blk",
    "scaled_e3m2_quad_dot(blk",
    "scaled_e3m2_element(in",
    // `push_q4_0_native_body` (`metal-q4_0-native`, on in `metal`) decodes the
    // nibbles inline with the fixed masks and calls no helper by name, so none
    // of the markers above reach it; this word-mask accumulation is unique to it.
    "(word & (ushort)0x000Fu)",
    // index32 multi-row reads the weight from the block-origin pointer, which
    // renders `<codec>_element(wblk0` for every codec instead of `(in`/`(blk`
    "_element(wblk0",
    // `PackedBodySelect::FlatRendered` (Q8_0 plain-product reduce) renders the matvec from the
    // block layout and calls none of the named helpers above.
    super::matmul_form::FLAT_BLOCK_LEVELS_MARKER,
    // `PackedBodySelect::BlockRendered` (Q5_0, Q5_1, Q4_1) reads the layout's planes instead.
    super::matmul_form::FLAT_BLOCK_COUNT_MARKER,
];

/// `cond ? a : (cond ? b : ...)` over `values`, picked by `lane`: the
/// register-resident way to give each lane its own entry of a short array,
/// where a private array indexed by `lane` is not.
fn lane_select_expression(values: &[String]) -> String {
    let last = values.len() - 1;
    values
        .iter()
        .enumerate()
        .rev()
        .fold(String::new(), |tail, (index, value)| {
            if index == last {
                value.clone()
            } else {
                format!("(lane == {index}u ? {value} : {tail})")
            }
        })
}

/// The row-blocked packed path's write tail when a fused epilogue follows the
/// fold: lane `q` of the simdgroup finishes output row `q`, so the `rows`
/// epilogue operand loads, the epilogue arithmetic and the stores of one
/// simdgroup run side by side instead of one row after another on lane 0
/// ([`push_multi_row_lane_epilogue`] does the same for a multi-token group).
/// Each row's value is the same `simd` combine the single-lane tail writes,
/// and each lane reads the same epilogue operands at the same coordinates,
/// so the output is unchanged; what changes is that the tail's memory round
/// trips overlap and one row's epilogue registers are live at a time.
#[allow(clippy::too_many_arguments)]
fn push_packed_row_lane_parallel_tail(
    source: &mut String,
    combine_fn: &str,
    rows: usize,
    rank: usize,
    output_axes: &[u16],
    direct_axis: Option<u16>,
    element_type: &str,
    epilogue_body: &ComposedBody,
    epilogue_operands: &[BoundOperand],
) {
    let rank_len = rank.max(1);
    let plain_direct_axis =
        direct_axis.filter(|_| reduce_epilogue_is_identity(epilogue_body, epilogue_operands));
    for row in 0..rows {
        source.push_str(&format!(
            "    {element_type} reduced_row{row} = {combine_fn}(sumf[{row}]);\n"
        ));
    }
    source.push_str(&format!("    if (lane < {rows}u) {{\n"));
    let reduced_rows: Vec<String> = (0..rows).map(|row| format!("reduced_row{row}")).collect();
    source.push_str(&format!(
        "        {element_type} reduced = {};\n",
        lane_select_expression(&reduced_rows)
    ));
    source.push_str("        long flat = group_first + (long)lane;\n");
    source.push_str("        if (flat < u.output_total) {\n");
    if let Some(axis) = plain_direct_axis {
        source.push_str(&format!(
            "            long out_offset = u.out_base + flat * u.out_strides[{axis}];\n"
        ));
        source.push_str("            out[out_offset] = reduced;\n");
        source.push_str("        }\n");
        source.push_str("    }\n");
        return;
    }
    source.push_str(&format!("            long lane_coord[{rank_len}];\n"));
    for dim in 0..rank {
        let coords: Vec<String> = (0..rows)
            .map(|row| format!("coord_q_cache[{row}][{dim}]"))
            .collect();
        source.push_str(&format!(
            "            lane_coord[{dim}] = {};\n",
            lane_select_expression(&coords)
        ));
    }
    source.push_str("            long out_offset = u.out_base;\n");
    for dim in 0..rank {
        source.push_str(&format!(
            "            out_offset += lane_coord[{dim}] * u.out_strides[{dim}];\n"
        ));
    }
    push_reduce_epilogue_write(
        source,
        epilogue_body,
        epilogue_operands,
        output_axes.len(),
        element_type,
        "            ",
        |dim| format!("lane_coord[{}]", output_axes[dim]),
        "reduced",
        "out_offset",
    );
    source.push_str("        }\n");
    source.push_str("    }\n");
}

/// The MSL scalar each operand's buffer holds: the dtype of the node that produced it, which
/// `plan_from_prepared` records in [`EmitKnobs::operand_dtypes`]; the op's own dtype when none is
/// recorded. Only the two float widths a Metal device buffer holds are readable here.
pub(super) fn elementwise_operand_types(
    resolved: &BoundOp,
    knobs: &EmitKnobs,
) -> Result<Vec<&'static str>, EmitError> {
    resolved
        .operands()
        .iter()
        .map(|(node, _, _, _)| type_token(*node, knobs.operand_dtype(*node, resolved.dtype)))
        .collect()
}
