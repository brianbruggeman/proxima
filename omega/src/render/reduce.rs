//! The one ordered reduce fold every backend spells.
//!
//! Teaching pointer: the sequence is the lowered op read straight through: the accumulator at the
//! fold's own init, one loop over the flat reduction index, the reduction-coordinate decode, one
//! offset per operand (plus a gather fetch where the operand gathers), a scratch row of operand
//! reads, the body steps, and the accumulate `seeded ? combine(acc, v) : v`. A [`Dialect`] only
//! spells the tokens (`docs/omega/08-the-ir.md`, section 6).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use proxima_numeric::DType;
use proxima_tensor::{BoundOp, BoundOpKind, BoundOperand, ComposedBody, ReduceInit, ScalarOp};

use super::dialect::Dialect;
use super::hardware::HardwareScalar;
use super::refusal::Refusal;
use crate::identity::reduce_epilogue_is_identity;
use crate::lowering::{Codec, gather_count, gather_slots, reduction_dims};

/// The row of `dialect` the accumulator format `accumulator` equals, field by field; a layout
/// with no spelled row computes in the dialect's word row. `None` only when `accumulator` is not
/// a float layout.
#[must_use]
pub fn accumulator_row<D: Dialect>(dialect: &D, accumulator: DType) -> Option<HardwareScalar> {
    let DType::Layout(layout) = accumulator else {
        return None;
    };
    HardwareScalar::of(dialect, &layout).or_else(|| Some(dialect.word()))
}

/// The [`ReduceInit`] `op` folds against without changing a value (`e op x == x` for every `x`);
/// `None` for an op that has none. Every dialect that spells a lane identity derives it from this
/// one table through [`Dialect::fold_init`].
#[must_use]
pub fn identity_init(op: ScalarOp) -> Option<ReduceInit> {
    match op {
        ScalarOp::Add => Some(ReduceInit::Zero),
        ScalarOp::Multiply => Some(ReduceInit::One),
        ScalarOp::Maximum => Some(ReduceInit::NegativeInfinity),
        ScalarOp::Minimum => Some(ReduceInit::PositiveInfinity),
        _ => None,
    }
}

/// The value a non-leader lane of `resolved`'s cross-lane fold seeds its accumulator with: the
/// identity of `op` in the reduce's own accumulator format, spelled by `dialect`.
///
/// # Errors
/// [`Refusal::NotAReduce`] for any other op, else [`Refusal::NoSpelling`] when `op` has no identity
/// or the dialect spells none in the accumulator's row.
pub fn lane_identity<D: Dialect>(
    dialect: &D,
    resolved: &BoundOp,
    op: ScalarOp,
) -> Result<String, Refusal> {
    let BoundOpKind::Reduce { accumulator, .. } = &resolved.kind else {
        return Err(Refusal::NotAReduce);
    };
    dialect
        .lane_identity(op, *accumulator)
        .ok_or(Refusal::NoSpelling("lane identity"))
}

/// Use the selected address width for both factors. Narrowing just the
/// destination would leave the stride product in the uniform ABI width.
fn address_term<D: Dialect>(dialect: &D, narrow: bool, value: String) -> Result<String, Refusal> {
    if narrow {
        let ty = dialect
            .unsigned(size_of::<u32>() as u8)
            .ok_or(Refusal::NoSpelling("offset"))?;
        Ok(dialect.cast(&ty, &value))
    } else {
        Ok(value)
    }
}

/// The reduction of `resolved` walked in index order by one thread, appended to `source` at
/// `indent`: `accumulator` starts at the op's own [`ReduceInit`] and each element folds in after
/// the previous one. `full_coord` must already hold the output coordinates. `narrow` decodes the
/// reduction coordinate in 32 bits.
///
/// # Errors
/// [`Refusal::NotAReduce`] for any other op, else [`Refusal::NoSpelling`] naming the first token
/// the dialect does not spell.
pub fn ordered_fold<D: Dialect>(
    dialect: &D,
    source: &mut String,
    resolved: &BoundOp,
    quantized: &[Option<Codec>],
    element_type: &str,
    indent: &str,
    narrow: bool,
) -> Result<(), Refusal> {
    let BoundOpKind::Reduce {
        init, accumulator, ..
    } = &resolved.kind
    else {
        return Err(Refusal::NotAReduce);
    };
    if resolved.reduce_static_extents.is_some() {
        return static_fold(
            dialect,
            source,
            resolved,
            quantized,
            element_type,
            indent,
            narrow_offsets(resolved, quantized, narrow),
        );
    }
    let body_indent = format!("{indent}    ");
    let init_expr = dialect
        .fold_init(*init, *accumulator)
        .ok_or(Refusal::NoSpelling("fold init"))?;
    let seeded = if matches!(init, ReduceInit::FirstElement) {
        "false"
    } else {
        "true"
    };
    source.push_str(&format!(
        "{indent}{}\n",
        dialect.variable(element_type, "accumulator", &init_expr)
    ));
    source.push_str(&format!(
        "{indent}{}\n",
        dialect.variable("bool", "seeded", seeded)
    ));
    let head = dialect
        .counted_loop("r", "u.reduction_total")
        .ok_or(Refusal::NoSpelling("counted loop"))?;
    source.push_str(&format!("{indent}{head}\n"));
    push_fold_step(
        dialect,
        source,
        resolved,
        (quantized, element_type),
        &body_indent,
        ("full_coord", ""),
        (narrow, false, false),
    )?;
    source.push_str(&format!("{indent}}}\n"));
    Ok(())
}

/// The cooperative reduce's fold of `resolved`, appended to `source` at `indent`: each lane walks
/// `r = lane; r < reduction_total; r += width` through the one fold step [`ordered_fold`] walks,
/// then the lanes' accumulators merge through [`Dialect::lane_combine`] into `reduced`. `width` is
/// the lane count the kernel was dispatched at (the lowered [`BoundOp::reduce_width`]); `accumulator`
/// and `seeded` must already hold each lane's seed and `full_coord` the output coordinates.
/// `coordinate` is the array the reduction coordinate is written into, and the statement that
/// declares it when it is not `full_coord`.
///
/// # Errors
/// [`Refusal::NotAReduce`] for any other op, else [`Refusal::NoSpelling`] naming the first token
/// the dialect does not spell.
pub fn lane_fold<D: Dialect>(
    dialect: &D,
    source: &mut String,
    resolved: &BoundOp,
    element_type: &str,
    indent: &str,
    width: u32,
    coordinate: (&str, &str),
) -> Result<(), Refusal> {
    let BoundOpKind::Reduce { reduce_op, .. } = &resolved.kind else {
        return Err(Refusal::NotAReduce);
    };
    lane_loop(
        dialect,
        source,
        resolved,
        (element_type, indent),
        width,
        ("lane", &format!("{width}u")),
        coordinate,
    )?;
    let merge = dialect
        .lane_combine(*reduce_op, "accumulator", width, element_type, indent)
        .ok_or(Refusal::NoSpelling("lane combine"))?;
    source.push_str(&merge);
    Ok(())
}

/// The loop of [`lane_fold`] without its lane merge, for a kernel whose lanes merge another way.
/// Where `resolved` lowered [`BoundOp::reduce_unit_stride`] and the dialect spells the walk for
/// the loop and for every operand's base (a dialect may decline a gathered operand), the lane walks `r = start; r < reduction_total; r += step` at unit
/// stride from a per-operand row base hoisted before the loop; else it walks the `width`-lane
/// strided loop and decodes the reduction coordinate every step.
///
/// # Errors
/// [`Refusal::NotAReduce`] for any other op, else [`Refusal::NoSpelling`] naming the first token
/// the dialect does not spell.
pub fn lane_loop<D: Dialect>(
    dialect: &D,
    source: &mut String,
    resolved: &BoundOp,
    (element_type, indent): (&str, &str),
    width: u32,
    (start, step): (&str, &str),
    coordinate: (&str, &str),
) -> Result<(), Refusal> {
    if !matches!(resolved.kind, BoundOpKind::Reduce { .. }) {
        return Err(Refusal::NotAReduce);
    }
    let quantized: Vec<Option<Codec>> = resolved.operand_formats().collect();
    let unit_walk = resolved
        .reduce_unit_stride
        .then(|| {
            let head = dialect.unit_walk_loop("r", "u.reduction_total", start, step, indent)?;
            let bases = gather_slots(resolved)
                .into_iter()
                .enumerate()
                .map(|(position, gather)| {
                    dialect.unit_walk_base(
                        resolved,
                        position,
                        gather,
                        (start, step),
                        coordinate.0,
                        indent,
                    )
                })
                .collect::<Option<String>>()?;
            Some((head, bases))
        })
        .flatten();
    let unit = unit_walk.is_some();
    let head = match unit_walk {
        Some((head, bases)) => {
            source.push_str(&bases);
            head
        }
        None => dialect
            .strided_loop("r", "u.reduction_total", width, indent)
            .ok_or(Refusal::NoSpelling("strided loop"))?,
    };
    source.push_str(&format!("{indent}{head}\n"));
    push_fold_step(
        dialect,
        source,
        resolved,
        (&quantized, element_type),
        &format!("{indent}    "),
        coordinate,
        (false, true, unit),
    )?;
    source.push_str(&format!("{indent}}}\n"));
    Ok(())
}

/// One iteration of a fold: the reduction coordinate decoded from `r` into `coordinate.0`, each
/// operand's offset and read, the body steps and the accumulate `seeded ? combine(acc, v) : v`.
fn push_fold_step<D: Dialect>(
    dialect: &D,
    source: &mut String,
    resolved: &BoundOp,
    (quantized, element_type): (&[Option<Codec>], &str),
    body_indent: &str,
    coordinate: (&str, &str),
    (narrow, hoisted, unit): (bool, bool, bool),
) -> Result<(), Refusal> {
    let BoundOpKind::Reduce {
        reduce_op,
        output_axes,
        ..
    } = &resolved.kind
    else {
        return Err(Refusal::NotAReduce);
    };
    let index = dialect.index().ok_or(Refusal::NoSpelling("index"))?;
    let rank = resolved.extents.len();
    let reduce_dims = reduction_dims(resolved, output_axes);
    let operand_count = resolved.operands().len();
    if !unit && !reduce_dims.is_empty() {
        push_reduction_decode(
            dialect,
            source,
            &index,
            &reduce_dims,
            body_indent,
            (narrow, coordinate),
        )?;
    }
    let unit_dim = match unit {
        true => Some(
            *reduce_dims
                .first()
                .ok_or(Refusal::NoSpelling("unit walk axis"))?,
        ),
        false => None,
    };
    let narrow = narrow_offsets(resolved, quantized, narrow);
    let slots = gather_slots(resolved);
    for (position, slot) in slots.iter().enumerate() {
        let cursor = unit.then(|| dialect.unit_walk_cursor(position)).flatten();
        let offset = cursor.clone().unwrap_or_else(|| format!("off{position}"));
        match dialect.fold_offset(resolved, quantized, position, output_axes, body_indent) {
            Some(text) => source.push_str(&text),
            None if cursor.is_some() => {}
            None if unit => {
                let text = unit_dim
                    .and_then(|dim| {
                        dialect.unit_walk_offset("r", position, dim, &offset, body_indent)
                    })
                    .ok_or(Refusal::NoSpelling("unit walk offset"))?;
                source.push_str(&text);
            }
            None => {
                let ty = if narrow {
                    dialect
                        .unsigned(size_of::<u32>() as u8)
                        .ok_or(Refusal::NoSpelling("offset"))?
                } else {
                    alloc::borrow::Cow::Borrowed(index.as_ref())
                };
                let base = address_term(dialect, narrow, format!("u.operand_base[{position}]"))?;
                source.push_str(&format!(
                    "{body_indent}{}\n",
                    dialect.variable(&ty, &offset, &base)
                ));
                for dim in 0..rank {
                    let axis = address_term(dialect, narrow, format!("{}[{dim}]", coordinate.0))?;
                    let stride = address_term(
                        dialect,
                        narrow,
                        format!("u.operand_strides[{position}][{dim}]"),
                    )?;
                    source.push_str(&format!("{body_indent}{offset} += {axis} * {stride};\n"));
                }
            }
        }
        if let Some(slot) = slot.filter(|_| !unit) {
            let base = hoisted
                .then(|| dialect.hoisted_gather_base(position, &offset, body_indent))
                .flatten();
            source.push_str(&match base {
                Some(text) => text,
                None => dialect
                    .gather_fetch(position, slot, rank, "full_coord", &offset)
                    .ok_or(Refusal::NoSpelling("gather fetch"))?,
            });
        }
    }
    let scratch = dialect
        .local_array(element_type, "scratch", &[operand_count.max(1)])
        .ok_or(Refusal::NoSpelling("array"))?;
    source.push_str(&format!("{body_indent}{scratch}\n"));
    for position in 0..operand_count {
        let offset = unit
            .then(|| dialect.unit_walk_cursor(position))
            .flatten()
            .unwrap_or_else(|| format!("off{position}"));
        let read = dialect
            .fold_read(quantized, position, &offset, element_type)
            .ok_or(Refusal::NoSpelling("operand read"))?;
        source.push_str(&format!("{body_indent}scratch[{position}] = {read};\n"));
    }
    let result = dialect
        .body_steps(source, resolved.element_body(), body_indent, element_type)
        .ok_or(Refusal::NoSpelling("body steps"))?;
    source.push_str(&format!(
        "{body_indent}{}\n",
        dialect.declare(element_type, "value", &result)
    ));
    let combine = dialect
        .scalar_op(*reduce_op, &["accumulator", "value"])
        .ok_or(Refusal::NoSpelling("scalar op"))?;
    source.push_str(&format!(
        "{body_indent}accumulator = {};\n",
        dialect.select("seeded", &combine, "value")
    ));
    source.push_str(&format!("{body_indent}seeded = true;\n"));
    for position in (0..operand_count).filter(|_| unit) {
        if let Some(text) = dialect.unit_walk_advance(position, body_indent) {
            source.push_str(&text);
        }
    }
    Ok(())
}

/// [`ordered_fold`] for a reduce `lower` wrote [`BoundOp::reduce_static_extents`] onto: one loop
/// per reduced axis with a constant trip count, outermost first, walking the same flat order the
/// runtime fold does. Each operand's offset is computed once from the output coordinate, then
/// advanced by its stride on the loop's own axis, so no step recomputes over all dims or decodes a
/// coordinate. The accumulator starts at the init and the first step combines with it (`0.0f +
/// -0.0f` is `+0.0f`; taking the first element would flip that sign).
fn static_fold<D: Dialect>(
    dialect: &D,
    source: &mut String,
    resolved: &BoundOp,
    quantized: &[Option<Codec>],
    element_type: &str,
    indent: &str,
    narrow: bool,
) -> Result<(), Refusal> {
    let BoundOpKind::Reduce {
        reduce_op,
        init,
        output_axes,
        accumulator,
        ..
    } = &resolved.kind
    else {
        return Err(Refusal::NotAReduce);
    };
    let index = if narrow {
        dialect.unsigned(size_of::<u32>() as u8)
    } else {
        dialect.index()
    }
    .ok_or(Refusal::NoSpelling("index"))?;
    let reduce_dims = reduction_dims(resolved, output_axes);
    let operand_count = resolved.operands().len();
    let reduce_extents = resolved
        .reduce_static_extents
        .as_deref()
        .and_then(|extents| extents.get(output_axes.len().saturating_sub(1)..))
        .unwrap_or_default();
    let init_expr = dialect
        .fold_init(*init, *accumulator)
        .ok_or(Refusal::NoSpelling("fold init"))?;
    source.push_str(&format!(
        "{indent}{}\n",
        dialect.variable(element_type, "accumulator", &init_expr)
    ));
    for position in 0..operand_count {
        let base = address_term(dialect, narrow, format!("u.operand_base[{position}]"))?;
        source.push_str(&format!(
            "{indent}{}\n",
            dialect.variable(&index, &format!("run{position}_0"), &base)
        ));
        for dim in output_axes {
            let axis = address_term(dialect, narrow, format!("full_coord[{dim}]"))?;
            let stride = address_term(
                dialect,
                narrow,
                format!("u.operand_strides[{position}][{dim}]"),
            )?;
            source.push_str(&format!("{indent}run{position}_0 += {axis} * {stride};\n"));
        }
    }
    let unroll = resolved
        .reduce_static_unrolled
        .then(|| dialect.unroll_directive())
        .flatten();
    let mut level_indent = String::from(indent);
    for (level, extent) in reduce_extents.iter().enumerate() {
        for position in (0..operand_count).filter(|_| level > 0) {
            let previous = format!("run{position}_{}", level - 1);
            source.push_str(&format!(
                "{level_indent}{}\n",
                dialect.variable(&index, &format!("run{position}_{level}"), &previous)
            ));
        }
        if let Some(directive) = unroll {
            source.push_str(&format!("{level_indent}{directive}\n"));
        }
        let bound = dialect
            .index_literal(*extent)
            .ok_or(Refusal::NoSpelling("index literal"))?;
        let head = dialect
            .counted_loop(&format!("fold{level}"), &bound)
            .ok_or(Refusal::NoSpelling("counted loop"))?;
        source.push_str(&format!("{level_indent}{head}\n"));
        level_indent.push_str("    ");
    }
    let last = reduce_extents.len().saturating_sub(1);
    for position in 0..operand_count {
        let start = format!("run{position}_{last}");
        source.push_str(&format!(
            "{level_indent}{}\n",
            dialect.variable(&index, &format!("off{position}"), &start)
        ));
    }
    let scratch = dialect
        .local_array(element_type, "scratch", &[operand_count.max(1)])
        .ok_or(Refusal::NoSpelling("array"))?;
    source.push_str(&format!("{level_indent}{scratch}\n"));
    for position in 0..operand_count {
        let offset = format!("off{position}");
        let read = dialect
            .fold_read(quantized, position, &offset, element_type)
            .ok_or(Refusal::NoSpelling("operand read"))?;
        source.push_str(&format!("{level_indent}scratch[{position}] = {read};\n"));
    }
    let result = dialect
        .body_steps(source, resolved.element_body(), &level_indent, element_type)
        .ok_or(Refusal::NoSpelling("body steps"))?;
    source.push_str(&format!(
        "{level_indent}{}\n",
        dialect.declare(element_type, "value", &result)
    ));
    let combine = dialect
        .scalar_op(*reduce_op, &["accumulator", "value"])
        .ok_or(Refusal::NoSpelling("scalar op"))?;
    source.push_str(&format!("{level_indent}accumulator = {combine};\n"));
    for (level, dim) in reduce_dims.iter().enumerate().rev() {
        level_indent.truncate(level_indent.len().saturating_sub(4));
        for position in 0..operand_count {
            let stride = address_term(
                dialect,
                narrow,
                format!("u.operand_strides[{position}][{dim}]"),
            )?;
            source.push_str(&format!(
                "{level_indent}    run{position}_{level} += {stride};\n"
            ));
        }
        source.push_str(&format!("{level_indent}}}\n"));
    }
    Ok(())
}

/// A reduce's epilogue written to its output element `out_offset_expr`: the epilogue scratch, each
/// operand's offset over the output coordinates `coord(dim)` and its read, the epilogue body steps
/// and the store. The untouched identity epilogue is the one-line store of `accumulator_expr`.
///
/// # Errors
/// [`Refusal::NoSpelling`] naming the first token the dialect does not spell.
#[allow(clippy::too_many_arguments)] // the epilogue's body, operands, rank and both expressions are all distinct inputs
pub fn reduce_epilogue_write<D: Dialect>(
    dialect: &D,
    source: &mut String,
    epilogue_body: &ComposedBody,
    epilogue_operands: &[BoundOperand],
    output_rank: usize,
    element_type: &str,
    indent: &str,
    coord: impl Fn(usize) -> String,
    accumulator_expr: &str,
    out_offset_expr: &str,
) -> Result<(), Refusal> {
    let value = reduce_epilogue_value(
        dialect,
        source,
        epilogue_body,
        epilogue_operands,
        output_rank,
        element_type,
        indent,
        coord,
        accumulator_expr,
    )?;
    source.push_str(&format!(
        "{indent}{}\n",
        dialect.reduce_store(out_offset_expr, &value, element_type)
    ));
    Ok(())
}

/// The value half of [`reduce_epilogue_write`]: the operand reads and body steps, returning the
/// expression holding the element to store, for a caller that packs several elements into one
/// vector store.
///
/// # Errors
/// [`Refusal::NoSpelling`] naming the first token the dialect does not spell.
#[allow(clippy::too_many_arguments)] // see reduce_epilogue_write
pub fn reduce_epilogue_value<D: Dialect>(
    dialect: &D,
    source: &mut String,
    epilogue_body: &ComposedBody,
    epilogue_operands: &[BoundOperand],
    output_rank: usize,
    element_type: &str,
    indent: &str,
    coord: impl Fn(usize) -> String,
    accumulator_expr: &str,
) -> Result<String, Refusal> {
    if reduce_epilogue_is_identity(epilogue_body, epilogue_operands) {
        return Ok(String::from(accumulator_expr));
    }
    let index = dialect.index().ok_or(Refusal::NoSpelling("index"))?;
    let operand_count = epilogue_operands.len();
    let scratch = dialect
        .local_array(element_type, "epi_scratch", &[operand_count + 1])
        .ok_or(Refusal::NoSpelling("array"))?;
    source.push_str(&format!("{indent}{scratch}\n"));
    let aliases = dialect.epilogue_aliases(epilogue_operands);
    for (position, alias) in aliases.iter().enumerate() {
        if *alias != position {
            source.push_str(&format!(
                "{indent}epi_scratch[{position}] = epi_scratch[{alias}];\n"
            ));
            continue;
        }
        let offset = format!("epi_off{position}");
        let base = format!("u.epilogue_operand_base[{position}]");
        source.push_str(&format!(
            "{indent}{}\n",
            dialect.variable(&index, &offset, &base)
        ));
        for dim in 0..output_rank {
            source.push_str(&format!(
                "{indent}{offset} += {} * u.epilogue_operand_strides[{position}][{dim}];\n",
                coord(dim)
            ));
        }
        source.push_str(&format!(
            "{indent}epi_scratch[{position}] = {};\n",
            dialect.epilogue_read(position, element_type)
        ));
    }
    source.push_str(&format!(
        "{indent}epi_scratch[{operand_count}] = {accumulator_expr};\n"
    ));
    dialect
        .epilogue_steps(source, epilogue_body, indent, element_type)
        .ok_or(Refusal::NoSpelling("epilogue steps"))
}

/// One step of a flat-index unflatten: `target` receives `remaining % extent` and `remaining`
/// becomes `remaining / extent`; `narrow` runs the pair in the dialect's 32-bit unsigned word.
fn push_divmod_step<D: Dialect>(
    dialect: &D,
    source: &mut String,
    index: &str,
    indent: &str,
    (remaining, target, extent): (&str, &str, &str),
    narrow: bool,
) -> Result<(), Refusal> {
    if narrow {
        let word = dialect
            .unsigned(4)
            .ok_or(Refusal::NoSpelling("coordinate type"))?;
        let numerator = dialect.cast(&word, remaining);
        let divisor = dialect.cast(&word, extent);
        let rest = dialect.cast(index, &format!("({numerator} % {divisor})"));
        let quotient = dialect.cast(index, &format!("({numerator} / {divisor})"));
        source.push_str(&format!(
            "{indent}{target} = {rest}; {remaining} = {quotient};\n"
        ));
    } else {
        let divide = dialect.divide_assign(remaining, extent);
        source.push_str(&format!(
            "{indent}{target} = {remaining} % {extent}; {divide};\n"
        ));
    }
    Ok(())
}

/// The serial reduce kernel of `resolved` from its uniforms struct to its closing brace, in
/// `dialect`: one thread per output element decodes its output coordinate, walks the
/// [`ordered_fold`], and writes the epilogue to its output offset. `operand_types` is the scalar
/// each plain buffer holds when it is not `element_type`; `narrow` decodes in 32 bits. Whatever
/// precedes the uniforms (includes, packed accessors) is the caller's.
///
/// # Errors
/// [`Refusal::NotAReduce`] for any other op, else [`Refusal::NoSpelling`] naming the first token
/// the dialect does not spell.
pub fn reduce_serial<D: Dialect>(
    dialect: &D,
    resolved: &BoundOp,
    entry: &str,
    quantized: &[Option<Codec>],
    operand_types: &[&str],
    element_type: &str,
    narrow: bool,
) -> Result<String, Refusal> {
    let BoundOpKind::Reduce {
        output_axes,
        epilogue_body,
        epilogue_operands,
        ..
    } = &resolved.kind
    else {
        return Err(Refusal::NotAReduce);
    };
    let index = dialect.index().ok_or(Refusal::NoSpelling("index"))?;
    let rank = resolved.extents.len();
    let rank_len = rank.max(1);
    let operand_count = resolved.operands().len();
    let output_rank = output_axes.len();
    let output_rank_len = output_rank.max(1);
    let reduce_rank_len = reduction_dims(resolved, output_axes).len().max(1);
    let gathers = gather_count(resolved);
    let epilogues = epilogue_operands.len();
    let array = |name: &str, dims: &[usize]| {
        dialect
            .array(&index, name, dims)
            .ok_or(Refusal::NoSpelling("array"))
    };
    let local = |name: &str, dims: &[usize]| {
        dialect
            .local_array(&index, name, dims)
            .ok_or(Refusal::NoSpelling("array"))
    };

    let mut fields = vec![
        array("output_total", &[])?,
        array("reduction_total", &[])?,
        array("output_extents", &[output_rank_len])?,
        array("reduction_extents", &[reduce_rank_len])?,
        array("operand_base", &[operand_count])?,
        array("operand_strides", &[operand_count, rank_len])?,
    ];
    fields.push(array("out_base", &[])?);
    fields.push(array("out_strides", &[rank_len])?);
    if epilogues > 0 {
        fields.push(array("epilogue_operand_base", &[epilogues])?);
        fields.push(array(
            "epilogue_operand_strides",
            &[epilogues, output_rank_len],
        )?);
    }
    if gathers > 0 {
        fields.push(array("gather_index_base", &[gathers])?);
        fields.push(array("gather_index_strides", &[gathers, rank_len])?);
        fields.push(array("gather_element_stride", &[gathers])?);
        fields.push(array("gather_extent", &[gathers])?);
    }
    let mut source = kernel_head(
        dialect,
        &fields,
        quantized,
        (operand_types, element_type),
        entry,
        (epilogues, gathers),
    )?;
    let guard = dialect
        .guard_return(&format!("{} >= u.output_total", dialect.as_index("gid")))
        .ok_or(Refusal::NoSpelling("guard return"))?;
    source.push_str(&format!("    {guard}\n"));

    source.push_str(&format!("    {}\n", local("full_coord", &[rank_len])?));
    for dim in 0..rank {
        source.push_str(&format!("    full_coord[{dim}] = 0;\n"));
    }
    if output_rank > 0 {
        source.push_str(&format!(
            "    {}\n",
            local("output_coord", &[output_rank_len])?
        ));
        source.push_str(&format!(
            "    {}\n",
            dialect.variable(&index, "remaining", &dialect.as_index("gid"))
        ));
        let literals = resolved.reduce_static_extents.as_deref();
        for position in (0..output_rank).rev() {
            let target = format!("output_coord[{position}]");
            let extent = match literals {
                Some(_) if position == 0 => {
                    source.push_str(&format!("    {target} = remaining;\n"));
                    continue;
                }
                Some(extents) => extents
                    .get(position - 1)
                    .and_then(|&value| dialect.index_literal(value))
                    .ok_or(Refusal::NoSpelling("index literal"))?,
                None => format!("u.output_extents[{position}]"),
            };
            push_divmod_step(
                dialect,
                &mut source,
                &index,
                "    ",
                ("remaining", &target, &extent),
                narrow,
            )?;
        }
        for (position, dim) in output_axes.iter().enumerate() {
            source.push_str(&format!(
                "    full_coord[{dim}] = output_coord[{position}];\n"
            ));
        }
    }
    ordered_fold(
        dialect,
        &mut source,
        resolved,
        quantized,
        element_type,
        "    ",
        narrow,
    )?;

    let narrow = narrow_offsets(resolved, quantized, narrow);
    let ty = if narrow {
        dialect
            .unsigned(size_of::<u32>() as u8)
            .ok_or(Refusal::NoSpelling("offset"))?
    } else {
        index
    };
    let base = address_term(dialect, narrow, String::from("u.out_base"))?;
    source.push_str(&format!(
        "    {}\n",
        dialect.variable(&ty, "out_offset", &base)
    ));
    for dim in 0..rank {
        let axis = address_term(dialect, narrow, format!("full_coord[{dim}]"))?;
        let stride = address_term(dialect, narrow, format!("u.out_strides[{dim}]"))?;
        source.push_str(&format!("    out_offset += {axis} * {stride};\n"));
    }
    reduce_epilogue_write(
        dialect,
        &mut source,
        epilogue_body,
        epilogue_operands,
        output_rank,
        element_type,
        "    ",
        |dim| {
            if output_rank > 0 {
                format!("output_coord[{dim}]")
            } else {
                String::from("0")
            }
        },
        "accumulator",
        "out_offset",
    )?;
    source.push_str(&dialect.end().ok_or(Refusal::NoSpelling("kernel end"))?);
    Ok(source)
}

/// The uniforms struct of `fields` and the kernel entry through `gid`: one buffer per operand
/// typed `operand_types[position]` (`element_type` when it names none, the dialect's packed
/// element for a packed operand), then `epilogues` and `gathers` buffers.
pub(super) fn kernel_head<D: Dialect>(
    dialect: &D,
    fields: &[String],
    quantized: &[Option<Codec>],
    (operand_types, element_type): (&[&str], &str),
    entry: &str,
    (epilogues, gathers): (usize, usize),
) -> Result<String, Refusal> {
    let mut source = dialect
        .uniforms(fields)
        .ok_or(Refusal::NoSpelling("uniforms"))?;
    let inputs = quantized
        .iter()
        .enumerate()
        .map(|(position, codec)| match codec {
            None => String::from(operand_types.get(position).copied().unwrap_or(element_type)),
            Some(_) => dialect
                .packed_buffer_element()
                .unwrap_or_default()
                .into_owned(),
        })
        .collect::<Vec<String>>();
    source.push_str(
        &dialect
            .kernel_entry(entry, element_type, &inputs, epilogues, gathers, 0, None)
            .ok_or(Refusal::NoSpelling("kernel entry"))?,
    );
    Ok(source)
}

/// The scan kernel of `resolved` from its uniforms struct to its closing brace, in `dialect`: one
/// thread walks every outer line in order and restarts the accumulator at each line, the way
/// the CPU oracle's `run_scan` does, writing that line's own running prefix to each element of the scanned
/// (last) axis. An operand that gathers fetches its row per step through [`Dialect::gather_fetch`]
/// over `full_coord`, so a dialect that spells none refuses a gathered scan. `operand_types` is
/// the scalar each plain buffer holds when it is not `element_type`. Whatever precedes the
/// uniforms (includes, packed accessors) is the caller's.
///
/// # Errors
/// [`Refusal::NotAReduce`] for any other op, else [`Refusal::NoSpelling`] naming the first token
/// the dialect does not spell.
pub fn scan<D: Dialect>(
    dialect: &D,
    resolved: &BoundOp,
    entry: &str,
    quantized: &[Option<Codec>],
    operand_types: &[&str],
    element_type: &str,
) -> Result<String, Refusal> {
    let BoundOpKind::Reduce {
        reduce_op,
        init,
        accumulator,
        ..
    } = &resolved.kind
    else {
        return Err(Refusal::NotAReduce);
    };
    let index = dialect.index().ok_or(Refusal::NoSpelling("index"))?;
    let rank = resolved.extents.len();
    let rank_len = rank.max(1);
    let outer_rank = rank.saturating_sub(1);
    let outer_rank_len = outer_rank.max(1);
    let last_dim = rank.saturating_sub(1);
    let operand_count = resolved.operands().len();
    let gathers = gather_count(resolved);
    let slots = gather_slots(resolved);
    let array = |name: &str, dims: &[usize]| {
        dialect
            .array(&index, name, dims)
            .ok_or(Refusal::NoSpelling("array"))
    };
    let local = |name: &str, dims: &[usize]| {
        dialect
            .local_array(&index, name, dims)
            .ok_or(Refusal::NoSpelling("array"))
    };
    let mut fields = vec![
        array("outer_total", &[])?,
        array("inner_len", &[])?,
        array("outer_extents", &[outer_rank_len])?,
        array("operand_base", &[operand_count])?,
        array("operand_strides", &[operand_count, rank_len])?,
        array("out_base", &[])?,
        array("out_strides", &[rank_len])?,
    ];
    if gathers > 0 {
        fields.push(array("gather_index_base", &[gathers])?);
        fields.push(array("gather_index_strides", &[gathers, rank_len])?);
        fields.push(array("gather_element_stride", &[gathers])?);
        fields.push(array("gather_extent", &[gathers])?);
    }
    let mut source = kernel_head(
        dialect,
        &fields,
        quantized,
        (operand_types, element_type),
        entry,
        (0, gathers),
    )?;
    let guard = dialect
        .guard_return("gid != 0")
        .ok_or(Refusal::NoSpelling("guard return"))?;
    source.push_str(&format!("    {guard}\n"));

    let init_expr = dialect
        .fold_init(*init, *accumulator)
        .ok_or(Refusal::NoSpelling("fold init"))?;
    let seeded = if matches!(init, ReduceInit::FirstElement) {
        "false"
    } else {
        "true"
    };
    let outer_head = dialect
        .counted_loop("outer", "u.outer_total")
        .ok_or(Refusal::NoSpelling("counted loop"))?;
    source.push_str(&format!("    {outer_head}\n"));
    let outer_indent = "        ";
    source.push_str(&format!(
        "{outer_indent}{}\n",
        dialect.variable(element_type, "accumulator", &init_expr)
    ));
    source.push_str(&format!(
        "{outer_indent}{}\n",
        dialect.variable("bool", "seeded", seeded)
    ));
    if outer_rank > 0 {
        source.push_str(&format!(
            "{outer_indent}{}\n",
            local("outer_coord", &[outer_rank_len])?
        ));
        source.push_str(&format!(
            "{outer_indent}{}\n",
            dialect.variable(&index, "remaining", "outer")
        ));
        for dim in (0..outer_rank).rev() {
            push_divmod_step(
                dialect,
                &mut source,
                &index,
                outer_indent,
                (
                    "remaining",
                    &format!("outer_coord[{dim}]"),
                    &format!("u.outer_extents[{dim}]"),
                ),
                false,
            )?;
        }
    }
    if gathers > 0 {
        source.push_str(&format!(
            "{outer_indent}{}\n",
            local("full_coord", &[rank_len])?
        ));
        for dim in 0..outer_rank {
            source.push_str(&format!(
                "{outer_indent}full_coord[{dim}] = outer_coord[{dim}];\n"
            ));
        }
    }
    for position in 0..operand_count {
        let base = format!("u.operand_base[{position}]");
        source.push_str(&format!(
            "{outer_indent}{}\n",
            dialect.variable(&index, &format!("running{position}"), &base)
        ));
        for dim in 0..outer_rank {
            source.push_str(&format!(
                "{outer_indent}running{position} += outer_coord[{dim}] * u.operand_strides[{position}][{dim}];\n"
            ));
        }
    }
    source.push_str(&format!(
        "{outer_indent}{}\n",
        dialect.variable(&index, "out_running", "u.out_base")
    ));
    for dim in 0..outer_rank {
        source.push_str(&format!(
            "{outer_indent}out_running += outer_coord[{dim}] * u.out_strides[{dim}];\n"
        ));
    }
    let step_head = dialect
        .counted_loop("step", "u.inner_len")
        .ok_or(Refusal::NoSpelling("counted loop"))?;
    source.push_str(&format!("{outer_indent}{step_head}\n"));
    let step_indent = "            ";
    let scratch = dialect
        .local_array(element_type, "scratch", &[operand_count.max(1)])
        .ok_or(Refusal::NoSpelling("array"))?;
    source.push_str(&format!("{step_indent}{scratch}\n"));
    if gathers > 0 {
        source.push_str(&format!("{step_indent}full_coord[{last_dim}] = step;\n"));
    }
    for (position, slot) in slots.iter().enumerate() {
        let running = format!("running{position}");
        let offset = match slot {
            Some(slot) => {
                let offset = format!("read_off{position}");
                source.push_str(&format!(
                    "{step_indent}{}\n",
                    dialect.variable(&index, &offset, &running)
                ));
                source.push_str(
                    &dialect
                        .gather_fetch(position, *slot, rank, "full_coord", &offset)
                        .ok_or(Refusal::NoSpelling("gather fetch"))?,
                );
                offset
            }
            None => running.clone(),
        };
        let read = dialect
            .fold_read(quantized, position, &offset, element_type)
            .ok_or(Refusal::NoSpelling("operand read"))?;
        source.push_str(&format!("{step_indent}scratch[{position}] = {read};\n"));
        source.push_str(&format!(
            "{step_indent}{running} += u.operand_strides[{position}][{last_dim}];\n"
        ));
    }
    let result = dialect
        .body_steps(
            &mut source,
            resolved.element_body(),
            step_indent,
            element_type,
        )
        .ok_or(Refusal::NoSpelling("body steps"))?;
    source.push_str(&format!(
        "{step_indent}{}\n",
        dialect.declare(element_type, "value", &result)
    ));
    let combine = dialect
        .scalar_op(*reduce_op, &["accumulator", "value"])
        .ok_or(Refusal::NoSpelling("scalar op"))?;
    source.push_str(&format!(
        "{step_indent}accumulator = {};\n",
        dialect.select("seeded", &combine, "value")
    ));
    source.push_str(&format!("{step_indent}seeded = true;\n"));
    source.push_str(&format!(
        "{step_indent}{}\n",
        dialect.reduce_store("out_running", "accumulator", element_type)
    ));
    source.push_str(&format!(
        "{step_indent}out_running += u.out_strides[{last_dim}];\n"
    ));
    source.push_str(&format!("{outer_indent}}}\n"));
    source.push_str("    }\n");
    source.push_str(&dialect.end().ok_or(Refusal::NoSpelling("kernel end"))?);
    Ok(source)
}

/// Write `reduction_coord` from the flat index `r`, innermost reduced axis first, then each
/// reduced dim of `full_coord` from it.
fn push_reduction_decode<D: Dialect>(
    dialect: &D,
    source: &mut String,
    index: &str,
    reduce_dims: &[u16],
    indent: &str,
    (narrow, (coordinate, coordinate_copy)): (bool, (&str, &str)),
) -> Result<(), Refusal> {
    let reduce_rank = reduce_dims.len();
    let coord = dialect
        .local_array(index, "reduction_coord", &[reduce_rank])
        .ok_or(Refusal::NoSpelling("array"))?;
    source.push_str(&format!("{indent}{coord}\n"));
    let walks_outermost = dialect.decodes_outermost_axis();
    if reduce_rank > 1 || walks_outermost {
        source.push_str(&format!(
            "{indent}{}\n",
            dialect.variable(index, "remaining_r", "r")
        ));
    }
    let lowest = usize::from(!walks_outermost);
    for axis in (lowest..reduce_rank).rev() {
        let extent = format!("u.reduction_extents[{axis}]");
        let target = format!("reduction_coord[{axis}]");
        push_divmod_step(
            dialect,
            source,
            index,
            indent,
            ("remaining_r", &target, &extent),
            narrow,
        )?;
    }
    if !walks_outermost {
        let outermost = if reduce_rank > 1 { "remaining_r" } else { "r" };
        source.push_str(&format!("{indent}reduction_coord[0] = {outermost};\n"));
    }
    source.push_str(coordinate_copy);
    for (position, dim) in reduce_dims.iter().enumerate() {
        source.push_str(&format!(
            "{indent}{coordinate}[{dim}] = reduction_coord[{position}];\n"
        ));
    }
    Ok(())
}

// Packed codecs keep their existing address arithmetic even when coordinates fit.
fn narrow_offsets(resolved: &BoundOp, quantized: &[Option<Codec>], narrow: bool) -> bool {
    narrow && quantized.iter().all(Option::is_none) && crate::lowering::serial_offsets_fit(resolved)
}
