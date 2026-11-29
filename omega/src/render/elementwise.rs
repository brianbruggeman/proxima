//! The one elementwise kernel body every backend spells.
//!
//! Teaching pointer: the sequence is the lowered op read straight through: uniforms, entry, bounds
//! guard, coordinate decomposition, one offset per operand (plus a gather fetch where the operand
//! gathers), a scratch row of operand reads, the body steps, the store. A [`Dialect`] only spells the
//! tokens; the order and the arithmetic are written here once (`docs/omega/08-the-ir.md`, section 6).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use proxima_tensor::BoundOp;

use super::dialect::Dialect;
use super::refusal::Refusal;
use crate::lowering::{Codec, gather_count, gather_slots};

/// The elementwise kernel of `resolved` from its uniforms struct to its closing brace, in `dialect`.
///
/// `quantized` is each operand's packed codec (`None` for a plain buffer), `operand_types` the scalar
/// each plain buffer holds when it is not `element_type`, and `entry` the kernel's name. Whatever
/// precedes the uniforms (includes, packed accessors) is the caller's.
///
/// # Errors
/// [`Refusal::NoSpelling`] naming the first token the dialect does not spell.
pub fn elementwise<D: Dialect>(
    dialect: &D,
    resolved: &BoundOp,
    entry: &str,
    quantized: &[Option<Codec>],
    operand_types: &[&str],
    element_type: &str,
) -> Result<String, Refusal> {
    let index = dialect.index().ok_or(Refusal::NoSpelling("index"))?;
    let rank = resolved.extents.len();
    let rank_len = rank.max(1);
    let operand_count = resolved.operands().len();
    let gathers = gather_count(resolved);
    let slots = gather_slots(resolved);
    let array = |ty: &str, name: &str, dims: &[usize]| {
        dialect
            .array(ty, name, dims)
            .ok_or(Refusal::NoSpelling("array"))
    };
    let local = |ty: &str, name: &str, dims: &[usize]| {
        dialect
            .local_array(ty, name, dims)
            .ok_or(Refusal::NoSpelling("array"))
    };

    let mut fields = vec![
        array(&index, "total_elements", &[])?,
        array(&index, "extents", &[rank_len])?,
        array(&index, "operand_base", &[operand_count])?,
        array(&index, "operand_strides", &[operand_count, rank_len])?,
    ];
    fields.extend(dialect.packed_row_fields(quantized, operand_count));
    if gathers > 0 {
        fields.push(array(&index, "gather_index_base", &[gathers])?);
        fields.push(array(&index, "gather_index_strides", &[gathers, rank_len])?);
        fields.push(array(&index, "gather_element_stride", &[gathers])?);
        fields.push(array(&index, "gather_extent", &[gathers])?);
    }
    let mut source = dialect
        .uniforms(&fields)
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
            .kernel_entry(entry, element_type, &inputs, gathers)
            .ok_or(Refusal::NoSpelling("kernel entry"))?,
    );
    let guard = dialect
        .guard_return("gid >= u.total_elements")
        .ok_or(Refusal::NoSpelling("guard return"))?;
    source.push_str(&format!("    {guard}\n"));

    if rank > 0 {
        source.push_str(&format!("    {}\n", local(&index, "coord", &[rank_len])?));
        source.push_str(&format!(
            "    {}\n",
            dialect.variable(&index, "remaining", "gid")
        ));
        for dim in (0..rank).rev() {
            let divide = dialect.divide_assign("remaining", &format!("u.extents[{dim}]"));
            source.push_str(&format!(
                "    coord[{dim}] = remaining % u.extents[{dim}]; {divide};\n"
            ));
        }
    }

    for (position, slot) in slots.iter().enumerate() {
        let offset = format!("off{position}");
        let base = format!("u.operand_base[{position}]");
        source.push_str(&format!(
            "    {}\n",
            dialect.variable(&index, &offset, &base)
        ));
        for dim in 0..rank {
            source.push_str(&format!(
                "    {offset} += coord[{dim}] * u.operand_strides[{position}][{dim}];\n"
            ));
        }
        if let Some(slot) = slot {
            source.push_str(
                &dialect
                    .gather_fetch(position, *slot, rank, "coord", &offset)
                    .ok_or(Refusal::NoSpelling("gather fetch"))?,
            );
        }
    }

    let scratch = local(element_type, "scratch", &[operand_count.max(1)])?;
    source.push_str(&format!("    {scratch}\n"));
    for (position, codec) in quantized.iter().enumerate() {
        let offset = format!("off{position}");
        if let Some(setup) = dialect.operand_setup(quantized, position, &offset) {
            source.push_str(&setup);
        }
        let read = dialect
            .operand_read(quantized, position, &offset, element_type)
            .ok_or(Refusal::NoSpelling("operand read"))?;
        let read = match operand_types.get(position) {
            Some(token) if codec.is_none() && *token != element_type => {
                dialect.cast(element_type, &read)
            }
            _ => read,
        };
        source.push_str(&format!("    scratch[{position}] = {read};\n"));
    }

    let result = dialect
        .body_steps(&mut source, resolved.element_body(), "    ", element_type)
        .ok_or(Refusal::NoSpelling("body steps"))?;
    source.push_str(
        &dialect
            .finish(&result, element_type)
            .ok_or(Refusal::NoSpelling("kernel finish"))?,
    );
    Ok(source)
}
