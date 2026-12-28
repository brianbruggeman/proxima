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

use proxima_tensor::{BoundOp, BoundOpKind};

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
    if gathers > 0 {
        fields.push(array(&index, "gather_index_base", &[gathers])?);
        fields.push(array(&index, "gather_index_strides", &[gathers, rank_len])?);
        fields.push(array(&index, "gather_element_stride", &[gathers])?);
        fields.push(array(&index, "gather_extent", &[gathers])?);
    }
    let mut source = dialect
        .uniforms(&fields)
        .ok_or(Refusal::NoSpelling("uniforms"))?;
    if resolved.elementwise_divmod_reciprocal {
        source.push_str(
            &dialect
                .divmod_helper()
                .ok_or(Refusal::NoSpelling("divmod helper"))?,
        );
    }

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
    let twin_body = match &resolved.kind {
        BoundOpKind::ElementwiseTwin { twin_body, .. } => Some(twin_body),
        _ => None,
    };
    source.push_str(
        &dialect
            .kernel_entry(
                entry,
                element_type,
                &inputs,
                0,
                gathers,
                usize::from(twin_body.is_some()),
                None,
            )
            .ok_or(Refusal::NoSpelling("kernel entry"))?,
    );
    let guard = dialect
        .guard_return(&format!("{} >= u.total_elements", dialect.as_index("gid")))
        .ok_or(Refusal::NoSpelling("guard return"))?;
    source.push_str(&format!("    {guard}\n"));

    let plan = match resolved.elementwise_decoded_axes.as_deref() {
        Some(axes) => Some(push_planned_coordinates(
            dialect,
            resolved,
            axes.iter().map(|&axis| usize::from(axis)).collect(),
            &mut source,
        )?),
        None => {
            push_coordinates(dialect, rank, &index, &mut source)?;
            None
        }
    };

    for (position, slot) in slots.iter().enumerate() {
        let offset = format!("off{position}");
        let base = format!("u.operand_base[{position}]");
        match &plan {
            Some(plan) => push_planned_offset(dialect, resolved, plan, position, &mut source)?,
            None => {
                source.push_str(&format!(
                    "    {}\n",
                    dialect.variable(&index, &offset, &base)
                ));
                for dim in 0..rank {
                    source.push_str(&format!(
                        "    {offset} += coord[{dim}] * u.operand_strides[{position}][{dim}];\n"
                    ));
                }
            }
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
            .store(&result, element_type)
            .ok_or(Refusal::NoSpelling("kernel store"))?,
    );
    if let Some(twin_body) = twin_body {
        source.push_str("    {\n");
        let twin_result = dialect
            .body_steps(&mut source, twin_body, "        ", element_type)
            .ok_or(Refusal::NoSpelling("body steps"))?;
        source.push_str(
            &dialect
                .store_extra(0, &twin_result, element_type, "        ")
                .ok_or(Refusal::NoSpelling("extra store"))?,
        );
        source.push_str("    }\n");
    }
    source.push_str(&dialect.end().ok_or(Refusal::NoSpelling("kernel end"))?);
    Ok(source)
}

/// The legacy decode: every axis, in the index type, one modulo and one divide each.
fn push_coordinates<D: Dialect>(
    dialect: &D,
    rank: usize,
    index: &str,
    source: &mut String,
) -> Result<(), Refusal> {
    if rank == 0 {
        return Ok(());
    }
    let coord = dialect
        .local_array(index, "coord", &[rank])
        .ok_or(Refusal::NoSpelling("array"))?;
    source.push_str(&format!("    {coord}\n"));
    source.push_str(&format!(
        "    {}\n",
        dialect.variable(index, "remaining", "gid")
    ));
    for dim in (0..rank).rev() {
        let divide = dialect.divide_assign("remaining", &format!("u.extents[{dim}]"));
        source.push_str(&format!(
            "    coord[{dim}] = remaining % u.extents[{dim}]; {divide};\n"
        ));
    }
    Ok(())
}

/// What `lower` planned for the grid, as the offsets read it: the coordinate type and the axes
/// decoded into `coord`.
struct Planned {
    coordinate_type: String,
    index: String,
    axes: Vec<usize>,
}

/// True when every axis below `dim` has extent 1, so the quotient left after dividing out the axes
/// above it is already below `extents[dim]` and its modulo is the identity.
pub(crate) fn dimension_is_outermost(resolved: &BoundOp, dim: usize) -> bool {
    resolved.extents[..dim].iter().all(|&extent| extent == 1)
}

/// The planned decode: only `axes`, in the width `lower` chose, by reciprocal multiply when
/// `lower` planned it. Nothing is written when no axis is decoded.
fn push_planned_coordinates<D: Dialect>(
    dialect: &D,
    resolved: &BoundOp,
    axes: Vec<usize>,
    source: &mut String,
) -> Result<Planned, Refusal> {
    let index = dialect.index().ok_or(Refusal::NoSpelling("index"))?;
    let bytes = resolved.elementwise_coordinate_bytes.unwrap_or(8);
    let coordinate_type = dialect
        .unsigned(bytes)
        .ok_or(Refusal::NoSpelling("coordinate type"))?
        .into_owned();
    let plan = Planned {
        coordinate_type,
        index: index.into_owned(),
        axes,
    };
    if plan.axes.is_empty() {
        return Ok(plan);
    }
    let kind = &plan.coordinate_type;
    let local = |name: &str, dims: &[usize]| {
        dialect
            .local_array(kind, name, dims)
            .ok_or(Refusal::NoSpelling("array"))
    };
    let rank_len = resolved.extents.len().max(1);
    source.push_str(&format!("    {}\n", local("coord", &[rank_len])?));
    source.push_str(&format!(
        "    {}\n",
        dialect.variable(kind, "remaining", &dialect.cast(kind, "gid"))
    ));
    let reciprocal = resolved.elementwise_divmod_reciprocal;
    if reciprocal {
        source.push_str(&format!("    {}\n", local("discarded", &[])?));
    }
    let lowest = plan.axes.iter().copied().min().unwrap_or(0);
    for dim in (lowest..resolved.extents.len()).rev() {
        let extent = dialect.cast(kind, &format!("u.extents[{dim}]"));
        let wanted = plan.axes.contains(&dim);
        let outermost = dimension_is_outermost(resolved, dim);
        let more_below = dim > lowest;
        let divide = dialect.divide_assign("remaining", &extent);
        let coord = format!("coord[{dim}]");
        let statement = |quotient: Option<&str>, remainder: &str| {
            dialect
                .divmod_statement(quotient, "remaining", &extent, remainder)
                .ok_or(Refusal::NoSpelling("divmod statement"))
        };
        if wanted && outermost {
            source.push_str(&format!("    {coord} = remaining;\n"));
            if more_below {
                source.push_str(&format!("    {divide};\n"));
            }
        } else if reciprocal && wanted && more_below {
            source.push_str(&format!("    {};\n", statement(Some("remaining"), &coord)?));
        } else if reciprocal && wanted {
            source.push_str(&format!("    {};\n", statement(None, &coord)?));
        } else if reciprocal {
            source.push_str(&format!(
                "    {};\n",
                statement(Some("remaining"), "discarded")?
            ));
        } else {
            if wanted {
                source.push_str(&format!("    {coord} = remaining % {extent};\n"));
            }
            if more_below {
                source.push_str(&format!("    {divide};\n"));
            }
        }
    }
    Ok(plan)
}

/// One operand's offset under the plan: `base + gid` for a dense operand, else `base` plus the
/// stride-weighted coordinate of each decoded axis.
fn push_planned_offset<D: Dialect>(
    dialect: &D,
    resolved: &BoundOp,
    plan: &Planned,
    position: usize,
    source: &mut String,
) -> Result<(), Refusal> {
    let offset = format!("off{position}");
    let base = format!("u.operand_base[{position}]");
    let dense = resolved
        .elementwise_dense_operands
        .get(position)
        .copied()
        .unwrap_or(false);
    if dense {
        let value = format!("{base} + {}", dialect.as_index("gid"));
        source.push_str(&format!(
            "    {}\n",
            dialect.variable(&plan.index, &offset, &value)
        ));
        return Ok(());
    }
    if crate::lowering::elementwise_narrow_offset(resolved, position) {
        let ty = &plan.coordinate_type;
        let initial = dialect.cast(ty, &base);
        source.push_str(&format!("    {}\n", dialect.variable(ty, &offset, &initial)));
        for &dim in &plan.axes {
            let stride = dialect.cast(ty, &format!("u.operand_strides[{position}][{dim}]"));
            source.push_str(&format!("    {offset} += coord[{dim}] * {stride};\n"));
        }
        return Ok(());
    }
    source.push_str(&format!(
        "    {}\n",
        dialect.variable(&plan.index, &offset, &base)
    ));
    for &dim in &plan.axes {
        let coord = format!("coord[{dim}]");
        let coord = if plan.coordinate_type == plan.index {
            coord
        } else {
            dialect.as_index(&coord)
        };
        source.push_str(&format!(
            "    {offset} += {coord} * u.operand_strides[{position}][{dim}];\n"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloc::borrow::Cow;
    use alloc::vec;

    use proxima_numeric::{DType, NumericPolicy};
    use proxima_tensor::{
        ComposedBody, Extent, IndexMap, NodeId, Op, ScalarOp, append, infer, map,
    };

    use super::*;
    use crate::render::{HardwareScalar, Intrinsic};

    /// A dialect that spells only the elementwise tokens, each unlike any shipped dialect, so a
    /// test reads which token the shared body asked for.
    struct Stub;

    impl Dialect for Stub {
        fn scalar(&self, _scalar: HardwareScalar) -> Option<Cow<'static, str>> {
            None
        }
        fn word(&self) -> HardwareScalar {
            HardwareScalar::row(0)
        }
        fn literal(&self, _scalar: HardwareScalar, digits: &str) -> String {
            String::from(digits)
        }
        fn unsigned(&self, bytes: u8) -> Option<Cow<'static, str>> {
            match bytes {
                4 => Some(Cow::Borrowed("narrow")),
                8 => Some(Cow::Borrowed("wide")),
                _ => None,
            }
        }
        fn signed(&self, _bytes: u8) -> Option<Cow<'static, str>> {
            Some(Cow::Borrowed("signed"))
        }
        fn unsigned_suffix(&self) -> &'static str {
            "u"
        }
        fn cast(&self, ty: &str, value: &str) -> String {
            format!("{ty}<{value}>")
        }
        fn to_bits(&self, _row: HardwareScalar, _value: &str) -> Option<String> {
            None
        }
        fn to_scalar(&self, _row: HardwareScalar, _code: &str) -> Option<String> {
            None
        }
        fn intrinsic(&self, _op: Intrinsic, _args: &[&str]) -> String {
            String::new()
        }
        fn dot(&self, _row: HardwareScalar, _left: &[&str], _right: &[&str]) -> Option<String> {
            None
        }
        fn function(&self, _returns: &str, _name: &str, _parameters: &str) -> String {
            String::new()
        }
        fn parameter(&self, _ty: &str, _name: &str) -> String {
            String::new()
        }
        fn byte_buffer(&self, _name: &str) -> Option<String> {
            None
        }
        fn byte_at(&self, _buffer: &str, _index: &str) -> String {
            String::new()
        }
        fn load(&self, _buffer: &str, _byte_index: &str, _bytes: u8) -> Option<String> {
            None
        }
        fn declare(&self, ty: &str, name: &str, value: &str) -> String {
            format!("let {name}: {ty} = {value};")
        }
        fn select(&self, _condition: &str, _then: &str, _otherwise: &str) -> String {
            String::new()
        }
        fn branch(&self, _condition: &str) -> String {
            String::new()
        }
        fn table(&self, _element: &str, _name: &str, _entries: &[String]) -> String {
            String::new()
        }
        fn index(&self) -> Option<Cow<'static, str>> {
            Some(Cow::Borrowed("signed"))
        }
        fn array(&self, ty: &str, name: &str, dims: &[usize]) -> Option<String> {
            Some(format!("{name}{dims:?}: {ty}"))
        }
        fn uniforms(&self, fields: &[String]) -> Option<String> {
            Some(format!("uniforms({})\n", fields.join(", ")))
        }
        fn kernel_entry(
            &self,
            entry: &str,
            _element_type: &str,
            inputs: &[String],
            _epilogues: usize,
            _gathers: usize,
            extra_outputs: usize,
            _launch_bounds: Option<u32>,
        ) -> Option<String> {
            Some(format!(
                "kernel {entry} in={} extra={extra_outputs}\n",
                inputs.len()
            ))
        }
        fn guard_return(&self, condition: &str) -> Option<String> {
            Some(format!("guard {condition}"))
        }
        fn operand_read(
            &self,
            _quantized: &[Option<Codec>],
            index: usize,
            offset: &str,
            _element_type: &str,
        ) -> Option<String> {
            Some(format!("in{index}@{offset}"))
        }
        fn body_steps(
            &self,
            _source: &mut String,
            _body: &ComposedBody,
            _indent: &str,
            _element_type: &str,
        ) -> Option<String> {
            Some(String::from("result"))
        }
        fn store(&self, value: &str, _element_type: &str) -> Option<String> {
            Some(format!("    out = {value};\n"))
        }
        fn end(&self) -> Option<String> {
            Some(String::from("end\n"))
        }
        fn as_index(&self, value: &str) -> String {
            format!("signed({value})")
        }
        fn divmod_helper(&self) -> Option<String> {
            Some(String::from("helper divmod\n"))
        }
        fn divmod_statement(
            &self,
            quotient: Option<&str>,
            numerator: &str,
            divisor: &str,
            remainder: &str,
        ) -> Option<String> {
            Some(format!(
                "{} = divmod({numerator}, {divisor}) -> {remainder}",
                quotient.unwrap_or("_")
            ))
        }
        fn barrier(&self) -> String {
            String::from("barrier;")
        }
        fn kernel_keyword(&self) -> &'static str {
            "kernel "
        }
    }

    fn broadcast_scale(hardware: HardwareScalar) -> BoundOp {
        let mut program = Vec::new();
        let tensor = append(
            &mut program,
            Op::Input {
                dtype: DType::Layout(hardware.layout()),
                shape: vec![Extent::Static(3), Extent::Static(4)],
                name: None,
            },
        );
        let row = append(
            &mut program,
            Op::Input {
                dtype: DType::Layout(hardware.layout()),
                shape: vec![Extent::Static(4)],
                name: None,
            },
        );
        let scaled = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::Layout(hardware.layout()),
                body: ScalarOp::Multiply,
                operands: vec![
                    (tensor, IndexMap::Affine(map::projection(2, &[0, 1]))),
                    (row, IndexMap::Affine(map::projection(2, &[1]))),
                ],
                name: None,
            },
        );
        let shapes = infer(&program, &[]).expect("broadcast scale infers");
        proxima_tensor::bind(
            &program,
            &shapes,
            &[NodeId((program.len() - 1) as u32)],
            NumericPolicy::default(),
        )
        .expect("broadcast scale binds")
        .into_iter()
        .find(|candidate| candidate.node == scaled)
        .expect("broadcast scale bound op")
    }

    fn render(op: &BoundOp) -> String {
        elementwise(&Stub, op, "stub", &[None, None], &["real", "real"], "real")
            .expect("the stub spells every token")
    }

    fn every_row(build: impl Fn(HardwareScalar) -> BoundOp, check: impl Fn(&str)) {
        let mut rendered = 0;
        for hardware in HardwareScalar::rows() {
            check(&render(&build(hardware)));
            rendered += 1;
        }
        assert!(rendered > 0, "the hardware table has rows");
    }

    fn planned(hardware: HardwareScalar, axes: Vec<u16>, reciprocal: bool) -> BoundOp {
        let mut op = broadcast_scale(hardware);
        op.elementwise_decoded_axes = Some(axes);
        op.elementwise_dense_operands = vec![true, false];
        op.elementwise_coordinate_bytes = Some(4);
        op.elementwise_divmod_reciprocal = reciprocal;
        op
    }

    #[test]
    fn a_planned_op_decodes_only_its_axes_in_the_planned_width_and_reads_dense_operands_from_gid() {
        every_row(
            |hardware| planned(hardware, vec![1], false),
            |source| {
                assert!(source.contains("coord[2]: narrow\n"), "{source}");
                assert!(
                    source.contains("let remaining: narrow = narrow<gid>;"),
                    "{source}"
                );
                assert!(
                    source.contains("coord[1] = remaining % narrow<u.extents[1]>;"),
                    "{source}"
                );
                assert!(
                    source.contains("let off0: signed = u.operand_base[0] + signed(gid);"),
                    "{source}"
                );
                assert!(
                    source.contains("off1 += coord[1] * narrow<u.operand_strides[1][1]>;"),
                    "{source}"
                );
                assert!(!source.contains("coord[0]"), "{source}");
                assert!(
                    source.contains("guard signed(gid) >= u.total_elements"),
                    "{source}"
                );
            },
        );
    }

    #[test]
    fn strided_offset_width_includes_base_and_preserves_signed_views() {
        let mut op = planned(HardwareScalar::row(0), vec![1], false);
        let max = i64::from(u32::MAX);
        for (base, stride, narrow) in [
            (max - 3, 1, true),
            (max - 2, 1, false),
            (0, max, false),
            (3, -1, false),
            (-1, 1, false),
            (0, 1, true),
        ] {
            let BoundOpKind::Elementwise { operands, .. } = &mut op.kind else {
                unreachable!()
            };
            operands[1].1.base = base;
            operands[1].1.strides[1] = stride;
            let source = render(&op);
            assert_eq!(source.contains("let off1: narrow"), narrow, "{source}");
            assert_eq!(source.contains("off1 += signed(coord[1])"), !narrow);
        }
    }

    #[test]
    fn a_planned_op_with_no_decoded_axis_writes_no_coordinate_array() {
        every_row(
            |hardware| {
                let mut op = planned(hardware, Vec::new(), false);
                op.elementwise_dense_operands = vec![true, true];
                op
            },
            |source| {
                assert!(!source.contains("coord"), "{source}");
                assert!(!source.contains("remaining"), "{source}");
                assert!(
                    source.contains("let off1: signed = u.operand_base[1] + signed(gid);"),
                    "{source}"
                );
            },
        );
    }

    #[test]
    fn a_reciprocal_plan_walks_the_axes_through_the_dialects_divmod() {
        every_row(
            |hardware| planned(hardware, vec![0, 1], true),
            |source| {
                assert!(source.contains("helper divmod\n"), "{source}");
                assert!(source.contains("discarded[]: narrow"), "{source}");
                assert!(
                    source.contains(
                        "remaining = divmod(remaining, narrow<u.extents[1]>) -> coord[1];"
                    ),
                    "{source}"
                );
                assert!(source.contains("coord[0] = remaining;"), "{source}");
                assert!(!source.contains('%'), "{source}");
            },
        );
    }

    #[test]
    fn an_unplanned_op_keeps_the_index_typed_full_decode() {
        every_row(broadcast_scale, |source| {
            assert!(source.contains("coord[2]: signed\n"), "{source}");
            assert!(
                source.contains("coord[1] = remaining % u.extents[1];"),
                "{source}"
            );
            assert!(
                source.contains("off1 += coord[1] * u.operand_strides[1][1];"),
                "{source}"
            );
            assert!(
                source.contains("guard signed(gid) >= u.total_elements"),
                "{source}"
            );
        });
    }
}
