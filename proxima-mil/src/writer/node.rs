//! One program node to its MIL operations, in the block's order.

use half::f16;
use proxima_numeric::DType;
use proxima_tensor::{Keep, NodeId, Op, Reduce, ReduceInit, ScalarOp};

use super::message::{
    Immediate, Kind, Name, attribute_blob, attribute_immediate, begin_operation, input_immediate,
    input_name, operation_output,
};
use super::views::{Site, Stack, broadcast_operand, not_emitted};
use super::{Context, MilError};
use crate::census::{MilForm, scalar_form};
use crate::weights::BlobWriter;
use crate::wire::Encoder;

/// Emits the operations of `node`; a node the contraction below absorbs emits none.
///
/// # Errors
/// [`MilError`] for a node the writer cannot express or a weight it cannot find.
pub fn emit_node(
    context: &Context<'_>,
    node: NodeId,
    encoder: &mut Encoder<'_>,
    blob: &mut BlobWriter<'_>,
) -> Result<(), MilError> {
    let op = context
        .program
        .get(node.0 as usize)
        .ok_or(MilError::UnknownNode { node })?;
    match op {
        Op::Input { dtype, name, .. } => {
            input(context, node, *dtype, name.as_deref(), encoder, blob)
        }
        Op::Constant { dtype, value, .. } => constant(context, node, *dtype, *value, encoder),
        Op::Iota { dtype, .. } => iota(context, node, *dtype, encoder),
        Op::Elementwise {
            dtype,
            body,
            operands,
            ..
        } => elementwise(context, node, *dtype, *body, operands, encoder),
        Op::Reduce(reduce) => reduction(context, node, reduce, encoder),
    }
}

pub(super) fn kind_of(node: NodeId, dtype: DType) -> Result<Kind, MilError> {
    match dtype {
        DType::FLOAT16 | DType::FLOAT32 | DType::BFLOAT16 => Ok(Kind::Float16),
        DType::Bool => Ok(Kind::Bool),
        DType::INT8 | DType::INT16 | DType::INT32 | DType::UINT8 | DType::UINT16 => Ok(Kind::Int32),
        other => Err(MilError::UnsupportedDType { node, dtype: other }),
    }
}

fn input(
    context: &Context<'_>,
    node: NodeId,
    dtype: DType,
    name: Option<&str>,
    encoder: &mut Encoder<'_>,
    blob: &mut BlobWriter<'_>,
) -> Result<(), MilError> {
    let kind = kind_of(node, dtype)?;
    let dims = context.shapes.of(node);
    match name.and_then(|wanted| context.weight(wanted)) {
        Some(weight) => weight_constant(node, weight, dims, encoder, blob),
        None => {
            let source = function_input_name(node, name)?;
            cast(encoder, &source, &Name::node(node.0), kind, dims);
            Ok(())
        }
    }
}

pub(super) fn function_input_name(node: NodeId, name: Option<&str>) -> Result<Name, MilError> {
    match name {
        Some(text) => Name::identifier(text).ok_or_else(|| MilError::InvalidName {
            node,
            name: text.into(),
        }),
        None => Ok(Name::step(node.0, "in", 0)),
    }
}

fn weight_constant(
    node: NodeId,
    weight: &super::WeightView<'_>,
    dims: &[u64],
    encoder: &mut Encoder<'_>,
    blob: &mut BlobWriter<'_>,
) -> Result<(), MilError> {
    let offset = blob.write_weight(weight.bytes, weight.dtype)?;
    let name = Name::node(node.0);
    let operation = begin_operation(encoder, "const");
    operation_output(encoder, &name, Kind::Float16, dims);
    attribute_immediate(encoder, "name", Immediate::Text(name_text(&name)));
    attribute_blob(encoder, "val", dims, offset);
    encoder.close(operation);
    Ok(())
}

fn name_text(name: &Name) -> &str {
    core::str::from_utf8(name.as_bytes()).unwrap_or_default()
}

fn constant(
    context: &Context<'_>,
    node: NodeId,
    dtype: DType,
    value: f32,
    encoder: &mut Encoder<'_>,
) -> Result<(), MilError> {
    let kind = kind_of(node, dtype)?;
    let dims = context.shapes.of(node);
    let count = dims.iter().product::<u64>();
    let name = Name::node(node.0);
    let immediate = match kind {
        Kind::Bool => Immediate::Flag(value != 0.0),
        Kind::Int32 => Immediate::Int(value as i64),
        _ if dims.is_empty() => Immediate::Half(f16::from_f32(value)),
        _ => Immediate::HalfFill {
            value: f16::from_f32(value),
            count,
        },
    };
    let operation = begin_operation(encoder, "const");
    operation_output(encoder, &name, kind, dims);
    attribute_immediate(encoder, "name", Immediate::Text(name_text(&name)));
    attribute_immediate(encoder, "val", immediate);
    encoder.close(operation);
    Ok(())
}

fn iota(
    context: &Context<'_>,
    node: NodeId,
    dtype: DType,
    encoder: &mut Encoder<'_>,
) -> Result<(), MilError> {
    let kind = kind_of(node, dtype)?;
    let dims = context.shapes.of(node);
    let extent = i64::try_from(dims.first().copied().unwrap_or(0)).unwrap_or(0);
    let counted = if kind == Kind::Int32 {
        Name::node(node.0)
    } else {
        Name::step(node.0, "r", 0)
    };
    let operation = begin_operation(encoder, "range_1d");
    input_immediate(encoder, "end", Immediate::Int(extent));
    input_immediate(encoder, "start", Immediate::Int(0));
    input_immediate(encoder, "step", Immediate::Int(1));
    operation_output(encoder, &counted, Kind::Int32, dims);
    encoder.close(operation);
    if kind != Kind::Int32 {
        cast(encoder, &counted, &Name::node(node.0), kind, dims);
    }
    Ok(())
}

pub(super) fn cast(
    encoder: &mut Encoder<'_>,
    source: &Name,
    target: &Name,
    kind: Kind,
    dims: &[u64],
) {
    let operation = begin_operation(encoder, "cast");
    input_name(encoder, "x", source);
    input_immediate(encoder, "dtype", Immediate::Text(kind.cast_name()));
    operation_output(encoder, target, kind, dims);
    encoder.close(operation);
}

fn elementwise(
    context: &Context<'_>,
    node: NodeId,
    dtype: DType,
    body: ScalarOp,
    operands: &[(NodeId, proxima_tensor::IndexMap)],
    encoder: &mut Encoder<'_>,
) -> Result<(), MilError> {
    if absorbed_by_contraction(context, node) {
        return Ok(());
    }
    let kind = kind_of(node, dtype)?;
    let extents = context.shapes.of(node);
    let mut inputs = Stack::<Name>::new();
    for (position, (operand, map)) in operands.iter().enumerate() {
        let site = Site {
            host: node,
            position,
            kind: kind_of(*operand, context.dtype_of(*operand)?)?,
        };
        let aligned = broadcast_operand(context, encoder, &site, *operand, map, extents)?;
        inputs.push(node, aligned.name)?;
    }
    let operand_kind = kind_of(operands[0].0, context.dtype_of(operands[0].0)?)?;
    scalar_operation(
        node,
        body,
        inputs.as_slice(),
        (kind, operand_kind),
        extents,
        encoder,
    )
}

fn scalar_operation(
    node: NodeId,
    body: ScalarOp,
    inputs: &[Name],
    (kind, operand_kind): (Kind, Kind),
    dims: &[u64],
    encoder: &mut Encoder<'_>,
) -> Result<(), MilError> {
    if body == ScalarOp::Identity && kind != operand_kind {
        cast(encoder, &inputs[0], &Name::node(node.0), kind, dims);
        return Ok(());
    }
    if body == ScalarOp::Trunc {
        return trunc_operation(node, inputs, kind, dims, encoder);
    }
    let produced = match body {
        ScalarOp::Greater | ScalarOp::Equal => Kind::Bool,
        _ => kind,
    };
    let result = if produced == kind {
        Name::node(node.0)
    } else {
        Name::step(node.0, "b", 0)
    };
    if body.runs_only_in_exact_row() {
        return Err(not_emitted(
            node,
            "bitwise or bitcast body, mil names no such operator",
        ));
    }
    let operator = single_operator(node, scalar_form(body))?;
    let operation = begin_operation(encoder, operator);
    scalar_inputs(encoder, body, inputs);
    operation_output(encoder, &result, produced, dims);
    encoder.close(operation);
    if produced != kind {
        cast(encoder, &result, &Name::node(node.0), kind, dims);
    }
    Ok(())
}

/// The one operator a form names; a form of several the writer does not spell is refused, never cut to its first.
fn single_operator(node: NodeId, form: MilForm) -> Result<&'static str, MilError> {
    match form.operators() {
        [only] => Ok(*only),
        _ => Err(not_emitted(node, "composition of several mil operators")),
    }
}

/// `select(x > 0, floor(x), ceil(x))`: the four operators `scalar_form` names for `Trunc`, in the order of the census.
/// It never reads `sign`, which turns `-0.0` into `+0.0`; `ceil` keeps `-0.0` and NaN.
fn trunc_operation(
    node: NodeId,
    inputs: &[Name],
    kind: Kind,
    dims: &[u64],
    encoder: &mut Encoder<'_>,
) -> Result<(), MilError> {
    if matches!(kind, Kind::Bool | Kind::Int32) {
        return Err(not_emitted(node, "trunc over a whole-number element type"));
    }
    let [positive, floored, ceiled] = [0, 1, 2].map(|step| Name::step(node.0, "t", step));
    greater_than_zero(encoder, &inputs[0], &positive, dims);
    unary_operation(encoder, "floor", &inputs[0], &floored, (kind, dims));
    unary_operation(encoder, "ceil", &inputs[0], &ceiled, (kind, dims));
    let operation = begin_operation(encoder, "select");
    input_name(encoder, "cond", &positive);
    input_name(encoder, "a", &floored);
    input_name(encoder, "b", &ceiled);
    operation_output(encoder, &Name::node(node.0), kind, dims);
    encoder.close(operation);
    Ok(())
}

fn half_immediate(value: f32) -> Immediate<'static> {
    Immediate::Half(f16::from_f32(value))
}

fn greater_than_zero(encoder: &mut Encoder<'_>, source: &Name, target: &Name, dims: &[u64]) {
    let compare = begin_operation(encoder, "greater");
    input_name(encoder, "x", source);
    input_immediate(encoder, "y", half_immediate(0.0));
    operation_output(encoder, target, Kind::Bool, dims);
    encoder.close(compare);
}

fn unary_operation(
    encoder: &mut Encoder<'_>,
    operator: &str,
    source: &Name,
    target: &Name,
    (kind, dims): (Kind, &[u64]),
) {
    let operation = begin_operation(encoder, operator);
    input_name(encoder, "x", source);
    operation_output(encoder, target, kind, dims);
    encoder.close(operation);
}

fn scalar_inputs(encoder: &mut Encoder<'_>, body: ScalarOp, inputs: &[Name]) {
    let keys: &[&str] = match body {
        ScalarOp::Select => &["cond", "a", "b"],
        _ if body.arity() == 2 => &["x", "y"],
        _ => &["x"],
    };
    keys.iter()
        .zip(inputs)
        .for_each(|(key, name)| input_name(encoder, key, name));
    match body {
        ScalarOp::Negate => input_immediate(encoder, "y", half_immediate(-1.0)),
        ScalarOp::Reciprocal | ScalarOp::Logarithm => {
            input_immediate(encoder, "epsilon", half_immediate(0.0));
        }
        _ => {}
    }
}

fn reads_node(op: &Op, node: NodeId) -> bool {
    match op {
        Op::Elementwise { operands, .. } => operands.iter().any(|(operand, _)| *operand == node),
        Op::Reduce(reduce) => reduce.operand == node,
        Op::Input { .. } | Op::Iota { .. } | Op::Constant { .. } => false,
    }
}

fn absorbed_by_contraction(context: &Context<'_>, node: NodeId) -> bool {
    let is_product = matches!(
        context.program.get(node.0 as usize),
        Some(Op::Elementwise {
            body: ScalarOp::Multiply,
            ..
        })
    );
    let mut readers = context
        .program
        .iter()
        .enumerate()
        .skip(node.0 as usize + 1)
        .filter(|(_, op)| reads_node(op, node))
        .peekable();
    is_product
        && readers.peek().is_some()
        && readers.all(|(index, _)| context.contraction_of(NodeId(index as u32)).is_some())
}

fn reduction(
    context: &Context<'_>,
    node: NodeId,
    reduce: &Reduce,
    encoder: &mut Encoder<'_>,
) -> Result<(), MilError> {
    if reduce.keep == Keep::Scan || reduce.init == ReduceInit::FirstElement {
        return Err(not_emitted(node, "scan or argmax reduction"));
    }
    match context.contraction_of(node) {
        Some(contraction) => super::contraction::emit(context, node, &contraction, encoder),
        None => super::reduce::emit(context, node, reduce, encoder),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_operator_of_an_operator_form_and_of_negates_one_mul_composition_is_that_operator() {
        assert_eq!(
            single_operator(NodeId(0), MilForm::Operator("add")),
            Ok("add")
        );
        assert_eq!(
            single_operator(NodeId(0), MilForm::Composition(&["mul"])),
            Ok("mul")
        );
    }

    #[test]
    fn single_operator_of_an_unspelled_two_operator_composition_is_refused_naming_the_node() {
        let verdict = single_operator(NodeId(3), MilForm::Composition(&["floor", "ceil"]));

        assert!(
            matches!(
                verdict,
                Err(MilError::NotEmitted {
                    node: NodeId(3),
                    ..
                })
            ),
            "{verdict:?}"
        );
    }

    #[test]
    fn single_operator_of_an_empty_composition_is_refused_not_defaulted_to_identity() {
        let verdict = single_operator(NodeId(1), MilForm::Composition(&[]));

        assert!(
            matches!(verdict, Err(MilError::NotEmitted { .. })),
            "{verdict:?}"
        );
    }
}
