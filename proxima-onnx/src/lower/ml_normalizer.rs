//! `Normalizer` lowered through [`super::function::lower_body`] over ops that
//! already lower. The reference (`op_normalizer.py:13-29`) divides each row by
//! `max(norm, 1e-30)`, where the norm is the row max of `abs(x)` (`MAX`), the
//! row sum of `abs(x)` (`L1`) or the root of the row sum of squares (`L2`): a
//! `ReduceMax` over `Abs`, a `ReduceL1` or a `ReduceL2` with `keepdims` 1 on
//! axis 1, then `Max` against the floor and `Div`.
//!
//! The floor is a single-width constant, so a wider `x` would round it; integer
//! `x` would need a cast whose target has no compliant source. Both are refused
//! by name, as is any `x` that is not rank 2 (the reference reduces axis 1 and
//! reshapes to `(N, -1)`).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::mem::size_of;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::function::{BodyStep, lower_body};
use super::ml::scope_name;
use super::string_tensor::refuse;
use super::{FoldState, LowerError, Value, declared_dtype, find_attr, lookup};
use crate::messages::NodeProto;

const NORM_FLOOR: ConstantLiteral = 1e-30;

#[derive(Clone, Copy)]
enum Norm {
    Max,
    L1,
    L2,
}

fn norm_of(node: &NodeProto<'_>) -> Result<Norm, LowerError> {
    let named = find_attr(node, "norm").map_or(&b"MAX"[..], |attribute| attribute.s);
    match named {
        b"MAX" => Ok(Norm::Max),
        b"L1" => Ok(Norm::L1),
        b"L2" => Ok(Norm::L2),
        other => {
            let shown = String::from_utf8_lossy(other);
            Err(refuse(
                node,
                format!("norm {shown:?} is not one of \"MAX\", \"L1\", \"L2\""),
            ))
        }
    }
}

fn refuse_input(
    program: &[Op],
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = node.input.first().copied().unwrap_or("");
    let shape = &lookup(values, node, 0)?.shape;
    if shape.len() != 2 {
        let reason = format!("input shape {shape:?} has rank {}, not 2", shape.len());
        return Err(refuse(node, reason));
    }
    let dtype = declared_dtype(program, values, fold, (node, input))?;
    if !dtype.is_float() {
        let reason =
            format!("input shape {shape:?} has element {dtype:?}, which is not fractional");
        return Err(refuse(node, reason));
    }
    if dtype.size_bytes() > size_of::<ConstantLiteral>() {
        let reason =
            format!("input shape {shape:?} has element {dtype:?}, wider than the 1e-30 floor");
        return Err(refuse(node, reason));
    }
    Ok(())
}

pub(super) fn lower_normalizer(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let norm = norm_of(node)?;
    refuse_input(program, values, fold, node)?;
    let mut body = norm_steps(node, norm);
    body.extend(divide_steps(node));
    lower_body(program, values, fold, &body)
}

fn norm_steps(node: &NodeProto<'_>, norm: Norm) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "normalizer", local);
    let input = node.input.first().copied().unwrap_or("");
    let reduced = &name("Norm");
    match norm {
        Norm::Max => alloc::vec![
            BodyStep::new("Abs", &[input], &[&name("Abs")]),
            reduce("ReduceMax", &name("Abs"), reduced),
        ],
        Norm::L1 => alloc::vec![reduce("ReduceL1", input, reduced)],
        Norm::L2 => alloc::vec![reduce("ReduceL2", input, reduced)],
    }
}

fn reduce(op_type: &'static str, source: &str, output: &str) -> BodyStep {
    BodyStep::new(op_type, &[source], &[output])
        .ints("axes", &[1])
        .int("keepdims", 1)
}

fn divide_steps(node: &NodeProto<'_>) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "normalizer", local);
    let input = node.input.first().copied().unwrap_or("");
    let output = node.output.first().copied().unwrap_or("");
    alloc::vec![
        BodyStep::float_constant(&name("Floor"), NORM_FLOOR),
        BodyStep::new("CastLike", &[&name("Floor"), input], &[&name("FloorLike")]),
        BodyStep::new(
            "Max",
            &[&name("Norm"), &name("FloorLike")],
            &[&name("Divisor")]
        ),
        BodyStep::new("Div", &[input, &name("Divisor")], &[output]),
    ]
}
