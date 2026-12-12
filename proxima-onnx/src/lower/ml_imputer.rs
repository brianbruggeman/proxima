//! `Imputer` lowered through [`super::function::lower_body`] over ops that
//! already lower. The reference (`op_imputer.py:20-45`) picks the float list
//! when it has values and the int64 list otherwise, then per column replaces
//! each entry that is NaN (`IsNaN`, when the replaced value is NaN) or equal to
//! the replaced value (`Equal`) with `values[min(column, len - 1)]`: a `Where`
//! of that mask over a value list cast to `x`'s element type, which broadcasts
//! on the last axis (length C) or everywhere (length 1).
//!
//! `x` must be rank 2 and the list one value or one per column; anything else
//! is refused by name, as is an int64 value the constant path cannot hold
//! exactly.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::function::{BodyStep, lower_body};
use super::ml::scope_name;
use super::string_tensor::refuse;
use super::{FoldState, LowerError, Value, attr_float, attr_int, find_attr, lookup};
use crate::messages::NodeProto;

pub(super) const EXACT_LIMIT: i64 = 16_777_216;

enum Fill<'node> {
    Floats(&'node [ConstantLiteral]),
    Ints(&'node [i64]),
}

impl Fill<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Floats(values) => values.len(),
            Self::Ints(values) => values.len(),
        }
    }
}

fn fill_of<'node>(node: &'node NodeProto<'_>) -> Result<Fill<'node>, LowerError> {
    let floats = find_attr(node, "imputed_value_floats")
        .map_or(&[][..], |attribute| attribute.floats.as_slice());
    let ints = find_attr(node, "imputed_value_int64s")
        .map_or(&[][..], |attribute| attribute.ints.as_slice());
    match (floats.is_empty(), ints.is_empty()) {
        (false, _) => Ok(Fill::Floats(floats)),
        (true, false) => Ok(Fill::Ints(ints)),
        (true, true) => Err(refuse(
            node,
            String::from("neither imputed_value_floats nor imputed_value_int64s has values"),
        )),
    }
}

fn refuse_shape(node: &NodeProto<'_>, shape: &[u64], fill: &Fill<'_>) -> Result<(), LowerError> {
    let Some(columns) = shape.last().copied().filter(|_| shape.len() == 2) else {
        let reason = format!("input shape {shape:?} has rank {}, not 2", shape.len());
        return Err(refuse(node, reason));
    };
    let count = fill.len() as u64;
    if count != columns && count != 1 {
        let reason = format!("{count} imputed values, not 1 or the {columns} columns of {shape:?}");
        return Err(refuse(node, reason));
    }
    Ok(())
}

fn refuse_inexact(node: &NodeProto<'_>, fill: &Fill<'_>, replaced: i64) -> Result<(), LowerError> {
    let Fill::Ints(values) = fill else {
        return Ok(());
    };
    let beyond = values
        .iter()
        .chain([&replaced])
        .find(|value| value.abs() > EXACT_LIMIT);
    match beyond {
        Some(value) => {
            let reason = format!("int64 value {value} is beyond the exact limit {EXACT_LIMIT}");
            Err(refuse(node, reason))
        }
        None => Ok(()),
    }
}

pub(super) fn lower_imputer(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let fill = fill_of(node)?;
    let replaced = attr_int(node, "replaced_value_int64").unwrap_or_default();
    refuse_shape(node, &lookup(values, node, 0)?.shape, &fill)?;
    refuse_inexact(node, &fill, replaced)?;
    let body = imputer_steps(node, &fill, replaced);
    lower_body(program, values, fold, &body)
}

fn imputer_steps(node: &NodeProto<'_>, fill: &Fill<'_>, replaced: i64) -> Vec<BodyStep> {
    let input = node.input.first().copied().unwrap_or("");
    let output = node.output.first().copied().unwrap_or("");
    let (mut steps, by_nan) = constant_steps(node, fill, replaced);
    steps.extend(select_steps(node, input, output, by_nan));
    steps
}

fn constant_steps(node: &NodeProto<'_>, fill: &Fill<'_>, replaced: i64) -> (Vec<BodyStep>, bool) {
    let name = |local: &str| scope_name(node, "imputer", local);
    match fill {
        Fill::Floats(list) => {
            let target = attr_float(node, "replaced_value_float").unwrap_or_default();
            let steps = alloc::vec![
                BodyStep::floats_constant(&name("Values"), list),
                BodyStep::float_constant(&name("Replaced"), target),
            ];
            (steps, target.is_nan())
        }
        Fill::Ints(list) => {
            let steps = alloc::vec![
                BodyStep::ints_constant(&name("Values"), list),
                BodyStep::ints_constant(&name("Replaced"), &[replaced]),
            ];
            (steps, false)
        }
    }
}

fn select_steps(node: &NodeProto<'_>, input: &str, output: &str, by_nan: bool) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "imputer", local);
    let missing = if by_nan {
        BodyStep::new("IsNaN", &[input], &[&name("Missing")])
    } else {
        BodyStep::new(
            "Equal",
            &[input, &name("ReplacedLike")],
            &[&name("Missing")],
        )
    };
    alloc::vec![
        BodyStep::new(
            "CastLike",
            &[&name("Values"), input],
            &[&name("ValuesLike")]
        ),
        BodyStep::new(
            "CastLike",
            &[&name("Replaced"), input],
            &[&name("ReplacedLike")]
        ),
        missing,
        BodyStep::new(
            "Where",
            &[&name("Missing"), &name("ValuesLike"), input],
            &[output]
        ),
    ]
}
