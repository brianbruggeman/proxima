//! `MatMulInteger(A, B, a_zero_point?, b_zero_point?)` (opset 10) as its function
//! body over [`super::function::lower_body`]: each operand cast to the compute
//! float and less its zero point (`A`'s per row when it is a vector), a `MatMul`,
//! and a cast to int32, as `op_matmul_integer.py` computes `A32 @ B32`. The sum is
//! exact only while its bound stays inside what the compute float stores, so the
//! bound is decided here from shapes and dtypes and a larger one is refused; the
//! base keeps an integer node's words in the compute float, so the sum is never
//! widened through it.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::extra::reject;
use super::function::{BodyStep, lower_body};
use super::{
    FoldState, LowerError, Value, declared_dtype, element_format, exact_integer_limit,
    lookup_by_name, optional_input,
};
use crate::messages::NodeProto;

pub(super) const COMPUTE_ELEMENT_ID: i64 = 1;
pub(super) const OUTPUT_ELEMENT_ID: i64 = 6;
const EIGHT_BIT_SPAN: u64 = 255;

/// `MatMulInteger` into its int32 output.
pub(super) fn lower_matmul_integer(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    for index in [0, 1] {
        require_eight_bit(program, values, fold, (node, index))?;
    }
    let terms = lookup_by_name(
        values,
        node.input.first().copied().unwrap_or(""),
        node.op_type,
        node.name,
    )?
    .shape
    .last()
    .copied();
    require_exact_sum(node, terms)?;
    let scope = node.output.first().copied().unwrap_or(node.name);
    let output = node.output.first().copied().unwrap_or("");
    let mut steps = shifted_operand(values, node, scope, (Role::Left, 0, 2))?;
    steps.extend(shifted_operand(values, node, scope, (Role::Right, 1, 3))?);
    let (left, right) = (Role::Left.shifted(scope), Role::Right.shifted(scope));
    let product = format!("{scope}/Product");
    steps.push(BodyStep::new("MatMul", &[&left, &right], &[&product]));
    steps.push(BodyStep::new("Cast", &[&product], &[output]).int("to", OUTPUT_ELEMENT_ID));
    lower_body(program, values, fold, &steps)
}

// each term is at most span * span for 8-bit operands, summed over the contracted extent; the
// bound is a shape fact, never read from data
pub(super) fn require_exact_sum(
    node: &NodeProto<'_>,
    terms: Option<u64>,
) -> Result<(), LowerError> {
    require_exact_sum_with(node, terms, 0)
}

// `extra` is a further addend to the sum, such as the largest magnitude of a bias
pub(super) fn require_exact_sum_with(
    node: &NodeProto<'_>,
    terms: Option<u64>,
    extra: u64,
) -> Result<(), LowerError> {
    let bound = terms
        .and_then(|count| count.checked_mul(EIGHT_BIT_SPAN * EIGHT_BIT_SPAN))
        .and_then(|sum| sum.checked_add(extra));
    let compute = element_format(COMPUTE_ELEMENT_ID as i32)?
        .to_dtype()
        .ok_or(LowerError::UnknownElementType {
            data_type: COMPUTE_ELEMENT_ID as i32,
        })?;
    let limit = exact_integer_limit(compute).unwrap_or(0);
    match bound {
        Some(sum) if sum <= limit => Ok(()),
        _ => Err(reject(
            node,
            format!(
                "{} contracts {terms:?} terms and sums up to {bound:?} past the {limit} the compute type {compute:?} stores exactly",
                node.op_type
            ),
        )),
    }
}

/// Which side of the product an operand is; the left one's vector zero point is per row.
#[derive(Clone, Copy)]
pub(super) enum Role {
    Left,
    Right,
}

impl Role {
    fn label(self) -> &'static str {
        match self {
            Self::Left => "Left",
            Self::Right => "Right",
        }
    }

    pub(super) fn shifted(self, scope: &str) -> String {
        format!("{scope}/Shifted{}", self.label())
    }
}

/// An operand that is not an 8-bit integer is refused by name.
pub(super) fn require_eight_bit(
    program: &[Op],
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    (node, index): (&NodeProto<'_>, usize),
) -> Result<(), LowerError> {
    let name = node.input.get(index).copied().unwrap_or("");
    let dtype = declared_dtype(program, values, fold, (node, name))?;
    let narrow = exact_integer_limit(dtype).is_some_and(|limit| limit <= 2 * (EIGHT_BIT_SPAN + 1));
    if dtype.is_integer() && narrow {
        return Ok(());
    }
    let reason = format!(
        "{} operand {name:?} is {dtype:?}, not an 8-bit integer",
        node.op_type
    );
    Err(reject(node, reason))
}

/// The steps that bind `operand` cast to int32, less its zero point when one is
/// given, to [`Role::shifted`].
pub(super) fn shifted_operand(
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    scope: &str,
    (role, operand, zero_index): (Role, usize, usize),
) -> Result<Vec<BodyStep>, LowerError> {
    let label = role.label();
    let wide = format!("{scope}/{label}Cast");
    let operand = node.input.get(operand).copied().unwrap_or("");
    let shifted = role.shifted(scope);
    let mut steps =
        alloc::vec![BodyStep::new("Cast", &[operand], &[&wide]).int("to", COMPUTE_ELEMENT_ID)];
    let Some(point) = optional_input(node, zero_index) else {
        steps.push(BodyStep::new("Identity", &[&wide], &[&shifted]));
        return Ok(steps);
    };
    let point_cast = format!("{scope}/{label}ZeroPointCast");
    steps.push(BodyStep::new("Cast", &[point], &[&point_cast]).int("to", COMPUTE_ELEMENT_ID));
    let subtrahend =
        per_row_zero_point(values, node, scope, (role, point, &point_cast), &mut steps)?;
    steps.push(BodyStep::new("Sub", &[&wide, &subtrahend], &[&shifted]));
    Ok(steps)
}

// a vector zero point of the left operand is one per row, so it becomes a column
fn per_row_zero_point(
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    scope: &str,
    (role, point, point_cast): (Role, &str, &str),
    steps: &mut Vec<BodyStep>,
) -> Result<String, LowerError> {
    let zero_point = lookup_by_name(values, point, node.op_type, node.name)?;
    let rows = match (role, zero_point.shape.as_slice()) {
        (Role::Left, &[rows]) if rows > 1 => rows,
        _ => return Ok(String::from(point_cast)),
    };
    let (shape_name, column) = (
        format!("{scope}/LeftZeroPointShape"),
        format!("{scope}/LeftZeroPointColumn"),
    );
    steps.push(BodyStep::ints_constant(&shape_name, &[rows as i64, 1]));
    steps.push(BodyStep::new(
        "Reshape",
        &[point_cast, &shape_name],
        &[&column],
    ));
    Ok(column)
}
