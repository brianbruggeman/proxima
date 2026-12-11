//! `BitShift`, `BitwiseNot`, `BitwiseAnd`, `BitwiseOr` and `BitwiseXor` lowered to the bitwise
//! [`ScalarOp`]s over the declared integer element. The width and signedness come from the
//! declared element's layout through [`declared_dtype`]; every node is built at that dtype, so
//! an integer row computes the op natively and the evaluator never emulates it. Operands are
//! read once through [`physical_read`] like [`super::pow`], then every node is built at that
//! iteration space.
//!
//! [`exact_row_body`] is the one map from an ONNX op type to the [`ScalarOp`] that runs only in an
//! exact element row ([`ScalarOp::runs_only_in_exact_row`]): the bitwise ops here and `BitCast`,
//! whose lowering is [`super::bitcast`]. [`lower_exact_row`] dispatches on it.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_numeric::{DType, NumericFormat};
use proxima_tensor::{Extent, IndexMap, NodeId, Op, ScalarOp, append};

use super::{
    FoldState, LowerError, PhysicalRead, Value, attr_str, bitcast, build_elementwise_dtype,
    declared_dtype, extra, identity_pattern, lookup, physical_read,
};
use crate::messages::NodeProto;

/// The one op_type to [`ScalarOp`] mapping of the bodies that run only in an exact element row
/// ([`ScalarOp::runs_only_in_exact_row`]). Both [`lower_exact_row`] and [`feeds_exact_row`] read
/// it; `direction` is `BitShift`'s attribute, and a direction other than `LEFT` or `RIGHT` has no
/// body.
pub(super) fn exact_row_body(op_type: &str, direction: Option<&[u8]>) -> Option<ScalarOp> {
    match (op_type, direction) {
        ("BitwiseAnd", _) => Some(ScalarOp::And),
        ("BitwiseOr", _) => Some(ScalarOp::Or),
        ("BitwiseXor", _) => Some(ScalarOp::Xor),
        ("BitwiseNot", _) => Some(ScalarOp::Not),
        ("BitShift", Some(b"LEFT")) => Some(ScalarOp::ShiftLeft),
        ("BitShift", Some(b"RIGHT")) => Some(ScalarOp::ShiftRight),
        ("BitCast", _) => Some(ScalarOp::BitCast),
        _ => None,
    }
}

/// Whether `node` lowers to a body that runs only in an exact row, so an input it reads is bound
/// at its declared element and fed exactly.
pub(super) fn feeds_exact_row(node: &NodeProto<'_>) -> bool {
    exact_row_body(node.op_type, attr_str(node, "direction"))
        .is_some_and(ScalarOp::runs_only_in_exact_row)
}

struct BitFrame {
    dtype: DType,
    shape: Vec<u64>,
    signed: bool,
}

impl BitFrame {
    // the layout of the declared element type, never the compute dtype an integer is fed in
    fn new(
        program: &[Op],
        values: &BTreeMap<String, Value>,
        fold: &FoldState,
        (node, value): (&NodeProto<'_>, &Value),
    ) -> Result<Self, LowerError> {
        let name = node.input.first().copied().unwrap_or("");
        let declared = declared_dtype(program, values, fold, (node, name))?;
        let op_type = node.op_type;
        let Some(NumericFormat::Scalar(layout)) = declared.format() else {
            return Err(extra::reject(
                node,
                format!("{op_type} needs a scalar element type"),
            ));
        };
        if !layout.is_integer() {
            let reason =
                format!("{op_type} needs an integer element type, {declared:?} is not one");
            return Err(extra::reject(node, reason));
        }
        extra::require_exact_integer_operands(program, fold, node, value)?;
        Ok(Self {
            dtype: declared,
            shape: Vec::new(),
            signed: layout.is_signed_integer(),
        })
    }

    // the operand re-addressed to the shared iteration space and retagged to the declared integer;
    // the one-valued constant pins every extent a broadcast operand leaves open
    fn read(
        &self,
        program: &mut Vec<Op>,
        physical: &PhysicalRead,
        (index, value): (usize, &Value),
    ) -> NodeId {
        let pattern = physical.patterns[index].clone();
        let shape = self
            .shape
            .iter()
            .map(|&extent| Extent::Static(extent as u32))
            .collect();
        let dtype = self.dtype;
        let ones = append(
            program,
            Op::Constant {
                dtype,
                shape,
                value: 1.0,
            },
        );
        let pin = IndexMap::Affine(identity_pattern(self.shape.len()));
        let operands = alloc::vec![(value.node, IndexMap::Affine(pattern)), (ones, pin)];
        build_elementwise_dtype(program, self.dtype, ScalarOp::Multiply, operands)
    }

    fn apply(&self, program: &mut Vec<Op>, body: ScalarOp, reads: &[NodeId]) -> NodeId {
        let rank = self.shape.len();
        let operands = reads
            .iter()
            .map(|&node| (node, IndexMap::Affine(identity_pattern(rank))))
            .collect();
        build_elementwise_dtype(program, self.dtype, body, operands)
    }
}

/// `BitShift(X, Y; direction)`: unsigned integers only, behind
/// [`extra::require_exact_integer_operands`]; a direction other than `LEFT` or `RIGHT` is refused.
fn lower_bitshift(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    (node, body): (&NodeProto<'_>, ScalarOp),
) -> Result<(), LowerError> {
    let value = lookup(values, node, 0)?.clone();
    let amount = lookup(values, node, 1)?.clone();
    let mut frame = BitFrame::new(program, values, fold, (node, &value))?;
    if frame.signed {
        return Err(extra::reject(
            node,
            "BitShift needs an unsigned element type".into(),
        ));
    }
    let read = physical_read(node, &[&value, &amount])?;
    frame.shape.clone_from(&read.extents);
    let shifted = frame.read(program, &read, (0, &value));
    let count = frame.read(program, &read, (1, &amount));
    let shifted_node = frame.apply(program, body, &[shifted, count]);
    extra::bind_value(values, node, read.output(shifted_node));
    Ok(())
}

/// `BitwiseNot(X)`: one [`ScalarOp::Not`] over the declared integer element, behind
/// [`extra::require_exact_integer_operands`].
fn lower_bitwise_not(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let value = lookup(values, node, 0)?.clone();
    let mut frame = BitFrame::new(program, values, fold, (node, &value))?;
    let read = physical_read(node, &[&value])?;
    frame.shape.clone_from(&read.extents);
    let operand = frame.read(program, &read, (0, &value));
    let complement = frame.apply(program, ScalarOp::Not, &[operand]);
    extra::bind_value(values, node, read.output(complement));
    Ok(())
}

/// `BitwiseAnd`, `BitwiseOr` and `BitwiseXor`: the one [`ScalarOp`] [`exact_row_body`] names over
/// the declared integer element; behind [`extra::require_exact_integer_operands`].
fn lower_bitwise(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    (node, body): (&NodeProto<'_>, ScalarOp),
) -> Result<(), LowerError> {
    let lhs = lookup(values, node, 0)?.clone();
    let rhs = lookup(values, node, 1)?.clone();
    let mut frame = BitFrame::new(program, values, fold, (node, &lhs))?;
    let read = physical_read(node, &[&lhs, &rhs])?;
    frame.shape.clone_from(&read.extents);
    let left = frame.read(program, &read, (0, &lhs));
    let right = frame.read(program, &read, (1, &rhs));
    let combined = frame.apply(program, body, &[left, right]);
    extra::bind_value(values, node, read.output(combined));
    Ok(())
}

/// Lowers `BitShift`, `BitwiseNot`, `BitwiseAnd`, `BitwiseOr`, `BitwiseXor` and `BitCast`: the
/// body comes from [`exact_row_body`], the same mapping [`feeds_exact_row`] reads, and each body
/// goes to its lowering. A `BitShift` direction other than `LEFT` or `RIGHT` is refused.
pub(super) fn lower_exact_row(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let direction = attr_str(node, "direction");
    let Some(body) = exact_row_body(node.op_type, direction) else {
        let named = String::from_utf8_lossy(direction.unwrap_or(b""));
        let reason = format!("{} direction {named:?} must be LEFT or RIGHT", node.op_type);
        return Err(extra::reject(node, reason));
    };
    let lowered = (node, body);
    match body {
        ScalarOp::ShiftLeft | ScalarOp::ShiftRight => {
            lower_bitshift(program, values, fold, lowered)
        }
        ScalarOp::Not => lower_bitwise_not(program, values, fold, node),
        ScalarOp::BitCast => bitcast::lower_bitcast(program, values, fold, node),
        _ => lower_bitwise(program, values, fold, lowered),
    }
}
