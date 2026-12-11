//! `BitShift`, `BitwiseNot`, `BitwiseAnd`, `BitwiseOr` and `BitwiseXor` lowered to the bitwise
//! [`ScalarOp`]s over the declared integer element. The width and signedness come from the
//! declared element's layout through [`declared_dtype`]; every node is built at that dtype, so
//! an integer row computes the op natively and the evaluator never emulates it. Operands are
//! read once through [`physical_read`] like [`super::pow`], then every node is built at that
//! iteration space.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_numeric::{DType, NumericFormat};
use proxima_tensor::{Extent, IndexMap, NodeId, Op, ScalarOp, append};

use super::{
    FoldState, LowerError, PhysicalRead, Value, attr_str, build_elementwise_dtype, declared_dtype,
    extra, identity_pattern, lookup, physical_read,
};
use crate::messages::NodeProto;

/// Whether `op_type` is one of the ONNX bitwise ops this module lowers.
pub(super) fn is_bitwise(op_type: &str) -> bool {
    matches!(
        op_type,
        "BitShift" | "BitwiseNot" | "BitwiseAnd" | "BitwiseOr" | "BitwiseXor"
    )
}

struct BitFrame {
    dtype: DType,
    shape: Vec<u64>,
    signed: bool,
}

/// The two-operand bitwise op a bit-for-bit lowering reads, one [`ScalarOp`] each.
#[derive(Clone, Copy)]
pub(super) enum BitCombine {
    And,
    Or,
    Xor,
}

impl BitCombine {
    fn body(self) -> ScalarOp {
        match self {
            Self::And => ScalarOp::And,
            Self::Or => ScalarOp::Or,
            Self::Xor => ScalarOp::Xor,
        }
    }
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
pub(super) fn lower_bitshift(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let value = lookup(values, node, 0)?.clone();
    let amount = lookup(values, node, 1)?.clone();
    let direction = attr_str(node, "direction").unwrap_or(b"");
    let body = match direction {
        b"LEFT" => ScalarOp::ShiftLeft,
        b"RIGHT" => ScalarOp::ShiftRight,
        other => {
            let named = String::from_utf8_lossy(other);
            let reason = format!("BitShift direction {named:?} must be LEFT or RIGHT");
            return Err(extra::reject(node, reason));
        }
    };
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
pub(super) fn lower_bitwise_not(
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

/// `BitwiseAnd`, `BitwiseOr` and `BitwiseXor`: one [`ScalarOp`] chosen by [`BitCombine`] over the
/// declared integer element; behind [`extra::require_exact_integer_operands`].
pub(super) fn lower_bitwise(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    (node, combine): (&NodeProto<'_>, BitCombine),
) -> Result<(), LowerError> {
    let lhs = lookup(values, node, 0)?.clone();
    let rhs = lookup(values, node, 1)?.clone();
    let mut frame = BitFrame::new(program, values, fold, (node, &lhs))?;
    let read = physical_read(node, &[&lhs, &rhs])?;
    frame.shape.clone_from(&read.extents);
    let left = frame.read(program, &read, (0, &lhs));
    let right = frame.read(program, &read, (1, &rhs));
    let combined = frame.apply(program, combine.body(), &[left, right]);
    extra::bind_value(values, node, read.output(combined));
    Ok(())
}
