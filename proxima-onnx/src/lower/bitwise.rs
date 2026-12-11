//! `BitShift` lowered from exact integer arithmetic over the existing [`ScalarOp`]s: a right shift
//! is `floor(x / 2^y)`, a left shift `x * 2^y mod 2^bits`, and `2^y` is a product of one
//! [`ScalarOp::Select`] per bit of `y`. The width and signedness are read from the declared
//! element's layout through [`declared_dtype`]; no `Op` and no [`ScalarOp`] is new. Operands are
//! read once through [`physical_read`] like [`super::pow`], then every node is built at that
//! iteration space.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_numeric::{DType, NumericFormat};
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{Extent, IndexMap, NodeId, Op, ScalarOp, append};

use super::{
    FoldState, LowerError, PhysicalRead, Value, attr_str, build_elementwise_dtype, declared_dtype,
    dtype_or_error, extra, identity_pattern, lookup, physical_read,
};
use crate::messages::NodeProto;

struct BitFrame {
    dtype: DType,
    shape: Vec<u64>,
    width: u32,
    signed: bool,
}

fn power_of_two(exponent: u32) -> ConstantLiteral {
    (0..exponent).fold(1.0, |product, _| product * 2.0)
}

/// The per-bit rule a two-operand bitwise op shares one bit loop through, over bits `a` and `b`
/// that are each 0 or 1: `And` is `ab`, `Or` is `a + b - ab`, `Xor` is `a + b - 2ab`.
#[derive(Clone, Copy)]
pub(super) enum BitCombine {
    And,
    Or,
    Xor,
}

impl BitCombine {
    fn apply(
        self,
        frame: &BitFrame,
        program: &mut Vec<Op>,
        (left, right): (NodeId, NodeId),
    ) -> NodeId {
        let both = frame.apply(program, ScalarOp::Multiply, &[left, right]);
        if matches!(self, Self::And) {
            return both;
        }
        let either = frame.apply(program, ScalarOp::Add, &[left, right]);
        let once = frame.apply(program, ScalarOp::Subtract, &[either, both]);
        match self {
            Self::Xor => frame.apply(program, ScalarOp::Subtract, &[once, both]),
            _ => once,
        }
    }
}

impl BitFrame {
    // the layout of the declared element type, never the compute dtype an integer is stored in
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
            dtype: dtype_or_error(program, value.node, node)?,
            shape: Vec::new(),
            width: u32::from(layout.width()),
            signed: layout.is_signed_integer(),
        })
    }

    fn read(
        &self,
        program: &mut Vec<Op>,
        physical: &PhysicalRead,
        (index, value): (usize, &Value),
    ) -> NodeId {
        let pattern = physical.patterns[index].clone();
        let ones = self.constant(program, 1.0);
        let pin = IndexMap::Affine(identity_pattern(self.shape.len()));
        let operands = alloc::vec![(value.node, IndexMap::Affine(pattern)), (ones, pin)];
        build_elementwise_dtype(program, self.dtype, ScalarOp::Multiply, operands)
    }

    fn constant(&self, program: &mut Vec<Op>, value: ConstantLiteral) -> NodeId {
        let shape = self
            .shape
            .iter()
            .map(|&extent| Extent::Static(extent as u32))
            .collect();
        let dtype = self.dtype;
        append(
            program,
            Op::Constant {
                dtype,
                shape,
                value,
            },
        )
    }

    fn apply(&self, program: &mut Vec<Op>, body: ScalarOp, reads: &[NodeId]) -> NodeId {
        let rank = self.shape.len();
        let operands = reads
            .iter()
            .map(|&node| (node, IndexMap::Affine(identity_pattern(rank))))
            .collect();
        build_elementwise_dtype(program, self.dtype, body, operands)
    }

    fn with_constant(
        &self,
        program: &mut Vec<Op>,
        body: ScalarOp,
        read: NodeId,
        literal: ConstantLiteral,
    ) -> NodeId {
        let constant = self.constant(program, literal);
        self.apply(program, body, &[read, constant])
    }

    // bit `position` of a non-negative integer: floor(x / 2^k) - 2 * floor(floor(x / 2^k) / 2)
    fn bit(&self, program: &mut Vec<Op>, code: NodeId, position: u32) -> NodeId {
        let scaled = match position {
            0 => code,
            _ => self.with_constant(
                program,
                ScalarOp::Multiply,
                code,
                1.0 / power_of_two(position),
            ),
        };
        let whole = self.apply(program, ScalarOp::Floor, &[scaled]);
        let halved = self.with_constant(program, ScalarOp::Multiply, whole, 0.5);
        let floor = self.apply(program, ScalarOp::Floor, &[halved]);
        let doubled = self.with_constant(program, ScalarOp::Multiply, floor, 2.0);
        self.apply(program, ScalarOp::Subtract, &[whole, doubled])
    }

    // 2^amount as the product over the bits of `amount` of (bit ? 2^(2^position) : 1)
    fn power_of_two_of(&self, program: &mut Vec<Op>, amount: NodeId) -> NodeId {
        let one = self.constant(program, 1.0);
        let mut product = one;
        for position in 0..self.width.ilog2() {
            let bit = self.bit(program, amount, position);
            let step = self.constant(program, power_of_two(2u32.pow(position)));
            let picked = self.apply(program, ScalarOp::Select, &[bit, step, one]);
            product = self.apply(program, ScalarOp::Multiply, &[product, picked]);
        }
        product
    }

    fn shift_right(&self, program: &mut Vec<Op>, value: NodeId, factor: NodeId) -> NodeId {
        let quotient = self.apply(program, ScalarOp::Divide, &[value, factor]);
        self.apply(program, ScalarOp::Floor, &[quotient])
    }

    // every bit flipped: (2^width - 1) - x unsigned, -x - 1 in two's complement
    fn complement(&self, program: &mut Vec<Op>, value: NodeId) -> NodeId {
        let addend = match self.signed {
            true => -1.0,
            false => power_of_two(self.width) - 1.0,
        };
        let negated = self.apply(program, ScalarOp::Negate, &[value]);
        self.with_constant(program, ScalarOp::Add, negated, addend)
    }

    // a signed value maps to its two's-complement code, x + 2^width when negative
    fn code(&self, program: &mut Vec<Op>, value: NodeId) -> NodeId {
        if !self.signed {
            return value;
        }
        let zero = self.constant(program, 0.0);
        let below = self.apply(program, ScalarOp::Greater, &[zero, value]);
        let wrapped = self.with_constant(program, ScalarOp::Add, value, power_of_two(self.width));
        self.apply(program, ScalarOp::Select, &[below, wrapped, value])
    }

    // the inverse of `code`: a code at or above 2^(width - 1) is negative
    fn decode(&self, program: &mut Vec<Op>, code: NodeId) -> NodeId {
        if !self.signed {
            return code;
        }
        let top = power_of_two(self.width - 1) - 1.0;
        let high = self.with_constant(program, ScalarOp::Greater, code, top);
        let wrapped =
            self.with_constant(program, ScalarOp::Subtract, code, power_of_two(self.width));
        self.apply(program, ScalarOp::Select, &[high, wrapped, code])
    }

    // the sum over every bit position of combine(bit_a, bit_b) * 2^position
    fn combine_bits(
        &self,
        program: &mut Vec<Op>,
        combine: BitCombine,
        (lhs, rhs): (NodeId, NodeId),
    ) -> NodeId {
        let mut sum = None;
        for position in 0..self.width {
            let left = self.bit(program, lhs, position);
            let right = self.bit(program, rhs, position);
            let combined = combine.apply(self, program, (left, right));
            let weighted = self.with_constant(
                program,
                ScalarOp::Multiply,
                combined,
                power_of_two(position),
            );
            sum = Some(match sum {
                Some(total) => self.apply(program, ScalarOp::Add, &[total, weighted]),
                None => weighted,
            });
        }
        sum.unwrap_or_else(|| self.constant(program, 0.0))
    }

    // the product modulo 2^width, so the bits shifted past the top are dropped
    fn shift_left(&self, program: &mut Vec<Op>, value: NodeId, factor: NodeId) -> NodeId {
        let product = self.apply(program, ScalarOp::Multiply, &[value, factor]);
        let modulus = power_of_two(self.width);
        let wraps = self.with_constant(program, ScalarOp::Divide, product, modulus);
        let whole = self.apply(program, ScalarOp::Floor, &[wraps]);
        let dropped = self.with_constant(program, ScalarOp::Multiply, whole, modulus);
        self.apply(program, ScalarOp::Subtract, &[product, dropped])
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
    let left = match direction {
        b"LEFT" => true,
        b"RIGHT" => false,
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
    let factor = frame.power_of_two_of(program, count);
    let id = match left {
        true => frame.shift_left(program, shifted, factor),
        false => frame.shift_right(program, shifted, factor),
    };
    extra::bind_value(values, node, read.output(id));
    Ok(())
}

/// `BitwiseNot(X)`: the complement of every bit of the declared element's width, behind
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
    let id = frame.complement(program, operand);
    extra::bind_value(values, node, read.output(id));
    Ok(())
}

/// `BitwiseAnd`, `BitwiseOr` and `BitwiseXor`: one bit loop over the declared element's width,
/// parameterized by [`BitCombine`], with a signed operand mapped to its two's-complement code
/// before the loop and back after it; behind [`extra::require_exact_integer_operands`].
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
    let codes = (frame.code(program, left), frame.code(program, right));
    let summed = frame.combine_bits(program, combine, codes);
    let id = frame.decode(program, summed);
    extra::bind_value(values, node, read.output(id));
    Ok(())
}
