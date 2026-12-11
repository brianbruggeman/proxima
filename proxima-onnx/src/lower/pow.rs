//! `Pow` with a runtime exponent: `|x|^y = exp(y * ln|x|)` plus one
//! [`ScalarOp::Select`] for every C99 Annex F.9.4.4 row the exponential form
//! gets wrong (the table is in the ticket notes). Both operands are read once
//! through [`physical_read`] (the view-aware read every pointwise arm shares),
//! then every node is built at that iteration space with the identity
//! pattern; no new `Op` and no new [`ScalarOp`].

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_numeric::DType;
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{Extent, IndexMap, NodeId, Op, ScalarOp, append};

use super::{
    FoldState, LowerError, PhysicalRead, Value, build_elementwise_dtype, declared_dtype,
    dtype_or_error, exact_integer_limit, extra, identity_pattern, lookup, physical_read,
};
use crate::messages::NodeProto;

struct PowFrame {
    dtype: DType,
    shape: Vec<u64>,
}

/// Lowers `Pow` with a runtime exponent. A float base takes [`PowFrame::power`]. A base whose
/// declared type (`declared_dtype`, never the compute dtype) is an integer takes
/// [`PowFrame::integer_power`]: an exact square-and-multiply chain, because the reference is
/// `np.power(a, b).astype(a.dtype)` and an f32 `exp`/`ln` result such as 31.999998 cannot be
/// stored as an integer. A non-integral exponent on an integer base is refused (NaN, which the
/// integer store rejects), and so is a result at or past the compute dtype's exact-integer
/// limit (the limit itself included, since a true result past it can round onto it).
pub(super) fn lower_runtime_exponent(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let base = lookup(values, node, 0)?.clone();
    let exponent = lookup(values, node, 1)?.clone();
    let dtype = shared_dtype(program, node, &base, &exponent)?;
    let integer_base = match node.input.first() {
        Some(name) => !declared_dtype(program, values, fold, (node, name))?.is_float(),
        None => false,
    };
    let read = physical_read(node, &[&base, &exponent])?;
    let frame = PowFrame {
        dtype,
        shape: read.extents.clone(),
    };
    let base_node = frame.read(program, &read, 0, &base);
    let exponent_node = frame.read(program, &read, 1, &exponent);
    let id = if integer_base {
        frame.integer_power(program, node, base_node, exponent_node)?
    } else {
        frame.power(program, base_node, exponent_node)
    };
    extra::bind_value(values, node, read.output(id));
    Ok(())
}

// an operand of another element type waits for that type work; refusing keeps a mixed pair from lowering at the base type
fn shared_dtype(
    program: &[Op],
    node: &NodeProto<'_>,
    base: &Value,
    exponent: &Value,
) -> Result<DType, LowerError> {
    let base_dtype = dtype_or_error(program, base.node, node)?;
    if dtype_or_error(program, exponent.node, node)? == base_dtype {
        return Ok(base_dtype);
    }
    Err(LowerError::UnsupportedShape {
        name: node.name.to_string(),
        op_type: node.op_type.to_string(),
        reason: "Pow with a runtime exponent needs the base and exponent in one element type"
            .to_string(),
    })
}

impl PowFrame {
    fn read(
        &self,
        program: &mut Vec<Op>,
        physical: &PhysicalRead,
        index: usize,
        value: &Value,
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

    fn is_infinite(&self, program: &mut Vec<Op>, read: NodeId) -> NodeId {
        let magnitude = extra::absolute_of(program, read, self.shape.len());
        self.with_constant(
            program,
            ScalarOp::Equal,
            magnitude,
            ConstantLiteral::INFINITY,
        )
    }

    fn is_integer(&self, program: &mut Vec<Op>, exponent: NodeId) -> NodeId {
        let floor = self.apply(program, ScalarOp::Floor, &[exponent]);
        self.apply(program, ScalarOp::Equal, &[exponent, floor])
    }

    // infinity counts as even, so pow(-1, +-inf) and pow(-x, +-inf) take the even-parity sign
    fn is_odd_integer(&self, program: &mut Vec<Op>, exponent: NodeId) -> NodeId {
        let integer = self.is_integer(program, exponent);
        let halved = self.with_constant(program, ScalarOp::Multiply, exponent, 0.5);
        let floor = self.apply(program, ScalarOp::Floor, &[halved]);
        let doubled = self.with_constant(program, ScalarOp::Multiply, floor, 2.0);
        let even = self.apply(program, ScalarOp::Equal, &[doubled, exponent]);
        self.apply(program, ScalarOp::Greater, &[integer, even])
    }

    // x < 0 or x == -0: the reciprocal of -0 is -inf, the one place the sign bit shows
    fn has_sign_bit(&self, program: &mut Vec<Op>, base: NodeId) -> NodeId {
        let zero = self.constant(program, 0.0);
        let below = self.apply(program, ScalarOp::Greater, &[zero, base]);
        let reciprocal = self.apply(program, ScalarOp::Reciprocal, &[base]);
        let negative_zero = self.with_constant(
            program,
            ScalarOp::Equal,
            reciprocal,
            ConstantLiteral::NEG_INFINITY,
        );
        self.apply(program, ScalarOp::Maximum, &[below, negative_zero])
    }
}

impl PowFrame {
    // exponent bits are peeled `ilog2(limit)` times; an exponent the chain does not exhaust, or a negative one, takes `power`
    fn integer_power(
        &self,
        program: &mut Vec<Op>,
        node: &NodeProto<'_>,
        base: NodeId,
        exponent: NodeId,
    ) -> Result<NodeId, LowerError> {
        let limit = exact_integer_limit(self.dtype).ok_or_else(|| {
            let dtype = self.dtype;
            extra::reject(
                node,
                format!("integer Pow needs an exact-integer compute type, {dtype:?} has none"),
            )
        })?;
        let one = self.constant(program, 1.0);
        let mut state = (one, base, exponent);
        for _ in 0..limit.ilog2() {
            state = self.square_step(program, state, one);
        }
        let exhausted = self.with_constant(program, ScalarOp::Equal, state.2, 0.0);
        let fallback = self.power(program, base, exponent);
        let chosen = self.apply(program, ScalarOp::Select, &[exhausted, state.0, fallback]);
        let whole = self.apply(program, ScalarOp::Trunc, &[chosen]);
        let integral = self.is_integer(program, exponent);
        let nan = self.constant(program, ConstantLiteral::NAN);
        let defined = self.apply(program, ScalarOp::Select, &[integral, whole, nan]);
        let pattern = identity_pattern(self.shape.len());
        let cap = (limit - 1) as ConstantLiteral;
        Ok(extra::nan_beyond(program, (defined, pattern), cap))
    }

    fn square_step(
        &self,
        program: &mut Vec<Op>,
        (acc, power, rem): (NodeId, NodeId, NodeId),
        one: NodeId,
    ) -> (NodeId, NodeId, NodeId) {
        let halved = self.with_constant(program, ScalarOp::Multiply, rem, 0.5);
        let next = self.apply(program, ScalarOp::Floor, &[halved]);
        let doubled = self.with_constant(program, ScalarOp::Multiply, next, 2.0);
        let bit = self.apply(program, ScalarOp::Subtract, &[rem, doubled]);
        let picked = self.apply(program, ScalarOp::Select, &[bit, power, one]);
        let product = self.apply(program, ScalarOp::Multiply, &[acc, picked]);
        let squared = self.apply(program, ScalarOp::Multiply, &[power, power]);
        (product, squared, next)
    }

    fn power(&self, program: &mut Vec<Op>, base: NodeId, exponent: NodeId) -> NodeId {
        let magnitude = self.magnitude(program, base, exponent);
        let signed = self.odd_power_of_negative(program, magnitude, base, exponent);
        let defined = self.nan_for_negative_base_non_integer(program, signed, base, exponent);
        let unit = self.one_for_unit_base(program, defined, base);
        let infinite = self.one_for_minus_one_infinite_exponent(program, unit, base, exponent);
        self.one_for_zero_exponent(program, infinite, exponent)
    }

    fn magnitude(&self, program: &mut Vec<Op>, base: NodeId, exponent: NodeId) -> NodeId {
        let absolute = extra::absolute_of(program, base, self.shape.len());
        let logarithm = self.apply(program, ScalarOp::Logarithm, &[absolute]);
        let scaled = self.apply(program, ScalarOp::Multiply, &[exponent, logarithm]);
        self.apply(program, ScalarOp::Exponential, &[scaled])
    }

    // pow(x, y) is negative where the base has its sign bit set and y is an odd integer, including pow(-0, odd) = -0 and pow(-inf, odd) = -inf
    fn odd_power_of_negative(
        &self,
        program: &mut Vec<Op>,
        magnitude: NodeId,
        base: NodeId,
        exponent: NodeId,
    ) -> NodeId {
        let signed = self.has_sign_bit(program, base);
        let odd = self.is_odd_integer(program, exponent);
        let flip = self.apply(program, ScalarOp::Multiply, &[signed, odd]);
        let negated = self.apply(program, ScalarOp::Negate, &[magnitude]);
        self.apply(program, ScalarOp::Select, &[flip, negated, magnitude])
    }

    // pow(finite x < 0, finite non-integer y) = NaN; -inf is excluded because pow(-inf, y) is +-inf or +-0 for every non-NaN y
    fn nan_for_negative_base_non_integer(
        &self,
        program: &mut Vec<Op>,
        value: NodeId,
        base: NodeId,
        exponent: NodeId,
    ) -> NodeId {
        let zero = self.constant(program, 0.0);
        let below = self.apply(program, ScalarOp::Greater, &[zero, base]);
        let integer = self.is_integer(program, exponent);
        let fractional = self.with_constant(program, ScalarOp::Equal, integer, 0.0);
        let difference = self.apply(program, ScalarOp::Subtract, &[base, base]);
        let finite = self.with_constant(program, ScalarOp::Equal, difference, 0.0);
        let partial = self.apply(program, ScalarOp::Multiply, &[below, fractional]);
        let undefined = self.apply(program, ScalarOp::Multiply, &[partial, finite]);
        let nan = self.constant(program, ConstantLiteral::NAN);
        self.apply(program, ScalarOp::Select, &[undefined, nan, value])
    }

    // pow(+1, y) = 1 for every y including NaN and +-inf, where exp(y * ln 1) is NaN
    fn one_for_unit_base(&self, program: &mut Vec<Op>, value: NodeId, base: NodeId) -> NodeId {
        let one = self.constant(program, 1.0);
        let unit = self.apply(program, ScalarOp::Equal, &[base, one]);
        self.apply(program, ScalarOp::Select, &[unit, one, value])
    }

    // pow(-1, +-inf) = 1, where exp(+-inf * ln 1) is NaN
    fn one_for_minus_one_infinite_exponent(
        &self,
        program: &mut Vec<Op>,
        value: NodeId,
        base: NodeId,
        exponent: NodeId,
    ) -> NodeId {
        let minus_one = self.with_constant(program, ScalarOp::Equal, base, -1.0);
        let infinite = self.is_infinite(program, exponent);
        let both = self.apply(program, ScalarOp::Multiply, &[minus_one, infinite]);
        let one = self.constant(program, 1.0);
        self.apply(program, ScalarOp::Select, &[both, one, value])
    }

    // pow(x, +-0) = 1 for every x including NaN, +-0 and +-inf, where y * ln|x| is NaN
    fn one_for_zero_exponent(
        &self,
        program: &mut Vec<Op>,
        value: NodeId,
        exponent: NodeId,
    ) -> NodeId {
        let one = self.constant(program, 1.0);
        let is_zero = self.with_constant(program, ScalarOp::Equal, exponent, 0.0);
        self.apply(program, ScalarOp::Select, &[is_zero, one, value])
    }
}
