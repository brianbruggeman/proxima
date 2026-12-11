//! `BitCast(X; to)` lowered to one [`ScalarOp::BitCast`] node at the element `to` names. The
//! operand is read once through [`physical_read`] like [`super::bitwise`] and is never retagged
//! or multiplied: a reinterpretation reads the operand's own bytes, so a value that passes
//! through a multiply could change a NaN payload. The two element widths are checked at bind.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::{IndexMap, Op, ScalarOp};

use super::{
    FoldState, LowerError, Value, attr_int, build_elementwise_dtype, element_dtype, extra, lookup,
    physical_read,
};
use crate::messages::NodeProto;

/// `BitCast(X; to)`: the operand's bytes read as the format `to` names, resolved through the
/// lowering's element map ([`element_dtype`]); an element with no format is refused naming its id.
pub(super) fn lower_bitcast(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    _fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let value = lookup(values, node, 0)?.clone();
    let Some(target) = attr_int(node, "to") else {
        return Err(extra::reject(node, "BitCast needs a `to` attribute".into()));
    };
    let target = i32::try_from(target)
        .map_err(|_| extra::reject(node, "BitCast `to` is not an element type id".into()))?;
    let dtype = element_dtype(target)?;
    let read = physical_read(node, &[&value])?;
    let pattern = IndexMap::Affine(read.patterns[0].clone());
    let operands = alloc::vec![(value.node, pattern)];
    let reinterpreted = build_elementwise_dtype(program, dtype, ScalarOp::BitCast, operands);
    extra::bind_value(values, node, read.output(reinterpreted));
    Ok(())
}
