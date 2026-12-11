//! The frame around the passes: numpy's `n=` crop or zero-pad of the signal axis. Real signals
//! stay on the matrix lowering: the conformance rows `test_dft` and `test_dft_rfft` carry words
//! a complex transform of a zero imaginary part does not produce (numpy's real plan, pocketfft's
//! `rfftp`, is the unported part).

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{AxisIndex, AxisTerm, Extent, Op, ScalarOp};

use super::dft::DftSpec;
use super::dft_blue::bluestein;
use super::dft_pass::{Stage, pattern, plain_axis};
use super::dft_plan::{self, Engine};
use super::dft_twiddle::table_codec;
use super::{
    FoldState, LowerError, Value, bind_output, build_elementwise, concat_pair, dtype_or_error,
    lookup_materialized, plain_value,
};
use crate::messages::NodeProto;

/// The complex transform through pocketfft's packed plan when the node's shape is covered;
/// `false` leaves the node to the matrix lowering.
pub(super) fn lower_complex(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    spec: &DftSpec<'_>,
) -> Result<bool, LowerError> {
    if !covered(spec) {
        return Ok(false);
    }
    let length = spec.length as usize;
    let factors = dft_plan::factorize(length);
    let input = lookup_materialized(program, values, node, 0)?;
    let dtype = dtype_or_error(program, input.node, node)?;
    let codec = table_codec(node, dtype)?;
    let axis = spec.axis;
    let mut stage = Stage {
        program,
        fold,
        node,
        codec,
        dtype,
        forward: !spec.inverse,
        scope: spec.output.to_string(),
        pre: spec.shape[..axis].to_vec(),
        post: spec.shape[axis + 1..spec.shape.len() - 1].to_vec(),
        factors,
        fct: spec.inverse.then(|| 1.0 / length as ConstantLiteral),
    };
    let sized = stage.resize(&input, axis, spec.length)?;
    let output = match dft_plan::engine(length) {
        Engine::Packed => stage.transform(&sized)?,
        Engine::Bluestein => bluestein(&mut stage, &sized, (axis, length))?,
    };
    bind_output(values, node, 0, output.node, output.shape);
    Ok(true)
}

fn covered(spec: &DftSpec<'_>) -> bool {
    spec.shape.last() == Some(&2) && !spec.onesided
}

impl Stage<'_, '_> {
    /// `value` cropped to its first `length` entries along `axis`.
    pub(super) fn crop(&mut self, value: &Value, axis: usize, length: u64) -> Value {
        let rank = value.shape.len();
        let mut axes: Vec<AxisIndex> = (0..rank).map(plain_axis).collect();
        axes[axis] = AxisIndex {
            terms: [AxisTerm::projection(axis as u16)].into_iter().collect(),
            offset: 0,
            len: Some(Extent::Static(length as u32)),
        };
        let operands = alloc::vec![(value.node, pattern(rank, axes))];
        let node = build_elementwise(self.program, ScalarOp::Identity, operands);
        let mut shape = value.shape.clone();
        shape[axis] = length;
        plain_value(node, shape)
    }

    /// `numpy`'s `n=`: crop when the signal is longer than `length`, zero-pad when shorter.
    fn resize(&mut self, value: &Value, axis: usize, length: u64) -> Result<Value, LowerError> {
        let extent = value.shape[axis];
        if length < extent {
            return Ok(self.crop(value, axis, length));
        }
        if length == extent {
            return Ok(value.clone());
        }
        let mut shape = value.shape.clone();
        shape[axis] = length - extent;
        let zeros = self.zero_leaf("Pad", shape)?;
        concat_pair(self.program, self.node, value, &zeros, axis)
    }

    pub(super) fn zero_leaf(&mut self, name: &str, shape: Vec<u64>) -> Result<Value, LowerError> {
        let cells = shape.iter().product::<u64>() as usize;
        let words = alloc::vec![ConstantLiteral::from(0u8); cells];
        let node = self.bind_words(name, &shape, words)?;
        Ok(plain_value(node, shape))
    }
}
