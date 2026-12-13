//! The frame around the passes: numpy's `n=` crop or zero-pad of the signal axis, and the route
//! each shape takes. Complex input runs pocketfft's complex plan (`cfftp`, or `fftblue` when the
//! length asks for it); real forward input runs the real plan (`rfftp`) through `rfft_impl`; a
//! one-sided inverse runs the backward real plan through `irfft_loop`; a real inverse that is not
//! one-sided is numpy's `ifft` of a real array, the complex plan over a zero imaginary part.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{AxisIndex, AxisTerm, Extent, Op, ScalarOp};

use super::dft::DftSpec;
use super::dft_blue::bluestein;
use super::dft_half::real_spectrum;
use super::dft_irfft::real_inverse;
use super::dft_pass::{Stage, pattern, plain_axis};
use super::dft_plan::{self, Engine};
use super::dft_twiddle::table_codec;
use super::extra::reject;
use super::{
    FoldState, LowerError, Value, bind_output, build_elementwise, concat_pair, dtype_or_error,
    lookup_by_name, materialize_view, plain_value,
};
use crate::messages::NodeProto;

/// Which plan a `(last dimension, inverse, onesided)` shape runs.
#[derive(Clone, Copy)]
enum Route {
    Complex,
    RealForward,
    RealInverse,
    WidenedInverse,
}

fn route(node: &NodeProto<'_>, spec: &DftSpec<'_>) -> Result<Route, LowerError> {
    let last = spec.shape.last().copied().unwrap_or(0);
    match (last, spec.inverse, spec.onesided) {
        (2, _, false) => Ok(Route::Complex),
        (2, true, true) => Ok(Route::RealInverse),
        (1, false, _) => Ok(Route::RealForward),
        (1, true, false) => Ok(Route::WidenedInverse),
        (2, false, true) => Err(reject(
            node,
            String::from("DFT onesided forward transform takes real input (last dimension 1)"),
        )),
        (1, true, true) => Err(reject(
            node,
            String::from("DFT onesided inverse transform takes complex input (last dimension 2)"),
        )),
        (other, _, _) => Err(reject(
            node,
            format!("DFT last dimension must be 1 (real) or 2 (complex), found {other}"),
        )),
    }
}

/// `DFT` or the transform of `STFT`'s windowed frames: `spec.input` through its plan into the
/// node's first output.
pub(super) fn lower_planned(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    spec: &DftSpec<'_>,
) -> Result<(), LowerError> {
    let route = route(node, spec)?;
    let found = lookup_by_name(values, spec.input, node.op_type, node.name)?;
    let input = materialize_view(program, node, found)?;
    let dtype = dtype_or_error(program, input.node, node)?;
    let length = spec.length as usize;
    let (codec, [layout, host]) = table_codec(node, dtype)?;
    let mut stage = Stage {
        program,
        fold,
        node,
        codec,
        layout,
        host,
        dtype,
        forward: !spec.inverse,
        scope: spec.output.to_string(),
        pre: spec.shape[..spec.axis].to_vec(),
        post: spec.shape[spec.axis + 1..spec.shape.len() - 1].to_vec(),
        factors: dft_plan::factorize(length),
        fct: None,
    };
    stage.fct = spec.inverse.then(|| stage.ratio_code(1, length as u128));
    let output = planned(&mut stage, &input, (spec, route))?;
    bind_output(values, node, 0, output.node, output.shape);
    Ok(())
}

fn planned(
    stage: &mut Stage<'_, '_>,
    input: &Value,
    (spec, route): (&DftSpec<'_>, Route),
) -> Result<Value, LowerError> {
    let (axis, length) = (spec.axis, spec.length as usize);
    if matches!(route, Route::RealInverse) {
        return real_inverse(stage, input, length);
    }
    let sized = stage.resize(input, axis, spec.length)?;
    match route {
        Route::RealForward => real_spectrum(stage, &sized, spec.onesided),
        Route::WidenedInverse => {
            let widened = stage.widen(&sized)?;
            stage.complex(&widened, (axis, length))
        }
        _ => stage.complex(&sized, (axis, length)),
    }
}

impl Stage<'_, '_> {
    fn complex(
        &mut self,
        value: &Value,
        (axis, length): (usize, usize),
    ) -> Result<Value, LowerError> {
        match dft_plan::engine(length) {
            Engine::Packed => self.transform(value),
            Engine::Bluestein => bluestein(self, value, (axis, length)),
        }
    }

    /// numpy's `ifft` of a real array: the same signal with a zero imaginary part.
    fn widen(&mut self, value: &Value) -> Result<Value, LowerError> {
        let zeros = self.zero_leaf("Imag", value.shape.clone())?;
        let last = value.shape.len() - 1;
        concat_pair(self.program, self.node, value, &zeros, last)
    }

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
    pub(super) fn resize(
        &mut self,
        value: &Value,
        axis: usize,
        length: u64,
    ) -> Result<Value, LowerError> {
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
