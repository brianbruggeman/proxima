//! Lower-time tables of the pocketfft passes: `comp_twiddle`'s `twiddle[j*blocks*i]`
//! (pocketfft_hdronly.h:1564) as named `Op::Input` leaves, each word `proxima_tensor::spec::unit_root`
//! rounded once and encoded through the bound dtype's codec, so no `Cos` or `Sin` runs in the graph.

use alloc::format;
use alloc::vec::Vec;

use proxima_numeric::{DType, FormatCodec};
use proxima_tensor::NodeId;
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::spec::unit_root;

use super::dft_pass::Stage;
use super::extra::reject;
use super::{LowerError, bind_leaf};
use crate::messages::NodeProto;

/// The three leaves of one pass: the twiddle's real and imaginary parts, and the 0/1 mask that
/// keeps the `i == 0` column out of the twiddle multiply (header 917-919).
pub(super) struct StageTwiddles {
    pub(super) real_part: NodeId,
    pub(super) imag_part: NodeId,
    pub(super) keep: NodeId,
}

/// The codec that carries `unit_root`'s words into `dtype`, or a refusal naming the dtype. A
/// layout the codec cannot encode would carry the tables at a precision the layout does not hold.
pub(super) fn table_codec(node: &NodeProto<'_>, dtype: DType) -> Result<FormatCodec, LowerError> {
    let codec = dtype
        .format()
        .filter(|_| dtype.is_float())
        .and_then(|format| FormatCodec::for_format(&format))
        .filter(FormatCodec::can_encode);
    codec.ok_or_else(|| {
        let reason = format!(
            "DFT of {dtype:?} needs twiddle tables the codec cannot carry exactly (PROXIMAONNX-195)"
        );
        reject(node, reason)
    })
}

/// `(cos, sin)` of `2*pi*numerator/denominator`, or an error naming the length.
pub(super) fn root(
    node: &NodeProto<'_>,
    numerator: usize,
    denominator: usize,
) -> Result<(ConstantLiteral, ConstantLiteral), LowerError> {
    let found = u32::try_from(denominator)
        .ok()
        .and_then(|length| unit_root(numerator as u64, length));
    found.ok_or_else(|| {
        reject(
            node,
            format!("DFT length {denominator} has no twiddle table"),
        )
    })
}

impl Stage<'_, '_> {
    pub(super) fn bind_words(
        &mut self,
        name: &str,
        shape: &[u64],
        words: Vec<ConstantLiteral>,
    ) -> Result<NodeId, LowerError> {
        let length = self.codec.packed_len(words.len());
        let mut bytes = alloc::vec![0u8; length.unwrap_or(0)];
        self.codec.encode(&words, &mut bytes).map_err(|fault| {
            reject(
                self.node,
                format!("DFT table {name} did not encode: {fault:?}"),
            )
        })?;
        let leaf = format!("{}/{name}", self.scope);
        Ok(bind_leaf(
            self.program,
            self.fold,
            &leaf,
            (self.dtype, shape),
            (words, bytes),
        ))
    }

    /// The twiddle leaves of the pass over factor `step`: shape `[radix - 1, ido digits...]`, one
    /// row per leg `1..radix` and one cell per flat column; `None` when `ido == 1`.
    pub(super) fn twiddle_leaves(
        &mut self,
        step: usize,
    ) -> Result<Option<StageTwiddles>, LowerError> {
        let radix = self.factors[step];
        let blocks: usize = self.factors[..step].iter().product();
        let digits: Vec<usize> = self.factors[step + 1..].to_vec();
        let ido: usize = digits.iter().product();
        if ido == 1 {
            return Ok(None);
        }
        let length = blocks * radix * ido;
        let cells = (1..radix).flat_map(|leg| (0..ido).map(move |index| leg * blocks * index));
        let mut roots = Vec::new();
        for numerator in cells {
            roots.push(root(self.node, numerator, length)?);
        }
        let (real_words, imag_words): (Vec<_>, Vec<_>) = roots.into_iter().unzip();
        let mut shape = alloc::vec![(radix - 1) as u64];
        shape.extend(digits.iter().map(|&digit| digit as u64));
        let mask_shape = shape[1..].to_vec();
        let keep_words = (0..ido)
            .map(|index| ConstantLiteral::from(u8::from(index > 0)))
            .collect();
        Ok(Some(StageTwiddles {
            real_part: self.bind_words(&format!("TwRe{step}"), &shape, real_words)?,
            imag_part: self.bind_words(&format!("TwIm{step}"), &shape, imag_words)?,
            keep: self.bind_words(&format!("Keep{step}"), &mask_shape, keep_words)?,
        }))
    }
}
