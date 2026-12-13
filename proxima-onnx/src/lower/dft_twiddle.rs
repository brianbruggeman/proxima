//! Lower-time tables of the pocketfft passes: `comp_twiddle`'s `twiddle[j*blocks*i]`
//! (pocketfft_hdronly.h:1564) as named `Op::Input` leaves, each word `proxima_tensor::spec::unit_root`
//! rounded once into the bound dtype's layout and encoded through its codec, so no `Cos` or `Sin`
//! runs in the graph. A wide layout keeps its exact bytes in `Lowered::initializer_bytes`; the
//! `f32` words beside them are a lossy copy that only the untyped evaluator reads.

use alloc::format;
use alloc::vec::Vec;

use proxima_numeric::float_layout::FloatLayout;
use proxima_numeric::float_layout_codec::{narrow_code, narrow_supported};
use proxima_numeric::wide::{from_ratio, neg, wide_supported};
use proxima_numeric::{DType, FormatCodec, NumericFormat, Overflow, Rounding};
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::spec::unit_root;
use proxima_tensor::{IndexMap, NodeId};

use super::dft_pass::{Operand, Stage};
use super::extra::reject;
use super::{LowerError, bind_leaf, scalar_broadcast_pattern};
use crate::messages::NodeProto;

/// The three leaves of one pass: the twiddle's real and imaginary parts, and the 0/1 mask that
/// keeps the `i == 0` column out of the twiddle multiply (header 917-919).
pub(super) struct StageTwiddles {
    pub(super) real_part: NodeId,
    pub(super) imag_part: NodeId,
    pub(super) keep: NodeId,
}

/// The codec, the dtype's layout and the layout of a `ConstantLiteral` that carry `unit_root`'s
/// codes into `dtype`, or a refusal naming the dtype. A layout the wide arithmetic cannot hold, or
/// that cannot meet the literal layout in both directions, would carry the tables inexactly.
pub(super) fn table_codec(
    node: &NodeProto<'_>,
    dtype: DType,
) -> Result<(FormatCodec, [FloatLayout; 2]), LowerError> {
    let found = dtype
        .format()
        .filter(|_| dtype.is_float())
        .and_then(|format| {
            let (layout, host) = (
                format.element_layout()?,
                NumericFormat::host_element().element_layout()?,
            );
            let codec = FormatCodec::for_format(&format)?;
            let reachable = narrow_supported(&host, &layout).and(narrow_supported(&layout, &host));
            wide_supported(&layout).and(reachable).ok()?;
            Some((codec, [layout, host]))
        });
    found.ok_or_else(|| {
        let reason = format!(
            "DFT of {dtype:?} needs twiddle tables the codec cannot carry exactly (PROXIMAONNX-195)"
        );
        reject(node, reason)
    })
}

/// `(cos, sin)` of `2*pi*numerator/denominator` as codes of the stage's layout, or an error
/// naming the length.
pub(super) fn root_codes(
    stage: &Stage<'_, '_>,
    numerator: usize,
    denominator: usize,
) -> Result<(u64, u64), LowerError> {
    let found = u32::try_from(denominator)
        .ok()
        .and_then(|length| unit_root(&stage.layout, numerator as u64, length));
    found.ok_or_else(|| {
        reject(
            stage.node,
            format!("DFT length {denominator} has no twiddle table"),
        )
    })
}

/// `root_codes` as `ConstantLiteral` words, for the passes whose constants are literals; a wide
/// layout is refused by name, since its roots do not fit a literal.
pub(super) fn root(
    stage: &Stage<'_, '_>,
    numerator: usize,
    denominator: usize,
) -> Result<(ConstantLiteral, ConstantLiteral), LowerError> {
    if stage.is_wide() {
        let reason = format!(
            "DFT of {:?} has this pass's constants only as literals (PROXIMAONNX-195)",
            stage.dtype
        );
        return Err(reject(stage.node, reason));
    }
    let (cosine, sine) = root_codes(stage, numerator, denominator)?;
    Ok((stage.word_of(cosine), stage.word_of(sine)))
}

impl Stage<'_, '_> {
    pub(super) fn is_wide(&self) -> bool {
        !self.codec.can_encode()
    }

    fn convert(&self, code: u64, source: &FloatLayout, target: FloatLayout) -> u64 {
        narrow_code(
            code,
            source,
            target,
            Rounding::NearestTiesEven,
            Overflow::Format,
        )
    }

    pub(super) fn code_of(&self, word: ConstantLiteral) -> u64 {
        let code = u64::from(word.to_bits());
        self.convert(code, &self.host, self.layout)
    }

    pub(super) fn word_of(&self, code: u64) -> ConstantLiteral {
        let narrowed = self.convert(code, &self.layout, self.host);
        ConstantLiteral::from_bits(narrowed as u32)
    }

    pub(super) fn ratio_code(&self, numerator: u128, denominator: u128) -> u64 {
        from_ratio(&self.layout, numerator, denominator)
    }

    /// `(fwd ? -1 : 1) * code`: the header's direction sign on an imaginary constant.
    pub(super) fn directed_code(&self, code: u64) -> u64 {
        if self.forward {
            neg(&self.layout, code)
        } else {
            code
        }
    }

    pub(super) fn bind_codes(
        &mut self,
        name: &str,
        shape: &[u64],
        codes: &[u64],
    ) -> Result<NodeId, LowerError> {
        let length = self.codec.packed_len(codes.len());
        let mut bytes = alloc::vec![0u8; length.unwrap_or(0)];
        self.codec
            .encode_wide(codes, &self.layout, &mut bytes)
            .map_err(|fault| {
                reject(
                    self.node,
                    format!("DFT table {name} did not encode: {fault:?}"),
                )
            })?;
        let words = codes.iter().map(|&code| self.word_of(code)).collect();
        let leaf = format!("{}/{name}", self.scope);
        Ok(bind_leaf(
            self.program,
            self.fold,
            &leaf,
            (self.dtype, shape),
            (words, bytes),
        ))
    }

    pub(super) fn bind_words(
        &mut self,
        name: &str,
        shape: &[u64],
        words: Vec<ConstantLiteral>,
    ) -> Result<NodeId, LowerError> {
        let codes: Vec<u64> = words.iter().map(|&word| self.code_of(word)).collect();
        self.bind_codes(name, shape, &codes)
    }

    /// A scalar operand holding `code`: a literal constant in a layout a literal carries, an exact
    /// one-element leaf in a wide one.
    pub(super) fn scalar_code(&mut self, code: u64) -> Result<Operand, LowerError> {
        if !self.is_wide() {
            return Ok(self.scalar(self.word_of(code)));
        }
        let node = self.bind_codes("Scalar", &[], &[code])?;
        let broadcast = scalar_broadcast_pattern(self.rank());
        Ok((node, IndexMap::Affine(broadcast)))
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
            roots.push(root_codes(self, numerator, length)?);
        }
        let (real_codes, imag_codes): (Vec<_>, Vec<_>) = roots.into_iter().unzip();
        let mut shape = alloc::vec![(radix - 1) as u64];
        shape.extend(digits.iter().map(|&digit| digit as u64));
        let mask_shape = shape[1..].to_vec();
        let keep_words = (0..ido)
            .map(|index| ConstantLiteral::from(u8::from(index > 0)))
            .collect();
        Ok(Some(StageTwiddles {
            real_part: self.bind_codes(&format!("TwRe{step}"), &shape, &real_codes)?,
            imag_part: self.bind_codes(&format!("TwIm{step}"), &shape, &imag_codes)?,
            keep: self.bind_words(&format!("Keep{step}"), &mask_shape, keep_words)?,
        }))
    }
}
