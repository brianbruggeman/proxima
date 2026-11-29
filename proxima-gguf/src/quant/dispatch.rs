//! One codec dispatch seam for GGUF tensor decoding.
//!
//! A [`GgmlType`] is mapped to its [`NumericFormat`] by the one wire table
//! ([`GgmlType::numeric_format`]) and decoded by the one block walker
//! ([`proxima_numeric::decode::decode_blocks`]), which is total over every format. No codec is named
//! here: a wire type with no numeric format (the integer and `f64` tensors) is the only refusal.

use proxima_numeric::{NumericError, decode_blocks};

use super::QuantError;
use crate::types::GgmlType;

/// Decode a complete GGML tensor payload into logical `f32` values.
///
/// # Errors
/// [`QuantError::UnsupportedCodec`] when `kind` has no numeric format or the walker refuses its
/// geometry, [`QuantError::InputNotBlockMultiple`] / [`QuantError::OutputSizeMismatch`] for a
/// mis-sized `data` or `output`.
pub fn dequantize(kind: GgmlType, data: &[u8], output: &mut [f32]) -> Result<(), QuantError> {
    let codec = kind.name();
    let Some(format) = kind.numeric_format() else {
        return Err(QuantError::UnsupportedCodec { codec });
    };
    decode_blocks(&format, data, output)
        .map(|_| ())
        .map_err(|error| match error {
            NumericError::InputNotBlockMultiple {
                found, block_bytes, ..
            } => QuantError::InputNotBlockMultiple {
                codec,
                found,
                block_bytes,
            },
            NumericError::OutputSizeMismatch { found, expected } => {
                QuantError::OutputSizeMismatch { found, expected }
            }
            _ => QuantError::UnsupportedCodec { codec },
        })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use proxima_numeric::block_layout::BlockLayout;
    use crate::quant::{
        bf16, block_layout, f16, iq2_xs, iq3_s, iq3_xxs, iq4_nl, iq4_xs, q1_0, q2_0, q2_k, q3_k, q4_0,
        q4_1, q4_k, q5_k, q6_k, q8_1, q8_k,
    };

    /// `dequantize` at d54ec106: one arm per decodable `GgmlType`, anything else unsupported.
    fn dequantize_before_the_format_keyed_dispatch(
        kind: GgmlType,
        data: &[u8],
        output: &mut [f32],
    ) -> Result<(), QuantError> {
        match kind {
            GgmlType::F16 => f16::dequantize(data, output),
            GgmlType::Bf16 => bf16::dequantize(data, output),
            GgmlType::Q2_K => q2_k::dequantize(data, output),
            GgmlType::Q1_0 => block_layout::dequantize(&BlockLayout::Q1_0, data, output),
            GgmlType::Q2_0 => block_layout::dequantize(&BlockLayout::Q2_0, data, output),
            GgmlType::Pq2_0 => block_layout::dequantize(&BlockLayout::PQ2_0, data, output),
            GgmlType::Ptq1_0 => block_layout::dequantize(&BlockLayout::PTQ1_0, data, output),
            GgmlType::Tq10 => block_layout::dequantize(&BlockLayout::TQ1_0, data, output),
            GgmlType::Tq20 => block_layout::dequantize(&BlockLayout::TQ2_0, data, output),
            GgmlType::Q3_K => q3_k::dequantize(data, output),
            GgmlType::Q4_0 => block_layout::dequantize(&BlockLayout::Q4_0, data, output),
            GgmlType::Q4_1 => block_layout::dequantize(&BlockLayout::Q4_1, data, output),
            GgmlType::Q4_K => q4_k::dequantize(data, output),
            GgmlType::Q5_0 => block_layout::dequantize(&BlockLayout::Q5_0, data, output),
            GgmlType::Q5_1 => block_layout::dequantize(&BlockLayout::Q5_1, data, output),
            GgmlType::Q5_K => q5_k::dequantize(data, output),
            GgmlType::Q6_K => q6_k::dequantize(data, output),
            GgmlType::Q8_0 => block_layout::dequantize(&BlockLayout::Q8_0, data, output),
            GgmlType::Q8_1 => block_layout::dequantize(&BlockLayout::Q8_1, data, output),
            GgmlType::Q8_K => q8_k::dequantize(data, output),
            GgmlType::Iq2Xs => iq2_xs::dequantize(data, output),
            GgmlType::Iq3S => iq3_s::dequantize(data, output),
            GgmlType::Iq3Xxs => iq3_xxs::dequantize(data, output),
            GgmlType::Iq4Nl => iq4_nl::dequantize(data, output),
            GgmlType::Iq4Xs => iq4_xs::dequantize(data, output),
            other => Err(QuantError::UnsupportedCodec {
                codec: other.name(),
            }),
        }
    }

    fn run_dequantize(
        dequantizer: impl Fn(GgmlType, &[u8], &mut [f32]) -> Result<(), QuantError>,
        kind: GgmlType,
        data: &[u8],
        elements: usize,
    ) -> Result<Vec<u32>, QuantError> {
        let mut output = vec![0.0_f32; elements];
        dequantizer(kind, data, &mut output)?;
        Ok(output.iter().map(|value| value.to_bits()).collect())
    }

    #[test]
    fn dequantize_returns_for_every_ggml_type_what_the_per_type_table_returned() {
        let mut compared = 0;
        let mut decoded = 0;
        for &kind in GgmlType::ALL {
            let shape = kind.wire_shape();
            let blocks = 2_usize;
            let elements = shape.block_elements as usize * blocks;
            let mut state = 0x9e37_79b9_u32 ^ kind.to_wire() as u32;
            let payload: Vec<u8> = (0..shape.block_bytes as usize * blocks)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    (state >> 8) as u8
                })
                .collect();
            let inputs: [(&[u8], usize); 3] = [
                (&payload, elements),
                (&payload[..payload.len() - 1], elements),
                (&payload, elements.saturating_sub(1)),
            ];
            for (data, wanted) in inputs {
                let old = run_dequantize(dequantize_before_the_format_keyed_dispatch, kind, data, wanted);
                let new = run_dequantize(dequantize, kind, data, wanted);
                if old.is_ok() {
                    assert_eq!(new, old, "{kind:?} with {} bytes into {wanted} values", data.len());
                    decoded += 1;
                } else if data.len() != payload.len() || wanted != elements {
                    assert!(new.is_err(), "{kind:?} accepted a mis-sized call");
                }
                compared += 1;
            }
        }
        assert_eq!(GgmlType::ALL.len(), 38);
        assert_eq!(compared, 38 * 3);
        assert!(decoded >= 25, "the 25 decodable types each decode their full input; {decoded} did");
    }

    #[test]
    fn dequantize_decodes_every_type_that_has_a_numeric_format() {
        let mut decoded = 0;
        for &kind in GgmlType::ALL.iter().filter(|kind| kind.numeric_format().is_some()) {
            let shape = kind.wire_shape();
            let data = vec![0_u8; shape.block_bytes as usize];
            let mut output = vec![Default::default(); shape.block_elements as usize];
            dequantize(kind, &data, &mut output).unwrap();
            decoded += 1;
        }
        assert!(decoded >= 33, "{decoded} types decoded");
    }

    #[test]
    fn dispatches_a_registered_decoder_without_format_specific_caller_logic() {
        let mut block = [0_u8; q4_0::BLOCK_BYTES];
        block[..2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        let mut output = [0.0_f32; q4_0::QK4_0];
        dequantize(GgmlType::Q4_0, &block, &mut output).expect("q4_0 is registered");
        assert!(output.iter().all(|value| *value == -8.0));
    }

    #[test]
    fn a_wire_type_with_no_numeric_format_is_a_typed_capability_result() {
        let error = dequantize(GgmlType::I8, &[0; 4], &mut [0.0; 4])
            .expect_err("i8 has no numeric format");
        assert_eq!(error, QuantError::UnsupportedCodec { codec: GgmlType::I8.name() });
    }

    #[test]
    fn decodes_legacy_scalar_formats_from_hand_packed_blocks() {
        let mut q1 = [0_u8; q1_0::BLOCK_BYTES];
        q1[..2].copy_from_slice(&half::f16::from_f32(2.0).to_le_bytes());
        q1[2] = 0b0000_0001;
        let mut q1_out = [0.0; q1_0::QK_Q1_0];
        dequantize(GgmlType::Q1_0, &q1, &mut q1_out).unwrap();
        assert_eq!(&q1_out[..2], &[2.0, -2.0]);

        let mut q2 = [0_u8; q2_0::BLOCK_BYTES];
        q2[..2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        q2[2] = 0b11_10_01_00;
        let mut q2_out = [0.0; q2_0::QK_Q2_0];
        dequantize(GgmlType::Q2_0, &q2, &mut q2_out).unwrap();
        assert_eq!(&q2_out[..4], &[-1.0, 0.0, 1.0, 2.0]);

        let mut q41 = [0_u8; q4_1::BLOCK_BYTES];
        q41[..2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        q41[2..4].copy_from_slice(&half::f16::from_f32(-1.0).to_le_bytes());
        q41[4] = 0xf0;
        let mut q41_out = [0.0; q4_1::QK_Q4_1];
        dequantize(GgmlType::Q4_1, &q41, &mut q41_out).unwrap();
        assert_eq!(q41_out[0], -1.0);
        assert_eq!(q41_out[16], 6.5);

        let mut q81 = [0_u8; q8_1::BLOCK_BYTES];
        q81[..2].copy_from_slice(&half::f16::from_f32(0.25).to_le_bytes());
        q81[4] = 4;
        q81[5] = 252;
        let mut q81_out = [0.0; q8_1::QK_Q8_1];
        dequantize(GgmlType::Q8_1, &q81, &mut q81_out).unwrap();
        assert_eq!(&q81_out[..2], &[1.0, -1.0]);

        let mut q8k = [0_u8; q8_k::BLOCK_BYTES];
        q8k[..4].copy_from_slice(&0.5f32.to_le_bytes());
        q8k[4] = 6;
        q8k[5] = 250;
        let mut q8k_out = [0.0; q8_k::QK_Q8_K];
        dequantize(GgmlType::Q8_K, &q8k, &mut q8k_out).unwrap();
        assert_eq!(&q8k_out[..2], &[3.0, -3.0]);
    }
}
