use super::*;

use alloc::boxed::Box;
use proxima_numeric::NumericFormat;
use proxima_numeric::block_layout::BlockLayout;

use super::dequant_x86::{
    dequantize_block_q4_k, dequantize_block_q5_0, dequantize_block_q6_k, dequantize_block_q8_0,
};
use core::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps};

type DecodeBlock = fn(&[u8], &mut [f32]);

const TILE_ROWS: usize = 2;
const TILE_POSITIONS: usize = 4;
const LANES: usize = 8;
const UNIT_BYTES_BUDGET: usize = 96 * 1024;
const POSITION_BYTES_BUDGET: usize = 64 * 1024;

pub(super) struct ExactOperands<'a> {
    pub(super) activation: &'a [f32],
    pub(super) k: usize,
    pub(super) positions: usize,
    pub(super) block_elements: usize,
}

// One decoded weight block is shared by TILE_POSITIONS positions; each output keeps
// `dot_fold_fused_multiply_add_fma`'s sequence exactly: 8-lane fma over the block,
// then `acc = acc + lane0 + .. + lane7` in lane order, block after block.
#[target_feature(enable = "avx2,fma")]
unsafe fn tile<const ROWS: usize, const TILE: usize>(
    operands: &ExactOperands<'_>,
    decoded: &[f32],
    first_row: usize,
    position: usize,
    out: &mut [f32],
) {
    let k = operands.k;
    let mut totals = [[0.0f32; ROWS]; TILE];
    for block in 0..k / operands.block_elements {
        let mut lanes = [[_mm256_setzero_ps(); ROWS]; TILE];
        for step in 0..operands.block_elements / LANES {
            let offset = block * operands.block_elements + step * LANES;
            // SAFETY: avx2 and fma are enabled; `offset + 8 <= k` for every row of `decoded`
            // and every position of `activation` (shapes checked by the caller).
            unsafe {
                let mut weights = [_mm256_setzero_ps(); ROWS];
                for (row, weight) in weights.iter_mut().enumerate() {
                    *weight = _mm256_loadu_ps(decoded.as_ptr().add((first_row + row) * k + offset));
                }
                for (lane, row_lanes) in lanes.iter_mut().enumerate() {
                    let activation = _mm256_loadu_ps(operands.activation.as_ptr().add((position + lane) * k + offset));
                    for (accumulator, weight) in row_lanes.iter_mut().zip(weights) {
                        *accumulator = _mm256_fmadd_ps(weight, activation, *accumulator);
                    }
                }
            }
        }
        for (lane_totals, row_lanes) in totals.iter_mut().zip(lanes) {
            for (total, accumulator) in lane_totals.iter_mut().zip(row_lanes) {
                let mut values = [0.0f32; LANES];
                // SAFETY: `values` is 8 f32; storeu has no alignment requirement.
                unsafe { _mm256_storeu_ps(values.as_mut_ptr(), accumulator) };
                for value in values {
                    *total += value;
                }
            }
        }
    }
    for (lane, lane_totals) in totals.into_iter().enumerate() {
        for (row, total) in lane_totals.into_iter().enumerate() {
            out[(first_row + row) * operands.positions + position + lane] = total;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn group<const ROWS: usize>(
    operands: &ExactOperands<'_>,
    decoded: &[f32],
    first_row: usize,
    positions: core::ops::Range<usize>,
    out: &mut [f32],
) {
    let mut position = positions.start;
    while position + TILE_POSITIONS <= positions.end {
        // SAFETY: avx2 and fma are enabled on this function.
        unsafe { tile::<ROWS, TILE_POSITIONS>(operands, decoded, first_row, position, out) };
        position += TILE_POSITIONS;
    }
    while position < positions.end {
        // SAFETY: avx2 and fma are enabled on this function.
        unsafe { tile::<ROWS, 1>(operands, decoded, first_row, position, out) };
        position += 1;
    }
}

fn unit_row_budget(k: usize) -> usize {
    (UNIT_BYTES_BUDGET / (4 * k)).clamp(TILE_ROWS, 16) / TILE_ROWS * TILE_ROWS
}

fn position_block(k: usize) -> usize {
    (POSITION_BYTES_BUDGET / (4 * k)).clamp(TILE_POSITIONS, 64) / TILE_POSITIONS * TILE_POSITIONS
}

#[target_feature(enable = "avx2,fma")]
unsafe fn unit(
    operands: &ExactOperands<'_>,
    weight_rows: &[u8],
    row_bytes: usize,
    block_bytes: usize,
    decode: DecodeBlock,
    out: &mut [f32],
) {
    let rows = weight_rows.len() / row_bytes;
    let k = operands.k;
    let mut decoded = vec![0.0f32; rows * k];
    for (weight_block, destination) in weight_rows
        .chunks_exact(block_bytes)
        .zip(decoded.chunks_exact_mut(operands.block_elements))
    {
        decode(weight_block, destination);
    }
    let grouped = rows / TILE_ROWS * TILE_ROWS;
    let block = position_block(k);
    for block_start in (0..operands.positions).step_by(block) {
        let range = block_start..(block_start + block).min(operands.positions);
        for first_row in (0..grouped).step_by(TILE_ROWS) {
            // SAFETY: avx2 and fma are enabled on this function.
            unsafe { group::<TILE_ROWS>(operands, &decoded, first_row, range.clone(), out) };
        }
        for first_row in grouped..rows {
            // SAFETY: avx2 and fma are enabled on this function.
            unsafe { group::<1>(operands, &decoded, first_row, range.clone(), out) };
        }
    }
}

/// Fills `output` (`[position][row]`) with `rows` quantized weight rows against `positions`
/// f32 activation rows, bit-identical to calling the codec's per-position
/// `dot_*_f32` kernel for every output. `None` when the host lacks avx2 or fma; a codec with
/// no decoder is [`TensorError::PositionTileUnregistered`].
pub(super) fn matmul_exact_into_positions(
    weights: &[u8],
    rows: usize,
    activation: &[f32],
    positions: usize,
    session: Option<&MatmulSession<'_>>,
    (node, codec, output): (NodeId, Codec, &mut [f32]),
) -> Option<Result<(), TensorError>> {
    let TileRow { block_bytes, block_elements, decode, .. } = match tile_row(node, &codec) {
        Ok(row) => row,
        Err(error) => return Some(Err(error)),
    };
    let (block_bytes, block_elements, decode) = (*block_bytes, *block_elements, *decode);
    if !fma_runtime_available() {
        return None;
    }
    let k = activation.len() / positions;
    let row_bytes = weights.len() / rows;
    if k == 0
        || !row_bytes.is_multiple_of(block_bytes)
        || row_bytes / block_bytes * block_elements != k
        || activation.len() != k * positions
    {
        return Some(Err(TensorError::QuantizedShapeMismatch {
            reason: "weight rows and f32 activation do not match the codec's block layout",
        }));
    }
    let operands = ExactOperands { activation, k, positions, block_elements };
    let unit_rows = unit_row_budget(k);
    let run_unit = |first_row: usize, group_rows: usize, scratch: &mut [f32]| {
        let unit_weights = &weights[first_row * row_bytes..(first_row + group_rows) * row_bytes];
        // SAFETY: avx2 and fma were detected above; shapes were checked above.
        unsafe { unit(&operands, unit_weights, row_bytes, block_bytes, decode, scratch) };
        Ok(())
    };
    let workers = quantized_matmul_workers(rows, activation.len());
    Some(matmul_units_to_positions(rows, positions, unit_rows, k, (workers, session), output, run_unit))
}

/// One weight layout's exact-tile decoder; the host side of [`Executes::position_tiled_by_layout`].
pub(super) struct TileRow {
    layout: BlockLayout,
    block_bytes: usize,
    block_elements: usize,
    decode: DecodeBlock,
}

const TILE_ROWS_BY_LAYOUT: &[TileRow] = &[
    TileRow { layout: BlockLayout::Q4_K, block_bytes: Q4K_BLOCK_BYTES, block_elements: Q4K_BLOCK_ELEMENTS, decode: dequantize_block_q4_k },
    TileRow { layout: BlockLayout::Q6_K, block_bytes: Q6K_BLOCK_BYTES, block_elements: Q4K_BLOCK_ELEMENTS, decode: dequantize_block_q6_k },
    TileRow { layout: BlockLayout::Q5_0, block_bytes: Q5_0_BLOCK_BYTES, block_elements: Q5_0_BLOCK_ELEMENTS, decode: dequantize_block_q5_0 },
    TileRow { layout: BlockLayout::Q8_0, block_bytes: Q8_0_BLOCK_BYTES, block_elements: Q8_0_BLOCK_ELEMENTS, decode: dequantize_block_q8_0 },
];

/// The tile row for a lowered position tile's weight format; a format with none is
/// [`TensorError::PositionTileUnregistered`], which `lower` never writes for a layout the
/// device's table omits.
pub(super) fn tile_row(node: NodeId, codec: &NumericFormat) -> Result<&'static TileRow, TensorError> {
    let layout = codec.block_layout().ok_or(TensorError::NotLowerable {
        node,
        reason: "a lowered position tile names a non-block layout",
    })?;
    TILE_ROWS_BY_LAYOUT
        .iter()
        .find(|row| row.layout == layout)
        .ok_or_else(|| TensorError::PositionTileUnregistered { node, layout: Box::new(layout) })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_bytes(seed: u64, length: usize) -> Vec<u8> {
        let mut state = seed;
        (0..length)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (state >> 33) as u8
            })
            .collect()
    }

    fn weight_rows(codec: Codec, rows: usize, blocks: usize, seed: u64) -> Vec<u8> {
        let block_bytes = tile_row(NodeId(0), &codec)
            .expect("codec has an exact wide shape")
            .block_bytes;
        let mut bytes = lcg_bytes(seed, rows * blocks * block_bytes);
        for (index, block) in bytes.chunks_exact_mut(block_bytes).enumerate() {
            let scale = half::f16::from_f32((seed + index as u64) as f32 % 97.0 / 211.0 + 0.003).to_le_bytes();
            let minimum = half::f16::from_f32((seed * 3 + index as u64) as f32 % 89.0 / 197.0 + 0.002).to_le_bytes();
            match codec {
                Codec::Q6K => block[Q6K_D_OFFSET..Q6K_D_OFFSET + 2].copy_from_slice(&scale),
                Codec::Q4K => {
                    block[Q4K_D_OFFSET..Q4K_D_OFFSET + 2].copy_from_slice(&scale);
                    block[Q4K_DMIN_OFFSET..Q4K_DMIN_OFFSET + 2].copy_from_slice(&minimum);
                }
                _ => block[..2].copy_from_slice(&scale),
            }
        }
        bytes
    }

    #[test]
    fn exact_wide_tile_is_bit_identical_to_the_per_position_f32_kernels() {
        let codecs = [(Codec::Q4K, 256usize), (Codec::Q6K, 256), (Codec::Q5_0, 32), (Codec::Q8_0, 32)];
        let shapes = [(1usize, 2usize), (3, 5), (2, 4), (5, 7), (16, 33), (17, 66), (9, 129)];
        for (codec, block_elements) in codecs {
            for (rows, positions) in shapes {
                let blocks = if block_elements == 256 { 3 } else { 24 };
                let k = blocks * block_elements;
                let weights = weight_rows(codec, rows, blocks, 5 + rows as u64);
                let activation: Vec<f32> = lcg_bytes(17 + positions as u64, positions * k)
                    .into_iter()
                    .map(|byte| (f32::from(byte) - 127.5) / 37.0)
                    .collect();
                
                let mut transposed = vec![0.0f32; rows * positions];
                matmul_exact_into_positions(&weights, rows, &activation, positions, None, (NodeId(0), codec, &mut transposed))
                    .expect("avx2 and fma are present on the test host")
                    .expect("exact matmul runs");
                let row_bytes = weights.len() / rows;
                for row in 0..rows {
                    for position in 0..positions {
                        let plan = proxima_numeric::DecodePlan::new(&codec, |_| true)
                            .expect("the codec lowers to a plan");
                        let expected = fused_decode_rows(
                            &plan,
                            &weights[row * row_bytes..(row + 1) * row_bytes],
                            1,
                            &activation[position * k..(position + 1) * k],
                            1,
                        )
                        .expect("per-position kernel runs")[0];
                        assert_eq!(
                            transposed[position * rows + row].to_bits(),
                            expected.to_bits(),
                            "{codec:?} rows={rows} positions={positions} row={row} position={position}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn exact_wide_rejects_an_activation_that_does_not_match_the_row_layout() {
        let weights = weight_rows(Codec::Q8_0, 2, 3, 1);
        let activation = vec![0.5f32; 2 * (3 * 32 + 1)];
        
        let mut sink = vec![0.0f32; 4];
        let result = matmul_exact_into_positions(&weights, 2, &activation, 2, None, (NodeId(0), Codec::Q8_0, &mut sink))
            .expect("avx2 and fma are present on the test host");
        assert!(result.is_err());
    }
}
