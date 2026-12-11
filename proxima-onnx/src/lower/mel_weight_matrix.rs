//! `MelWeightMatrix`, folded at lower time.
//!
//! The output extent `[dft_length / 2 + 1, num_mel_bins]` depends on the values of its five
//! scalar inputs (`CONSTANT_SLOTS`, `lower_time_inputs`), so the matrix is computed here, step for
//! step as `op_mel_weight_matrix.py` does, and bound as a folded leaf through `bind_folded_leaf`;
//! a graph output retags it to its declared `output_datatype`. No `Op` and no `ScalarOp` is added.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::op::ConstantLiteral;

use super::extra::reject;
use super::{FoldState, LowerError, Value, bind_folded_leaf, folded_array};
use crate::messages::NodeProto;

struct MelScalars {
    bins: usize,
    dft_length: usize,
    sample_rate: ConstantLiteral,
    lower_edge: ConstantLiteral,
    upper_edge: ConstantLiteral,
}

fn scalar_input(
    fold: &FoldState,
    node: &NodeProto<'_>,
    index: usize,
) -> Result<ConstantLiteral, LowerError> {
    let name = node.input.get(index).copied().unwrap_or_default();
    folded_array(fold, name)
        .and_then(|data| data.first().copied())
        .ok_or_else(|| {
            let reason = alloc::format!(
                "MelWeightMatrix's output shape depends on its scalars' values, so input {index} {name:?} must be a lower-time constant"
            );
            reject(node, reason)
        })
}

fn mel_scalars(fold: &FoldState, node: &NodeProto<'_>) -> Result<MelScalars, LowerError> {
    Ok(MelScalars {
        bins: scalar_input(fold, node, 0)? as usize,
        dft_length: scalar_input(fold, node, 1)? as usize,
        sample_rate: scalar_input(fold, node, 2)?,
        lower_edge: scalar_input(fold, node, 3)?,
        upper_edge: scalar_input(fold, node, 4)?,
    })
}

fn hertz_to_mel(hertz: ConstantLiteral) -> ConstantLiteral {
    2595.0 * (1.0 + hertz / 700.0).log10()
}

fn mel_to_hertz(mel: ConstantLiteral) -> ConstantLiteral {
    700.0 * (ConstantLiteral::powf(10.0, mel / 2595.0) - 1.0)
}

/// The `bins + 2` band edges as spectrogram-bin indices: equally spaced on the mel scale, mapped
/// back to hertz, then `floor((dft_length + 1) * hertz / sample_rate)` truncated to an integer.
fn mel_bins(scalars: &MelScalars) -> Vec<usize> {
    let low = hertz_to_mel(scalars.lower_edge);
    let high = hertz_to_mel(scalars.upper_edge);
    let edges = scalars.bins + 2;
    let step = (high - low) / edges as ConstantLiteral;
    let scale = (scalars.dft_length + 1) as ConstantLiteral;
    (0..edges)
        .map(|edge| mel_to_hertz(edge as ConstantLiteral * step + low))
        .map(|hertz| (scale * hertz / scalars.sample_rate).floor() as usize)
        .collect()
}

fn rising(position: usize, left: usize, center: usize) -> ConstantLiteral {
    (position - left) as ConstantLiteral / (center - left) as ConstantLiteral
}

fn falling(position: usize, center: usize, right: usize) -> ConstantLiteral {
    (right - position) as ConstantLiteral / (right - center) as ConstantLiteral
}

fn fill_band(matrix: &mut [ConstantLiteral], bins: usize, band: usize, edges: &[usize]) {
    let (left, center, right) = (edges[band], edges[band + 1], edges[band + 2]);
    if center == left {
        matrix[center * bins + band] = 1.0;
    } else {
        for position in left..=center {
            matrix[position * bins + band] = rising(position, left, center);
        }
    }
    for position in center..right {
        matrix[position * bins + band] = falling(position, center, right);
    }
}

fn mel_weight_matrix(
    node: &NodeProto<'_>,
    scalars: &MelScalars,
) -> Result<(Vec<u64>, Vec<ConstantLiteral>), LowerError> {
    let rows = scalars.dft_length / 2 + 1;
    let edges = mel_bins(scalars);
    if edges.iter().any(|&edge| edge >= rows) {
        let reason = alloc::format!(
            "MelWeightMatrix band edges {edges:?} fall outside the {rows} spectrogram bins"
        );
        return Err(reject(node, reason));
    }
    let mut matrix = alloc::vec![0.0; rows * scalars.bins];
    for band in 0..scalars.bins {
        fill_band(&mut matrix, scalars.bins, band, &edges);
    }
    Ok((alloc::vec![rows as u64, scalars.bins as u64], matrix))
}

/// `MelWeightMatrix(num_mel_bins, dft_length, sample_rate, lower_edge_hertz, upper_edge_hertz)`
/// with all five scalars lower-time constants: the triangular mel filter bank as a
/// `[dft_length / 2 + 1, num_mel_bins]` matrix. A scalar that is not a lower-time constant, or a
/// band edge past the last spectrogram bin, errors naming it.
pub(super) fn lower_mel_weight_matrix(
    program: &mut Vec<proxima_tensor::Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let scalars = mel_scalars(fold, node)?;
    let (shape, matrix) = mel_weight_matrix(node, &scalars)?;
    if let Some(name) = node.output.first() {
        let leaf = bind_folded_leaf(program, fold, name, &shape, matrix);
        values.insert((*name).into(), Value::leaf(leaf, shape));
    }
    Ok(())
}
