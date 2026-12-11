//! `NonMaxSuppression`, folded at lower time.
//!
//! The number of selected rows depends on the scores' values, the way `Unique`'s extents depend
//! on `X`, so all five inputs are lower-time constants (`CONSTANT_SLOTS`, `lower_time_inputs`)
//! and `selected_indices` is computed here and bound as a folded leaf through `bind_folded_leaf`.
//! A graph output retags the leaf to its declared `int64`. No `Op` and no `ScalarOp` is added.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use proxima_tensor::op::ConstantLiteral;

use super::extra::reject;
use super::{FoldState, LowerError, Value, attr_int, bind_folded_leaf, folded_array};
use crate::messages::NodeProto;

const BOX_WIDTH: usize = 4;

struct Problem {
    boxes: Vec<ConstantLiteral>,
    scores: Vec<ConstantLiteral>,
    batches: usize,
    classes: usize,
    count: usize,
    center_point_box: bool,
    max_per_class: usize,
    iou_threshold: ConstantLiteral,
    score_floor: Option<ConstantLiteral>,
}

fn constant_input(
    fold: &FoldState,
    node: &NodeProto<'_>,
    index: usize,
) -> Result<Option<Vec<ConstantLiteral>>, LowerError> {
    let name = node.input.get(index).copied().unwrap_or_default();
    if name.is_empty() {
        return Ok(None);
    }
    folded_array(fold, name).map(Some).ok_or_else(|| {
        let reason = alloc::format!(
            "NonMaxSuppression's output count depends on the scores' values, so input {index} ({name:?}) must be a lower-time constant"
        );
        reject(node, reason)
    })
}

fn first_value(
    fold: &FoldState,
    node: &NodeProto<'_>,
    index: usize,
) -> Result<Option<ConstantLiteral>, LowerError> {
    let data = constant_input(fold, node, index)?;
    Ok(data.and_then(|values| values.first().copied()))
}

fn input_dims(
    fold: &FoldState,
    node: &NodeProto<'_>,
    index: usize,
    rank: usize,
) -> Result<Vec<usize>, LowerError> {
    let name = node.input.get(index).copied().unwrap_or_default();
    let dims = fold
        .constant_tensor_shapes
        .get(name)
        .filter(|dims| dims.len() == rank)
        .ok_or_else(|| {
            let reason = alloc::format!(
                "NonMaxSuppression input {index} ({name:?}) needs a known rank-{rank} constant shape"
            );
            reject(node, reason)
        })?;
    Ok(dims.iter().map(|&extent| extent as usize).collect())
}

fn read_problem(fold: &FoldState, node: &NodeProto<'_>) -> Result<Problem, LowerError> {
    let boxes = constant_input(fold, node, 0)?.unwrap_or_default();
    let scores = constant_input(fold, node, 1)?.unwrap_or_default();
    let box_dims = input_dims(fold, node, 0, 3)?;
    let score_dims = input_dims(fold, node, 1, 3)?;
    let [batches, count, width] = [box_dims[0], box_dims[1], box_dims[2]];
    if width != BOX_WIDTH || score_dims[0] != batches || score_dims[2] != count {
        let reason = alloc::format!(
            "NonMaxSuppression boxes {box_dims:?} and scores {score_dims:?} must be [B, N, 4] and [B, C, N]"
        );
        return Err(reject(node, reason));
    }
    let first = |index| first_value(fold, node, index);
    let max_per_class = first(2)?.map_or(0, |limit| limit.max(0.0) as usize);
    Ok(Problem {
        boxes,
        scores,
        batches,
        classes: score_dims[1],
        count,
        center_point_box: attr_int(node, "center_point_box").is_some_and(|flag| flag != 0),
        max_per_class,
        iou_threshold: first(3)?.unwrap_or_default(),
        score_floor: first(4)?,
    })
}

fn min_max(first: ConstantLiteral, second: ConstantLiteral) -> (ConstantLiteral, ConstantLiteral) {
    if first >= second {
        (second, first)
    } else {
        (first, second)
    }
}

impl Problem {
    fn span(&self, row: usize, horizontal: bool) -> (ConstantLiteral, ConstantLiteral) {
        let corners = &self.boxes[row * BOX_WIDTH..(row + 1) * BOX_WIDTH];
        let (origin, size) = if horizontal { (0, 2) } else { (1, 3) };
        if self.center_point_box {
            let half = corners[size] / 2.0;
            (corners[origin] - half, corners[origin] + half)
        } else if horizontal {
            min_max(corners[1], corners[3])
        } else {
            min_max(corners[0], corners[2])
        }
    }

    // reference operation order: x overlap, y overlap, intersection, both areas, union, ratio
    fn overlap_ratio(&self, first: usize, second: usize) -> Option<ConstantLiteral> {
        let (first_x_min, first_x_max) = self.span(first, true);
        let (second_x_min, second_x_max) = self.span(second, true);
        let x_min = first_x_min.max(second_x_min);
        let x_max = first_x_max.min(second_x_max);
        if x_max <= x_min {
            return None;
        }
        let (first_y_min, first_y_max) = self.span(first, false);
        let (second_y_min, second_y_max) = self.span(second, false);
        let y_min = first_y_min.max(second_y_min);
        let y_max = first_y_max.min(second_y_max);
        if y_max <= y_min {
            return None;
        }
        let intersection = (x_max - x_min) * (y_max - y_min);
        let first_area = (first_x_max - first_x_min) * (first_y_max - first_y_min);
        let second_area = (second_x_max - second_x_min) * (second_y_max - second_y_min);
        let union = first_area + second_area - intersection;
        let degenerate =
            intersection <= 0.0 || first_area <= 0.0 || second_area <= 0.0 || union <= 0.0;
        (!degenerate).then(|| intersection / union)
    }

    fn suppresses(&self, batch: usize, candidate: usize, chosen: usize) -> bool {
        let base = batch * self.count;
        self.overlap_ratio(base + candidate, base + chosen)
            .is_some_and(|ratio| ratio > self.iou_threshold)
    }

    // descending score, ties keep the lower box index first: the reference's BoxInfo order popped from the end
    fn ranked_candidates(&self, batch: usize, class: usize) -> Vec<usize> {
        let start = (batch * self.classes + class) * self.count;
        let scores = &self.scores[start..start + self.count];
        let mut ranked: Vec<usize> = (0..self.count)
            .filter(|&index| self.score_floor.is_none_or(|floor| scores[index] > floor))
            .collect();
        ranked.sort_by(|left, right| {
            scores[*right]
                .total_cmp(&scores[*left])
                .then(left.cmp(right))
        });
        ranked
    }

    fn selected_boxes(&self, batch: usize, class: usize) -> Vec<usize> {
        let mut chosen: Vec<usize> = Vec::new();
        for candidate in self.ranked_candidates(batch, class) {
            if chosen.len() >= self.max_per_class {
                break;
            }
            if !chosen
                .iter()
                .any(|&picked| self.suppresses(batch, candidate, picked))
            {
                chosen.push(candidate);
            }
        }
        chosen
    }

    fn selected_rows(&self) -> Vec<ConstantLiteral> {
        (0..self.batches)
            .flat_map(|batch| (0..self.classes).map(move |class| (batch, class)))
            .flat_map(|(batch, class)| {
                self.selected_boxes(batch, class)
                    .into_iter()
                    .flat_map(move |index| [batch, class, index])
            })
            .map(|index| index as ConstantLiteral)
            .collect()
    }
}

/// `NonMaxSuppression(boxes, scores, max_output_boxes_per_class, iou_threshold, score_threshold;
/// center_point_box = 0)` with every input a lower-time constant: per batch and class the boxes
/// above `score_threshold` are taken best score first (lowest index on ties) and kept unless their
/// IoU with a kept box exceeds `iou_threshold`, up to `max_output_boxes_per_class`. The output is
/// the `[K, 3]` `selected_indices`. An input that is not a lower-time constant errors naming that
/// the output count depends on the scores' values.
pub(super) fn lower_non_max_suppression(
    program: &mut Vec<proxima_tensor::Op>,
    values: &mut BTreeMap<alloc::string::String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let rows = read_problem(fold, node)?.selected_rows();
    let shape = alloc::vec![(rows.len() / 3) as u64, 3];
    let Some(name) = node.output.first().filter(|name| !name.is_empty()) else {
        return Ok(());
    };
    let leaf = bind_folded_leaf(program, fold, name, &shape, rows);
    values.insert((*name).into(), Value::leaf(leaf, shape));
    Ok(())
}
