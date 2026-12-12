//! The tiled reader against `lower`'s simdgroup contraction tile: over every format, dense and
//! gathered op, token count and knob cell, the reader admits exactly the ops the lowered tile
//! admits and agrees on form, weight slot and weight format.

use alloc::vec::Vec;

use proxima_tensor::{ContractionForm, TiledContractionFacts};

use super::emit_and_classify::{lowered, lowered_tiled_block};
use super::tests::{TILED_ADMITTED_TOKENS, gathered_matmul_op, tiled_gemm_op};
use super::tiled_key_golden_tests::{knob_cells, switched_off_label};
use super::*;
use crate::fixture_format::reading_packed;
use crate::lowering::tiled_tile::tiled_contraction_tile_for;

const REDUCTION: u32 = 256;
const FEATURES: u32 = 4;
const GATHERED_EXPERTS: u32 = 8;
const GATHERED_ROWS: u32 = 8;

fn cells() -> Vec<(&'static str, BoundOp)> {
    let dense = |tokens: u32| tiled_gemm_op(tokens, REDUCTION, FEATURES);
    let gathered =
        |tokens: u32| gathered_matmul_op(tokens, GATHERED_EXPERTS, GATHERED_ROWS, REDUCTION);
    alloc::vec![
        ("dense_below_minimum", dense(TILED_ADMITTED_TOKENS - 1)),
        ("dense_at_minimum", dense(TILED_ADMITTED_TOKENS)),
        ("gathered_8_tokens", gathered(8)),
        ("gathered_64_tokens", gathered(64)),
    ]
}

fn output_axes(bound: &BoundOp) -> Vec<u16> {
    match &bound.kind {
        BoundOpKind::Reduce { output_axes, .. } => output_axes.to_vec(),
        _ => Vec::new(),
    }
}

#[test]
fn metal_states_no_stage_and_tiled_facts_so_the_two_admissions_never_both_apply() {
    let limits = executes_for(&EmitKnobs::default())
        .contraction
        .expect("metal states contraction limits");

    assert!(limits.stage.is_none());
    assert!(limits.tiled != TiledContractionFacts::NONE);
}

#[test]
fn the_tiled_reader_admits_what_the_lowered_tile_admits_per_format_cell_and_knob() {
    let switched = switched_off_label().expect("the tiled switch turns one format off");
    let (mut compared, mut admitted, mut declined) = (0_usize, 0_usize, 0_usize);
    for format in Codec::every().filter(|format| format.packed_len(REDUCTION as usize).is_some()) {
        for (cell, base) in cells() {
            let weight = base.operands()[0].0;
            let bound = reading_packed(base, weight, format);
            let codecs: Vec<Option<Codec>> = bound.operand_formats().collect();
            let axes = output_axes(&bound);
            for (label, knobs) in knob_cells(format, &switched) {
                let low = lowered(&bound, NumericPolicy::default(), &knobs);
                let read = lowered_tiled_block(&low, &codecs, &axes, &knobs);
                let tile = low.contraction_tile;
                let reason = tiled_contraction_tile_for(&low, &executes_for(&knobs));
                assert_eq!(
                    read.is_ok(),
                    tile.is_some(),
                    "{cell} {format:?} knobs={label}: reader {:?}",
                    read.as_ref().map(drop)
                );
                assert_eq!(
                    reason.is_ok(),
                    tile.is_some(),
                    "{cell} {format:?} knobs={label}: admission {reason:?}"
                );
                if let (Ok(block), Some(tile)) = (&read, tile) {
                    assert_eq!(tile.weight_slot, block.weight, "{cell} {format:?} {label}");
                    assert_eq!(tile.weight_format, block.codec, "{cell} {format:?} {label}");
                    assert_eq!(
                        tile.form == ContractionForm::Grouped,
                        block.gathered.is_some(),
                        "{cell} {format:?} {label}"
                    );
                    admitted += 1;
                } else {
                    declined += 1;
                }
                compared += 1;
            }
        }
    }
    assert!(compared > 0, "ops are compared");
    assert!(admitted > 0, "some ops are admitted by both");
    assert!(declined > 0, "some ops are declined by both");
    assert_eq!(
        (compared, admitted, declined),
        (912, 73, 839),
        "compared, admitted, declined"
    );
}
