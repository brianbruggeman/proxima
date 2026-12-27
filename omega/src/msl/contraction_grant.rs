use alloc::vec::Vec;

use proxima_numeric::NumericFormat;
use proxima_tensor::{ContractionLimits, Executes, Form, TiledContractionFacts};

use super::executes::KNOB_SWITCHED_LAYOUTS;
use super::expert_grouped_gemm::GROUPED_MAX_TOKEN_AXES;
use super::{
    EmitKnobs, static_tiled_decode, tiled_gemm_block_k_chunk_aligned, tiled_gemm_codec_chunk_width,
};

/// The formats `[tiled_gemm] early_formats` names, a comma separated list of format names. A name
/// no format answers to is dropped here and caught by the unit test below.
fn early_tiled_formats() -> Vec<NumericFormat> {
    crate::sized::TILED_GEMM_EARLY_FORMATS
        .split(',')
        .filter_map(|name| NumericFormat::from_name(name.trim()))
        .collect()
}

/// The staged block extent the tiled decode table states for `NumericFormat::ALL[index]`, `None`
/// for a format the table has no decode for or whose staging chunk the configured `block_k` would
/// overrun; leaving it unstated is how the admission declines it.
const fn staged_entry(index: usize) -> Option<(NumericFormat, u32)> {
    let format = NumericFormat::ALL[index];
    let aligned = tiled_gemm_block_k_chunk_aligned(
        crate::sized::TILED_GEMM_BLOCK_K,
        tiled_gemm_codec_chunk_width(format),
    );
    match static_tiled_decode(format) {
        Some(decode) if aligned => Some((format, decode.block_elements as u32)),
        _ => None,
    }
}

const fn staged_count() -> usize {
    let mut count = 0;
    let mut index = 0;
    while index < NumericFormat::ALL.len() {
        if staged_entry(index).is_some() {
            count += 1;
        }
        index += 1;
    }
    count
}

/// Every format the tiled decode table describes with its staged block extent, read from
/// that table so the two cannot drift; the unit test walks every format against it. The array is
/// seeded with the first described format and overwritten in `ALL` order. A table that
/// describes nothing fails at compile time, which is the only panic here.
const fn staged_table<const COUNT: usize>() -> [(NumericFormat, u32); COUNT] {
    let mut seed = None;
    let mut index = 0;
    while seed.is_none() && index < NumericFormat::ALL.len() {
        seed = staged_entry(index);
        index += 1;
    }
    let Some(first) = seed else {
        panic!("the tiled decode table describes no format");
    };
    let mut table = [first; COUNT];
    let mut filled = 0;
    let mut cursor = 0;
    while cursor < NumericFormat::ALL.len() {
        if let Some(entry) = staged_entry(cursor) {
            table[filled] = entry;
            filled += 1;
        }
        cursor += 1;
    }
    table
}

static DECODE_BLOCK_EXTENT: [(NumericFormat, u32); staged_count()] = staged_table();

/// Whether the dense batched tile is compiled in; without it the device states no tile extents.
const DENSE_TILE: bool = cfg!(feature = "metal-tiled-gemm");

/// The tiled-contraction inputs `tiled_contraction_tile_for` reads today, from the same knobs, feature
/// gates and constants, so the supplied values equal its inputs by construction.
fn tiled_facts(knobs: &EmitKnobs) -> TiledContractionFacts {
    TiledContractionFacts {
        decode_block_extent: &DECODE_BLOCK_EXTENT,
        gathered_without_grouped: cfg!(feature = "metal-grouped-gemm")
            || cfg!(feature = "metal-gathered-packed-row"),
        weight_stage_override: knobs.grouped_gemm_dequant_out,
        max_grouped_token_axes: u32::try_from(GROUPED_MAX_TOKEN_AXES).ok(),
        block_k: Some(crate::sized::TILED_GEMM_BLOCK_K),
        dense_admitted: knobs.tiled_gemm_dense,
        affine_runs: knobs.tiled_gemm_affine && tiled_gemm_block_k_chunk_aligned(
            crate::sized::TILED_GEMM_BLOCK_K, super::STAGED_K_STEP_ELEMENTS,
        ),
        tile_feature_extent: DENSE_TILE.then_some(crate::sized::TILED_GEMM_BLOCK_M),
        tile_token_extent: DENSE_TILE.then_some(crate::sized::TILED_GEMM_BLOCK_N),
        dense_min_threadgroups: DENSE_TILE.then_some(crate::sized::DENSE_TILED_MIN_THREADGROUPS),
        excluded_layouts: if knobs.tiled_gemm_q4_0 {
            &[]
        } else {
            KNOB_SWITCHED_LAYOUTS
        },
    }
}

/// `base` plus the contraction forms the Metal renderer executes, with the dense
/// token minimum from `[tiled_gemm] min_tokens` (and `early_min_tokens` for the formats
/// `early_formats` names) and the gathered-weight minimum from `[grouped_gemm] min_tokens`,
/// read against the expected tokens per expert. The renderer's classifier and
/// `crate::metal::executes` both read these values, so what the binder admits and what the
/// emitter renders cannot drift. The tiled facts follow the plan's own `knobs`.
#[must_use]
pub(crate) fn with_contraction_grants_for(base: Executes, knobs: &EmitKnobs) -> Executes {
    let limits = ContractionLimits::new(
        crate::sized::TILED_GEMM_MIN_TOKENS,
        crate::sized::GROUPED_GEMM_MIN_TOKENS,
    )
    .with_early_tiled(
        &early_tiled_formats(),
        crate::sized::TILED_GEMM_EARLY_MIN_TOKENS,
    )
    .with_mma_operand(NumericFormat::from_name(crate::sized::METAL_MMA_OPERAND))
    .with_tiled(tiled_facts(knobs));
    let granted = base.with(Form::TiledContraction).with_contraction(limits);
    if cfg!(feature = "metal-grouped-gemm") {
        granted.with(Form::GroupedContraction)
    } else {
        granted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_configured_early_format_names_a_real_format() {
        let named = crate::sized::TILED_GEMM_EARLY_FORMATS
            .split(',')
            .filter(|name| !name.trim().is_empty())
            .count();

        assert_eq!(early_tiled_formats().len(), named);
        assert!(
            named > 0,
            "the sizing config names at least one early format"
        );
    }

    #[test]
    fn the_granted_limits_carry_the_early_minimum_for_exactly_the_configured_formats() {
        let limits = with_contraction_grants_for(Executes::BASE, &EmitKnobs::default())
            .contraction
            .expect("the grant states contraction limits");
        let early = early_tiled_formats();

        for format in NumericFormat::ALL {
            let expected = if early.contains(&format) {
                crate::sized::TILED_GEMM_EARLY_MIN_TOKENS
            } else {
                crate::sized::TILED_GEMM_MIN_TOKENS
            };
            assert_eq!(limits.tiled_min_tokens_for(Some(&format)), expected);
        }
        assert_eq!(
            limits.tiled_min_tokens_for(None),
            crate::sized::TILED_GEMM_MIN_TOKENS
        );
    }
}
