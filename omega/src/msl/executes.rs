use alloc::vec::Vec;

use proxima_numeric::NumericFormat;
use proxima_numeric::block_layout::BlockLayout;
use proxima_tensor::{
    AttentionLimits, Executes, FlashLimits, Form, PackedRowReference, ReduceLimits,
};

use super::EmitKnobs;
use super::PACKED_ROWS_PER_GROUP;
use super::SELECTION_THREADGROUP_WIDTH;
use super::codec_cache_key;
use super::dialect::Msl;
use super::elementwise_reduce_core::RECIPROCAL_DECOMPOSITION_MAX_ELEMENTS;
use super::layout_render::buffer_rows;
use super::packed_row_nsg_factor;
use crate::render::hardware_facts;

#[cfg(feature = "metal-tiled-gemm")]
use super::contraction_grant::with_contraction_grants_for;

/// Layouts whose per-element field reads (low plane, high plane and a byte-wide scale) hold more
/// live registers per row than the base count, so a simdgroup folds fewer rows; the
/// `EmitKnobs::packed_rows` override does not move them.
const PACKED_ROWS_BY_LAYOUT: &[(BlockLayout, usize)] =
    &[(BlockLayout::Q6_K, crate::sized::PACKED_ROWS_PER_GROUP_Q6K)];

/// Reference bodies for the super-block layouts, behind the feature that renders them; the
/// paired-lane flat block joins under its own feature.
#[cfg(all(feature = "metal", not(feature = "metal-q4_0-native")))]
const PACKED_ROW_REFERENCES: &[(BlockLayout, PackedRowReference)] = &[
    (BlockLayout::Q4_K, PackedRowReference::SubBlock),
    (BlockLayout::Q5_K, PackedRowReference::HighPlanePort),
    (BlockLayout::Q6_K, PackedRowReference::SubBlock),
];

#[cfg(all(feature = "metal", feature = "metal-q4_0-native"))]
const PACKED_ROW_REFERENCES: &[(BlockLayout, PackedRowReference)] = &[
    (BlockLayout::Q4_K, PackedRowReference::SubBlock),
    (BlockLayout::Q5_K, PackedRowReference::HighPlanePort),
    (BlockLayout::Q6_K, PackedRowReference::SubBlock),
    (BlockLayout::Q4_0, PackedRowReference::FlatPair),
];

#[cfg(not(feature = "metal"))]
const PACKED_ROW_REFERENCES: &[(BlockLayout, PackedRowReference)] = &[];

pub(crate) fn stated_activation_rows_per_fold() -> Option<u32> {
    u32::try_from(crate::sized::PACKED_ROW_ACTIVATION_GROUP).ok()
}

fn stated_packed_rows(rows: Option<usize>) -> Option<u32> {
    u32::try_from(rows.unwrap_or(PACKED_ROWS_PER_GROUP)).ok()
}

/// The packed-row facts Metal states with no `EmitKnobs::packed_rows` override.
pub(crate) fn default_packed_row_executes() -> Executes {
    Executes::BASE.with_packed_rows(stated_packed_rows(None), PACKED_ROWS_BY_LAYOUT)
}

/// The attention geometry Metal states, from the build-time `sized` constants; every Metal call
/// site of the shared geometry helpers passes this one value.
pub(crate) const METAL_ATTENTION: AttentionLimits = AttentionLimits {
    threadgroup_memory_bytes: crate::sized::CACHED_ATTENTION_THREADGROUP_MEMORY_BYTES,
    context_chunk_cap: crate::sized::ATTENTION_CONTEXT_CHUNK_CAP,
    decode_keys_per_split: crate::sized::ATTENTION_SPLIT_KEYS_PER_SPLIT_DECODE,
    decode_keys_per_simdgroup: crate::sized::ATTENTION_DECODE_KEYS_PER_SIMDGROUP,
    decode_simdgroups_max: crate::sized::ATTENTION_DECODE_SIMDGROUPS_MAX,
    rows_mma_min_query_rows: crate::sized::ATTENTION_ROWS_MMA_MIN_QUERY_ROWS,
    rows_accumulator_fragments: crate::sized::ATTENTION_ROWS_ACCUMULATOR_FRAGMENTS,
    rows_vector_blocks_per_tile: crate::sized::ATTENTION_ROWS_VECTOR_BLOCKS_PER_TILE,
    rows_head_dims_per_simdgroup: crate::sized::ATTENTION_ROWS_HEAD_DIMS_PER_SIMDGROUP,
    rows_min_simdgroups: crate::sized::ATTENTION_ROWS_MIN_SIMDGROUPS,
    rows_keys_per_block: crate::sized::ATTENTION_ROWS_KEYS_PER_BLOCK,
    rows_keys_per_split: crate::sized::ATTENTION_ROWS_KEYS_PER_SPLIT,
    rows_target_simdgroups: crate::sized::ATTENTION_ROWS_TARGET_SIMDGROUPS,
    splits_max: crate::sized::ATTENTION_SPLIT_MAX,
    row_tiled: cfg!(feature = "metal-attn-split-rows"),
    decode_split: cfg!(feature = "metal-attn-split-decode"),
    flash: Some(FLASH_LIMITS),
};

/// The three served attention widths the flash body is verified against Legacy for: each a whole
/// number of float4 per lane of one simdgroup (`head_dim / 128` per lane), which is what the
/// body's O rescale and row write step by.
const FLASH_HEAD_DIMS: [u64; 3] = [128, 256, 512];

/// The flash body's fragment map assumes eight query heads per kv head; its threadgroup is
/// `[attention_rows].flash_simdgroups` simdgroups (llama.cpp's `nsg` for a head under 512).
const FLASH_LIMITS: FlashLimits = FlashLimits {
    head_dims: &FLASH_HEAD_DIMS,
    query_groups: 8,
    simdgroups: crate::sized::ATTENTION_ROWS_FLASH_SIMDGROUPS,
};

/// One lane per four reduced elements, held between a simdgroup and the build-time caps.
fn with_reduce_widening(granted: Executes) -> Executes {
    granted.with_reduce_widening(
        Some(4),
        u32::try_from(crate::sized::WIDE_COOPERATIVE_REDUCE_MAX_WIDTH).ok(),
        u32::try_from(crate::sized::BROADCAST_REDUCE_MAX_WIDTH).ok(),
    )
}

/// What the Metal renderer executes, as the value the binder admits fusions by.
///
/// Composes [`proxima_tensor::Executes`], the same value `crate::cuda::executes`
/// builds for CUDA, so the binder reads one shape for every backend. Each grant
/// mirrors an arm of `crate::msl::emit_and_classify`'s kind match:
/// `CachedAttention`, `WholeAttention` (the per-row static and single-range
/// forms; `CachedAttentionWholePlanesNotSupported` refuses the rest),
/// `CachedSoftmaxWeights`, `ElementwiseTwin`,
/// `GatedDeltaNet`, `MoeTopK` and `TopFractionSelect` have renderers
/// unconditionally; `RoundBatchedReduce` renders only with
/// `metal-moe-mul-mat-id` (the other arm returns `EpilogueNotSupported`);
/// `BlockQuantize` returns `BlockQuantizeNotSupported`, so it is not granted.
/// The reduce epilogue forms are rendered inside `render_reduce`.
///
/// It lives beside the renderer, not the driver, because the emit entries lower an
/// unlowered op with it and the renderer builds without the macOS driver.
///
/// The packed-row geometry facts are the `knobs` the plan renders under, so a plan that
/// carries one [`EmitKnobs`] lowers under facts that agree with what its emitters read.
#[must_use]
pub fn executes_for(knobs: &EmitKnobs) -> Executes {
    let (rows, word) = hardware_facts(&Msl);
    let granted = Executes::BASE
        .with_hardware_rows(rows)
        .with_word_layout(word)
        .with_buffer_rows(buffer_rows())
        .with(Form::ElementwiseTwin)
        .with(Form::ReduceEpilogue)
        .with(Form::ReduceBroadcastEpilogue)
        .with(Form::CachedAttention)
        .with(Form::WholeAttention)
        .with(Form::CachedSoftmaxWeights)
        .with(Form::AttentionSink)
        .with(Form::GatedDeltaNet)
        .with(Form::MoeTopK)
        .with(Form::TopFractionSelect)
        .with(Form::PartialScalarUnit)
        .with(Form::FloatDeviceOperands)
        .with(Form::OutputIdsAtBind)
        .with(Form::BlocksPairedAtBind)
        .with(Form::CallerKnobsAtBind)
        .with_reduce(ReduceLimits {
            tree_width: u32::try_from(crate::sized::SIMD_WIDTH).ok(),
            min_fold_len: crate::sized::COOPERATIVE_REDUCE_MIN_LEN,
            serial_below_len: crate::sized::COOPERATIVE_SERIAL_BELOW_LEN,
            serial_min_outputs: crate::sized::COOPERATIVE_SERIAL_MIN_OUTPUTS,
            serial_only: false,
            static_fold_unroll_below: Some(crate::sized::COOPERATIVE_SERIAL_BELOW_LEN),
            cooperative_unroll: Some(crate::sized::COOPERATIVE_REDUCE_UNROLL),
        })
        .with_attention(METAL_ATTENTION)
        .with_attention_schedule(knobs.attention_schedule)
        .with_wave_width(u32::try_from(crate::sized::SIMD_WIDTH).ok())
        .with_selection_width(u32::try_from(SELECTION_THREADGROUP_WIDTH).ok())
        .with_stage_budget_bytes(Some(
            crate::sized::PACKED_ROW_LEVEL_STAGE_BUDGET_BYTES as u64,
        ))
        .with_activation_rows_per_fold(stated_activation_rows_per_fold())
        .with_packed_k_split_max(Some(knobs.packed_k_split))
        .with_packed_rows_ksplit(u32::try_from(knobs.packed_rows_ksplit).ok())
        .with_packed_rows(stated_packed_rows(knobs.packed_rows), PACKED_ROWS_BY_LAYOUT)
        .with_packed_row_references(PACKED_ROW_REFERENCES)
        .with_packed_row_simdgroups(u32::try_from(packed_row_nsg_factor()).ok())
        .with_packed_lane_run_bytes(u32::try_from(knobs.packed_lane_run_bytes).ok())
        .with_packed_scalar_run(u32::try_from(crate::sized::PACKED_ROW_SCALAR_RUN).ok())
        .with_unsafe_expert_sources(knobs.enable_unsafe_metal_expert_sources)
        .with_packed_row_disabled(&disabled_packed_row_formats(knobs))
        .with_header_hoisted(&header_hoisted_formats(knobs))
        .with_tiled_gemm_disabled(&disabled_tiled_gemm_formats(knobs))
        // measured pipeline limit is 576 at head_dim 128 for the group-8 single-range kernel
        .with_attention_group_threads_max(Some(512))
        .with_attention_splits(
            u32::try_from(crate::sized::ATTENTION_SPLIT_KEYS_PER_SPLIT).ok(),
            u32::try_from(crate::sized::ATTENTION_SPLIT_KEYS_PER_SPLIT_AT_SCALE).ok(),
        )
        .with_elementwise_coordinate_bytes(Some(4))
        .with_elementwise_reciprocal_window(
            Some(crate::sized::ELEMENTWISE_RECIPROCAL_MIN_ELEMENTS),
            Some(RECIPROCAL_DECOMPOSITION_MAX_ELEMENTS),
        );
    #[cfg(feature = "top-fraction-fusion")]
    let granted =
        granted.with_top_fraction_min_rows(Some(crate::sized::SELECTION_TOP_FRACTION_MIN_ROWS));
    let granted = with_reduce_widening(granted);
    let granted = if cfg!(feature = "metal-gathered-packed-row") {
        granted.with(Form::GatheredPackedRows)
    } else {
        granted
    };
    let granted = if cfg!(feature = "metal") {
        granted.with(Form::LevelCodecRowBody)
    } else {
        granted
    };
    let granted = if cfg!(feature = "metal-moe-mul-mat-id") {
        granted.with(Form::RoundBatchedReduce)
    } else {
        granted
    };
    #[cfg(feature = "metal-tiled-gemm")]
    {
        with_contraction_grants_for(granted, knobs)
    }
    #[cfg(not(feature = "metal-tiled-gemm"))]
    {
        granted
    }
}

/// The formats [`EmitKnobs::packed_row_disable`] names, resolved once here so the lowering
/// compares formats and never spellings.
fn disabled_packed_row_formats(knobs: &EmitKnobs) -> Vec<NumericFormat> {
    NumericFormat::ALL
        .iter()
        .copied()
        .filter(|format| {
            let key = codec_cache_key(*format);
            knobs
                .packed_row_disable
                .iter()
                .any(|name| name.as_str() == key)
        })
        .collect()
}

/// The layouts [`EmitKnobs::tiled_gemm_q4_0`] keeps off the tiled GEMM while it is off; the one
/// place the knob's layout is named, read by both the format fact and the layout fact.
pub(super) const KNOB_SWITCHED_LAYOUTS: &[BlockLayout] = &[BlockLayout::Q4_0];

/// The formats kept off the tiled GEMM under `knobs`: the formats
/// [`EmitKnobs::tiled_gemm_disable`] holds, resolved once where the environment is read,
/// plus Q4_0 while [`EmitKnobs::tiled_gemm_q4_0`] is off.
fn disabled_tiled_gemm_formats(knobs: &EmitKnobs) -> Vec<NumericFormat> {
    NumericFormat::ALL
        .iter()
        .copied()
        .filter(|format| {
            knobs.tiled_gemm_disable.contains(format)
                || (!knobs.tiled_gemm_q4_0
                    && format
                        .block_layout()
                        .is_some_and(|layout| KNOB_SWITCHED_LAYOUTS.contains(&layout)))
        })
        .collect()
}

/// The formats whose block header the multi-row packed matvec decodes once per block under
/// `knobs`: the one format the hoist knob names, resolved here so `lower` compares formats.
fn header_hoisted_formats(knobs: &EmitKnobs) -> Vec<NumericFormat> {
    NumericFormat::ALL
        .iter()
        .copied()
        .filter(|format| {
            knobs.q4_0_multi_row_hoist && *format == NumericFormat::Block(BlockLayout::Q4_0)
        })
        .collect()
}

/// [`executes_for`] under the all-default knobs, for a caller that holds none.
#[must_use]
pub fn executes() -> Executes {
    executes_for(&EmitKnobs::default())
}

/// The kernel identity reads the same operand as the contraction grant.
/// Keep this scalar query independent of the allocated device capability tables.
pub(super) fn mma_operand() -> Option<NumericFormat> {
    #[cfg(feature = "metal-tiled-gemm")]
    {
        NumericFormat::from_name(crate::sized::METAL_MMA_OPERAND)
    }
    #[cfg(not(feature = "metal-tiled-gemm"))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use proxima_numeric::float_layout::HARDWARE;
    use proxima_tensor::AttentionSchedule;

    use super::*;
    use crate::msl::layout_render::{BUFFER_SCALARS, SCALAR_SPELLINGS, WORD, buffer_rows};

    #[test]
    fn specialization_operand_matches_the_lowering_grant() {
        for tiled in [false, true] {
            let knobs = EmitKnobs::default().with_tiled_gemm_q4_0(tiled);
            let grant = executes_for(&knobs).contraction;
            assert_eq!(mma_operand(), grant.and_then(|limits| limits.mma_operand));
        }
    }

    #[test]
    fn metal_attention_fact_equals_the_sized_constants_field_by_field() {
        let granted = executes();

        let limits = granted
            .attention
            .expect("metal states its attention geometry");

        assert_eq!(
            limits.threadgroup_memory_bytes,
            crate::sized::CACHED_ATTENTION_THREADGROUP_MEMORY_BYTES
        );
        assert_eq!(
            limits.context_chunk_cap,
            crate::sized::ATTENTION_CONTEXT_CHUNK_CAP
        );
        assert_eq!(
            limits.decode_keys_per_split,
            crate::sized::ATTENTION_SPLIT_KEYS_PER_SPLIT_DECODE
        );
        assert_eq!(
            limits.decode_keys_per_simdgroup,
            crate::sized::ATTENTION_DECODE_KEYS_PER_SIMDGROUP
        );
        assert_eq!(
            limits.decode_simdgroups_max,
            crate::sized::ATTENTION_DECODE_SIMDGROUPS_MAX
        );
        assert_eq!(
            limits.rows_mma_min_query_rows,
            crate::sized::ATTENTION_ROWS_MMA_MIN_QUERY_ROWS
        );
        assert_eq!(
            limits.rows_accumulator_fragments,
            crate::sized::ATTENTION_ROWS_ACCUMULATOR_FRAGMENTS
        );
        assert_eq!(
            limits.rows_vector_blocks_per_tile,
            crate::sized::ATTENTION_ROWS_VECTOR_BLOCKS_PER_TILE
        );
        assert_eq!(
            limits.rows_head_dims_per_simdgroup,
            crate::sized::ATTENTION_ROWS_HEAD_DIMS_PER_SIMDGROUP
        );
        assert_eq!(
            limits.rows_min_simdgroups,
            crate::sized::ATTENTION_ROWS_MIN_SIMDGROUPS
        );
        assert_eq!(
            limits.rows_keys_per_block,
            crate::sized::ATTENTION_ROWS_KEYS_PER_BLOCK
        );
        assert_eq!(
            limits.rows_keys_per_split,
            crate::sized::ATTENTION_ROWS_KEYS_PER_SPLIT
        );
        assert_eq!(
            limits.rows_target_simdgroups,
            crate::sized::ATTENTION_ROWS_TARGET_SIMDGROUPS
        );
        assert_eq!(limits.splits_max, crate::sized::ATTENTION_SPLIT_MAX);
        assert_eq!(limits.flash, Some(FLASH_LIMITS));
    }

    #[test]
    fn metal_attention_schedule_fact_follows_the_knobs_and_defaults_to_the_legacy_schedule() {
        let asked = AttentionSchedule {
            simdgroups: Some(4),
            ..AttentionSchedule::NEUTRAL
        };

        let granted = executes_for(&EmitKnobs::default().with_attention_schedule(asked));

        assert_eq!(executes().attention_schedule, AttentionSchedule::NEUTRAL);
        assert_eq!(granted.attention_schedule, asked);
        assert_eq!(
            granted.with_attention_schedule(AttentionSchedule::NEUTRAL),
            executes()
        );
    }

    #[test]
    fn metal_packed_row_geometry_facts_follow_the_knobs_the_plan_renders_under() {
        let knobs = EmitKnobs::default()
            .with_packed_k_split(2)
            .with_packed_rows_ksplit(3)
            .with_packed_lane_run_bytes(0);

        let granted = executes_for(&knobs);

        assert_eq!(granted.packed_k_split_max, Some(2));
        assert_eq!(granted.packed_rows_ksplit, Some(3));
        assert_eq!(granted.packed_lane_run_bytes, Some(0));
        assert_eq!(
            granted.packed_scalar_run,
            u32::try_from(crate::sized::PACKED_ROW_SCALAR_RUN).ok()
        );
        assert_eq!(executes(), executes_for(&EmitKnobs::default()));
        assert_eq!(granted.attention_group_threads_max, Some(512));
    }

    #[test]
    fn metal_unsafe_expert_sources_fact_follows_the_knob_and_changes_nothing_else() {
        let off = executes_for(&EmitKnobs::default());
        let on = executes_for(&EmitKnobs::default().with_enable_unsafe_metal_expert_sources(true));

        assert!(!off.unsafe_expert_sources);
        assert!(on.unsafe_expert_sources);
        assert_eq!(on.with_unsafe_expert_sources(false), off);
    }

    fn tiled_disabled_formats(knobs: &EmitKnobs) -> Vec<NumericFormat> {
        let granted = executes_for(knobs);
        NumericFormat::ALL
            .iter()
            .copied()
            .filter(|format| granted.tiled_gemm_disables(format))
            .collect()
    }

    #[test]
    fn metal_tiled_gemm_fact_names_exactly_the_formats_the_classifier_refuses_per_knob_cell() {
        let own = NumericFormat::ALL[0];
        let other = NumericFormat::ALL[1];
        let q4_0_off = EmitKnobs::default().with_tiled_gemm_q4_0(false);
        let switched = tiled_disabled_formats(&q4_0_off);
        assert_eq!(switched.len(), 1, "the q4_0 knob names exactly one format");
        let knob_format = switched[0];

        assert_eq!(
            tiled_disabled_formats(&EmitKnobs::default()),
            Vec::<NumericFormat>::new()
        );
        let own_off = EmitKnobs::default().with_tiled_gemm_disable(alloc::vec![own]);
        assert_eq!(tiled_disabled_formats(&own_off), alloc::vec![own]);
        let other_off = EmitKnobs::default().with_tiled_gemm_disable(alloc::vec![other]);
        assert_eq!(tiled_disabled_formats(&other_off), alloc::vec![other]);
        let knob_named = EmitKnobs::default().with_tiled_gemm_disable(alloc::vec![knob_format]);
        assert_eq!(tiled_disabled_formats(&knob_named), switched);
        let both = q4_0_off.with_tiled_gemm_disable(alloc::vec![own]);
        let expected: Vec<NumericFormat> = NumericFormat::ALL
            .iter()
            .copied()
            .filter(|format| *format == own || *format == knob_format)
            .collect();
        assert_eq!(tiled_disabled_formats(&both), expected);
        assert_eq!(executes_for(&EmitKnobs::default()).tiled_gemm_disabled, 0);
    }

    #[cfg(feature = "metal-tiled-gemm")]
    #[test]
    fn metal_tiled_contraction_facts_equal_the_inputs_the_classifier_reads_per_knob_cell() {
        use crate::msl::emit_and_classify::tiled_gemm_extent_multiple;
        use crate::msl::expert_grouped_gemm::GROUPED_MAX_TOKEN_AXES;
        use crate::msl::{tiled_gemm_block_k_chunk_aligned, tiled_gemm_codec_chunk_width};

        let stage = HARDWARE[WORD.index()];
        let cells = [
            EmitKnobs::default(),
            EmitKnobs::default().with_tiled_gemm_q4_0(false),
            EmitKnobs::default().with_tiled_gemm_dense(false),
            EmitKnobs::default().with_grouped_gemm_dequant_out(Some(stage)),
        ];
        let mut compared = 0_usize;

        for knobs in &cells {
            let tiled = executes_for(knobs)
                .contraction
                .expect("metal states contraction limits")
                .tiled;
            for format in NumericFormat::every() {
                let aligned = tiled_gemm_block_k_chunk_aligned(
                    crate::sized::TILED_GEMM_BLOCK_K,
                    tiled_gemm_codec_chunk_width(format),
                );
                let expected = tiled_gemm_extent_multiple(format)
                    .filter(|_| aligned)
                    .map(|extent| extent as u32);
                assert_eq!(tiled.block_extent(&format), expected);
                assert!(
                    tiled.block_extent(&format).is_none() || aligned,
                    "{format:?} is listed with a staging chunk the configured block_k overruns"
                );
                compared += 1;
                let Some(layout) = format.block_layout() else {
                    continue;
                };
                assert_eq!(
                    tiled.excludes(&layout),
                    !knobs.tiled_gemm_q4_0 && KNOB_SWITCHED_LAYOUTS.contains(&layout)
                );
            }
            assert_eq!(tiled.weight_stage_override, knobs.grouped_gemm_dequant_out);
            assert_eq!(tiled.dense_admitted, knobs.tiled_gemm_dense);
            assert_eq!(
                tiled.max_grouped_token_axes,
                u32::try_from(GROUPED_MAX_TOKEN_AXES).ok()
            );
            assert_eq!(tiled.block_k, Some(crate::sized::TILED_GEMM_BLOCK_K));
            assert_eq!(
                tiled.gathered_without_grouped,
                cfg!(feature = "metal-grouped-gemm") || cfg!(feature = "metal-gathered-packed-row")
            );
        }

        assert!(compared > 0, "at least one block layout is compared");
    }

    #[test]
    fn metal_elementwise_plan_facts_are_a_32_bit_coordinate_and_the_reciprocal_window() {
        let granted = executes();

        assert_eq!(granted.elementwise_coordinate_bytes, Some(4));
        assert_eq!(
            granted.elementwise_reciprocal_min,
            Some(crate::sized::ELEMENTWISE_RECIPROCAL_MIN_ELEMENTS)
        );
        assert_eq!(
            granted.elementwise_reciprocal_max,
            Some(RECIPROCAL_DECOMPOSITION_MAX_ELEMENTS)
        );
    }

    #[test]
    fn metal_hardware_rows_are_the_rows_its_scalar_table_spells_and_its_word_is_one_of_them() {
        let spelled = SCALAR_SPELLINGS
            .iter()
            .enumerate()
            .filter(|(_, spelling)| spelling.is_some())
            .fold(0_u32, |mask, (index, _)| mask | (1 << index));

        let granted = executes();

        assert_ne!(spelled, 0, "metal spells at least one row");
        assert_eq!(granted.hardware_rows, spelled);
        assert_eq!(granted.word_layout, Some(HARDWARE[WORD.index()]));
        assert!(SCALAR_SPELLINGS[WORD.index()].is_some());
        assert_eq!(
            granted.hardware_rows & (1 << WORD.index()),
            1 << WORD.index()
        );
    }

    #[test]
    fn metal_buffer_rows_are_spelled_rows_and_include_the_word() {
        let granted = executes();

        assert_eq!(granted.buffer_rows, buffer_rows());
        assert_eq!(granted.buffer_rows & !granted.hardware_rows, 0);
        assert!(BUFFER_SCALARS.contains(&WORD));
        assert!(
            BUFFER_SCALARS
                .iter()
                .all(|row| SCALAR_SPELLINGS[row.index()].is_some())
        );
        assert_eq!(
            granted.buffer_row(&HARDWARE[WORD.index()]),
            granted.word_layout
        );
    }

    #[test]
    fn metal_schedule_facts_equal_the_sized_simd_width_and_level_stage_budget() {
        let granted = executes();

        assert_eq!(granted.wave_width, Some(crate::sized::SIMD_WIDTH as u32));
        assert_eq!(granted.multiprocessors, None);
        assert_eq!(
            granted.activation_rows_per_fold,
            Some(crate::sized::PACKED_ROW_ACTIVATION_GROUP as u32)
        );
        assert_eq!(
            granted.stage_budget_bytes,
            Some(crate::sized::PACKED_ROW_LEVEL_STAGE_BUDGET_BYTES as u64)
        );
        assert_eq!(
            granted.packed_row_simdgroups,
            u32::try_from(packed_row_nsg_factor()).ok()
        );
    }
}
