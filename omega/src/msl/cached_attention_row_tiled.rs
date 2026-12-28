use super::cached_attention_flash_tiled::render_cached_attention_flash_tiled;
use crate::attention_geometry::{has_ninth_operand, merged_single_range};
use super::layout_render::{
    block_element_msl, hardware_type, layout_load_msl, readable_block_layout, readable_scalar_cache,
};
use super::signature_tokens_prelude::{QUERY_STAGE_PAD, query_tile_staged};
use super::*;
use super::dialect::Msl;
use crate::render::{Dialect, HardwareScalar, float_text, render_fragments};
use proxima_numeric::float_layout::FloatLayout;
use proxima_tensor::bind::ScorePlanes;

/// `omega_cache_element(base, element)`: element `element` of the cache at `base`, as binary32,
/// defined from the cache's own description: the layout load of a scalar of whole bytes, the block
/// accessor of a readable block layout, or a plain read when the cache is binary32 (the branches that
/// call it are dead there). One definition serves every format the row-tiled kernel reads.
fn cache_element_helper(cached_kv_codec: Option<Codec>) -> String {
    let Some(format) = cached_kv_codec else {
        return String::from(
            "inline float omega_cache_element(device const uchar* base, long element) { return ((device const float*)base)[element]; }\n",
        );
    };
    if let Some((layout, storage)) = readable_scalar_cache(&format) {
        return scalar_element_helper(layout, storage, "omega_cache");
    }
    match readable_block_layout(&format) {
        Some(layout) => format!(
            "{}inline float omega_cache_element(device const uchar* base, long element) {{ return omega_cache_block(base + (element / {elements}L) * {bytes}L, (uint)(element % {elements}L)); }}\n",
            block_element_msl(layout, "omega_cache_block"),
            elements = layout.elements,
            bytes = layout.block_bytes,
        ),
        None => String::new(),
    }
}

fn scalar_element_helper(layout: FloatLayout, storage: &str, prefix: &str) -> String {
    let word = super::layout_render::accumulation_word();
    format!(
        "{}inline {word} {prefix}_element(device const uchar* base, long element) {{ return {prefix}_code((uint)((device const {storage}*)base)[element]); }}\n",
        layout_load_msl(layout, &format!("{prefix}_code"))
    )
}

/// The MSL scalar a matrix-multiply fragment of `format` holds: the one place the row-tiled
/// kernel's operand, probability and accumulator widths are spelled, each read off a proxima-numeric
/// [`Codec`] so llama.cpp's binary16 operands over binary32 accumulators (`fa_f16.metal` `FA_TYPES`)
/// is a choice of formats, not a literal in the kernel text.
fn fragment_scalar_type(format: Codec) -> &'static str {
    match format {
        Codec::Float16 => "half",
        _ => "float",
    }
}

/// The fragment load every described cache layout shares: element `offset + r * stride + c` of the
/// cache at `base`, decoded by `omega_cache_element`, which [`cache_element_helper`] defines from the
/// cache's own description.
const CACHE_MATRIX_HELPER: &str = r#"
inline void omega_cache_load_matrix(thread @FRAGMENT_WORD@& destination, device const uchar* base, long offset, ulong stride, ushort lane, bool transposed) {
    short quad = (short)(lane / 4); short row = (short)((quad & 4) + ((lane / 2) % 4)); short column = (short)((quad & 2) * 2 + (lane % 2) * 2);
    if (transposed) {
        destination.thread_elements()[0] = @KEY_ELEMENT@(base, offset + (long)(column) * stride + row);
        destination.thread_elements()[1] = @KEY_ELEMENT@(base, offset + (long)(column + 1) * stride + row);
    } else {
        destination.thread_elements()[0] = omega_cache_element(base, offset + (long)row * stride + column);
        destination.thread_elements()[1] = omega_cache_element(base, offset + (long)row * stride + column + 1);
    }
}
inline @FRAGMENT_WORD@ omega_widen_fragment(@FRAGMENT_NARROW@ narrow) { @FRAGMENT_WORD@ wide; wide.thread_elements()[0] = float(narrow.thread_elements()[0]); wide.thread_elements()[1] = float(narrow.thread_elements()[1]); return wide; }
inline float omega_key_scalar(device const float* source) { return *source; }
inline float omega_key_scalar(device const half* source) { return float(*source); }
inline void omega_cache_load_key_matrix(thread @FRAGMENT_WORD@& destination, device const uchar* base, long offset, ulong stride, ushort lane, long rows_left) {
    short quad = (short)(lane / 4); short row = (short)((quad & 4) + ((lane / 2) % 4)); short column = (short)((quad & 2) * 2 + (lane % 2) * 2);
    long last_key = max(rows_left - 1L, 0L);
    destination.thread_elements()[0] = @KEY_ELEMENT@(base, offset + min((long)column, last_key) * (long)stride + row);
    destination.thread_elements()[1] = @KEY_ELEMENT@(base, offset + min((long)column + 1L, last_key) * (long)stride + row);
}
template <typename Matrix, typename Source>
inline void omega_load_key_matrix(thread Matrix& destination, device const Source* source, ulong stride, ushort lane, long rows_left) {
    short quad = (short)(lane / 4); short row = (short)((quad & 4) + ((lane / 2) % 4)); short column = (short)((quad & 2) * 2 + (lane % 2) * 2);
    long last_key = max(rows_left - 1L, 0L);
    destination.thread_elements()[0] = omega_key_scalar(source + min((long)column, last_key) * (long)stride + row);
    destination.thread_elements()[1] = omega_key_scalar(source + min((long)column + 1L, last_key) * (long)stride + row);
}
inline void omega_zero_padded_value_rows(thread @FRAGMENT_WORD@& value, long key_start, long valid_end, ushort lane) {
    short quad = (short)(lane / 4); short row = (short)((quad & 4) + ((lane / 2) % 4));
    if (key_start + row >= valid_end) {
        value.thread_elements()[0] = 0.0f;
        value.thread_elements()[1] = 0.0f;
    }
}
"#;

/// The split-KV partial for [`CachedAttentionForm::TwoRangeRowTiled`]: one
/// threadgroup per `(kv_head, row tile, split)` of `simdgroups` simdgroups,
/// for `K = query_rows = new_key_rows` rows, from a verify of two rows to a
/// whole prompt. Where
/// [`render_cached_attention_decode_split`](super::render_cached_attention_decode_split)
/// gives every `(query row, query head)` its own threadgroup and so re-reads
/// every K and V byte once per row, this walks the keys in `keys_per_block`
/// blocks and scores each block against a whole tile of query vectors.
///
/// Each simdgroup owns a slice of the K block's 8-key fragments for Q.K^T (even
/// and odd rotary plane as two accumulations into one score fragment), an online
/// softmax runs per query vector with the per-row window mask, and P.V
/// accumulates into 8x8 output fragments that each simdgroup keeps in registers
/// for the output columns it owns, rescaled in place by the softmax's per-row
/// factor (the lane-to-row map of an 8x8 fragment is the one MLX's steel
/// attention uses). A vector block is eight heads of one query row when the query
/// groups fill whole blocks, and eight consecutive rows of one head otherwise
/// (a query-group size of two), so every group size shares one kernel. The cached
/// range, then the new range, are walked with the same fragment code; the keys of
/// the new range past its last whole 8-key fragment run on a scalar tail, so no
/// fragment reads past the in-graph new keys. A block no row of the tile can
/// see, above its causal diagonal or below its window, is never visited, and the
/// heaviest tiles are dispatched first. `u.splits == 1` stores the normalized
/// rows into `out`; above that the unnormalized partial plus `(max, sum)` go to
/// the interleaved scratch layout [`super::render_cached_attention_merge`] reads
/// back, the same layout the decode split writes.
///
/// Composes `simdgroup_matrix` MMA (Metal), llama.cpp's non-vec flash attention
/// block structure (`kernel_flash_attn_ext`, `fa_common.metal`), the decode
/// split's scalar pass for the tail, and the shared merge. The row count, the
/// live cached rows and the split count are read at run time, so one compiled
/// kernel serves every K and every bucket.
///
/// The operand precision of the two matrix multiplies is `[attention_rows].mma_precision`:
/// `float` multiplies `simdgroup_float8x8` fragments; `half` narrows each fragment to
/// `simdgroup_half8x8` as it is loaded (the `simdgroup_load` overloads in
/// [`HALF_OPERAND_HELPERS`]) and still accumulates into `simdgroup_float8x8`. Cached
/// K/V storage is independent: F32 loads directly, while BF16 and BF8 widen into
/// float fragments before the selected MMA operand conversion. New-range buffers,
/// softmax and output accumulation remain F32. This is not llama.cpp's F16 K/V path.
pub(super) fn render_cached_attention_row_tiled(
    resolved: &BoundOp,
    entry: &str,
    tile: (u64, u64, u64),
    codecs: (Option<Codec>, Option<Codec>),
    mma_selection: AttentionMmaSelection,
    row_schedule: AttentionRowSchedule,
    flash_qk_operand: Option<FloatLayout>,
) -> Result<String, EmitError> {
    let half_operands = match mma_selection {
        AttentionMmaSelection::Legacy => crate::sized::ATTENTION_ROWS_MMA_HALF,
        #[cfg(feature = "metal-attn-variants")]
        AttentionMmaSelection::F32 => false,
        #[cfg(feature = "metal-attn-variants")]
        AttentionMmaSelection::F16 => true,
    };
    render_cached_attention_row_tiled_with(
        resolved,
        entry,
        tile,
        half_operands,
        codecs,
        row_schedule,
        flash_qk_operand,
    )
}

pub(super) fn render_cached_attention_row_tiled_with(
    resolved: &BoundOp,
    entry: &str,
    (rows_per_threadgroup, simdgroups, block): (u64, u64, u64),
    half_operands: bool,
    (key_codec, cached_kv_codec): (Option<Codec>, Option<Codec>),
    row_schedule: AttentionRowSchedule,
    flash_qk_operand: Option<FloatLayout>,
) -> Result<String, EmitError> {
    let BoundOpKind::CachedAttention {
        query_rows,
        kv_heads,
        query_groups,
        head_dim,
        rotary_dim,
        scale,
        cached_lower_inclusive,
        new_upper_inclusive,
        attention_sink,
        planes,
        ..
    } = &resolved.kind
    else {
        return Err(EmitError::RenderKindMismatch {
            node: resolved.node,
            expected: "cached_attention_row_tiled",
            found: resolved.kind.name(),
        });
    };
    let whole = *planes == ScorePlanes::Whole;
    #[cfg(feature = "metal-attn-variants")]
    if whole && !row_schedule.is_legacy() {
        return Err(EmitError::CachedAttentionKvReuseNotSupported {
            node: resolved.node,
            reason: "a whole plane is read by the legacy row-tiled schedule only",
        });
    }
    validate_attention_split_limit(resolved.node, crate::sized::ATTENTION_SPLIT_MAX)?;
    if resolved.dtype != DType::FLOAT32 {
        return Err(EmitError::UnsupportedDType {
            node: resolved.node,
            dtype: resolved.dtype,
            backend: "metal",
        });
    }
    let pass_present = rotary_dim < head_dim;
    let pass_dim = head_dim.saturating_sub(*rotary_dim);
    let merged_range = merged_single_range(&resolved.kind);
    let ninth = has_ninth_operand(&resolved.kind);
    let mixed = key_codec != cached_kv_codec;
    if row_schedule.for_op(&resolved.kind).is_flash() {
        if mixed {
            return Err(EmitError::CachedAttentionKvCodecNotSupported {
                node: resolved.node,
                reason: "flash attention requires matching cache formats",
            });
        }
        if pass_present {
            return Err(EmitError::CachedAttentionKvReuseNotSupported {
                node: resolved.node,
                reason: "a partial-rotary head is read by the legacy row-tiled schedule only",
            });
        }
        if merged_range {
            return Err(EmitError::CachedAttentionKvReuseNotSupported {
                node: resolved.node,
                reason: "a merged single range is read by the legacy row-tiled schedule only",
            });
        }
        return render_cached_attention_flash_tiled(
            resolved,
            entry,
            cached_kv_codec,
            flash_qk_operand,
        );
    }
    let cached_lower = if *cached_lower_inclusive == i64::MIN {
        "-9223372036854775807L".to_string()
    } else {
        format!("{cached_lower_inclusive}L")
    };
    // the staged query carries an even and an odd half plane; a whole plane reads the query from device
    let stages_query = !whole
        && query_tile_staged(
            rows_per_threadgroup,
            *query_groups,
            *head_dim,
            block,
            crate::sized::CACHED_ATTENTION_THREADGROUP_MEMORY_BYTES,
            crate::sized::ATTENTION_ROWS_MAX_STAGED_QUERY_BYTES,
        );
    #[cfg(feature = "metal-attn-variants")]
    let shared_k = row_schedule.has_shared_k();
    #[cfg(feature = "metal-attn-variants")]
    let shared_v = row_schedule.is_shared_kv();
    #[cfg(feature = "metal-attn-variants")]
    let query_parallel_rows = row_schedule.is_simdgroup_rows();
    #[cfg(feature = "metal-attn-variants")]
    let prefetch_next_block = row_schedule.is_prefetch_next_block();
    #[cfg(feature = "metal-attn-variants")]
    let simd_per_head = row_schedule.is_per_head_topology();
    #[cfg(not(feature = "metal-attn-variants"))]
    let shared_k = false;
    #[cfg(not(feature = "metal-attn-variants"))]
    let shared_v = false;
    #[cfg(not(feature = "metal-attn-variants"))]
    let query_parallel_rows = false;
    #[cfg(not(feature = "metal-attn-variants"))]
    let prefetch_next_block = false;
    #[cfg(not(feature = "metal-attn-variants"))]
    let simd_per_head = false;
    #[cfg(not(feature = "metal-attn-variants"))]
    let _ = row_schedule;
    // the width of one score plane: half a head for the even and odd planes, a whole head for one plane
    let half_dim = if whole { *head_dim } else { *rotary_dim / 2 };
    let depth_unroll = if (half_dim / 8).is_multiple_of(2) {
        2
    } else {
        1
    };
    let query_blocks = if !(*query_groups).is_multiple_of(8) {
        (rows_per_threadgroup / 8) * *query_groups
    } else {
        (rows_per_threadgroup * *query_groups) / 8
    };
    let query_owner_rows = shared_v || query_parallel_rows || prefetch_next_block;
    let score_vectors = if shared_k || query_owner_rows {
        query_blocks.div_ceil(simdgroups)
    } else {
        query_blocks
    };
    let query_owner_accumulator_fragments = (*head_dim / 8) * score_vectors;
    if query_owner_rows
        && query_owner_accumulator_fragments > crate::sized::ATTENTION_ROWS_ACCUMULATOR_FRAGMENTS
    {
        if query_parallel_rows {
            return Err(EmitError::CachedAttentionQueryParallelismNotSupported {
                node: resolved.node,
                query_rows: *query_rows,
                reason: "simdgroup row ownership exceeds the configured accumulator-fragment budget",
            });
        }
        return Err(EmitError::CachedAttentionKvReuseNotSupported {
            node: resolved.node,
            reason: "shared K/V query ownership exceeds the configured accumulator-fragment budget",
        });
    }
    let shared_k_bytes = if shared_k {
        2 * block * 8 * depth_unroll * if half_operands { 2 } else { 4 }
    } else {
        0
    };
    let operand_bytes = if half_operands { 2 } else { 4 };
    let prefetch_bytes = if prefetch_next_block {
        2 * block * *head_dim * operand_bytes
    } else {
        0
    };
    let base_threadgroup_bytes = row_tile_bytes(rows_per_threadgroup, *query_groups, block)
        + if stages_query {
            query_stage_bytes(rows_per_threadgroup, *query_groups, *head_dim)
        } else {
            0
        };
    let shared_kv_bytes = base_threadgroup_bytes + shared_k_bytes;
    let value_fragment_bytes = 64 * if half_operands { 2 } else { 4 };
    let shared_v_dimension_blocks = if shared_v {
        let available =
            crate::sized::CACHED_ATTENTION_THREADGROUP_MEMORY_BYTES.saturating_sub(shared_kv_bytes);
        (available / value_fragment_bytes).min(*head_dim / 8)
    } else {
        1
    };
    let shared_v_bytes = if shared_v {
        shared_v_dimension_blocks * value_fragment_bytes
    } else {
        0
    };
    let threadgroup_bytes = shared_kv_bytes + shared_v_bytes + prefetch_bytes;
    if prefetch_next_block
        && threadgroup_bytes > crate::sized::CACHED_ATTENTION_THREADGROUP_MEMORY_BYTES
    {
        return Err(EmitError::CachedAttentionPrefetchNotSupported {
            node: resolved.node,
            required_bytes: threadgroup_bytes,
            available_bytes: crate::sized::CACHED_ATTENTION_THREADGROUP_MEMORY_BYTES,
            reason: "double-buffered K/V staging exceeds the configured threadgroup-memory budget",
        });
    }
    if shared_v && shared_v_dimension_blocks == 0 {
        return Err(EmitError::CachedAttentionKvReuseNotSupported {
            node: resolved.node,
            reason: "shared K/V staging exceeds the configured threadgroup-memory budget",
        });
    }
    if threadgroup_bytes > crate::sized::CACHED_ATTENTION_THREADGROUP_MEMORY_BYTES {
        return Err(EmitError::CachedAttentionKvReuseNotSupported {
            node: resolved.node,
            reason: "shared K staging exceeds the configured threadgroup-memory budget",
        });
    }
    let cached_type = row_tiled_cached_type(cached_kv_codec).ok_or(
        EmitError::CachedAttentionKvCodecNotSupported {
            node: resolved.node,
            reason: ROW_TILED_KV_REASON,
        },
    )?;
    for format in [key_codec.as_ref(), cached_kv_codec.as_ref()].into_iter().flatten() {
        let rotary_width = if pass_present { *rotary_dim } else { *head_dim };
        for width in [*head_dim, rotary_width] {
            let width = width.checked_mul(*kv_heads).ok_or(
                EmitError::CachedAttentionKvCodecNotSupported {
                    node: resolved.node,
                    reason: ROW_TILED_KV_REASON,
                },
            )?;
            cached_attention_row_tiled_reads(format, width).map_err(|reason| {
                EmitError::CachedAttentionKvCodecNotSupported {
                    node: resolved.node,
                    reason,
                }
            })?;
        }
    }
    let native_half_cache = !mixed && cached_kv_codec
        .as_ref()
        .and_then(readable_scalar_cache)
        .is_some_and(|(layout, _)| hardware_type(&layout) == Some("half"));
    let narrow_cache = cached_kv_codec.is_some();
    let operand_format = if half_operands {
        Codec::Float16
    } else {
        Codec::Float32
    };
    let operand_row = if half_operands {
        HardwareScalar::narrowest(&Msl)
    } else {
        HardwareScalar::widest(&Msl)
    };
    let operand_fragment = operand_row
        .and_then(|row| Msl.fragment_type(row))
        .ok_or_else(|| fragment_refusal("fragment_type"))?;
    let element = type_token(resolved.node, resolved.dtype)?;
    // the pass triple follows the ninth operand and precedes the sink, so each buffer after it moves up three
    let pass_shift = if pass_present { 3 } else { 0 };
    let pass_first = 8 + usize::from(ninth);
    let pass_param = if pass_present {
        format!(
            "device const {element}* pass_query [[buffer({})]], device const {element}* pass_cached_key [[buffer({})]], device const {element}* pass_new_key [[buffer({})]], ",
            pass_first,
            pass_first + 1,
            pass_first + 2
        )
    } else {
        String::new()
    };
    let (sink_param, sink_init, out_buffer, uniforms_buffer) = match (*attention_sink, ninth) {
        (true, _) => (
            format!("device const {element}* in9 [[buffer({})]], ", 9 + pass_shift),
            SINK_INIT,
            (10 + pass_shift).to_string(),
            (11 + pass_shift).to_string(),
        ),
        (false, true) => (String::new(), "", (9 + pass_shift).to_string(), (10 + pass_shift).to_string()),
        (false, false) => (String::new(), "", (8 + pass_shift).to_string(), (9 + pass_shift).to_string()),
    };
    // an op with eight operands has no cached range, so the ninth operand's live count is the constant 0
    let live_init = if ninth { "(long)in8[0]" } else { "0L" };
    let plane_width = match (whole, pass_present) {
        (true, _) => "head_dim".to_string(),
        (false, true) => half_dim.to_string(),
        (false, false) => "head_dim / 2".to_string(),
    };
    let (pass_constants, pass_key_decl, new_pass_key) = if pass_present {
        (
            format!(" constexpr long pass_dim = {pass_dim}; constexpr long pass_depth_unroll = (((pass_dim / 8) % 2 == 0) && depth_unroll == 2) ? 2 : 1; constexpr long pass_query_stride = rows_in_fragment ? kv_heads * query_groups * pass_dim : pass_dim;"),
            format!("            device const {element}* pass_key = mode == 0L ? (device const {element}*)pass_cached_key : @NEW_PASS_KEY@;\n"),
            if merged_range { "(pass_new_key + live * (kv_heads * pass_dim))".to_string() } else { "pass_new_key".to_string() },
        )
    } else {
        (String::new(), String::new(), String::new())
    };
    // the merged range's new rows start at merged row `live` and its causal bound is the row itself, so the filler `new_upper_inclusive` is never rendered
    let (new_upper, new_key_even, new_key_odd, new_value) = if merged_range {
        (
            "0L".to_string(),
            "(in4 + live * (kv_heads * half_dim))".to_string(),
            "(in5 + live * (kv_heads * half_dim))".to_string(),
            "(in7 + live * (kv_heads * head_dim))".to_string(),
        )
    } else {
        (
            format!("{new_upper_inclusive}L"),
            "in4".to_string(),
            "in5".to_string(),
            "in7".to_string(),
        )
    };
    let substitutions = [
        ("@LIVE_OPEN@", String::new()),
        ("@LIVE_CLOSE@", String::new()),
        ("@LIVE@", live_init.to_string()),
        ("@ODD_GUARD@", String::new()),
        ("@PLANE_WIDTH@", plane_width),
        ("@PASS_PARAM@", pass_param),
        ("@PASS_CONSTANTS@", pass_constants),
        ("@PASS_KEY_DECL@\n", pass_key_decl),
        ("@NEW_PASS_KEY@", new_pass_key),
        ("@SINK_PARAM@", sink_param.to_string()),
        ("@SINK_INIT@", sink_init.to_string()),
        ("@OUT_BUFFER@", out_buffer.to_string()),
        ("@UNIFORMS_BUFFER@", uniforms_buffer.to_string()),
        ("@KV_TYPE@", if mixed { "uchar" } else { cached_type }.to_string()),
        (
            "@NARROW_TO_OPERAND_EVEN@",
            if half_operands {
                "narrow_fragment(even_float)"
            } else {
                "even_float"
            }
            .to_string(),
        ),
        (
            "@NARROW_TO_OPERAND_ODD@",
            if half_operands {
                "narrow_fragment(odd_float)"
            } else {
                "odd_float"
            }
            .to_string(),
        ),
        (
            "@NARROW_TO_OPERAND_VALUE@",
            if half_operands {
                "narrow_fragment(value_float)"
            } else {
                "value_float"
            }
            .to_string(),
        ),
        ("@NARROW_CACHE@", narrow_cache.to_string()),
        (
            "@GENERIC_CACHE@",
            (narrow_cache && !native_half_cache).to_string(),
        ),
        (
            "@MMA_HELPERS@",
            if half_operands {
                HALF_OPERAND_HELPERS
            } else {
                ""
            }
            .to_string(),
        ),
        ("@OPERAND@", operand_fragment),
        (
            "@OPERAND_SCALAR@",
            fragment_scalar_type(operand_format).to_string(),
        ),
        ("@F16_CACHE@", native_half_cache.to_string()),
        ("@KV_REUSE_SHARED_K@", shared_k.to_string()),
        ("@KV_REUSE_SHARED_V@", shared_v.to_string()),
        ("@QUERY_PARALLEL_ROWS@", query_parallel_rows.to_string()),
        ("@QUERY_OWNER_ROWS@", query_owner_rows.to_string()),
        ("@PREFETCH_NEXT_BLOCK@", prefetch_next_block.to_string()),
        ("@SIMD_TOPOLOGY_PER_HEAD@", simd_per_head.to_string()),
        (
            "@PREFETCH_KEY_ELEMENTS@",
            if prefetch_next_block {
                (block * half_dim).to_string()
            } else {
                "1".to_string()
            },
        ),
        (
            "@PREFETCH_VALUE_ELEMENTS@",
            if prefetch_next_block {
                (block * *head_dim).to_string()
            } else {
                "1".to_string()
            },
        ),
        (
            "@SHARED_K_LOAD@",
            if half_operands {
                "omega_load_shared_half"
            } else {
                "omega_load_shared_float"
            }
            .to_string(),
        ),
        (
            "@SHARED_K_ELEMENTS@",
            if shared_k {
                (block * 8 * depth_unroll).to_string()
            } else {
                "1".to_string()
            },
        ),
        (
            "@SHARED_V_LOAD@",
            if half_operands {
                "omega_load_shared_half"
            } else {
                "omega_load_shared_float"
            }
            .to_string(),
        ),
        (
            "@PREFETCH_LOAD@",
            if half_operands {
                "omega_load_prefetched_half"
            } else {
                "omega_load_shared_float"
            }
            .to_string(),
        ),
        (
            "@SHARED_V_ELEMENTS@",
            (64 * shared_v_dimension_blocks).to_string(),
        ),
        (
            "@SHARED_V_DIMENSION_BLOCKS@",
            shared_v_dimension_blocks.to_string(),
        ),
        ("@ENTRY@", entry.to_string()),
        ("@KV_HEADS@", kv_heads.to_string()),
        ("@QUERY_GROUPS@", query_groups.to_string()),
        ("@HEAD_DIM@", head_dim.to_string()),
        ("@SCALE@", float_text(&Msl, *scale)),
        ("@CACHED_LOWER@", cached_lower),
        ("@NEW_UPPER@", new_upper),
        ("@NEW_KEY_EVEN@", new_key_even),
        ("@NEW_KEY_ODD@", new_key_odd),
        ("@NEW_VALUE@", new_value),
        ("@TILE_ROWS@", rows_per_threadgroup.to_string()),
        ("@STAGE_QUERY@", stages_query.to_string()),
        ("@QUERY_STAGE_PAD@", QUERY_STAGE_PAD.to_string()),
        ("@SIMDGROUPS@", simdgroups.to_string()),
        ("@BLOCK@", block.to_string()),
        (
            "@SPLIT_KEYS@",
            crate::sized::ATTENTION_ROWS_KEYS_PER_SPLIT.to_string(),
        ),
    ];
    let mut source = String::new();
    preamble(&mut source);
    source.push_str(&cache_element_helper(cached_kv_codec));
    // The transposed loads and the partial final tile read keys. Value
    // fragments are never transposed. Dispatch selects this pair at build time.
    let key_element = if !mixed {
        "omega_cache_element"
    } else if let Some((layout, storage)) = key_codec.as_ref().and_then(readable_scalar_cache) {
        source.push_str(&scalar_element_helper(layout, storage, "omega_key"));
        "omega_key_element"
    } else {
        use core::fmt::Write as _;
        let layout = key_codec.as_ref().and_then(readable_block_layout).ok_or(
            EmitError::CachedAttentionKvCodecNotSupported {
                node: resolved.node,
                reason: ROW_TILED_KV_REASON,
            },
        )?;
        source.push_str(&block_element_msl(layout, "omega_key_block"));
        let scalar = super::layout_render::accumulation_word();
        let _ = writeln!(
            source,
            "inline {scalar} omega_key_element(device const uchar* base, long element) {{ return omega_key_block(base + (element / {elements}L) * {bytes}L, (uint)(element % {elements}L)); }}",
            elements = layout.elements,
            bytes = layout.block_bytes,
        );
        "omega_key_element"
    };
    let mut chunks = CACHE_MATRIX_HELPER.split("@KEY_ELEMENT@");
    source.push_str(chunks.next().unwrap_or_default());
    for chunk in chunks {
        source.push_str(key_element);
        source.push_str(chunk);
    }
    if !half_operands {
        source.push_str(SHARED_K_FLOAT_HELPER);
    }
    let (score_planes, tail_planes) = score_plane_texts(pass_present);
    let template = ROW_TILED_KERNEL
        .replace("@SCORE_PLANES@\n", &score_planes)
        .replace("@TAIL_PLANES@\n", &tail_planes);
    let mut body = if whole {
        without_odd_plane(&template)
    } else {
        template
    };
    if !ninth {
        body = without_live_operand(&body);
    }
    for (token, value) in &substitutions {
        body = body.replace(token, value);
    }
    source.push_str(&split_step_loop_with(resolved.node, &body, ninth)?);
    render_fragments(&Msl, &source).map_err(fragment_refusal)
}

// the names one score plane reads: its width, its query and key sources and which load paths it takes. The rotary pair plane
// is the head the kernel always had; the pass plane reads plain device memory, so the staged query, the prefetched keys and
// the narrow caches (K and V caches hold only the rotary pair planes) are off for it.
const PAIR_PLANE: [(&str, &str); 14] = [
    ("@P_WIDTH@", "half_dim"),
    ("@P_UNROLL@", "depth_unroll"),
    ("@P_QEVEN@", "in0"),
    ("@P_QODD@", "in1"),
    ("@P_QSTRIDE@", "query_stride"),
    ("@P_KEY_EVEN@", "key_even"),
    ("@P_KEY_ODD@", "key_odd"),
    ("@P_STAGE@", "stage_query"),
    ("@P_PREFETCH@", "prefetch_next_block"),
    ("@P_GENERIC@", "@GENERIC_CACHE@"),
    ("@P_F16@", "@F16_CACHE@"),
    ("@P_NEW_EVEN@", "@NEW_KEY_EVEN@"),
    ("@P_NEW_ODD@", "@NEW_KEY_ODD@"),
    ("@P_SUFFIX@", ""),
];

const PASS_PLANE: [(&str, &str); 14] = [
    ("@P_WIDTH@", "pass_dim"),
    ("@P_UNROLL@", "pass_depth_unroll"),
    ("@P_QEVEN@", "pass_query"),
    ("@P_QODD@", "pass_query"),
    ("@P_QSTRIDE@", "pass_query_stride"),
    ("@P_KEY_EVEN@", "pass_key"),
    ("@P_KEY_ODD@", "pass_key"),
    ("@P_STAGE@", "false"),
    ("@P_PREFETCH@", "false"),
    ("@P_GENERIC@", "false"),
    ("@P_F16@", "false"),
    ("@P_NEW_EVEN@", "@NEW_PASS_KEY@"),
    ("@P_NEW_ODD@", "@NEW_PASS_KEY@"),
    ("@P_SUFFIX@", "_pass"),
];

fn plane_text(template: &str, tokens: &[(&str, &str)], odd_plane: bool) -> String {
    let mut text = if odd_plane {
        template.to_string()
    } else {
        without_odd_plane(template)
    };
    for (token, value) in tokens {
        text = text.replace(token, value);
    }
    text
}

/// The score loop and the tail dot of every plane the op reads, in order: the rotary pair planes, then the pass plane when
/// only part of the head rotates. Each plane adds into the same score fragment and the same tail accumulator.
fn score_plane_texts(pass_present: bool) -> (String, String) {
    let mut score = plane_text(SCORE_PLANE_LOOP, &PAIR_PLANE, true);
    let mut tail = plane_text(TAIL_PLANE_DOT, &PAIR_PLANE, true);
    if pass_present {
        score.push_str(&plane_text(SCORE_PLANE_LOOP, &PASS_PLANE, false));
        tail.push_str(&plane_text(TAIL_PLANE_DOT, &PASS_PLANE, false));
    }
    (score, tail)
}

/// The refusal for a dialect that states no spelling for a fragment op.
fn fragment_refusal(op: &'static str) -> EmitError {
    EmitError::CachedAttentionVariantAxisNotSupported {
        axis: "matrix fragment",
        value: op,
    }
}

const ODD_GUARD_TOKEN: &str = "@ODD_GUARD@";
const LIVE_OPEN_TOKEN: &str = "@LIVE_OPEN@";
const LIVE_CLOSE_TOKEN: &str = "@LIVE_CLOSE@";

/// The kernel text for one whole plane: every line guarded by `@ODD_GUARD@` (a read of the odd
/// half plane) is removed, so the text holds no statement that cannot run.
fn without_odd_plane(template: &str) -> String {
    template
        .split_inclusive('\n')
        .filter(|line| !line.contains(ODD_GUARD_TOKEN))
        .collect()
}

/// The kernel text for an op with eight operands: the ninth-operand parameter between the
/// `@LIVE_*@` markers is removed. The paired text replaces the markers with nothing.
fn without_live_operand(kept: &str) -> String {
    match (kept.find(LIVE_OPEN_TOKEN), kept.find(LIVE_CLOSE_TOKEN)) {
        (Some(open), Some(close)) if open < close => format!(
            "{}{}",
            &kept[..open],
            &kept[close + LIVE_CLOSE_TOKEN.len()..]
        ),
        _ => kept.to_string(),
    }
}

pub(super) const HALF_OPERAND_HELPERS: &str = r#"
inline @FRAGMENT_NARROW@ narrow_fragment(@FRAGMENT_WORD@ wide) { @FRAGMENT_NARROW@ narrowed; narrowed.thread_elements()[0] = half(wide.thread_elements()[0]); narrowed.thread_elements()[1] = half(wide.thread_elements()[1]); return narrowed; }
inline void simdgroup_load(thread @FRAGMENT_NARROW@& destination, device const float* source, ulong stride, ulong2 origin, bool transposed) { @FRAGMENT_WORD@ loaded; simdgroup_load(loaded, source, stride, origin, transposed); destination = narrow_fragment(loaded); }
inline void simdgroup_load(thread @FRAGMENT_NARROW@& destination, device const float* source, ulong stride) { @FRAGMENT_WORD@ loaded; simdgroup_load(loaded, source, stride); destination = narrow_fragment(loaded); }
inline void simdgroup_load(thread @FRAGMENT_NARROW@& destination, threadgroup const float* source, ulong stride) { @FRAGMENT_WORD@ loaded; simdgroup_load(loaded, source, stride); destination = narrow_fragment(loaded); }
inline void omega_load_shared_half(thread @FRAGMENT_NARROW@& destination, threadgroup const half* source, ulong stride, ushort lane) { short quad = (short)(lane / 4); short row = (short)((quad & 4) + ((lane / 2) % 4)); short column = (short)((quad & 2) * 2 + (lane % 2) * 2); destination.thread_elements()[0] = source[(long)row * stride + column]; destination.thread_elements()[1] = source[(long)row * stride + column + 1]; }
inline void omega_load_prefetched_half(thread @FRAGMENT_WORD@& destination, threadgroup const half* source, ulong stride, ushort lane) { short quad = (short)(lane / 4); short row = (short)((quad & 4) + ((lane / 2) % 4)); short column = (short)((quad & 2) * 2 + (lane % 2) * 2); destination.thread_elements()[0] = float(source[(long)row * stride + column]); destination.thread_elements()[1] = float(source[(long)row * stride + column + 1]); }
"#;

pub(super) const SHARED_K_FLOAT_HELPER: &str = r#"
inline void omega_load_shared_float(thread @FRAGMENT_WORD@& destination, threadgroup const float* source, ulong stride, ushort lane) { (void)lane; simdgroup_load(destination, source, stride); }
"#;

// the sink is the softmax reduction's initial state: one key of zero value, so the running maximum starts at the sink and the
// running sum at 1 (exp(sink - sink)); split 0 alone carries it so the cross-split merge counts it once per query head.
const SINK_INIT: &str = "if (split == 0L) {
            float sink = in9[kv_head * query_groups + head];
            row_maximum[index] = sink;
            row_sum[index] = (sink == -INFINITY) ? 0.0f : 1.0f;
        }";

const STEP_BODY_BEGIN: &str = "    //@STEP_BODY_BEGIN@\n";
const STEP_BODY_END: &str = "    //@STEP_BODY_END@\n";

/// Folds the per-step `mode` tests of one step-loop body to constants. `mode == 0L`
/// is the cached range and `mode` 1 or 2 the new range, so each phase knows which
/// side of every load site it is on and a narrow cache's loads and the f32
/// new-row loads stop sharing one live branch inside the unrolled K and V loops.
fn fold_step_mode(body: &str, cached_phase: bool) -> String {
    if cached_phase {
        body.replace("mode == 0L", "true")
            .replace("mode != 2L", "true")
            .replace("mode == 1L", "false")
            .replace("mode == 2L", "false")
    } else {
        body.replace("mode == 0L", "false")
    }
}

/// Splits the step loop into a cached and a new-rows phase. A false `cached_phase` leaves the first
/// out: a bind with no cached range never runs it, so its text is not rendered.
fn split_step_loop_with(
    node: NodeId,
    source: &str,
    cached_phase: bool,
) -> Result<String, EmitError> {
    let begin = source
        .find(STEP_BODY_BEGIN)
        .ok_or(EmitError::KernelTemplateMarkerMissing {
            node,
            marker: "STEP_BODY_BEGIN",
        })?;
    let end = source
        .find(STEP_BODY_END)
        .ok_or(EmitError::KernelTemplateMarkerMissing {
            node,
            marker: "STEP_BODY_END",
        })?;
    let body = &source[begin + STEP_BODY_BEGIN.len()..end];
    let mut out = String::with_capacity(source.len() + body.len());
    out.push_str(&source[..begin]);
    if cached_phase {
        out.push_str("    for (long step = 0L; step < cached_blocks; step++) {\n");
        out.push_str(&fold_step_mode(body, true));
        out.push_str("    }\n");
    }
    out.push_str("    for (long step = cached_blocks; step < cached_blocks + new_blocks + tail_steps; step++) {\n");
    out.push_str("        long mode = step < cached_blocks + new_blocks ? 1L : 2L;\n");
    out.push_str(&fold_step_mode(body, false));
    out.push_str("    }\n");
    out.push_str(&source[end + STEP_BODY_END.len()..]);
    Ok(out)
}

const ROW_TILED_KERNEL: &str = r#"struct Uniforms { long total_elements; long splits; };@MMA_HELPERS@

#define FOR_UNROLL _Pragma("clang loop unroll(full)")

kernel void @ENTRY@(device const float* in0 [[buffer(0)]], device const float* in1 [[buffer(1)]], device const @KV_TYPE@* in2 [[buffer(2)]], device const @KV_TYPE@* in3 [[buffer(3)]], device const float* in4 [[buffer(4)]], device const float* in5 [[buffer(5)]], device const @KV_TYPE@* in6 [[buffer(6)]], device const float* in7 [[buffer(7)]], @LIVE_OPEN@device const float* in8 [[buffer(8)]], @LIVE_CLOSE@@PASS_PARAM@@SINK_PARAM@device float* out [[buffer(@OUT_BUFFER@)]], constant Uniforms& u [[buffer(@UNIFORMS_BUFFER@)]], uint tgid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort simdgroup_slot [[simdgroup_index_in_threadgroup]]) {
    constexpr long kv_heads = @KV_HEADS@; constexpr long query_groups = @QUERY_GROUPS@; constexpr long head_dim = @HEAD_DIM@; constexpr long half_dim = @PLANE_WIDTH@; constexpr float scale = @SCALE@; constexpr long cached_lower = @CACHED_LOWER@; constexpr long new_upper = @NEW_UPPER@;
    constexpr long tile_rows = @TILE_ROWS@; constexpr long simdgroups = @SIMDGROUPS@; constexpr long block = @BLOCK@; constexpr long split_keys = @SPLIT_KEYS@;
    constexpr bool rows_in_fragment = (query_groups % 8) != 0;
    constexpr long groups_per_row = rows_in_fragment ? 1 : query_groups / 8;
    constexpr long tile_blocks = rows_in_fragment ? (tile_rows / 8) * query_groups : (tile_rows * query_groups) / 8;
    constexpr long tile_vectors = tile_blocks * 8; constexpr long threads = simdgroups * 32;
    constexpr long dims_per_group = head_dim / 8 / simdgroups; constexpr long depth_unroll = ((half_dim / 8) % 2 == 0) ? 2 : 1;
    constexpr bool shared_k = @KV_REUSE_SHARED_K@; constexpr bool shared_v = @KV_REUSE_SHARED_V@; constexpr bool query_parallel_rows = @QUERY_PARALLEL_ROWS@; constexpr bool prefetch_next_block = @PREFETCH_NEXT_BLOCK@; constexpr bool simd_per_head = @SIMD_TOPOLOGY_PER_HEAD@; constexpr bool query_owner_rows = @QUERY_OWNER_ROWS@;
    constexpr long key_tiles_per_group = (block / 8) / simdgroups;
    constexpr long score_key_tiles = (shared_k || query_owner_rows) ? (block / 8) : key_tiles_per_group;
    constexpr long key_tiles_per_simdgroup = (!shared_k && query_owner_rows) ? (block / 8) : key_tiles_per_group;
    constexpr long score_vectors_per_simdgroup = query_owner_rows ? (tile_blocks + simdgroups - 1) / simdgroups : tile_blocks;
    constexpr long accumulator_dimensions = query_owner_rows ? (head_dim / 8) : dims_per_group;
    constexpr long accumulator_vectors = query_owner_rows ? score_vectors_per_simdgroup : tile_blocks;
    constexpr long query_stride = rows_in_fragment ? kv_heads * query_groups * half_dim : half_dim;@PASS_CONSTANTS@
    long splits = u.splits;
    long total_rows = u.total_elements / (kv_heads * query_groups);
    long tiles = (total_rows + tile_rows - 1L) / tile_rows;
    if ((long)tgid >= kv_heads * tiles * splits) { return; }
    long split = (long)tgid % splits;
    long tile = tiles - 1L - ((long)tgid / splits) % tiles;
    long kv_head = (long)tgid / (splits * tiles);
    long row0 = tile * tile_rows;
    long rows_here = min(tile_rows, total_rows - row0);
    long live = @LIVE@;
    long thread_id = (long)simdgroup_slot * 32L + (long)lane;
    short quad = (short)(lane / 4); short fragment_row = (short)((quad & 4) + ((lane / 2) % 4)); short fragment_column = (short)((quad & 2) * 2 + (lane % 2) * 2);
    threadgroup float score_tile[tile_vectors * block]; threadgroup float row_maximum[tile_vectors]; threadgroup float row_sum[tile_vectors]; threadgroup float rescale_tile[tile_vectors];
    threadgroup int vector_row[tile_vectors]; threadgroup int vector_head[tile_vectors]; threadgroup int vector_live[tile_vectors];
    threadgroup @OPERAND_SCALAR@ shared_key_even[@SHARED_K_ELEMENTS@]; threadgroup @OPERAND_SCALAR@ shared_key_odd[@SHARED_K_ELEMENTS@];
    threadgroup @OPERAND_SCALAR@ shared_value[@SHARED_V_ELEMENTS@];
    threadgroup @OPERAND_SCALAR@ prefetched_key_even[@PREFETCH_KEY_ELEMENTS@];
    threadgroup @OPERAND_SCALAR@ prefetched_key_odd[@PREFETCH_KEY_ELEMENTS@];
    threadgroup @OPERAND_SCALAR@ prefetched_value[@PREFETCH_VALUE_ELEMENTS@];
    constexpr long shared_v_dimension_blocks = @SHARED_V_DIMENSION_BLOCKS@;
    constexpr bool stage_query = @STAGE_QUERY@; constexpr long query_stage_stride = half_dim + @QUERY_STAGE_PAD@L;
    threadgroup float query_stage[stage_query ? tile_blocks * 2L * 8L * query_stage_stride : 1L];
    for (long index = thread_id; index < tile_vectors; index += threads) {
        long block_index = index / 8L; long within = index % 8L;
        long row; long head; long owned;
        if (rows_in_fragment) {
            long row_block = simd_per_head ? block_index % (tile_rows / 8L) : block_index / query_groups;
            long owned_from = row0 + row_block * 8L;
            row = min(owned_from, total_rows - 8L) + within;
            head = simd_per_head ? block_index / (tile_rows / 8L) : block_index % query_groups;
            owned = (row >= owned_from && row < total_rows) ? 1L : 0L;
        } else {
            row = simd_per_head ? row0 + (index / 8L) % tile_rows : row0 + index / query_groups;
            head = simd_per_head ? (index / (tile_rows * 8L)) * 8L + index % 8L : index % query_groups;
            owned = (row < total_rows) ? 1L : 0L;
        }
        vector_row[index] = (int)row; vector_head[index] = (int)head; vector_live[index] = (int)owned;
        row_maximum[index] = -INFINITY; row_sum[index] = 0.0f; rescale_tile[index] = 0.0f;
        @SINK_INIT@
    }
    long block_row[tile_blocks]; long block_head[tile_blocks];
    FOR_UNROLL for (long vector_block = 0L; vector_block < tile_blocks; vector_block++) {
        if (rows_in_fragment) {
            long row_block = simd_per_head ? vector_block % (tile_rows / 8L) : vector_block / query_groups;
            block_row[vector_block] = min(row0 + row_block * 8L, total_rows - 8L);
            block_head[vector_block] = simd_per_head ? vector_block / (tile_rows / 8L) : vector_block % query_groups;
        } else {
            block_row[vector_block] = simd_per_head ? min(row0 + vector_block % tile_rows, total_rows - 1L) : min(row0 + vector_block / groups_per_row, total_rows - 1L);
            block_head[vector_block] = simd_per_head ? (vector_block / tile_rows) * 8L : (vector_block % groups_per_row) * 8L;
        }
    }
    @FRAGMENT_WORD@ accumulated[accumulator_dimensions][accumulator_vectors];
    FOR_UNROLL for (long slot = 0L; slot < accumulator_dimensions; slot++) { FOR_UNROLL for (long vector_block = 0L; vector_block < accumulator_vectors; vector_block++) { accumulated[slot][vector_block] = fragment_fill(float, 0.0f); } }
    if (stage_query) {
        FOR_UNROLL for (long vector_block = 0L; vector_block < tile_blocks; vector_block++) {
            long query_base = (block_row[vector_block] * (kv_heads * query_groups) + kv_head * query_groups + block_head[vector_block]) * half_dim;
            for (long index = thread_id; index < 8L * half_dim; index += threads) {
                long stage_row = index / half_dim; long stage_column = index % half_dim;
                long source = query_base + stage_row * query_stride + stage_column;
                query_stage[(vector_block * 16L + stage_row) * query_stage_stride + stage_column] = in0[source];
                query_stage[(vector_block * 16L + 8L + stage_row) * query_stage_stride + stage_column] = in1[source];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long last_row = row0 + rows_here - 1L;
    long first_key = max(0L, live + cached_lower + row0) & ~7L;
    long band = max(0L, live - first_key);
    long slice = ((((band + splits - 1L) / splits) + split_keys - 1L) / split_keys) * split_keys;
    long slice_start = first_key + split * slice;
    long slice_end = min(slice_start + slice, live);
    long cached_blocks = slice_start < slice_end ? (slice_end - slice_start + block - 1L) / block : 0L;
    long total_aligned = total_rows & ~7L;
    long new_first = max(0L, row0 + cached_lower);
    long new_end = min(total_rows, last_row + new_upper + 1L);
    long new_start = new_first & ~7L;
    long mma_end = min(new_end, total_aligned);
    bool last_split = split == splits - 1L;
    long new_blocks = (last_split && mma_end > new_start) ? (mma_end - new_start + block - 1L) / block : 0L;
    long tail_steps = (last_split && new_end > total_aligned && new_first < total_rows) ? 1L : 0L;
    //@STEP_BODY_BEGIN@
        long key0 = mode == 0L ? slice_start + step * block : (mode == 1L ? new_start + (step - cached_blocks) * block : total_aligned);
        long columns = mode == 0L ? min(block, slice_end - key0) : (mode == 1L ? min(block, mma_end - key0) : total_rows - total_aligned);
        if (mode != 2L) {
            device const float* key_even = mode == 0L ? (device const float*)in2 : @NEW_KEY_EVEN@;
            @ODD_GUARD@device const float* key_odd = mode == 0L ? (device const float*)in3 : @NEW_KEY_ODD@;
@PASS_KEY_DECL@
            int fragments = (int)((columns + 7L) / 8L);
            @FRAGMENT_WORD@ scores[score_key_tiles][score_vectors_per_simdgroup];
            FOR_UNROLL for (int key_slot = 0; key_slot < (int)score_key_tiles; key_slot++) { FOR_UNROLL for (int vector_slot = 0; vector_slot < (int)score_vectors_per_simdgroup; vector_slot++) { scores[key_slot][vector_slot] = fragment_fill(float, 0.0f); } }
@SCORE_PLANES@
            if (@KV_REUSE_SHARED_K@) {
                for (int key_tile = 0; key_tile < fragments; key_tile++) {
                    for (int vector_block = (int)simdgroup_slot; vector_block < (int)tile_blocks; vector_block += (int)simdgroups) {
                        int vector_slot = vector_block / (int)simdgroups;
                        fragment_store(scores[key_tile][vector_slot], score_tile + vector_block * 8 * (int)block + key_tile * 8, (ulong)block);
                    }
                }
            } else if (query_owner_rows) {
                for (int key_tile = 0; key_tile < fragments; key_tile++) {
                    for (int vector_block = (int)simdgroup_slot; vector_block < (int)tile_blocks; vector_block += (int)simdgroups) {
                        int vector_slot = vector_block / (int)simdgroups;
                        fragment_store(scores[key_tile][vector_slot], score_tile + vector_block * 8 * (int)block + key_tile * 8, (ulong)block);
                    }
                }
            } else {
                FOR_UNROLL for (int group = 0; group < (int)key_tiles_per_group; group++) {
                    int key_tile = (int)simdgroup_slot + group * (int)simdgroups;
                    if (key_tile < fragments) {
                        FOR_UNROLL for (int vector_block = 0; vector_block < (int)tile_blocks; vector_block++) { fragment_store(scores[group][vector_block], score_tile + vector_block * 8 * (int)block + key_tile * 8, (ulong)block); }
                    }
                }
            }
        } else {
            long pairs = tile_vectors * columns;
            short ty = (short)(lane / 8); short tx = (short)(lane % 8);
            for (long group = (long)simdgroup_slot; group * 4L < pairs; group += simdgroups) {
                long pair = group * 4L + (long)ty;
                long vector = pair / columns;
                long column = pair % columns;
                long query_row = (long)vector_row[vector];
                long relative = key0 + column - query_row;
                bool valid = pair < pairs && vector_live[vector] != 0 && relative <= new_upper && relative >= cached_lower;
                float partial_score = 0.0f;
                if (valid) {
                    long query_index = query_row * (kv_heads * query_groups) + kv_head * query_groups + (long)vector_head[vector];
@TAIL_PLANES@
                }
                partial_score += simd_shuffle_down(partial_score, 4);
                partial_score += simd_shuffle_down(partial_score, 2);
                partial_score += simd_shuffle_down(partial_score, 1);
                if (tx == 0 && pair < pairs) { score_tile[vector * block + column] = valid ? partial_score * scale : -INFINITY; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (long vector = (long)simdgroup_slot; vector < tile_vectors; vector += simdgroups) {
            long query_row = (long)vector_row[vector];
            float local_scores[block / 32];
            float block_maximum = -INFINITY;
            FOR_UNROLL for (long item = 0L; item < block / 32L; item++) {
                long column = (long)lane + item * 32L;
                float raw_score = -INFINITY;
                if (item * 32L < columns) {
                    if (mode == 2L) {
                        if (column < columns) { raw_score = score_tile[vector * block + column]; }
                    } else if (mode == 1L) {
                        long relative = key0 + column - query_row;
                        if (column < columns && relative <= new_upper && relative >= cached_lower) { raw_score = score_tile[vector * block + column] * scale; }
                    } else {
                        long key = key0 + column;
                        if (key < slice_end && (key - live - query_row) >= cached_lower) { raw_score = score_tile[vector * block + column] * scale; }
                    }
                }
                local_scores[item] = raw_score;
                block_maximum = max(block_maximum, raw_score);
            }
            block_maximum = simd_max(block_maximum);
            float previous_maximum = row_maximum[vector];
            float next_maximum = max(previous_maximum, block_maximum);
            float rescale = (previous_maximum == -INFINITY) ? 0.0f : exp(previous_maximum - next_maximum);
            float block_sum = 0.0f;
            FOR_UNROLL for (long item = 0L; item < block / 32L; item++) {
                if (item * 32L < columns) {
                    float weight = (local_scores[item] == -INFINITY) ? 0.0f : exp(local_scores[item] - next_maximum);
                    score_tile[vector * block + (long)lane + item * 32L] = weight;
                    block_sum += weight;
                }
            }
            block_sum = simd_sum(block_sum);
            if (lane == 0) { row_maximum[vector] = next_maximum; row_sum[vector] = row_sum[vector] * rescale + block_sum; rescale_tile[vector] = rescale; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (@QUERY_OWNER_ROWS@) {
            for (int vector_block = (int)simdgroup_slot; vector_block < (int)tile_blocks; vector_block += (int)simdgroups) {
                int vector_slot = vector_block / (int)simdgroups;
                float row_scale = rescale_tile[vector_block * 8 + fragment_row];
                FOR_UNROLL for (int dimension_block = 0; dimension_block < (int)(head_dim / 8); dimension_block++) {
                    accumulated[dimension_block][vector_slot].thread_elements()[0] *= row_scale;
                    accumulated[dimension_block][vector_slot].thread_elements()[1] *= row_scale;
                }
            }
        } else {
            FOR_UNROLL for (int vector_block = 0; vector_block < (int)tile_blocks; vector_block++) {
                float row_scale = rescale_tile[vector_block * 8 + fragment_row];
                FOR_UNROLL for (int slot = 0; slot < (int)dims_per_group; slot++) {
                    accumulated[slot][vector_block].thread_elements()[0] *= row_scale;
                    accumulated[slot][vector_block].thread_elements()[1] *= row_scale;
                }
            }
        }
        if (mode != 2L) {
            device const float* value_base = mode == 0L ? (device const float*)in6 : @NEW_VALUE@;
            device const float* value_ptr = value_base + key0 * (kv_heads * head_dim) + kv_head * head_dim;
            int fragments = (int)((columns + 7L) / 8L);
            if (@KV_REUSE_SHARED_V@) {
                for (int key_tile = 0; key_tile < fragments; key_tile++) {
                    @OPERAND@ weights[score_vectors_per_simdgroup];
                    for (int vector_block = (int)simdgroup_slot; vector_block < (int)tile_blocks; vector_block += (int)simdgroups) {
                        int vector_slot = vector_block / (int)simdgroups;
                        fragment_load(weights[vector_slot], score_tile + vector_block * 8 * (int)block + key_tile * 8, (ulong)block);
                    }
                    for (int dimension_base = 0; dimension_base < (int)(head_dim / 8); dimension_base += (int)shared_v_dimension_blocks) {
                        int dimension_count = min((int)shared_v_dimension_blocks, (int)(head_dim / 8) - dimension_base);
                        for (int slab_slot = 0; slab_slot < dimension_count; slab_slot++) {
                            int dimension_block = dimension_base + slab_slot;
                            if (dimension_block % (int)simdgroups == (int)simdgroup_slot) {
                                @FRAGMENT_WORD@ value_float;
                                if (prefetch_next_block && mode == 0L && step > 0L) {
                                    long fragment_offset = ((long)key_tile * (head_dim / 8L) + dimension_block) * 64L;
                                    @PREFETCH_LOAD@(value_float, prefetched_value + fragment_offset, 8, lane);
                                } else if (@GENERIC_CACHE@ && mode == 0L) {
                                    long cached_offset = key0 * (kv_heads * head_dim) + kv_head * head_dim + (long)key_tile * 8L * (kv_heads * head_dim) + dimension_block * 8;
                                    omega_cache_load_matrix(value_float, (device const uchar*)in6, cached_offset, (ulong)(kv_heads * head_dim), lane, false);
                                } else if (@F16_CACHE@ && mode == 0L) {
                                    device const half* cached_value = (device const half*)in6 + key0 * (kv_heads * head_dim) + kv_head * head_dim + (long)key_tile * 8L * (kv_heads * head_dim) + dimension_block * 8;
                                    @FRAGMENT_NARROW@ value_half; fragment_load(value_half, cached_value, (ulong)(kv_heads * head_dim));
                                    value_float = omega_widen_fragment(value_half);
                                } else {
                                    fragment_load(value_float, value_ptr + (long)key_tile * 8L * (kv_heads * head_dim) + dimension_block * 8, (ulong)(kv_heads * head_dim));
                                }
                                omega_zero_padded_value_rows(value_float, key0 + (long)key_tile * 8L, mode == 0L ? slice_end : mma_end, lane);
                                @OPERAND@ value_operand = @NARROW_TO_OPERAND_VALUE@;
                                fragment_store(value_operand, shared_value + slab_slot * 64, 8);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (int slab_slot = 0; slab_slot < dimension_count; slab_slot++) {
                            int dimension_block = dimension_base + slab_slot;
                            @OPERAND@ value_operand;
                            @SHARED_V_LOAD@(value_operand, shared_value + slab_slot * 64, 8, lane);
                            for (int vector_block = (int)simdgroup_slot; vector_block < (int)tile_blocks; vector_block += (int)simdgroups) {
                                int vector_slot = vector_block / (int)simdgroups;
                                fragment_mma(accumulated[dimension_block][vector_slot], weights[vector_slot], value_operand);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            } else if (@QUERY_PARALLEL_ROWS@) {
                for (int key_tile = 0; key_tile < fragments; key_tile++) {
                    @OPERAND@ weights[score_vectors_per_simdgroup];
                    for (int vector_block = (int)simdgroup_slot; vector_block < (int)tile_blocks; vector_block += (int)simdgroups) {
                        int vector_slot = vector_block / (int)simdgroups;
                        fragment_load(weights[vector_slot], score_tile + vector_block * 8 * (int)block + key_tile * 8, (ulong)block);
                    }
                    FOR_UNROLL for (int dimension_block = 0; dimension_block < (int)(head_dim / 8); dimension_block++) {
                        @FRAGMENT_WORD@ value_float;
                        if (prefetch_next_block && mode == 0L && step > 0L) {
                            long fragment_offset = ((long)key_tile * (head_dim / 8L) + dimension_block) * 64L;
                            @PREFETCH_LOAD@(value_float, prefetched_value + fragment_offset, 8, lane);
                        } else if (@GENERIC_CACHE@ && mode == 0L) {
                            long cached_offset = key0 * (kv_heads * head_dim) + kv_head * head_dim + (long)key_tile * 8L * (kv_heads * head_dim) + dimension_block * 8;
                            omega_cache_load_matrix(value_float, (device const uchar*)in6, cached_offset, (ulong)(kv_heads * head_dim), lane, false);
                        } else if (@F16_CACHE@ && mode == 0L) {
                            device const half* cached_value = (device const half*)in6 + key0 * (kv_heads * head_dim) + kv_head * head_dim + (long)key_tile * 8L * (kv_heads * head_dim) + dimension_block * 8;
                            @FRAGMENT_NARROW@ value_half; fragment_load(value_half, cached_value, (ulong)(kv_heads * head_dim));
                            value_float = omega_widen_fragment(value_half);
                        } else {
                            fragment_load(value_float, value_ptr + (long)key_tile * 8L * (kv_heads * head_dim) + dimension_block * 8, (ulong)(kv_heads * head_dim));
                        }
                        omega_zero_padded_value_rows(value_float, key0 + (long)key_tile * 8L, mode == 0L ? slice_end : mma_end, lane);
                        @OPERAND@ value = @NARROW_TO_OPERAND_VALUE@;
                        for (int vector_block = (int)simdgroup_slot; vector_block < (int)tile_blocks; vector_block += (int)simdgroups) {
                            int vector_slot = vector_block / (int)simdgroups;
                            fragment_mma(accumulated[dimension_block][vector_slot], weights[vector_slot], value);
                        }
                    }
                }
            } else {
                for (int key_tile = 0; key_tile < fragments; key_tile++) {
                    @OPERAND@ weights[tile_blocks];
                    FOR_UNROLL for (int vector_block = 0; vector_block < (int)tile_blocks; vector_block++) { fragment_load(weights[vector_block], score_tile + vector_block * 8 * (int)block + key_tile * 8, (ulong)block); }
                    FOR_UNROLL for (int slot = 0; slot < (int)dims_per_group; slot++) {
                        int dimension_block = (int)simdgroup_slot + slot * (int)simdgroups;
                        @FRAGMENT_WORD@ value_float;
                        if (prefetch_next_block && mode == 0L && step > 0L) {
                            long fragment_offset = ((long)key_tile * (head_dim / 8L) + dimension_block) * 64L;
                            @PREFETCH_LOAD@(value_float, prefetched_value + fragment_offset, 8, lane);
                        } else if (@NARROW_CACHE@ && mode == 0L) {
                            long cached_offset = key0 * (kv_heads * head_dim) + kv_head * head_dim + (long)key_tile * 8L * (kv_heads * head_dim) + dimension_block * 8;
                            omega_cache_load_matrix(value_float, (device const uchar*)in6, cached_offset, (ulong)(kv_heads * head_dim), lane, false);
                        } else {
                            fragment_load(value_float, value_ptr + (long)key_tile * 8L * (kv_heads * head_dim) + dimension_block * 8, (ulong)(kv_heads * head_dim));
                        }
                        omega_zero_padded_value_rows(value_float, key0 + (long)key_tile * 8L, mode == 0L ? slice_end : mma_end, lane);
                        @OPERAND@ value = @NARROW_TO_OPERAND_VALUE@;
                        FOR_UNROLL for (int vector_block = 0; vector_block < (int)tile_blocks; vector_block++) { fragment_mma(accumulated[slot][vector_block], weights[vector_block], value); }
                    }
                }
            }
        } else if (@QUERY_OWNER_ROWS@) {
            FOR_UNROLL for (int dimension_block = 0; dimension_block < (int)(head_dim / 8); dimension_block++) {
                long dimension = (long)dimension_block * 8L + (long)fragment_column;
                for (int vector_block = (int)simdgroup_slot; vector_block < (int)tile_blocks; vector_block += (int)simdgroups) {
                    int vector_slot = vector_block / (int)simdgroups;
                    float sum_even = 0.0f; float sum_odd = 0.0f;
                    for (long column = 0L; column < columns; column++) {
                        float weight = score_tile[(vector_block * 8 + fragment_row) * block + column];
                        long value_offset = (key0 + column) * (kv_heads * head_dim) + kv_head * head_dim + dimension;
                        sum_even += weight * @NEW_VALUE@[value_offset];
                        sum_odd += weight * @NEW_VALUE@[value_offset + 1L];
                    }
                    accumulated[dimension_block][vector_slot].thread_elements()[0] += sum_even;
                    accumulated[dimension_block][vector_slot].thread_elements()[1] += sum_odd;
                }
            }
        } else {
            FOR_UNROLL for (int slot = 0; slot < (int)dims_per_group; slot++) {
                long dimension = ((long)simdgroup_slot + (long)slot * simdgroups) * 8L + (long)fragment_column;
                FOR_UNROLL for (int vector_block = 0; vector_block < (int)tile_blocks; vector_block++) {
                    float sum_even = 0.0f; float sum_odd = 0.0f;
                    for (long column = 0L; column < columns; column++) {
                        float weight = score_tile[(vector_block * 8 + fragment_row) * block + column];
                        long value_offset = (key0 + column) * (kv_heads * head_dim) + kv_head * head_dim + dimension;
                        sum_even += weight * @NEW_VALUE@[value_offset];
                        sum_odd += weight * @NEW_VALUE@[value_offset + 1L];
                    }
                    accumulated[slot][vector_block].thread_elements()[0] += sum_even;
                    accumulated[slot][vector_block].thread_elements()[1] += sum_odd;
                }
            }
        }
        if (prefetch_next_block && mode == 0L && step + 1L < cached_blocks) {
            long next_key0 = key0 + block;
            long next_columns = min(block, slice_end - next_key0);
            int next_fragments = (int)((next_columns + 7L) / 8L);
            int depth_fragments = (int)(half_dim / 8L);
            int value_fragments = (int)(head_dim / 8L);
            for (int fragment_index = (int)simdgroup_slot; fragment_index < next_fragments * depth_fragments; fragment_index += (int)simdgroups) {
                int key_tile = fragment_index / depth_fragments;
                int depth_tile = fragment_index % depth_fragments;
                long fragment_offset = (long)fragment_index * 64L;
                long next_rows_left = slice_end - (next_key0 + (long)key_tile * 8L);
                device const float* key_even_ptr = (device const float*)in2 + (next_key0 + (long)key_tile * 8L) * (kv_heads * half_dim) + kv_head * half_dim + depth_tile * 8L;
                device const float* key_odd_ptr = (device const float*)in3 + (next_key0 + (long)key_tile * 8L) * (kv_heads * half_dim) + kv_head * half_dim + depth_tile * 8L;
                @FRAGMENT_WORD@ even_float;
                @FRAGMENT_WORD@ odd_float;
                if (@NARROW_CACHE@) {
                    long cached_offset = (next_key0 + (long)key_tile * 8L) * (kv_heads * half_dim) + kv_head * half_dim + depth_tile * 8L;
                    if (next_rows_left >= 8L) {
                        omega_cache_load_matrix(even_float, (device const uchar*)in2, cached_offset, (ulong)(kv_heads * half_dim), lane, true);
                        omega_cache_load_matrix(odd_float, (device const uchar*)in3, cached_offset, (ulong)(kv_heads * half_dim), lane, true);
                    } else {
                        omega_cache_load_key_matrix(even_float, (device const uchar*)in2, cached_offset, (ulong)(kv_heads * half_dim), lane, next_rows_left);
                        omega_cache_load_key_matrix(odd_float, (device const uchar*)in3, cached_offset, (ulong)(kv_heads * half_dim), lane, next_rows_left);
                    }
                } else if (next_rows_left >= 8L) {
                    fragment_load(even_float, key_even_ptr, (ulong)(kv_heads * half_dim), true);
                    fragment_load(odd_float, key_odd_ptr, (ulong)(kv_heads * half_dim), true);
                } else {
                    omega_load_key_matrix(even_float, key_even_ptr, (ulong)(kv_heads * half_dim), lane, next_rows_left);
                    omega_load_key_matrix(odd_float, key_odd_ptr, (ulong)(kv_heads * half_dim), lane, next_rows_left);
                }
                @OPERAND@ even_operand = @NARROW_TO_OPERAND_EVEN@;
                @OPERAND@ odd_operand = @NARROW_TO_OPERAND_ODD@;
                fragment_store(even_operand, prefetched_key_even + fragment_offset, 8);
                fragment_store(odd_operand, prefetched_key_odd + fragment_offset, 8);
            }
            for (int fragment_index = (int)simdgroup_slot; fragment_index < next_fragments * value_fragments; fragment_index += (int)simdgroups) {
                int key_tile = fragment_index / value_fragments;
                int dimension_block = fragment_index % value_fragments;
                long fragment_offset = (long)fragment_index * 64L;
                device const float* value_ptr = (device const float*)in6 + next_key0 * (kv_heads * head_dim) + kv_head * head_dim + (long)key_tile * 8L * (kv_heads * head_dim) + dimension_block * 8L;
                @FRAGMENT_WORD@ value_float;
                if (@NARROW_CACHE@) {
                    long cached_offset = next_key0 * (kv_heads * head_dim) + kv_head * head_dim + (long)key_tile * 8L * (kv_heads * head_dim) + dimension_block * 8L;
                    omega_cache_load_matrix(value_float, (device const uchar*)in6, cached_offset, (ulong)(kv_heads * head_dim), lane, false);
                } else {
                    fragment_load(value_float, value_ptr, (ulong)(kv_heads * head_dim));
                }
                omega_zero_padded_value_rows(value_float, next_key0 + (long)key_tile * 8L, slice_end, lane);
                @OPERAND@ value_operand = @NARROW_TO_OPERAND_VALUE@;
                fragment_store(value_operand, prefetched_value + fragment_offset, 8);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    //@STEP_BODY_END@
    if (@QUERY_OWNER_ROWS@) {
        for (int vector_block = (int)simdgroup_slot; vector_block < (int)tile_blocks; vector_block += (int)simdgroups) {
            int vector_slot = vector_block / (int)simdgroups;
            long vector = (long)vector_block * 8L + (long)fragment_row;
            if (vector_live[vector] != 0) {
                long query_index = (long)vector_row[vector] * (kv_heads * query_groups) + kv_head * query_groups + (long)vector_head[vector];
                float sum = row_sum[vector];
                float inverse = sum == 0.0f ? 0.0f : 1.0f / sum;
                FOR_UNROLL for (int dimension_block = 0; dimension_block < (int)(head_dim / 8); dimension_block++) {
                    long dimension = (long)dimension_block * 8L + (long)fragment_column;
                    if (splits == 1L) {
                        out[query_index * head_dim + dimension] = accumulated[dimension_block][vector_slot].thread_elements()[0] * inverse;
                        out[query_index * head_dim + dimension + 1L] = accumulated[dimension_block][vector_slot].thread_elements()[1] * inverse;
                    } else {
                        device float* attn_scratch = out;
                        long base = ((query_index * (head_dim / 4L) + (dimension >> 2)) * splits + split) * 4L + (dimension & 3L);
                        attn_scratch[base] = accumulated[dimension_block][vector_slot].thread_elements()[0];
                        attn_scratch[base + 1L] = accumulated[dimension_block][vector_slot].thread_elements()[1];
                    }
                }
            }
        }
    } else {
        FOR_UNROLL for (int slot = 0; slot < (int)dims_per_group; slot++) {
            long dimension = ((long)simdgroup_slot + (long)slot * simdgroups) * 8L + (long)fragment_column;
            FOR_UNROLL for (int vector_block = 0; vector_block < (int)tile_blocks; vector_block++) {
                long vector = (long)vector_block * 8L + (long)fragment_row;
                if (vector_live[vector] != 0) {
                    long query_index = (long)vector_row[vector] * (kv_heads * query_groups) + kv_head * query_groups + (long)vector_head[vector];
                    if (splits == 1L) {
                        float sum = row_sum[vector];
                        float inverse = sum == 0.0f ? 0.0f : 1.0f / sum;
                        out[query_index * head_dim + dimension] = accumulated[slot][vector_block].thread_elements()[0] * inverse;
                        out[query_index * head_dim + dimension + 1L] = accumulated[slot][vector_block].thread_elements()[1] * inverse;
                    } else {
                        device float* attn_scratch = out;
                        long base = ((query_index * (head_dim / 4L) + (dimension >> 2)) * splits + split) * 4L + (dimension & 3L);
                        attn_scratch[base] = accumulated[slot][vector_block].thread_elements()[0];
                        attn_scratch[base + 1L] = accumulated[slot][vector_block].thread_elements()[1];
                    }
                }
            }
        }
    }
    if (splits > 1L) {
        device float* attn_scratch = out;
        for (long vector = thread_id; vector < tile_vectors; vector += threads) {
            if (vector_live[vector] != 0) {
                long query_index = (long)vector_row[vector] * (kv_heads * query_groups) + kv_head * query_groups + (long)vector_head[vector];
                long stats_index = u.total_elements * head_dim * splits + (query_index * splits + split) * 2L;
                attn_scratch[stats_index] = row_maximum[vector];
                attn_scratch[stats_index + 1L] = row_sum[vector];
            }
        }
    }
}
"#;

// the score loop of one plane: the rotary pair planes and the pass plane are the same fragment multiply-accumulate into
// the same `scores`, so the loop is written once and each plane states its own width, pointers and load paths
const SCORE_PLANE_LOOP: &str = r#"            for (int depth = 0; depth < (int)@P_WIDTH@; depth += 8 * (int)@P_UNROLL@) {
                @OPERAND@ key_even_tile[key_tiles_per_simdgroup][@P_UNROLL@]; @OPERAND@ key_odd_tile[key_tiles_per_simdgroup][@P_UNROLL@];
                FOR_UNROLL for (int group = 0; group < (int)key_tiles_per_simdgroup; group++) {
                    int key_tile = (!shared_k && query_parallel_rows) ? group : ((int)simdgroup_slot + group * (int)simdgroups);
                    if (key_tile < fragments) {
                        device const float* key_even_ptr = @P_KEY_EVEN@ + (key0 + (long)key_tile * 8L) * (kv_heads * @P_WIDTH@) + kv_head * @P_WIDTH@;
                        @ODD_GUARD@device const float* key_odd_ptr = @P_KEY_ODD@ + (key0 + (long)key_tile * 8L) * (kv_heads * @P_WIDTH@) + kv_head * @P_WIDTH@;
                        long key_rows_left = (mode == 0L ? slice_end : mma_end) - (key0 + (long)key_tile * 8L);
                        FOR_UNROLL for (int step_index = 0; step_index < (int)@P_UNROLL@; step_index++) {
                            if (@P_PREFETCH@ && mode == 0L && step > 0L) {
                                long fragment_offset = ((long)key_tile * (@P_WIDTH@ / 8L) + (depth / 8L) + step_index) * 64L;
                                @SHARED_K_LOAD@(key_even_tile[group][step_index], prefetched_key_even + fragment_offset, 8, lane);
                                @SHARED_K_LOAD@(key_odd_tile[group][step_index], prefetched_key_odd + fragment_offset, 8, lane);
                            } else if (@P_GENERIC@ && mode == 0L) {
                                long cached_offset = (key0 + (long)key_tile * 8L) * (kv_heads * @P_WIDTH@) + kv_head * @P_WIDTH@ + depth + 8 * step_index;
                                @FRAGMENT_WORD@ even_float; @FRAGMENT_WORD@ odd_float;
                                if (key_rows_left >= 8L) {
                                    omega_cache_load_matrix(even_float, (device const uchar*)in2, cached_offset, (ulong)(kv_heads * @P_WIDTH@), lane, true);
                                    omega_cache_load_matrix(odd_float, (device const uchar*)in3, cached_offset, (ulong)(kv_heads * @P_WIDTH@), lane, true);
                                } else {
                                    omega_cache_load_key_matrix(even_float, (device const uchar*)in2, cached_offset, (ulong)(kv_heads * @P_WIDTH@), lane, key_rows_left);
                                    omega_cache_load_key_matrix(odd_float, (device const uchar*)in3, cached_offset, (ulong)(kv_heads * @P_WIDTH@), lane, key_rows_left);
                                }
                                key_even_tile[group][step_index] = @NARROW_TO_OPERAND_EVEN@;
                                key_odd_tile[group][step_index] = @NARROW_TO_OPERAND_ODD@;
                            } else if (@P_F16@ && mode == 0L) {
                                device const half* cached_even = (device const half*)in2 + (key0 + (long)key_tile * 8L) * (kv_heads * @P_WIDTH@) + kv_head * @P_WIDTH@ + depth + 8 * step_index;
                                device const half* cached_odd = (device const half*)in3 + (key0 + (long)key_tile * 8L) * (kv_heads * @P_WIDTH@) + kv_head * @P_WIDTH@ + depth + 8 * step_index;
                                @FRAGMENT_WORD@ even_float; @FRAGMENT_WORD@ odd_float;
                                if (key_rows_left >= 8L) {
                                    @FRAGMENT_NARROW@ even_half; @FRAGMENT_NARROW@ odd_half;
                                    fragment_load(even_half, cached_even, (ulong)(kv_heads * @P_WIDTH@), true);
                                    fragment_load(odd_half, cached_odd, (ulong)(kv_heads * @P_WIDTH@), true);
                                    even_float = omega_widen_fragment(even_half); odd_float = omega_widen_fragment(odd_half);
                                } else {
                                    omega_load_key_matrix(even_float, cached_even, (ulong)(kv_heads * @P_WIDTH@), lane, key_rows_left);
                                    omega_load_key_matrix(odd_float, cached_odd, (ulong)(kv_heads * @P_WIDTH@), lane, key_rows_left);
                                }
                                key_even_tile[group][step_index] = @NARROW_TO_OPERAND_EVEN@;
                                key_odd_tile[group][step_index] = @NARROW_TO_OPERAND_ODD@;
                            } else {
                                if (key_rows_left >= 8L) {
                                    fragment_load(key_even_tile[group][step_index], key_even_ptr + depth + 8 * step_index, (ulong)(kv_heads * @P_WIDTH@), true);
                                    @ODD_GUARD@fragment_load(key_odd_tile[group][step_index], key_odd_ptr + depth + 8 * step_index, (ulong)(kv_heads * @P_WIDTH@), true);
                                } else {
                                    omega_load_key_matrix(key_even_tile[group][step_index], key_even_ptr + depth + 8 * step_index, (ulong)(kv_heads * @P_WIDTH@), lane, key_rows_left);
                                    @ODD_GUARD@omega_load_key_matrix(key_odd_tile[group][step_index], key_odd_ptr + depth + 8 * step_index, (ulong)(kv_heads * @P_WIDTH@), lane, key_rows_left);
                                }
                            }
                        }
                    }
                }
                if (@KV_REUSE_SHARED_K@) {
                    FOR_UNROLL for (int group = 0; group < (int)key_tiles_per_group; group++) {
                        int key_tile = (int)simdgroup_slot + group * (int)simdgroups;
                        if (key_tile < fragments) {
                            FOR_UNROLL for (int step_index = 0; step_index < (int)@P_UNROLL@; step_index++) {
                                int shared_index = (key_tile * (int)@P_UNROLL@ + step_index) * 64;
                                fragment_store(key_even_tile[group][step_index], shared_key_even + shared_index, 8);
                                fragment_store(key_odd_tile[group][step_index], shared_key_odd + shared_index, 8);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (@KV_REUSE_SHARED_K@) {
                    FOR_UNROLL for (int key_tile = 0; key_tile < fragments; key_tile++) {
                        int shared_index = (key_tile * (int)@P_UNROLL@) * 64;
                        @OPERAND@ shared_even[@P_UNROLL@]; @OPERAND@ shared_odd[@P_UNROLL@];
                        FOR_UNROLL for (int step_index = 0; step_index < (int)@P_UNROLL@; step_index++) {
                            int fragment_index = shared_index + step_index * 64;
                            @SHARED_K_LOAD@(shared_even[step_index], shared_key_even + fragment_index, 8, lane);
                            @SHARED_K_LOAD@(shared_odd[step_index], shared_key_odd + fragment_index, 8, lane);
                        }
                        for (int vector_block = (int)simdgroup_slot; vector_block < (int)tile_blocks; vector_block += (int)simdgroups) {
                            int vector_slot = vector_block / (int)simdgroups;
                            long query_offset = (block_row[vector_block] * (kv_heads * query_groups) + kv_head * query_groups + block_head[vector_block]) * @P_WIDTH@ + depth;
                            @OPERAND@ query_even[@P_UNROLL@]; @OPERAND@ query_odd[@P_UNROLL@];
                            FOR_UNROLL for (int step_index = 0; step_index < (int)@P_UNROLL@; step_index++) {
                                if (@P_STAGE@) {
                                    threadgroup const float* stage_even = query_stage + (long)vector_block * 16L * query_stage_stride + depth + 8 * step_index;
                                    fragment_load(query_even[step_index], stage_even, (ulong)query_stage_stride);
                                    @ODD_GUARD@fragment_load(query_odd[step_index], stage_even + 8L * query_stage_stride, (ulong)query_stage_stride);
                                } else {
                                    fragment_load(query_even[step_index], @P_QEVEN@ + query_offset + 8 * step_index, (ulong)@P_QSTRIDE@);
                                    @ODD_GUARD@fragment_load(query_odd[step_index], @P_QODD@ + query_offset + 8 * step_index, (ulong)@P_QSTRIDE@);
                                }
                                fragment_mma(scores[key_tile][vector_slot], query_even[step_index], shared_even[step_index]);
                                fragment_mma(scores[key_tile][vector_slot], query_odd[step_index], shared_odd[step_index]);
                            }
                        }
                    }
                } else {
                    FOR_UNROLL for (int vector_block = 0; vector_block < (int)tile_blocks; vector_block++) {
                        if (query_owner_rows && vector_block % (int)simdgroups != (int)simdgroup_slot) { continue; }
                        int vector_slot = query_owner_rows ? vector_block / (int)simdgroups : vector_block;
                        long query_offset = (block_row[vector_block] * (kv_heads * query_groups) + kv_head * query_groups + block_head[vector_block]) * @P_WIDTH@ + depth;
                        @OPERAND@ query_even[@P_UNROLL@]; @OPERAND@ query_odd[@P_UNROLL@];
                        FOR_UNROLL for (int step_index = 0; step_index < (int)@P_UNROLL@; step_index++) {
                            if (@P_STAGE@) {
                                threadgroup const float* stage_even = query_stage + (long)vector_block * 16L * query_stage_stride + depth + 8 * step_index;
                                fragment_load(query_even[step_index], stage_even, (ulong)query_stage_stride);
                                @ODD_GUARD@fragment_load(query_odd[step_index], stage_even + 8L * query_stage_stride, (ulong)query_stage_stride);
                            } else {
                                fragment_load(query_even[step_index], @P_QEVEN@ + query_offset + 8 * step_index, (ulong)@P_QSTRIDE@);
                                @ODD_GUARD@fragment_load(query_odd[step_index], @P_QODD@ + query_offset + 8 * step_index, (ulong)@P_QSTRIDE@);
                            }
                        }
                        FOR_UNROLL for (int group = 0; group < (int)score_key_tiles; group++) {
                            int key_tile = query_owner_rows ? group : ((int)simdgroup_slot + group * (int)simdgroups);
                            if (key_tile < fragments) {
                                FOR_UNROLL for (int step_index = 0; step_index < (int)@P_UNROLL@; step_index++) {
                                    fragment_mma(scores[group][vector_slot], query_even[step_index], key_even_tile[group][step_index]);
                                    @ODD_GUARD@fragment_mma(scores[group][vector_slot], query_odd[step_index], key_odd_tile[group][step_index]);
                                }
                            }
                        }
                    }
                }
                if (@KV_REUSE_SHARED_K@) { threadgroup_barrier(mem_flags::mem_threadgroup); }
            }
"#;

// the scalar dot of one plane over the unaligned tail rows, accumulated into the same `partial_score` as every other plane
const TAIL_PLANE_DOT: &str = r#"                    long key_offset@P_SUFFIX@ = (key0 + column) * (kv_heads * @P_WIDTH@) + kv_head * @P_WIDTH@;
                    device const float4* query_even4@P_SUFFIX@ = (device const float4*)(@P_QEVEN@ + query_index * @P_WIDTH@);
                    @ODD_GUARD@device const float4* query_odd4@P_SUFFIX@ = (device const float4*)(@P_QODD@ + query_index * @P_WIDTH@);
                    device const float4* key_even4@P_SUFFIX@ = (device const float4*)(@P_NEW_EVEN@ + key_offset@P_SUFFIX@);
                    @ODD_GUARD@device const float4* key_odd4@P_SUFFIX@ = (device const float4*)(@P_NEW_ODD@ + key_offset@P_SUFFIX@);
                    for (short index = tx; index < (short)(@P_WIDTH@ / 4L); index += 8) {
                        partial_score += dot(key_even4@P_SUFFIX@[index], query_even4@P_SUFFIX@[index]);
                        @ODD_GUARD@partial_score += dot(key_odd4@P_SUFFIX@[index], query_odd4@P_SUFFIX@[index]);
                    }
"#;
