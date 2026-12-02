#[cfg(any(
    test,
    feature = "test-support",
    all(feature = "metal", target_os = "macos")
))]
use super::signature_tokens_prelude::resolve_preamble_splices;
use proxima_numeric::float_layout::FloatLayout;
use proxima_tensor::bind::ScorePlanes;

use super::dialect::Msl;
use super::layout_render::{readable_block_layout, readable_scalar_cache, scalar_cache_read};
use super::*;
use crate::render::float_text;

/// `BoundOpKind::CachedAttention`'s Metal kernel: online (running max/sum,
/// register-resident weighted-value accumulator) softmax attention over a
/// cached range plus a new range, one 32-lane simdgroup per
/// `(query_row, kv_head, group[, chunk])` tuple. Each simdgroup reads ONLY
/// its own assigned keys straight from device memory into per-lane
/// registers (`head_dim / 2` even/odd K pairs, `head_dim` V elements,
/// lane-strided), reduces the QK dot with `simd_sum`, and folds the running
/// max/sum/weighted-value purely in registers — the same per-simdgroup
/// register-resident shape as llama.cpp's `kernel_flash_attn_ext_vec`
/// (ggml-metal.metal:4014-4110), which loads K/V per simdgroup from device
/// memory and reduces with `simd_shuffle_down`/`simd_max` rather than
/// staging through `threadgroup` memory. There is no `threadgroup_barrier`
/// inside the per-key loop: nothing is shared across simdgroups until the
/// keys are exhausted, so there is nothing to synchronize on every
/// iteration. The only `threadgroup_barrier` calls left are around the
/// cross-simdgroup merge below, when `context_chunks > 1` splits one
/// `(query_row, kv_head, group)` triple's key range across simdgroups that
/// must combine their partial online-softmax state afterward.
/// Shared body of `render_cached_attention`'s three per-key sequential score
/// loops (`chunks<=1`, `context_chunks>1`, and the single-range dynamic
/// path's `block_width<=1` arm) -- byte-identical across all three, and
/// identical to the pre-pass-plane text, whenever `pass_present` is `false`
/// (every full-rotary caller today). `true` inserts one extra lane-strided
/// accumulation into the SAME `partial_score` reduction the rotary planes
/// already feed (`physical.rs:477-488`'s additive pass-dot term, the CPU
/// reference this must match) and switches the V read off the `kbase * 2`
/// pair-doubling shortcut -- only valid when `rotary_dim == head_dim`, since
/// it assumes `pair_dim * 2 == head_dim` -- to a value address computed
/// straight from `head_dim`, mirroring `physical.rs`'s own separate
/// `value_start`/`key_start` addressing.
pub(super) fn cached_attention_scalar_score_body(
    pass_present: bool,
    planes: ScorePlanes,
    new_range_windowed: bool,
    cached_load: Option<&str>,
) -> String {
    let lower_guard = if new_range_windowed {
        "if (relative < cached_lower) { continue; }"
    } else {
        "if (cached && relative < cached_lower) { continue; }"
    };
    let whole = planes == ScorePlanes::Whole;
    let pair_expr = if pass_present {
        "pair_dim"
    } else if whole {
        "head_dim"
    } else {
        "head_dim / 2"
    };
    let value_addr = if pass_present {
        "value_base"
    } else if whole {
        "kbase"
    } else {
        "kbase * 2"
    };
    let value_base_decl = if pass_present {
        "long value_base = (cached ? key : new_index) * (kv_heads * head_dim) + kv_head * head_dim;\n        "
    } else {
        ""
    };
    let pass_accum = if pass_present {
        "\n        long pass_kbase = (cached ? key : new_index) * (kv_heads * pass_dim) + kv_head * pass_dim;\n        for (long dimension = (long)lane; dimension < pass_dim; dimension += 32L) {\n            partial_score += pass_query[pass_qbase + dimension] * (cached ? pass_cached_key[pass_kbase + dimension] : pass_new_key[pass_kbase + dimension]);\n        }".to_string()
    } else {
        String::new()
    };
    let key_even = cached_read(cached_load, "in2", "kbase + pair");
    let key_odd = cached_read(cached_load, "in3", "kbase + pair");
    let value_read = cached_read(cached_load, "in6", &format!("{value_addr} + dimension"));
    let odd_term = if whole {
        String::new()
    } else {
        format!(
            "\n            partial_score += in1[qbase + pair] * (cached ? {key_odd} : in5[kbase + pair]);"
        )
    };
    format!(
        "        bool cached = key < cached_key_rows; long new_index = key - cached_key_rows;\n        long relative = (cached ? key - cached_key_rows : new_index) - query_row;\n        {lower_guard}\n        if (!cached && relative > new_upper) {{ continue; }}\n        long kbase = (cached ? key : new_index) * (kv_heads * ({pair_expr})) + kv_head * ({pair_expr});\n        {value_base_decl}float partial_score = 0.0f;\n        for (long pair = (long)lane; pair < {pair_expr}; pair += 32L) {{\n            partial_score += in0[qbase + pair] * (cached ? {key_even} : in4[kbase + pair]);{odd_term}\n        }}{pass_accum}\n        float score = simd_broadcast_first(simd_sum(partial_score)) * scale;\n        float next_max = max(maximum, score);\n        float weight = exp(score - next_max); float rescale = (maximum == -INFINITY) ? 0.0f : exp(maximum - next_max);\n        sum = sum * rescale + weight;\n        for (long dimension = (long)lane; dimension < head_dim; dimension += 32L) {{\n            long local_dimension = dimension / 32L;\n            weighted[local_dimension] = weighted[local_dimension] * rescale + weight * (cached ? {value_read} : in7[{value_addr} + dimension]);\n        }}\n        maximum = next_max;\n"
    )
}

/// The operands of a cached attention bind that hold the cached K even plane,
/// K odd plane and V rows -- the only ones that may be packed, and only as
/// one `Codec::Float16`, `Codec::BFloat16` or `Codec::BFloat8` triple read by a narrow-K/V kernel form.
const CACHED_KV_OPERANDS: [usize; 3] = [2, 3, 6];

/// Classifies a cached attention bind's operand codecs: `None` when every
/// operand is a plain buffer (every kernel form reads this), or a uniform
/// Float16/BFloat16/BFloat8 cache triple (the decode split and the row-tiled kernel read all three), an
/// error for any other packing. `quantized` is the op's
/// `operand_formats()`; entries past its end count as plain, so a hand-built bind with no
/// packed operands passes `&[]`.
pub(super) fn cached_attention_kv_codec(
    node: NodeId,
    quantized: &[Option<Codec>],
) -> Result<Option<Codec>, EmitError> {
    let (key, value) = cached_attention_kv_codecs(node, quantized)?;
    if key == value {
        return Ok(key);
    }
    Err(EmitError::CachedAttentionKvCodecNotSupported {
        node,
        reason: "this form reads one codec for the cached K and V; a block K cache is read by the decode split only",
    })
}

/// The scalar codecs the decode split reads a cached V row through: every layout of whole bytes
/// ([`readable_scalar_cache`]).
fn is_scalar_value_codec(codec: &Codec) -> bool {
    readable_scalar_cache(codec).is_some()
}

/// [`cached_attention_kv_codec`] with K and V answered separately, `(key, value)`: the uniform
/// triples it accepts answer `(codec, codec)`, and a K cache stored as a block layout the
/// renderer can unpack ([`readable_block_layout`]) answers its own format beside a scalar V.
pub(super) fn cached_attention_kv_codecs(
    node: NodeId,
    quantized: &[Option<Codec>],
) -> Result<(Option<Codec>, Option<Codec>), EmitError> {
    let packed_elsewhere = quantized
        .iter()
        .enumerate()
        .any(|(index, codec)| codec.is_some() && !CACHED_KV_OPERANDS.contains(&index));
    if packed_elsewhere {
        return Err(EmitError::CachedAttentionKvCodecNotSupported {
            node,
            reason: "only the cached K even/odd planes and V rows (operands 2, 3, 6) may be packed",
        });
    }
    let [first, second, third] =
        CACHED_KV_OPERANDS.map(|index| quantized.get(index).copied().flatten());
    match (first, second, third) {
        (None, None, None) => Ok((None, None)),
        (Some(even), Some(odd), Some(value))
            if even == odd && even == value && readable_scalar_cache(&even).is_some() =>
        {
            Ok((Some(even), Some(even)))
        }
        (Some(even), Some(odd), Some(value))
            if even == odd
                && readable_block_layout(&even).is_some()
                && (is_scalar_value_codec(&value) || readable_block_layout(&value).is_some()) =>
        {
            Ok((Some(even), Some(value)))
        }
        _ => Err(EmitError::CachedAttentionKvCodecNotSupported {
            node,
            reason: "the cached K and V operands must be all plain, all one scalar layout of whole bytes, or a readable block K beside a scalar or readable block V",
        }),
    }
}

fn form_reads_generic_scalar_kv(form: CachedAttentionForm) -> bool {
    matches!(
        form,
        CachedAttentionForm::Static
            | CachedAttentionForm::SingleRangeDynamic { .. }
            | CachedAttentionForm::TwoRangeCachedBound
    )
}

/// `load` is the scalar-cache decode name when the cached operands are narrow.
fn cached_read(load: Option<&str>, buffer: &str, index: &str) -> String {
    match load {
        Some(name) => format!("{name}((uint){buffer}[{index}])"),
        None => format!("{buffer}[{index}]"),
    }
}

fn form_reads_block_key(form: CachedAttentionForm) -> bool {
    #[cfg(feature = "metal-attn-split-decode")]
    {
        matches!(form, CachedAttentionForm::TwoRangeDecodeSplit { .. })
    }
    #[cfg(not(feature = "metal-attn-split-decode"))]
    {
        let _ = form;
        false
    }
}

#[cfg(test)]
pub(super) fn render_cached_attention(
    resolved: &BoundOp,
    entry: &str,
    numeric_policy: NumericPolicy,
    cached_kv_codec: Option<Codec>,
) -> Result<String, EmitError> {
    render_cached_attention_with_mma_selection(
        &lowered(resolved, numeric_policy, &EmitKnobs::default()),
        entry,
        numeric_policy,
        (cached_kv_codec, cached_kv_codec),
        AttentionMmaSelection::Legacy,
        AttentionRowSchedule::legacy(),
        None,
    )
}

pub(super) fn render_cached_attention_with_mma_selection(
    resolved: &BoundOp,
    entry: &str,
    numeric_policy: NumericPolicy,
    (cached_key_codec, cached_kv_codec): (Option<Codec>, Option<Codec>),
    mma_selection: AttentionMmaSelection,
    row_schedule: AttentionRowSchedule,
    // only the row-tiled flash kernel reads the operand; without split-rows it is inert
    #[cfg_attr(not(feature = "metal-attn-split-rows"), allow(unused_variables))]
    flash_qk_operand: Option<FloatLayout>,
) -> Result<String, EmitError> {
    let BoundOpKind::CachedAttention {
        query_rows,
        cached_key_rows,
        new_key_rows,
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
            expected: "cached_attention",
            found: resolved.kind.name(),
        });
    };
    let planes = *planes;
    // `rotary_dim < head_dim` (`BoundOpKind::CachedAttention`'s own doc) is
    // the recurrent-interval family's partial-rotary shape: the trailing `pass_query`/
    // `pass_cached_key`/`pass_new_key` operands carry one un-rotated plane
    // per side, scored as an extra additive dot term (`physical.rs:477-488`,
    // the same CPU reference this kernel must match). `rotary_dim > head_dim`
    // is never legal (`physical.rs`'s own `score_cached_attention_rotary`
    // guard), so that shape alone still rejects.
    if rotary_dim > head_dim {
        return Err(EmitError::CachedAttentionPartialRotaryNotSupported {
            node: resolved.node,
        });
    }
    let pass_present = rotary_dim < head_dim;
    let pass_dim = head_dim - rotary_dim;
    let element_type = type_token(resolved.node, resolved.dtype)?;
    let cached_lower = if *cached_lower_inclusive == i64::MIN {
        "-9223372036854775807L".to_string()
    } else {
        format!("{cached_lower_inclusive}L")
    };
    let new_range_windowed = *cached_lower_inclusive != i64::MIN
        && i64::try_from(*new_key_rows).is_ok_and(|rows| rows > 1 - *cached_lower_inclusive);
    // The ninth operand slot carries two DIFFERENT runtime scalars,
    // discriminated by `cached_key_rows` (`BoundOpKind::CachedAttention`'s
    // own doc): `cached_key_rows == 0` is the single-range fusion's true
    // `cached_len`, read here as `new_upper`; `cached_key_rows != 0` is the
    // two-range fusion's own live cached-row count, read further down as a
    // runtime `cached_key_rows` (`row_count_decl`) instead -- that shape
    // needs no dynamic `new_upper` at all, since its "new" range is never
    // bucketed. `entry_name`'s own "dyn"/"cb" markers are what let one
    // compiled kernel serve every live value on each path.
    let Some(form) = cached_attention_form_with_schedule(resolved, numeric_policy, row_schedule)
    else {
        return Err(match resolved.kind {
            BoundOpKind::CachedAttention { .. } => {
                crate::attention_geometry::attention_form_not_lowered(resolved)
            }
            _ => EmitError::RenderKindMismatch {
                node: resolved.node,
                expected: "cached_attention",
                found: resolved.kind.name(),
            },
        });
    };
    let per_row_form = matches!(
        form,
        CachedAttentionForm::Static | CachedAttentionForm::SingleRangeDynamic { .. }
    );
    #[cfg(feature = "metal-attn-split-rows")]
    let row_tiled_whole = matches!(form, CachedAttentionForm::TwoRangeRowTiled { .. });
    #[cfg(not(feature = "metal-attn-split-rows"))]
    let row_tiled_whole = false;
    #[cfg(feature = "metal-attn-split-decode")]
    let decode_whole = matches!(form, CachedAttentionForm::TwoRangeDecodeSplit { .. });
    #[cfg(not(feature = "metal-attn-split-decode"))]
    let decode_whole = false;
    if planes == ScorePlanes::Whole
        && !((per_row_form && !pass_present) || row_tiled_whole || decode_whole)
    {
        return Err(EmitError::CachedAttentionWholePlanesNotSupported {
            node: resolved.node,
        });
    }
    #[cfg(feature = "metal-attn-split-decode")]
    let decode_draws_sink = matches!(form, CachedAttentionForm::TwoRangeDecodeSplit { .. });
    #[cfg(not(feature = "metal-attn-split-decode"))]
    let decode_draws_sink = false;
    #[cfg(feature = "metal-attn-split-rows")]
    let rows_draw_sink = matches!(form, CachedAttentionForm::TwoRangeRowTiled { .. });
    #[cfg(not(feature = "metal-attn-split-rows"))]
    let rows_draw_sink = false;
    if *attention_sink && !(decode_draws_sink || rows_draw_sink) {
        return Err(EmitError::CachedAttentionSinkNotSupported {
            node: resolved.node,
            reason: "only the decode split form (one decode row, whole float4 lanes) and the row-tiled form (a query-row tile, bound cached range) draw a sink, under the split-merge policy",
        });
    }
    #[cfg(all(feature = "metal-attn-variants", feature = "metal-attn-split-rows"))]
    let has_row_tiled_mma = matches!(form, CachedAttentionForm::TwoRangeRowTiled { .. });
    #[cfg(all(
        feature = "metal-attn-variants",
        not(feature = "metal-attn-split-rows")
    ))]
    let has_row_tiled_mma = false;
    #[cfg(feature = "metal-attn-variants")]
    if mma_selection == AttentionMmaSelection::F16 && !has_row_tiled_mma {
        return Err(EmitError::CachedAttentionMmaPrecisionNotSupported {
            node: resolved.node,
            precision: "f16",
            reason: "F16 MMA operands require the row-tiled simdgroup-matrix form",
        });
    }
    #[cfg(feature = "metal-attn-variants")]
    if !row_schedule.is_legacy() && !has_row_tiled_mma {
        return Err(EmitError::CachedAttentionKvReuseNotSupported {
            node: resolved.node,
            reason: "shared K/V reuse requires the row-tiled simdgroup-matrix form",
        });
    }
    #[cfg(not(feature = "metal-attn-split-rows"))]
    let _ = mma_selection;
    let codec_supported_by_form = {
        let generic = form_reads_generic_scalar_kv(form)
            && cached_kv_codec
                .as_ref()
                .is_some_and(|codec| readable_scalar_cache(codec).is_some());
        let decode = {
            #[cfg(feature = "metal-attn-split-decode")]
            {
                matches!(form, CachedAttentionForm::TwoRangeDecodeSplit { .. })
            }
            #[cfg(not(feature = "metal-attn-split-decode"))]
            {
                false
            }
        };
        let rows = {
            #[cfg(feature = "metal-attn-split-rows")]
            {
                matches!(form, CachedAttentionForm::TwoRangeRowTiled { .. })
                    && row_tiled_cached_type(cached_kv_codec).is_some()
            }
            #[cfg(not(feature = "metal-attn-split-rows"))]
            {
                false
            }
        };
        generic || decode || rows
    };
    if cached_kv_codec.is_some() && !codec_supported_by_form {
        return Err(EmitError::CachedAttentionKvCodecNotSupported {
            node: resolved.node,
            reason: "every form reads a whole-byte scalar cache; a block cache is read by the decode split (and row-tiled) only",
        });
    }
    if cached_key_codec != cached_kv_codec && !form_reads_block_key(form) {
        return Err(EmitError::CachedAttentionKvCodecNotSupported {
            node: resolved.node,
            reason: "a block K cache is read by the decode split only; row-tiled and the other forms read one codec for K and V",
        });
    }
    let (single_range_dynamic, two_range_cached_bound) = match form {
        CachedAttentionForm::Static => (false, false),
        CachedAttentionForm::SingleRangeDynamic { .. } => (true, false),
        CachedAttentionForm::TwoRangeCachedBound => (false, true),
        #[cfg(feature = "metal-attn-split-decode")]
        CachedAttentionForm::TwoRangeDecodeSplit { .. } => {
            return render_cached_attention_decode_split(
                resolved,
                entry,
                (cached_key_codec, cached_kv_codec),
            );
        }
        #[cfg(not(feature = "metal-attn-split-decode"))]
        CachedAttentionForm::TwoRangeDecodeSplit { .. } => {
            return Err(EmitError::CachedAttentionFormNotRendered {
                node: resolved.node,
                form: "decode split",
            });
        }
        #[cfg(feature = "metal-attn-split-rows")]
        CachedAttentionForm::TwoRangeRowTiled {
            rows_per_threadgroup,
            simdgroups,
            block,
            ..
        } => {
            return render_cached_attention_row_tiled(
                resolved,
                entry,
                (rows_per_threadgroup, simdgroups, block),
                cached_kv_codec,
                mma_selection,
                row_schedule,
                flash_qk_operand,
            );
        }
        #[cfg(not(feature = "metal-attn-split-rows"))]
        CachedAttentionForm::TwoRangeRowTiled { .. } => {
            return Err(EmitError::CachedAttentionFormNotRendered {
                node: resolved.node,
                form: "row-tiled",
            });
        }
    };
    let has_ninth_operand = single_range_dynamic || two_range_cached_bound;
    let (cached_len_param, new_upper_decl) = if single_range_dynamic {
        (
            format!(", device const {element_type}* in8 [[buffer(8)]]"),
            "long new_upper = (long)in8[0];".to_string(),
        )
    } else if two_range_cached_bound {
        (
            format!(", device const {element_type}* in8 [[buffer(8)]]"),
            format!("constexpr long new_upper = {new_upper_inclusive}L;"),
        )
    } else {
        (
            String::new(),
            format!("constexpr long new_upper = {new_upper_inclusive}L;"),
        )
    };
    // Trailing pass-plane buffers land immediately after the optional ninth
    // `cached_len` slot (`BoundOpKind::CachedAttention`'s own operand-layout
    // doc), so their buffer indices shift by one when that slot is present --
    // `bindings()` (`msl.rs`'s own doc) already derives the same order
    // generically from `resolved.all_read_sources()`, this just names the
    // matching Metal buffer indices in the kernel text.
    let pass_base_index = 8 + usize::from(has_ninth_operand);
    let pass_param = if pass_present {
        format!(
            ", device const {element_type}* pass_query [[buffer({})]], device const {element_type}* pass_cached_key [[buffer({})]], device const {element_type}* pass_new_key [[buffer({})]]",
            pass_base_index,
            pass_base_index + 1,
            pass_base_index + 2,
        )
    } else {
        String::new()
    };
    let out_index_offset = if pass_present { 3 } else { 0 };
    // The split kernel-plus-merge shape (redesign §4c) reads WHICH
    // threadgroup a simdgroup belongs to directly from Metal's own
    // per-dispatch coordinate rather than re-deriving it from `gid` --
    // `gid / threadgroup_width` would give the same value today, but that
    // equality holds only because `threadgroup_width` never itself depends
    // on `splits` (see `grid_threads`'s own doc); a hardware-native readback
    // does not carry that assumption. Only the single-range dynamic path
    // dispatches more than one threadgroup per `(query_row, kv_head)` pair,
    // so only that path declares the parameter.
    let tgid_param = if single_range_dynamic {
        ", uint tgid [[threadgroup_position_in_grid]]"
    } else {
        ""
    };
    let (out_buffer_index, uniforms_buffer_index) = {
        let out_index = pass_base_index + out_index_offset;
        (out_index, out_index + 1)
    };
    // `cached_key_rows`/`new_key_rows` are runtime `Uniforms` fields on the
    // single-range fused path (`dynamic_cached_len`, the ninth-operand
    // form). Redesign §5 option 2: `context_chunks` joins them as a fourth
    // runtime field on that SAME path, so `entry_name` (below) can drop the
    // `_c{}`/`_n{}` row-count tokens entirely -- the compiled kernel text no
    // longer depends on the compiled `kv-capacity-bucket` extent at all, and
    // one pipeline serves every bucket, matching llama.cpp's own `ne11`-as-
    // runtime-field property (`ggml-metal.m:4790-4813`).
    // `splits` (redesign §4c, [`NumericRewrite::ContextSplitMerge`]) rides
    // the SAME "runtime `Uniforms` field, never a `constexpr`" precedent
    // `context_chunks` just set two lines below -- packed by
    // `crate::metal::pack_cached_attention_uniforms` from the SAME
    // compiled-capacity input `context_chunks_for` already takes, via
    // the lowered `attention_splits`. Declared here so the packed byte layout the driver
    // writes (`pack_cached_attention_uniforms`) and the struct this text
    // declares never drift out of sync. Not yet read anywhere in this
    // kernel body -- `render_cached_attention_merge`, the split/scratch
    // write, and the encoder's second dispatch are the follow-up that
    // consumes it (see this crate's `attention-kernel-design.md` §4c, risk
    // 1: the scratch-buffer plumbing this needs is unverified against
    // `metal.rs`'s current allocation call sites and is out of scope here).
    let uniforms_struct = if single_range_dynamic {
        "struct Uniforms { long total_elements; long cached_key_rows; long new_key_rows; long context_chunks; long splits; };\n\n"
    } else {
        "struct Uniforms { long total_elements; };\n\n"
    };
    // `two_range_cached_bound` substitutes a runtime-read `cached_key_rows`
    // for the compiled `constexpr` everywhere downstream that name already
    // appears (`bool cached = key < cached_key_rows`, the `new_index`
    // offset subtraction, `last_key_decl`'s sum below) -- one declaration
    // site changes what every existing use of the variable name means,
    // rather than a new gate at each of those uses (`BoundOpKind::
    // CachedAttention`'s own doc on why this is the fewer-renderer-lines
    // shape). `new_key_rows` is never bucketed on this path, so it stays a
    // compiled constant.
    let row_count_decl = if single_range_dynamic {
        "long cached_key_rows = u.cached_key_rows; long new_key_rows = u.new_key_rows;"
    } else if two_range_cached_bound {
        "long cached_key_rows = (long)in8[0]; constexpr long new_key_rows = {new_key_rows};"
    } else {
        "constexpr long cached_key_rows = {cached_key_rows}; constexpr long new_key_rows = {new_key_rows};"
    };
    let row_count_decl = row_count_decl
        .replace("{cached_key_rows}", &cached_key_rows.to_string())
        .replace("{new_key_rows}", &new_key_rows.to_string());
    let scalar = cached_kv_codec.as_ref().and_then(scalar_cache_read);
    let cached_load = scalar.as_ref().map(|read| read.load.as_str());
    let kv_store = scalar.as_ref().map_or(element_type, |read| read.storage);
    let mut source = String::new();
    preamble(&mut source);
    if let Some(read) = &scalar {
        source.push_str(&read.helper);
    }
    source.push_str(uniforms_struct);
    source.push_str(&format!(
        "kernel void {entry}(device const {element_type}* in0 [[buffer(0)]], device const {element_type}* in1 [[buffer(1)]], device const {kv_store}* in2 [[buffer(2)]], device const {kv_store}* in3 [[buffer(3)]], device const {element_type}* in4 [[buffer(4)]], device const {element_type}* in5 [[buffer(5)]], device const {kv_store}* in6 [[buffer(6)]], device const {element_type}* in7 [[buffer(7)]]{cached_len_param}{pass_param}, device {element_type}* out [[buffer({out_buffer_index})]], constant Uniforms& u [[buffer({uniforms_buffer_index})]], uint gid [[thread_position_in_grid]]{tgid_param}) {{\n"
    ));
    source.push_str("    if ((long)gid >= u.total_elements * 32L) { return; }\n");
    // `pair_dim`/`pass_dim` are only ever declared when a pass plane is
    // bound -- the full-rotary path never emits this text, keeping its
    // kernel source byte-identical to before this plane existed.
    let pass_dim_decl = if pass_present {
        format!(
            " constexpr long pair_dim = {rotary_dim} / 2; constexpr long pass_dim = {pass_dim};"
        )
    } else {
        String::new()
    };
    source.push_str(&format!(
        "    {row_count_decl} constexpr long kv_heads = {kv_heads}; constexpr long query_groups = {query_groups}; constexpr long head_dim = {head_dim}; constexpr float scale = {}; constexpr long cached_lower = {cached_lower}; {new_upper_decl}{pass_dim_decl}\n",
        float_text(&Msl, *scale),
    ));
    // One threadgroup per (query_row, kv_head) pair -- `tiled_gemm_
    // threadgroup_width`'s `CachedAttention` arm dispatches exactly
    // `query_groups * SIMD_WIDTH` threads per threadgroup, and `dispatchThreads_
    // threadsPerThreadgroup`'s linear grouping (`thread_position_in_grid =
    // threadgroup_position_in_grid * width + thread_position_in_threadgroup`)
    // lands every one of `query_groups` simdgroups (one per query head sharing
    // this kv_head) in the SAME threadgroup, because `vector_index`'s own
    // encoding already cycles `group` fastest, then `kv_head`, then
    // `query_row` -- see this function's doc. `tid`/`group_width` below are
    // therefore derivable from the existing `group`/`lane` split without a
    // new `[[thread_position_in_threadgroup]]` kernel parameter.
    // Two distinct decisions, both fed by the bind-time `cached_key_rows` /
    // `new_key_rows` fields but not the same computation: CHUNK SIZING
    // (`context_chunks`, immediately below -- how many simdgroups share this
    // key range) versus the per-simdgroup stride LOOP's own upper bound
    // (`last_key`, below that). A merged-KV bind that declares its empty
    // cached half as `cached_key_rows: 0` (rather than duplicating the
    // capacity into it) changes what this line feeds `context_chunks_for`,
    // which can change the chunk count -- a repartitioning, not merely a
    // loop-bound change.
    // The rotary Q/K planes are `rotary_dim / 2` pairs wide, never
    // `head_dim / 2` -- identical to `head_dim / 2` whenever `rotary_dim ==
    // head_dim` (every full-rotary caller today), so substituting this
    // token in place of the literal keeps full-rotary kernel text
    // byte-identical while partial rotary addresses only its rotated width.
    let pair_expr = if pass_present {
        "pair_dim"
    } else if planes == ScorePlanes::Whole {
        "head_dim"
    } else {
        "head_dim / 2"
    };
    // Companion to `qbase`, in `pass_dim` units instead of `pair_expr`
    // units -- `physical.rs:444`'s own `pass_query_start` addressing, ported
    // verbatim. Empty for full rotary, so that path's `qbase` line renders
    // byte-identical to before this plane existed.
    let pass_qbase_decl = if pass_present {
        " long pass_qbase = query_row * (kv_heads * query_groups * pass_dim) + query_head * pass_dim;"
    } else {
        ""
    };
    let context_chunks = context_chunks_for(
        *cached_key_rows + *new_key_rows,
        *query_groups,
        *head_dim,
        numeric_policy,
    );
    // Redesign §5 option 2: on the single-range fused path, the compiled
    // MAXIMUM simdgroup count (`cap`) sizes both the dispatch grid and the
    // threadgroup-memory merge arrays -- never the bind's own compiled
    // `context_chunks_for(...)` result, which varies with the compiled
    // `kv-capacity-bucket` extent and is exactly the quantity `entry_name`
    // must stop depending on. A live `chunks <= cap` still travels as a
    // runtime `Uniforms` field (packed by `pack_cached_attention_uniforms`),
    // and simdgroups `chunk >= chunks` contribute the merge's own identity
    // (`maximum = -INFINITY`, `sum = 0.0`) rather than looping -- the same
    // "idle simdgroup, identity partial" shape llama.cpp's own dispatch-time
    // `nsg` uses against a compiled maximum (`ggml-metal.m:4887-4913`).
    let cap = effective_context_chunk_cap(*query_groups, *head_dim);
    // The block-staged body's `float4` K/Q loads (below) reinterpret each
    // real/imaginary plane offset as `device const {element_type}4*` --
    // legal only when every `qbase`/`kbase` offset this kernel computes is a
    // multiple of 4 floats. Both offsets are integer multiples of
    // `head_dim / 2`, so `head_dim / 2` itself being a multiple of 4
    // (equivalently, `head_dim` a multiple of 8) is sufficient regardless of
    // `kv_heads`/`query_row`/`kv_head` -- see [`EmitError::
    // AttentionBlockMisaligned`]'s own doc.
    // Partial rotary falls back to the sequential per-key walk regardless of
    // policy: the block-staged float4 loads below assume the rotary plane
    // spans the whole head (`qbase`/`kbase` offsets a multiple of
    // `head_dim / 2`), and vectorizing the extra pass-plane dot term is
    // unimplemented -- correctness first, the TreeReduce speed rewrite for
    // this shape is a follow-up, not a blocker for landing the plane itself.
    let block_width = if pass_present || planes == ScorePlanes::Whole {
        1
    } else {
        block_width_for(numeric_policy)
    };
    if single_range_dynamic && block_width > 1 && !head_dim.is_multiple_of(8) {
        return Err(EmitError::AttentionBlockMisaligned {
            node: resolved.node,
            head_dim: *head_dim,
        });
    }
    // The stride loop's live upper bound: every key past this point would
    // hit the `relative > new_upper` / `relative < cached_lower` `continue`
    // on every remaining iteration within THIS simdgroup's own assigned
    // subset (both bands are monotone in `key`), so stopping here changes
    // no arithmetic and no read this simdgroup would have skipped anyway --
    // it removes iteration/address/control overhead, not any accumulate or
    // K/V load, and the dead-band checks already preceded every load and
    // multiply-add in the loop this replaces. This does NOT halve dispatched
    // work: chunks stride-interleave keys across simdgroups, so a "fake"
    // key was never confined to one simdgroup's idle range, and this bound
    // is evaluated per simdgroup, independently of the chunk-sizing decision
    // above. `new_key_rows` is still the compiled buffer extent (the read
    // bound never moves); only the iteration count does.
    let last_key_decl = if single_range_dynamic {
        "long last_key = cached_key_rows + min(new_key_rows - 1L, query_row + new_upper);\n"
    } else {
        "long last_key = cached_key_rows + new_key_rows - 1L;\n"
    };
    // `grid_threads` widens the dispatch by the compiled `ATTENTION_SPLIT_MAX`
    // (never the live lowered split count) exactly when a merge is needed --
    // `tgid`'s own decode below must divide out that SAME compiled multiplier,
    // not the live `u.splits` value, or a `tgid` beyond `rows * kv_heads *
    // live_splits` (which the widened grid always dispatches) decodes a
    // `query_row` past the real row count and reads/writes out of bounds.
    // Computed once here so the decode and `final_store`'s scratch-vs-direct
    // branch below can never disagree on which case this compiled kernel is.
    let merge_needed =
        cached_attention_merge_needed_with_schedule(resolved, numeric_policy, row_schedule);
    // ROW 385: below the split-at-scale knee, `query_groups` moves out of
    // this threadgroup's own width (`tiled_gemm_threadgroup_width`'s own
    // `CachedAttention` arm) and into a threadgroup-COUNT factor instead, so
    // `group` decodes off `tgid` here rather than off `vector_index`.
    // `entry_name` names this decision (`_qh{0|1}`) precisely because it
    // changes the text below -- the compiled `kv-capacity-bucket` extent
    // still never appears in the text ITSELF, only this boolean does.
    let per_query_head_grid = single_range_dynamic && resolved.attention_per_query_head_grid;
    if single_range_dynamic {
        let grid_splits = if merge_needed {
            crate::sized::ATTENTION_SPLIT_MAX
        } else {
            1
        };
        let tgid_decode = if per_query_head_grid {
            "long kv_head_and_group = (long)tgid % (kv_heads * query_groups);\n    long query_row_and_split = (long)tgid / (kv_heads * query_groups);\n    long kv_head = kv_head_and_group / query_groups;\n    long group = kv_head_and_group % query_groups;\n    long chunk = vector_index % cap;\n"
        } else {
            "long chunk = vector_index % cap;\n    long group = (vector_index / cap) % query_groups;\n    long kv_head = (long)tgid % kv_heads;\n    long query_row_and_split = (long)tgid / kv_heads;\n"
        };
        source.push_str(&format!(
            "    long vector_index = (long)gid / 32L; uint lane = gid % 32u;\n    if (vector_index >= u.total_elements) {{ return; }}\n    constexpr long cap = {cap};\n    long chunks = u.context_chunks;\n    long splits = u.splits;\n    {tgid_decode}    constexpr long grid_splits = {grid_splits};\n    long split = query_row_and_split % grid_splits;\n    long query_row = query_row_and_split / grid_splits;\n    if (split >= splits) {{ return; }}\n    long query_index = query_row * (kv_heads * query_groups) + kv_head * query_groups + group;\n    long query_head = kv_head * query_groups + group;\n    long qbase = query_row * (kv_heads * query_groups * ({pair_expr})) + query_head * ({pair_expr});{pass_qbase_decl}\n    long local_group_index = group * cap + chunk;\n    float maximum = -INFINITY; float sum = 0.0f; float weighted[(head_dim + 31) / 32];\n    for (long dimension = 0; dimension < (head_dim + 31) / 32; dimension++) {{ weighted[dimension] = 0.0f; }}\n"
        ));
        source.push_str(&format!("    {last_key_decl}"));
        // Declared once here (not per `block_width` arm) because the
        // cross-chunk merge below -- `shared_m`/`shared_l`/`shared_o` reads
        // and the `final_store` that follows it -- runs identically whether
        // `block_width <= 1` (bit_exact) or `> 1` (the block-staged body);
        // only the `block_width > 1` arm additionally reuses `shared_o` as
        // its own V-accumulate scratch (this function's own doc on that
        // arm), never a second, separate allocation.
        source.push_str("    threadgroup float shared_m[query_groups * cap]; threadgroup float shared_l[query_groups * cap]; threadgroup float shared_o[query_groups * cap * head_dim];\n");
        // Redesign §4c: this threadgroup's slice of the LIVE key range
        // (`last_key + 1`, ROW 366's live upper) -- `ceil_div(live, splits)`
        // sized so every split but the last is exactly `slice_len` keys and
        // the last absorbs the remainder; `lo >= hi` (a `split` past the end
        // of a short live range) leaves the per-key loop below empty, which
        // is already this kernel's identity partial (`maximum = -INFINITY`,
        // `sum = 0.0`, `weighted` zeroed above) -- no separate branch needed.
        source.push_str(
            "    long live = last_key + 1L;\n    long slice_len = (live + splits - 1L) / splits;\n    long lo = split * slice_len;\n    long hi = min(lo + slice_len, live);\n",
        );
        // Idle simdgroups (`chunk >= chunks`, live count below the compiled
        // maximum) skip the walk entirely and keep the identity partial
        // (`maximum = -INFINITY`, `sum = 0.0`, `weighted` zeroed above) --
        // the merge below already treats a `-INFINITY` partial as
        // zero-weight (`rescale = 0.0f`), so an idle simdgroup contributes
        // nothing to the merged result, bit-for-bit.
        // `block_width == 1` renders EXACTLY the strictly-sequential per-key
        // walk (byte for byte) -- see [`block_width_for`]'s own doc for why
        // this is the `bit_exact` lowering, not a fallback bolted on beside
        // it. `block_width > 1` renders §4b's block-staged walk: llama.cpp's
        // `kernel_flash_attn_ext_vec` shape (ggml-metal.metal:4014-4143)
        // ported onto this kernel's cached/new dual-range band masking --
        // `ss[]` stages `block_width` raw scores via a `float4` Q·K dot plus
        // an 8-lane `simd_shuffle_down` tree reduce (`ty = lane/8` selects
        // one of 4 concurrent keys, `tx = lane%8` selects a float4 chunk of
        // the real/imaginary planes), one `simd_max`/`simd_sum` combine per
        // 32-lane sub-block (not per key), then a threadgroup-broadcast read
        // of each key's softmax weight back out of the SAME `ss[]` slots for
        // the V accumulate -- llama.cpp's own `ss[]` reuse
        // (ggml-metal.metal:4114, `ss[tiisg] = vs;`). `ss[]` is sized and
        // indexed per `local_group_index` exactly like `shared_m`/
        // `shared_l`/`shared_o` below it, so concurrent simdgroups in the
        // same threadgroup never alias each other's staged scores.
        if block_width <= 1 {
            source.push_str(&format!(
                "    if (chunk < chunks) {{\n    for (long key = lo + chunk; key < hi; key += chunks) {{\n{}    }}\n    }}\n",
                cached_attention_scalar_score_body(pass_present, planes, new_range_windowed, cached_load),
            ));
        } else {
            // The float4/ty-group V accumulate (llama.cpp's `kernel_flash_attn_
            // ext_vec` register form, ggml-metal.metal:4125-4143) needs each
            // `tx` lane's `v_registers` float4 loads to land on a 16-byte
            // boundary and never read past `head_dim` floats -- true only
            // when `head_dim` is itself a multiple of 32 (8 `tx` lanes times
            // 4 floats/float4). Smaller/odd `head_dim` (the `head_dim == 8`
            // fixtures below) keep today's scalar per-key V loop, byte for
            // byte, rather than mis-sizing the vector loads or rejecting a
            // shape the Q·K side already renders correctly.
            let value_scalar = cached_read(cached_load, "in6", "kbase * 2 + dimension");
            let (v_pointers, v_read, k_pointers, k_dots) = match cached_load {
                Some(load) => (
                    format!("device const {kv_store}4* v4c = (device const {kv_store}4*)(in6 + kbase * 2);\n                    device const {element_type}4* v4n = (device const {element_type}4*)(in7 + kbase * 2);"),
                    format!("(cached ? {load}_x4(v4c[(long)tx + 8L * register_index]) : float4(v4n[(long)tx + 8L * register_index]))"),
                    format!("                device const {kv_store}4* kr4c = (device const {kv_store}4*)(in2 + kbase);\n                device const {kv_store}4* ki4c = (device const {kv_store}4*)(in3 + kbase);\n                device const {element_type}4* kr4n = (device const {element_type}4*)(in4 + kbase);\n                device const {element_type}4* ki4n = (device const {element_type}4*)(in5 + kbase);\n"),
                    format!("partial_score += dot(cached ? {load}_x4(kr4c[index]) : float4(kr4n[index]), float4(qr4[index]));\n                    partial_score += dot(cached ? {load}_x4(ki4c[index]) : float4(ki4n[index]), float4(qi4[index]));"),
                ),
                None => (
                    format!("device const {element_type}4* v4 = (device const {element_type}4*)((cached ? in6 : in7) + kbase * 2);"),
                    "float4(v4[(long)tx + 8L * register_index])".to_string(),
                    format!("                device const {element_type}4* kr4 = (device const {element_type}4*)((cached ? in2 : in4) + kbase);\n                device const {element_type}4* ki4 = (device const {element_type}4*)((cached ? in3 : in5) + kbase);\n"),
                    "partial_score += dot(kr4[index], qr4[index]);\n                    partial_score += dot(ki4[index], qi4[index]);".to_string(),
                ),
            };
            let v_accumulate = if head_dim.is_multiple_of(32) {
                let v_registers = head_dim / 8 / 4;
                format!(
                    "            {{\n                constexpr long v_registers = {v_registers};\n                float4 v_acc[v_registers];\n                for (long register_index = 0L; register_index < v_registers; register_index++) {{ v_acc[register_index] = float4(0.0f); }}\n                for (long cc4 = 0L; cc4 < 8L; cc4++) {{\n                    long local_index = block_start + sub + 4L * cc4 + (long)ty;\n                    bool valid = local_index < min(block_start + sub + 32L, num_local_keys);\n                    long key = slice_start + local_index * chunks;\n                    bool cached = key < cached_key_rows; long new_index = key - cached_key_rows;\n                    long kbase = (cached ? key : new_index) * (kv_heads * (head_dim / 2)) + kv_head * (head_dim / 2);\n                    float key_weight = valid ? ss[local_group_index * block_width + (local_index - block_start)] : 0.0f;\n                    {v_pointers}\n                    for (long register_index = 0L; register_index < v_registers; register_index++) {{\n                        v_acc[register_index] += valid ? {v_read} * key_weight : float4(0.0f);\n                    }}\n                }}\n                for (long register_index = 0L; register_index < v_registers; register_index++) {{\n                    v_acc[register_index] += simd_shuffle_xor(v_acc[register_index], 8);\n                    v_acc[register_index] += simd_shuffle_xor(v_acc[register_index], 16);\n                }}\n                if (ty == 0) {{\n                    threadgroup float4* shared_o4 = (threadgroup float4*)(shared_o + local_group_index * head_dim);\n                    for (long register_index = 0L; register_index < v_registers; register_index++) {{ shared_o4[(long)tx + 8L * register_index] = v_acc[register_index]; }}\n                }}\n                simdgroup_barrier(mem_flags::mem_threadgroup);\n                for (long dimension = (long)lane; dimension < head_dim; dimension += 32L) {{\n                    long local_dimension = dimension / 32L;\n                    weighted[local_dimension] += shared_o[local_group_index * head_dim + dimension];\n                }}\n                simdgroup_barrier(mem_flags::mem_threadgroup);\n            }}\n"
                )
            } else {
                "            for (long local_index = block_start + sub; local_index < min(block_start + sub + 32L, num_local_keys); local_index++) {\n                long key = slice_start + local_index * chunks;\n                bool cached = key < cached_key_rows; long new_index = key - cached_key_rows;\n                long kbase = (cached ? key : new_index) * (kv_heads * (head_dim / 2)) + kv_head * (head_dim / 2);\n                float key_weight = ss[local_group_index * block_width + (local_index - block_start)];\n                for (long dimension = (long)lane; dimension < head_dim; dimension += 32L) {\n                    long local_dimension = dimension / 32L;\n                    weighted[local_dimension] += key_weight * (cached ? @VALUE_SCALAR@ : in7[kbase * 2 + dimension]);\n                }\n            }\n".replace("@VALUE_SCALAR@", &value_scalar)
            };
            source.push_str(&format!(
                "    constexpr long block_width = {block_width};\n    short ty = (short)(lane / 8u); short tx = (short)(lane % 8u);\n    threadgroup float ss[query_groups * cap * block_width];\n    if (chunk < chunks) {{\n    long slice_start = lo + chunk;\n    long num_local_keys = (slice_start < hi) ? ((hi - 1L - slice_start) / chunks) + 1L : 0L;\n    for (long block_start = 0L; block_start < num_local_keys; block_start += block_width) {{\n        for (long cc = 0L; cc < block_width / 4L; cc++) {{\n            long local_index = block_start + 4L * cc + (long)ty;\n            bool valid = local_index < num_local_keys;\n            long key = slice_start + local_index * chunks;\n            bool cached = key < cached_key_rows; long new_index = key - cached_key_rows;\n            if (valid) {{\n                long relative = (cached ? key - cached_key_rows : new_index) - query_row;\n                if (cached && relative < cached_lower) {{ valid = false; }}\n                if (!cached && relative > new_upper) {{ valid = false; }}\n            }}\n            long kbase = (cached ? key : new_index) * (kv_heads * (head_dim / 2)) + kv_head * (head_dim / 2);\n            float partial_score = 0.0f;\n            if (valid) {{\n                device const {element_type}4* qr4 = (device const {element_type}4*)(in0 + qbase);\n                device const {element_type}4* qi4 = (device const {element_type}4*)(in1 + qbase);\n{k_pointers}                for (short index = tx; index < (short)((head_dim / 2) / 4L); index += 8) {{\n                    {k_dots}\n                }}\n            }}\n            partial_score += simd_shuffle_down(partial_score, 4);\n            partial_score += simd_shuffle_down(partial_score, 2);\n            partial_score += simd_shuffle_down(partial_score, 1);\n            if (tx == 0) {{ ss[local_group_index * block_width + 4L * cc + (long)ty] = valid ? partial_score * scale : -INFINITY; }}\n        }}\n        simdgroup_barrier(mem_flags::mem_threadgroup);\n        for (long sub = 0L; sub < block_width; sub += 32L) {{\n            long lane_index = sub + (long)lane;\n            float raw_score = ss[local_group_index * block_width + lane_index];\n            float next_max = simd_max(max(maximum, raw_score));\n            float rescale = (maximum == -INFINITY) ? 0.0f : exp(maximum - next_max);\n            float weight = exp(raw_score - next_max);\n            sum = sum * rescale + simd_sum(weight);\n            ss[local_group_index * block_width + lane_index] = weight;\n            for (long dimension = 0L; dimension < (head_dim + 31) / 32; dimension++) {{ weighted[dimension] *= rescale; }}\n            maximum = next_max;\n            simdgroup_barrier(mem_flags::mem_threadgroup);\n{v_accumulate}            simdgroup_barrier(mem_flags::mem_threadgroup);\n        }}\n    }}\n    }}\n"
            ));
        }
        // Redesign §4c ([`NumericRewrite::ContextSplitMerge`]): once the
        // active policy admits it, this simdgroup-level combine's own
        // result (`merged_max`/`merged_sum`/`weighted`, exactly what the
        // `bit_exact` arm below normalizes straight into `out`) is instead
        // the SPLIT kernel's own partial for split 0 -- written raw
        // (un-normalized) into the scratch buffer this position's
        // `Binding::Scratch` slot backs, at `splits` (the LIVE `u.splits`
        // value, not the compiled `ATTENTION_SPLIT_MAX`) stride so a later
        // slice's real `split = threadgroup_index % splits` can address its
        // own slot with the identical layout. This must be the same live
        // value `crate::metal::cached_attention_scratch_len` sizes the
        // buffer with (the lowered `attention_splits` at
        // `query_rows > 1`, the compiled max only at `query_rows == 1`) --
        // striding by the compiled max here while the buffer holds only
        // `splits` slots per row was an out-of-bounds write on every
        // `query_index > 0` (production, 2026-09-07: turn two of a chat,
        // ~600 cached keys plus ~100 new rows, produced 1024 `!!!!` tokens).
        // `render_cached_attention_merge` reads exactly this layout back and
        // performs the online-softmax combine over every live split -- the
        // final `weighted[..] / sum` normalize this arm always did is
        // deferred to that kernel, generalizing this exact combine one
        // hardware level up (`ContextSplitMerge`'s own doc). `split` is the
        // real per-threadgroup value this function's own index-unpack
        // derived from `tgid` above -- at `u.splits == 1` it is always `0`,
        // so this reduces to exactly the prior forced-`0L` behaviour byte
        // for byte.
        let final_store = if merge_needed && INTERLEAVED_SPLIT_SCRATCH {
            format!(
                "        device float* attn_scratch = (device float*)out;\n        constexpr long total_rows = {query_rows} * kv_heads * query_groups;\n        long value_base = query_index * (head_dim / 4L);\n        long stats_index = total_rows * head_dim * splits + (query_index * splits + split) * 2L;\n        if (lane == 0u) {{ attn_scratch[stats_index] = merged_max; attn_scratch[stats_index + 1L] = merged_sum; }}\n        for (long dimension = (long)lane; dimension < head_dim; dimension += 32L) {{ long local_dimension = dimension / 32L; attn_scratch[((value_base + (dimension >> 2)) * splits + split) * 4L + (dimension & 3L)] = weighted[local_dimension]; }}\n"
            )
        } else if merge_needed {
            "        device float* attn_scratch = (device float*)out;\n        long scratch_index = (query_index * splits + split) * (2L + head_dim);\n        if (lane == 0u) { attn_scratch[scratch_index] = merged_max; attn_scratch[scratch_index + 1] = merged_sum; }\n        for (long dimension = (long)lane; dimension < head_dim; dimension += 32L) { long local_dimension = dimension / 32L; attn_scratch[scratch_index + 2L + dimension] = weighted[local_dimension]; }\n".to_string()
        } else {
            format!(
                "        for (long dimension = (long)lane; dimension < head_dim; dimension += 32L) {{ long local_dimension = dimension / 32L; out[query_index * head_dim + dimension] = ({element_type})(sum == 0.0f ? 0.0f : weighted[local_dimension] / sum); }}\n"
            )
        };
        source.push_str(&format!(
            "    if (lane == 0u) {{ shared_m[local_group_index] = maximum; shared_l[local_group_index] = sum; }}\n    for (long dimension = (long)lane; dimension < head_dim; dimension += 32L) {{ shared_o[local_group_index * head_dim + dimension] = weighted[dimension / 32L]; }}\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n    if (chunk == 0L) {{\n        float merged_max = -INFINITY;\n        for (long c = 0; c < cap; c++) {{ merged_max = max(merged_max, shared_m[group * cap + c]); }}\n        float merged_sum = 0.0f;\n        for (long c = 0; c < cap; c++) {{\n            float partial_max = shared_m[group * cap + c];\n            float rescale = (partial_max == -INFINITY) ? 0.0f : exp(partial_max - merged_max);\n            merged_sum += shared_l[group * cap + c] * rescale;\n        }}\n        for (long dimension = (long)lane; dimension < head_dim; dimension += 32L) {{\n            long local_dimension = dimension / 32L;\n            float acc = 0.0f;\n            for (long c = 0; c < cap; c++) {{\n                float partial_max = shared_m[group * cap + c];\n                float rescale = (partial_max == -INFINITY) ? 0.0f : exp(partial_max - merged_max);\n                acc += shared_o[(group * cap + c) * head_dim + dimension] * rescale;\n            }}\n            weighted[local_dimension] = acc;\n        }}\n        sum = merged_sum;\n{final_store}    }}\n}}\n"
        ));
    } else if context_chunks <= 1 {
        source.push_str(&format!("    long vector_index = (long)gid / 32L; uint lane = gid % 32u;\n    if (vector_index >= u.total_elements) {{ return; }}\n    long query_index = vector_index;\n    long query_row = query_index / (kv_heads * query_groups);\n    long remainder = query_index % (kv_heads * query_groups);\n    long kv_head = remainder / query_groups;\n    long group = remainder % query_groups;\n    long query_head = kv_head * query_groups + group;\n    long qbase = query_row * (kv_heads * query_groups * ({pair_expr})) + query_head * ({pair_expr});{pass_qbase_decl}\n    float maximum = -INFINITY; float sum = 0.0f; float weighted[(head_dim + 31) / 32];\n    for (long dimension = 0; dimension < (head_dim + 31) / 32; dimension++) {{ weighted[dimension] = 0.0f; }}\n"));
        source.push_str(&format!("    {last_key_decl}"));
        // Each lane reads its own K/V elements straight from device memory
        // into registers, llama.cpp's `kernel_flash_attn_ext_vec` shape
        // (ggml-metal.metal:4037-4058 for K, the V accumulate mirrors it) --
        // no `threadgroup` staging, so no barrier is needed inside the loop:
        // nothing is shared across lanes or simdgroups until `simd_sum`
        // reduces the per-lane partial dot product within this simdgroup.
        source.push_str(&format!(
            "    for (long key = 0; key <= last_key; key++) {{\n{}    }}\n",
            cached_attention_scalar_score_body(
                pass_present,
                planes,
                new_range_windowed,
                cached_load
            ),
        ));
        source.push_str(&format!("    for (long dimension = (long)lane; dimension < head_dim; dimension += 32L) {{ long local_dimension = dimension / 32L; out[query_index * head_dim + dimension] = ({element_type})(sum == 0.0f ? 0.0f : weighted[local_dimension] / sum); }}\n}}\n"));
    } else {
        // `context_chunks` simdgroups per (query_row, kv_head, group) triple
        // now share one threadgroup -- `local_group_index` (`group *
        // context_chunks + chunk`) is what `tiled_gemm_threadgroup_width`'s
        // `CachedAttention` arm sizes the dispatch width against, and its
        // encoding cycles `chunk` fastest so the SAME `dispatchThreads_
        // threadsPerThreadgroup` linear-grouping invariant this function's
        // doc already relies on for `group` still holds. Each simdgroup
        // walks ONLY the keys assigned to its `chunk` (`key = chunk; key <
        // total; key += context_chunks`), llama.cpp's own context-stride
        // partition (`ic0 += C*nsg`, ggml-metal.metal:4016), reading K/V
        // straight from device memory into registers exactly like the
        // `chunks<=1` body above -- so there is no per-key barrier here
        // either, and the set of keys this chunk visits is identical to the
        // old `key % context_chunks == chunk` gate, visited in the same
        // increasing order, so the accumulated floats are bit-identical.
        source.push_str(&format!(
            "    long vector_index = (long)gid / 32L; uint lane = gid % 32u;\n    if (vector_index >= u.total_elements) {{ return; }}\n    constexpr long context_chunks = {context_chunks};\n    long query_index = vector_index / context_chunks;\n    long chunk = vector_index % context_chunks;\n    long query_row = query_index / (kv_heads * query_groups);\n    long remainder = query_index % (kv_heads * query_groups);\n    long kv_head = remainder / query_groups;\n    long group = remainder % query_groups;\n    long query_head = kv_head * query_groups + group;\n    long qbase = query_row * (kv_heads * query_groups * ({pair_expr})) + query_head * ({pair_expr});{pass_qbase_decl}\n    long local_group_index = group * context_chunks + chunk;\n    float maximum = -INFINITY; float sum = 0.0f; float weighted[(head_dim + 31) / 32];\n    for (long dimension = 0; dimension < (head_dim + 31) / 32; dimension++) {{ weighted[dimension] = 0.0f; }}\n"
        ));
        source.push_str(&format!("    {last_key_decl}"));
        source.push_str(&format!(
            "    for (long key = chunk; key <= last_key; key += context_chunks) {{\n{}    }}\n",
            cached_attention_scalar_score_body(
                pass_present,
                planes,
                new_range_windowed,
                cached_load
            ),
        ));
        // Single cross-simdgroup merge: each chunk's own (max, sum,
        // weighted) is the same online-softmax state the `chunks<=1` body
        // already computes over its own key subset; combining them is the
        // one piece of NEW arithmetic (`render_cached_attention`'s own
        // doc) -- rescale each chunk's partial by `exp(m_i - m_max)`, sum
        // `l`, sum `o`, exactly llama.cpp's `kernel_flash_attn_ext_vec`
        // cross-simdgroup reduction (ggml-metal.metal). Only `chunk == 0`
        // writes the merged result and the final output -- the other
        // chunks' registers are dead past this point.
        source.push_str(&format!(
            "    threadgroup float shared_m[query_groups * context_chunks]; threadgroup float shared_l[query_groups * context_chunks]; threadgroup float shared_o[query_groups * context_chunks * head_dim];\n    if (lane == 0u) {{ shared_m[local_group_index] = maximum; shared_l[local_group_index] = sum; }}\n    for (long dimension = (long)lane; dimension < head_dim; dimension += 32L) {{ shared_o[local_group_index * head_dim + dimension] = weighted[dimension / 32L]; }}\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n    if (chunk == 0L) {{\n        float merged_max = -INFINITY;\n        for (long c = 0; c < context_chunks; c++) {{ merged_max = max(merged_max, shared_m[group * context_chunks + c]); }}\n        float merged_sum = 0.0f;\n        for (long c = 0; c < context_chunks; c++) {{\n            float partial_max = shared_m[group * context_chunks + c];\n            float rescale = (partial_max == -INFINITY) ? 0.0f : exp(partial_max - merged_max);\n            merged_sum += shared_l[group * context_chunks + c] * rescale;\n        }}\n        for (long dimension = (long)lane; dimension < head_dim; dimension += 32L) {{\n            long local_dimension = dimension / 32L;\n            float acc = 0.0f;\n            for (long c = 0; c < context_chunks; c++) {{\n                float partial_max = shared_m[group * context_chunks + c];\n                float rescale = (partial_max == -INFINITY) ? 0.0f : exp(partial_max - merged_max);\n                acc += shared_o[(group * context_chunks + c) * head_dim + dimension] * rescale;\n            }}\n            weighted[local_dimension] = acc;\n        }}\n        sum = merged_sum;\n        for (long dimension = (long)lane; dimension < head_dim; dimension += 32L) {{ long local_dimension = dimension / 32L; out[query_index * head_dim + dimension] = ({element_type})(sum == 0.0f ? 0.0f : weighted[local_dimension] / sum); }}\n    }}\n}}\n"
        ));
    }
    let _ = query_rows;
    Ok(source)
}

/// `BoundOpKind::CachedAttention`'s MERGE kernel -- [`render_cached_attention`]'s
/// own doc, redesign §4c: reads back the `(max, sum, weighted[head_dim])`
/// partial each of `u.splits` split-kernel threadgroups wrote into the
/// scratch buffer (one simdgroup per output row) and combines them with the
/// SAME online-softmax rescale llama.cpp's own
/// `kernel_flash_attn_ext_vec_reduce` uses (`ggml-metal-ops.cpp:2063-2097`
/// on `origin/master`, this crate's `attention-kernel-design.md` §4c cites
/// it verbatim): lane `i` (`i < splits`) loads that split's own `(M_i,
/// S_i)`; `simd_max`/`simd_sum` combine the up-to-32 lanes (one lane per
/// split, `ATTENTION_SPLIT_MAX <= 32` so every live split fits in one
/// simdgroup's shuffle network, the same reason llama.cpp's own reduce needs no
/// tree); each lane then walks its own lane-strided subset of `head_dim`
/// dimensions, re-deriving every split's rescale weight straight from
/// device memory (cheap here -- this kernel is `O(splits * head_dim)`, not
/// the hot per-key loop) rather than shuffling `M`/`S` across lanes. At
/// `u.splits == 1` this reduces to exactly the prior forced-`split = 0`
/// copy-and-normalize, since the single live lane's rescale weight is
/// always `1.0` (or `0.0` under the all-`-INFINITY`/empty-context corner).
#[cfg(any(
    test,
    feature = "test-support",
    all(feature = "metal", target_os = "macos")
))]
pub(super) fn render_cached_attention_merge(
    resolved: &BoundOp,
    entry: &str,
) -> Result<String, EmitError> {
    let BoundOpKind::CachedAttention { head_dim, .. } = &resolved.kind else {
        return Err(EmitError::RenderKindMismatch {
            node: resolved.node,
            expected: "cached_attention_merge",
            found: resolved.kind.name(),
        });
    };
    validate_attention_split_limit(resolved.node, crate::sized::ATTENTION_SPLIT_MAX)?;
    let element_type = type_token(resolved.node, resolved.dtype)?;
    let mut source = String::new();
    preamble(&mut source);
    source.push_str("struct Uniforms { long total_elements; long splits; };\n\n");
    if INTERLEAVED_SPLIT_SCRATCH {
        if !head_dim.is_multiple_of(8) {
            return Err(EmitError::AttentionBlockMisaligned {
                node: resolved.node,
                head_dim: *head_dim,
            });
        }
        source.push_str(&interleaved_merge_body(
            entry,
            element_type,
            *head_dim,
            decode_index_tokens(&resolved.kind),
        ));
        return Ok(source);
    }
    source.push_str(&format!(
        "kernel void {entry}(device const float* in0 [[buffer(0)]], device {element_type}* out [[buffer(1)]], constant Uniforms& u [[buffer(2)]], uint gid [[thread_position_in_grid]]) {{\n"
    ));
    source.push_str(
        "    long vector_index = (long)gid / 32L; uint lane = gid % 32u;\n    if (vector_index >= u.total_elements) { return; }\n",
    );
    // `splits` is the SAME live `u.splits` value the split kernel's own
    // `final_store` addresses its scratch write with
    // (`render_cached_attention`'s doc) -- and the same value
    // `crate::metal::cached_attention_scratch_len` sized this buffer's
    // per-row extent against. Reading it back with the compiled
    // `ATTENTION_SPLIT_MAX` instead (this function's own bug until fixed
    // alongside the split kernel) would address a stride the allocator
    // never reserved.
    source.push_str(&format!(
        "    constexpr long head_dim = {head_dim};\n    long query_index = vector_index;\n    long splits = u.splits;\n    long iwg = (long)lane;\n    long own_scratch = (query_index * splits + iwg) * (2L + head_dim);\n    float own_max = (iwg < splits) ? in0[own_scratch] : -INFINITY;\n    float own_sum = (iwg < splits) ? in0[own_scratch + 1] : 0.0f;\n    float global_max = simd_max(own_max);\n    float own_weight = (own_max == -INFINITY) ? 0.0f : exp(own_max - global_max);\n    float total_sum = simd_sum(own_weight * own_sum);\n    float inv_sum = (total_sum == 0.0f) ? 0.0f : 1.0f / total_sum;\n    for (long dimension = (long)lane; dimension < head_dim; dimension += 32L) {{\n        float accumulated = 0.0f;\n        for (long split = 0; split < splits; split++) {{\n            long scratch_index = (query_index * splits + split) * (2L + head_dim);\n            float split_max = in0[scratch_index];\n            float split_weight = (split_max == -INFINITY) ? 0.0f : exp(split_max - global_max);\n            accumulated += split_weight * in0[scratch_index + 2L + dimension];\n        }}\n        out[query_index * head_dim + dimension] = ({element_type})(accumulated * inv_sum);\n    }}\n}}\n"
    ));
    Ok(source)
}

/// [`render_cached_attention_merge`]'s body for the interleaved scratch layout,
/// transcribed from llama.cpp's `kernel_flash_attn_ext_vec_reduce`
/// (`fa.metal:2256-2296`): one threadgroup per output row with one simdgroup
/// per potential split, lane `i` holding split `i`'s `(max, sum)`. `simd_max`
/// and a rescaled `simd_sum` give the global max and normalizer once; then
/// each simdgroup strides over the row's `head_dim / 4` float4 slots, one
/// `simd_sum` per slot, so a row's merge costs `head_dim / 4 / simdgroups`
/// dependent steps instead of `head_dim / 32 * splits`. The partial for
/// `(row, dim4, split)` sits at float4 index `(row * head_dim/4 + dim4) *
/// splits + split`, which the lane-contiguous read here coalesces.
#[cfg(any(
    test,
    feature = "test-support",
    all(feature = "metal", target_os = "macos")
))]
fn interleaved_merge_body(
    entry: &str,
    element_type: &str,
    head_dim: u64,
    (index, lit): (&str, &str),
) -> String {
    format!(
        "kernel void {entry}(device const float* in0 [[buffer(0)]], device {element_type}* out [[buffer(1)]], constant Uniforms& u [[buffer(2)]], uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort simdgroup_slot [[simdgroup_index_in_threadgroup]], ushort simdgroup_count [[simdgroups_per_threadgroup]]) {{\n    if (({index})tg >= ({index})u.total_elements) {{ return; }}\n    constexpr {index} head_dim = {head_dim};\n    {index} splits = ({index})u.splits;\n    device const float* stats = in0 + ({index})u.total_elements * head_dim * splits;\n    bool live = ({index})lane < splits;\n    float own_max = live ? stats[(({index})tg * splits + ({index})lane) * 2{lit}] : -INFINITY;\n    float own_sum = live ? stats[(({index})tg * splits + ({index})lane) * 2{lit} + 1{lit}] : 0.0f;\n    float global_max = simd_max(own_max);\n    float weight = (own_max == -INFINITY) ? 0.0f : exp(own_max - global_max);\n    float total = simd_sum(own_sum * weight);\n    float inverse = (total == 0.0f) ? 0.0f : 1.0f / total;\n    device const float4* partial4 = (device const float4*)in0 + ({index})tg * (head_dim / 4{lit}) * splits;\n    device {element_type}* out_row = out + ({index})tg * head_dim;\n    for ({index} dim4 = ({index})simdgroup_slot; dim4 < head_dim / 4{lit}; dim4 += ({index})simdgroup_count) {{\n        float4 summed = simd_sum(live ? partial4[dim4 * splits + ({index})lane] * weight : float4(0.0f));\n        if (lane == 0) {{\n            out_row[dim4 * 4{lit}] = ({element_type})(summed.x * inverse);\n            out_row[dim4 * 4{lit} + 1{lit}] = ({element_type})(summed.y * inverse);\n            out_row[dim4 * 4{lit} + 2{lit}] = ({element_type})(summed.z * inverse);\n            out_row[dim4 * 4{lit} + 3{lit}] = ({element_type})(summed.w * inverse);\n        }}\n    }}\n}}\n"
    )
}

/// The integer type and literal suffix the decode split partial and merge
/// kernels do their index arithmetic in: `("int", "")` when
/// [`crate::sized::ATTENTION_DECODE_INDEX_BITS`] (`omega-runtime.toml`'s
/// `[attention_decode].index_bits`) is 32 and every element offset the pair
/// can form fits in 31 bits, `("long", "L")` otherwise. The offsets are
/// bounded by the cache extent (`(cached + new) keys * kv_heads * head_dim`,
/// the V plane's last row) and by the scratch the splits write
/// (`query_rows * kv_heads * query_groups * (head_dim + 2) * splits_max`);
/// the compiled capacity is the sum of `cached_key_rows` and `new_key_rows`,
/// so the text changes with the kv capacity bucket only where 32 bits would
/// overflow.
#[cfg(any(
    test,
    feature = "metal-attn-split-decode",
    all(feature = "metal", target_os = "macos")
))]
#[must_use]
pub(super) fn decode_index_tokens(kind: &BoundOpKind) -> (&'static str, &'static str) {
    const WIDE: (&str, &str) = ("long", "L");
    let BoundOpKind::CachedAttention {
        query_rows,
        cached_key_rows,
        new_key_rows,
        kv_heads,
        query_groups,
        head_dim,
        ..
    } = kind
    else {
        return WIDE;
    };
    if crate::sized::ATTENTION_DECODE_INDEX_BITS != 32 {
        return WIDE;
    }
    let cache_extent = cached_key_rows
        .saturating_add(*new_key_rows)
        .saturating_mul(*kv_heads)
        .saturating_mul(*head_dim);
    let scratch_extent = query_rows
        .saturating_mul(*kv_heads)
        .saturating_mul(*query_groups)
        .saturating_mul(head_dim.saturating_add(2))
        .saturating_mul(crate::sized::ATTENTION_SPLIT_MAX);
    if cache_extent.max(scratch_extent) <= u64::from(i32::MAX.unsigned_abs()) {
        ("int", "")
    } else {
        WIDE
    }
}

/// Whether the split writers and the merge kernel use llama.cpp's interleaved
/// scratch layout (`fa.metal:1781,1787-1788`) rather than the row-major
/// `(max, sum, weighted[head_dim])` triples. One constant for both ends of the
/// scratch hop so the writer and the reader cannot disagree on the layout;
/// on only under `metal-attn-split-decode`, which keeps every feature-off
/// kernel text identical to before it existed.
const INTERLEAVED_SPLIT_SCRATCH: bool = cfg!(feature = "metal-attn-split-decode");

/// Whether `resolved` needs a companion merge dispatch under `numeric_policy`
/// and, if so, that dispatch's [`Kernel`] -- `None` for every op kind other
/// than `CachedAttention` and for `CachedAttention` itself when
/// [`cached_attention_merge_needed`] withholds `ContextSplitMerge` (the
/// `bit_exact` lowering: single dispatch, byte-identical to before this
/// redesign). This is [`emit`]'s own companion rather than a change to
/// `emit`'s signature: every OTHER caller of `emit` (`cuda.rs`, `wgsl.rs`,
/// the module doc's own example) keeps binding one `BoundOp` to one
/// `Kernel`, and `CachedAttention`'s own two-dispatch shape is additive —
/// `crate::metal`'s plan-resolution path calls this alongside `emit` for
/// every position, exactly as it already calls `kernel_dispatch_shape`
/// alongside `emit`.
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn emit_cached_attention_merge(
    resolved: &BoundOp,
    numeric_policy: NumericPolicy,
) -> Result<Option<Kernel>, EmitError> {
    emit_cached_attention_merge_with_schedule(
        &lowered(resolved, numeric_policy, &EmitKnobs::default()),
        numeric_policy,
        AttentionRowSchedule::legacy(),
    )
}

#[cfg(any(
    test,
    feature = "test-support",
    all(feature = "metal", target_os = "macos")
))]
pub(crate) fn emit_cached_attention_merge_with_schedule(
    resolved: &BoundOp,
    numeric_policy: NumericPolicy,
    schedule: AttentionRowSchedule,
) -> Result<Option<Kernel>, EmitError> {
    if !cached_attention_merge_needed_with_schedule(resolved, numeric_policy, schedule) {
        return Ok(None);
    }
    validate(resolved)?;
    let entry = alloc::format!(
        "{}_merge",
        entry_name_with_schedule(resolved, numeric_policy, &EmitKnobs::default(), schedule)
    );
    let source = render_cached_attention_merge(resolved, &entry)?;
    let total_elements = checked_product(resolved.node, resolved.extents.iter().copied())?
        .checked_div(match &resolved.kind {
            BoundOpKind::CachedAttention { head_dim, .. } => *head_dim,
            _ => 1,
        })
        .unwrap_or(0);
    let grid = merge_grid(resolved.node, total_elements)?;
    let source = resolve_preamble_splices(widen_for_grid(resolved.node, source, grid.grid2d)?);
    Ok(Some(Kernel {
        source,
        entry,
        bindings: merge_bindings(resolved),
        grid,
    }))
}

/// The merge dispatch's grid, from the one flat-grid rule every kernel takes
/// (`exceeds_linear_grid` / `flat_grid2d`, the decision `grid2d_for` makes for
/// `emit_inner` kernels). The interleaved reduce is one threadgroup per row
/// with a simdgroup per potential split (llama.cpp's `32 * nwg` threads,
/// `ggml-metal-ops.cpp:3712`), a pinned width `flat_grid2d` launches exactly;
/// the row-major reduce is one simdgroup per row at the driver's width.
#[cfg(any(
    test,
    feature = "test-support",
    all(feature = "metal", target_os = "macos")
))]
fn merge_grid(node: NodeId, total_elements: u64) -> Result<GridSpec, EmitError> {
    let threadgroup_width =
        INTERLEAVED_SPLIT_SCRATCH.then_some(SIMD_WIDTH * crate::sized::ATTENTION_SPLIT_MAX);
    let threads = checked_product(
        node,
        [total_elements, threadgroup_width.unwrap_or(SIMD_WIDTH)],
    )?;
    let grid2d = exceeds_linear_grid(threads)
        .then(|| flat_grid2d(node, threads, threadgroup_width, false))
        .transpose()?;
    Ok(GridSpec {
        threads,
        threadgroup_width,
        depth: 1,
        grid2d,
    })
}

pub(super) const ROW_TILED_KV_REASON: &str = "row-tiled attention reads cached K/V as binary32, one scalar layout of whole bytes, or one readable block layout";

/// The storage element type the row-tiled kernel (`cached_attention_row_tiled`) reads a cache of
/// `codec` through, `None` when it has no read path for it. The row-tiled renderer and
/// [`cached_attention_row_tiled_kv_codec_for`] both ask this one classifier; it lives here, with
/// the other codec classifier, so the query exists in builds that do not compile the kernel.
pub(super) fn row_tiled_cached_type(codec: Option<Codec>) -> Option<&'static str> {
    let Some(format) = codec else {
        return Some("float");
    };
    readable_scalar_cache(&format)
        .map(|(_, storage)| storage)
        .or_else(|| readable_block_layout(&format).map(|_| "uchar"))
}

/// Whether the row-tiled kernel reads one side (K or V) of a cache stored as `format` for a head of
/// `head_dim` elements: binary32, a scalar layout of whole bytes ([`readable_scalar_cache`]), or a
/// readable block layout ([`readable_block_layout`]) whose blocks tile both `head_dim / 2` (the K
/// plane rows) and `head_dim` (the V rows). The row-tiled emitter and admission both ask this, so
/// neither keeps a list of formats.
///
/// # Errors
/// The property of the layout the kernel cannot read.
pub fn cached_attention_row_tiled_reads(format: &Codec, head_dim: u64) -> Result<(), &'static str> {
    if format.is_identity_of(&Codec::Scalar(FloatLayout::BF32)) {
        return Ok(());
    }
    if row_tiled_cached_type(Some(*format)).is_none() {
        return Err(ROW_TILED_KV_REASON);
    }
    if let Some(layout) = readable_block_layout(format) {
        let elements = u64::from(layout.elements);
        if !(head_dim / 2).is_multiple_of(elements) || !head_dim.is_multiple_of(elements) {
            return Err(
                "a block cache needs K plane rows of head_dim / 2 and V rows of head_dim to be whole blocks",
            );
        }
    }
    Ok(())
}

/// The row-tiled counterpart of [`cached_attention_kv_codec_for`]: the codec a cache stored as
/// `format` is read with, or the emitter's error when the cached-attention kernels read `format`
/// but the row-tiled (speculative verify) kernel does not, as for a block K beside a differently coded V.
///
/// # Errors
/// [`EmitError::CachedAttentionKvCodecNotSupported`] for a format the row-tiled kernel cannot read.
pub fn cached_attention_row_tiled_kv_codec_for(format: &Codec) -> Result<Option<Codec>, EmitError> {
    let codec = cached_attention_kv_codec_for(format)?;
    row_tiled_cached_type(codec).map(|_| codec).ok_or(
        EmitError::CachedAttentionKvCodecNotSupported {
            node: NodeId(0),
            reason: ROW_TILED_KV_REASON,
        },
    )
}

/// The codec the cached-attention emitter reads a K/V cache stored as `format` with: `Ok(None)`
/// when `format` is the plain buffer every kernel form reads (the graph's own f32 output lands in
/// it directly), `Ok(Some(codec))` for a narrow cache the step must be narrowed into, and the
/// emitter's own error for a format no kernel form reads. This asks `cached_attention_kv_codec`,
/// the classifier the emit path runs, so a caller never keeps a second list of readable formats.
///
/// # Errors
/// [`EmitError::CachedAttentionKvCodecNotSupported`] for a format the kernel cannot read.
pub fn cached_attention_kv_codec_for(format: &Codec) -> Result<Option<Codec>, EmitError> {
    // binary32 is the graph's own output layout, the one source every narrow cache is narrowed from
    if format.is_identity_of(&Codec::Scalar(FloatLayout::BF32)) {
        return Ok(None);
    }
    let mut quantized = [None; 7];
    for operand in CACHED_KV_OPERANDS {
        quantized[operand] = Some(*format);
    }
    cached_attention_kv_codec(NodeId(0), &quantized)
}

/// The codec the cached-attention emitter reads a K cache stored as `format` with, whatever the V
/// cache is: [`cached_attention_kv_codec_for`]'s answer for a plain or scalar format, and `format`
/// itself for a block layout [`readable_block_layout`] accepts. Admission asks this for the K side
/// and [`cached_attention_kv_codecs_for`] for the pair.
///
/// # Errors
/// [`EmitError::CachedAttentionKvCodecNotSupported`] for a format no kernel form reads as K.
pub fn cached_attention_key_codec_for(format: &Codec) -> Result<Option<Codec>, EmitError> {
    if readable_block_layout(format).is_some() {
        return Ok(Some(*format));
    }
    cached_attention_kv_codec_for(format)
}

/// The `(key, value)` codecs the cached-attention emitter reads a cache stored as `key` and
/// `value` with; the pair counterpart of [`cached_attention_kv_codec_for`] and the same classifier
/// the emit path runs. A pair the kernels cannot read is the emitter's own refusal.
///
/// # Errors
/// [`EmitError::CachedAttentionKvCodecNotSupported`] for a pair no kernel form reads.
pub fn cached_attention_kv_codecs_for(
    key: &Codec,
    value: &Codec,
) -> Result<(Option<Codec>, Option<Codec>), EmitError> {
    let as_operand = |format: &Codec| {
        (!format.is_identity_of(&Codec::Scalar(FloatLayout::BF32))).then_some(*format)
    };
    let mut quantized = [None; 7];
    quantized[2] = as_operand(key);
    quantized[3] = as_operand(key);
    quantized[6] = as_operand(value);
    cached_attention_kv_codecs(NodeId(0), &quantized)
}

#[cfg(test)]
mod whole_plane_tests {
    use super::super::attn_golden_tests::attention_op;
    use super::*;

    const ENCODER_ROWS: u64 = 1500;
    const ENCODER_HEADS: u64 = 6;
    const ENCODER_HEAD_DIM: u64 = 64;

    /// whisper's encoder self-attention as the binder emits it
    /// (`BoundOpKind::CachedAttention` with `ScorePlanes::Whole`): one range of `t` keys, no
    /// cache, `new_upper = t`, eight operands whose odd slots alias the even ones.
    fn whole_encoder_op() -> BoundOp {
        let mut op = attention_op(8, 1, ENCODER_HEAD_DIM, 0, ENCODER_ROWS, i64::MIN);
        op.extents = vec![ENCODER_ROWS, ENCODER_HEADS, 1, ENCODER_HEAD_DIM];
        let BoundOpKind::CachedAttention {
            query_rows,
            kv_heads,
            new_upper_inclusive,
            planes,
            ..
        } = &mut op.kind
        else {
            unreachable!("attention_op always builds a CachedAttention kind");
        };
        *query_rows = ENCODER_ROWS;
        *kv_heads = ENCODER_HEADS;
        *new_upper_inclusive = i64::try_from(ENCODER_ROWS).expect("the encoder row count fits");
        *planes = ScorePlanes::Whole;
        op
    }

    fn with_planes(mut op: BoundOp, wanted: ScorePlanes) -> BoundOp {
        let BoundOpKind::CachedAttention { planes, .. } = &mut op.kind else {
            unreachable!("the fixtures always build a CachedAttention kind");
        };
        *planes = wanted;
        op
    }

    fn render(op: &BoundOp) -> Result<String, EmitError> {
        render_cached_attention(op, "entry", NumericPolicy::llama_relaxed(), None)
    }

    /// bit-exact grants no split-merge rewrite, so the whole op stays the per-row form
    fn render_per_row(op: &BoundOp) -> Result<String, EmitError> {
        render_cached_attention(op, "entry", NumericPolicy::bit_exact(), None)
    }

    #[test]
    fn whole_kernel_at_h6_g1_d64_scores_one_head_dim_plane_with_no_odd_reads() {
        let source =
            render_per_row(&whole_encoder_op()).expect("the whole-plane encoder kernel renders");

        let pinned = [
            "constexpr long kv_heads = 6; constexpr long query_groups = 1; constexpr long head_dim = 64;",
            "constexpr long new_upper = 1500L;",
            "long qbase = query_row * (kv_heads * query_groups * (head_dim)) + query_head * (head_dim);",
            "long kbase = (cached ? key : new_index) * (kv_heads * (head_dim)) + kv_head * (head_dim);",
            "for (long pair = (long)lane; pair < head_dim; pair += 32L) {\n            partial_score += in0[qbase + pair] * (cached ? in2[kbase + pair] : in4[kbase + pair]);\n        }",
            "score = simd_broadcast_first(simd_sum(partial_score)) * scale;",
            "weight * (cached ? in6[kbase + dimension] : in7[kbase + dimension])",
        ];
        for line in pinned {
            assert!(source.contains(line), "missing `{line}` in:\n{source}");
        }
        for absent in ["in1[qbase", "in3[kbase", "in5[kbase", "kbase * 2"] {
            assert!(
                !source.contains(absent),
                "`{absent}` is a paired read, in:\n{source}"
            );
        }
    }

    #[test]
    fn whole_kernel_keeps_the_online_softmax_and_value_accumulation_of_the_paired_kernel() {
        let whole = render_per_row(&whole_encoder_op()).expect("the whole-plane kernel renders");
        let mut one_row = whole_encoder_op();
        let BoundOpKind::CachedAttention {
            query_rows,
            new_key_rows,
            ..
        } = &mut one_row.kind
        else {
            unreachable!("whole_encoder_op always builds a CachedAttention kind");
        };
        *query_rows = 1;
        *new_key_rows = 1;
        let paired = render_per_row(&with_planes(one_row, ScorePlanes::Paired))
            .expect("the paired kernel renders");

        for shared in [
            "next_max = max(maximum, score);",
            "weight = exp(score - next_max);",
            "sum = sum * rescale + weight;",
            "maximum = next_max;",
        ] {
            assert!(
                whole.contains(shared) && paired.contains(shared),
                "`{shared}` differs"
            );
        }
        assert_ne!(whole, paired, "the two plane layouts are different kernels");
    }

    #[test]
    fn whole_and_paired_kernels_never_share_a_pipeline_name() {
        let policy = NumericPolicy::llama_relaxed();
        let whole = whole_encoder_op();
        let paired = with_planes(whole_encoder_op(), ScorePlanes::Paired);

        let whole_name = super::super::signature_tokens_prelude::entry_name(&whole, policy);
        let paired_name = super::super::signature_tokens_prelude::entry_name(&paired, policy);

        assert_ne!(whole_name, paired_name);
        assert!(whole_name.ends_with("_wp"), "{whole_name}");
        assert!(!paired_name.ends_with("_wp"), "{paired_name}");
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn whole_encoder_op_above_the_row_threshold_selects_the_row_tiled_form_with_one_split() {
        let form = cached_attention_form_with_schedule(
            &lowered(
                &whole_encoder_op(),
                NumericPolicy::llama_relaxed(),
                &EmitKnobs::default(),
            ),
            NumericPolicy::llama_relaxed(),
            AttentionRowSchedule::legacy(),
        );

        let Some(CachedAttentionForm::TwoRangeRowTiled { splits, .. }) = form else {
            panic!("a whole op at 1500 rows is the row-tiled form, got {form:?}");
        };
        assert_eq!(splits, 1, "a whole bind has no merge dispatch");
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn whole_op_below_the_row_threshold_keeps_the_per_row_form() {
        let mut op = whole_encoder_op();
        let BoundOpKind::CachedAttention {
            query_rows,
            new_key_rows,
            ..
        } = &mut op.kind
        else {
            unreachable!("whole_encoder_op always builds a CachedAttention kind");
        };
        *query_rows = 1;
        *new_key_rows = 1;

        let form = cached_attention_form_with_schedule(
            &lowered(&op, NumericPolicy::llama_relaxed(), &EmitKnobs::default()),
            NumericPolicy::llama_relaxed(),
            AttentionRowSchedule::legacy(),
        );

        assert!(
            matches!(form, Some(CachedAttentionForm::Static)),
            "{form:?}"
        );
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn whole_row_tiled_kernel_reads_one_head_dim_plane_with_no_odd_plane_and_no_ninth_operand() {
        let source = render(&whole_encoder_op()).expect("the whole-plane row-tiled kernel renders");

        let pinned = [
            "constexpr long half_dim = head_dim;",
            "out [[buffer(8)]], constant Uniforms& u [[buffer(9)]]",
            "long live = 0L;",
            "constexpr bool stage_query = false;",
        ];
        for line in pinned {
            assert!(source.contains(line), "missing `{line}` in:\n{source}");
        }
        for absent in [
            "in8",
            "/*",
            "@",
            "query_odd[step_index], key_odd_tile",
            "in1 + query_offset",
            "key_odd4",
            "for (long step = 0L; step < cached_blocks; step++)",
        ] {
            assert!(
                !source.contains(absent),
                "`{absent}` is dead text in a whole kernel, in:\n{source}"
            );
        }
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn eight_operand_paired_row_tiled_kernel_has_the_constant_live_count_and_no_ninth_parameter() {
        let source = render(&with_planes(whole_encoder_op(), ScorePlanes::Paired))
            .expect("the eight-operand paired row-tiled kernel renders");

        let pinned = [
            "constexpr long half_dim = head_dim / 2;",
            "out [[buffer(8)]], constant Uniforms& u [[buffer(9)]]",
            "long live = 0L;",
            "simdgroup_multiply_accumulate(scores[group][vector_slot], query_odd[step_index], key_odd_tile[group][step_index]",
        ];
        for line in pinned {
            assert!(source.contains(line), "missing `{line}` in:\n{source}");
        }
        for absent in ["in8", "@LIVE", "(long)in8[0]"] {
            assert!(
                !source.contains(absent),
                "`{absent}` is a ninth-operand read in an eight-operand kernel, in:\n{source}"
            );
        }
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn whole_and_paired_row_tiled_kernels_never_share_a_pipeline_name() {
        let policy = NumericPolicy::llama_relaxed();
        let whole = whole_encoder_op();
        let mut paired = with_planes(whole_encoder_op(), ScorePlanes::Paired);
        paired.kind = super::super::attn_golden_tests::attention_rows_op(
            9,
            1,
            ENCODER_HEAD_DIM,
            512,
            64,
            i64::MIN,
        )
        .kind;

        let whole_name = super::super::signature_tokens_prelude::entry_name(&whole, policy);
        let paired_name = super::super::signature_tokens_prelude::entry_name(&paired, policy);

        assert!(whole_name.ends_with("_wp"), "{whole_name}");
        assert!(!paired_name.ends_with("_wp"), "{paired_name}");
    }

    #[cfg(feature = "metal-attn-split-rows")]
    #[test]
    fn paired_row_tiled_kernel_text_is_unchanged_by_the_whole_plane_tokens() {
        let paired =
            super::super::attn_golden_tests::attention_rows_op(9, 2, 64, 512, 64, i64::MIN);

        let source = render(&paired).expect("the paired row-tiled kernel renders");

        let pinned = [
            "constexpr long half_dim = head_dim / 2;",
            "in7 [[buffer(7)]], device const",
            "in8 [[buffer(8)]], device",
            "out [[buffer(9)]], constant Uniforms& u [[buffer(10)]]",
            "long live = (long)in8[0];",
            "simdgroup_multiply_accumulate(scores[group][vector_slot], query_odd[step_index], key_odd_tile[group][step_index]",
        ];
        for line in pinned {
            assert!(source.contains(line), "missing `{line}` in:\n{source}");
        }
        for token in ["@LIVE", "@ODD_GUARD@", "@PLANE_WIDTH@", "/*device"] {
            assert!(
                !source.contains(token),
                "`{token}` leaked into the paired kernel"
            );
        }
    }

    #[cfg(feature = "metal-attn-split-decode")]
    fn whole_op_of(rows: u64, keys: u64, heads: u64, head_dim: u64) -> BoundOp {
        let mut op = attention_op(8, 1, head_dim, 0, keys, i64::MIN);
        op.extents = vec![rows, heads, 1, head_dim];
        let BoundOpKind::CachedAttention {
            query_rows,
            kv_heads,
            new_upper_inclusive,
            planes,
            ..
        } = &mut op.kind
        else {
            unreachable!("attention_op always builds a CachedAttention kind");
        };
        *query_rows = rows;
        *kv_heads = heads;
        *new_upper_inclusive = i64::try_from(keys).expect("the key count fits");
        *planes = ScorePlanes::Whole;
        op
    }

    #[cfg(feature = "metal-attn-split-decode")]
    const WHOLE_DECODE_SHAPES: [(&str, u64, u64, u64, u64); 2] = [
        ("one_decode_row_over_the_encoder_keys", 1, 1500, 6, 64),
        ("three_ragged_rows_over_a_short_key_run", 3, 211, 3, 40),
    ];

    #[cfg(feature = "metal-attn-split-decode")]
    #[test]
    fn whole_op_with_few_rows_and_many_keys_selects_the_decode_split_form() {
        for (name, rows, keys, heads, head_dim) in WHOLE_DECODE_SHAPES {
            let op = whole_op_of(rows, keys, heads, head_dim);

            let form = cached_attention_form_with_schedule(
                &lowered(&op, NumericPolicy::llama_relaxed(), &EmitKnobs::default()),
                NumericPolicy::llama_relaxed(),
                AttentionRowSchedule::legacy(),
            );

            let Some(CachedAttentionForm::TwoRangeDecodeSplit { splits, chunks }) = form else {
                panic!("{name}: a few-row whole op over many keys is the decode split, got {form:?}");
            };
            assert_eq!(splits, decode_splits_for(keys), "{name}: splits follow the key count");
            assert!(splits > 1 || chunks > 1, "{name}: the keys are spread over workers");
        }
    }

    #[cfg(feature = "metal-attn-split-decode")]
    #[test]
    fn whole_decode_split_entry_name_carries_the_whole_plane_token() {
        let policy = NumericPolicy::llama_relaxed();
        let whole = whole_op_of(1, 1500, 6, 64);

        let lowered_whole = lowered(&whole, policy, &EmitKnobs::default());
        let name = super::super::signature_tokens_prelude::entry_name(&lowered_whole, policy);

        assert!(name.contains("_ds"), "{name}");
        assert!(name.ends_with("_wp"), "{name}");
    }

    #[cfg(feature = "metal-attn-split-decode")]
    #[test]
    fn whole_decode_split_kernel_reads_one_head_dim_plane_with_no_odd_plane_and_no_ninth_operand() {
        for (name, rows, keys, heads, head_dim) in WHOLE_DECODE_SHAPES {
            let source = render(&whole_op_of(rows, keys, heads, head_dim))
                .unwrap_or_else(|error| panic!("{name}: the whole decode split renders: {error:?}"));

            let pinned = [
                "out [[buffer(8)]], constant Uniforms& u [[buffer(9)]]",
                "cached_key_rows = 0",
                "qbase = query_index * (head_dim);",
                "plane_vectors = head_dim / 4;",
                "* (kv_heads * (head_dim)) + kv_head * (head_dim);",
            ];
            for line in pinned {
                assert!(source.contains(line), "{name}: missing `{line}` in:\n{source}");
            }
            for absent in ["in8", "qi4", "ki4", "key_imag", "query_imag", "kbase * 2", "@"] {
                assert!(
                    !source.contains(absent),
                    "{name}: `{absent}` is dead text in a whole kernel, in:\n{source}"
                );
            }
        }
    }

    #[cfg(feature = "metal-attn-split-decode")]
    #[test]
    fn paired_decode_split_kernel_text_is_unchanged_by_the_whole_plane_tokens() {
        let paired = attention_op(9, 8, 256, 512, 1, i64::MIN);

        let source = render(&paired).expect("the paired decode split renders");

        let pinned = [
            "in7 [[buffer(7)]], device const",
            "in8 [[buffer(8)]], device",
            "out [[buffer(9)]], constant Uniforms& u [[buffer(10)]]",
            "cached_key_rows = (",
            ")in8[0];",
            "qbase = query_index * (head_dim / 2);",
            "plane_vectors = head_dim / 8;",
            "key_imag[batch][plane_slots]; ",
            "partial_score += dot(key_imag[step][slot], query_imag[slot]);",
            "qi4 = (device const ",
            "+ kbase * 2);",
        ];
        for line in pinned {
            assert!(source.contains(line), "missing `{line}` in:\n{source}");
        }
        for token in ["@ODD_", "@PLANE_", "@CACHED_ROWS", "@VALUE_BASE@"] {
            assert!(!source.contains(token), "`{token}` leaked into the paired kernel");
        }
    }

    #[test]
    fn whole_planes_with_a_pass_triple_refuse_with_a_typed_error() {
        let mut op = whole_encoder_op();
        let BoundOpKind::CachedAttention { rotary_dim, .. } = &mut op.kind else {
            unreachable!("whole_encoder_op always builds a CachedAttention kind");
        };
        *rotary_dim = ENCODER_HEAD_DIM / 2;

        let refusal = render(&op).expect_err("a whole bind has no pass triple");

        assert!(
            matches!(
                refusal,
                EmitError::CachedAttentionWholePlanesNotSupported { .. }
            ),
            "{refusal:?}"
        );
    }

    #[test]
    fn whole_planes_in_a_two_range_form_refuse_with_a_typed_error() {
        let op = with_planes(
            attention_op(9, 1, ENCODER_HEAD_DIM, 512, 1, i64::MIN),
            ScorePlanes::Whole,
        );

        let refusal = render(&op).expect_err("a cached range is not a whole-plane form");

        assert!(
            matches!(
                refusal,
                EmitError::CachedAttentionWholePlanesNotSupported { .. }
            ),
            "{refusal:?}"
        );
    }
}
