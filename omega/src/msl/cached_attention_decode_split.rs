use super::cached_attention_render::decode_index_tokens;
use super::dialect::Msl;
use super::layout_render::{block_unpack_msl, readable_block_layout, scalar_cache_read};
use super::*;
use crate::render::float_text;
use proxima_numeric::block_layout::BlockLayout;
use proxima_tensor::bind::ScorePlanes;

/// The split-KV partial for [`CachedAttentionForm::TwoRangeDecodeSplit`]: one
/// threadgroup per `(query_row, query_head, split)` with `chunks` simdgroups,
/// llama.cpp's `kernel_flash_attn_ext_vec` grid (`(iq1, iq2, iwg)` at
/// `fa.metal:1224-1228`) for `n_q = 1`. Each simdgroup strides its split's
/// slice of the live key band and keeps a running `(max, sum, weighted V)` in
/// registers; the simdgroups merge in threadgroup memory. `u.splits == 1`
/// stores the normalized row into `out`; above that it stores the unnormalized
/// partial plus `(max, sum)` into the interleaved scratch layout
/// [`super::render_cached_attention_merge`] reads back.
///
/// The lane layout is llama.cpp's `NE`/`NL` split of a simdgroup
/// (`[attention_decode].keys_in_flight`): `32 / keys_in_flight` lanes span one
/// key's head dim, so a lane owns `head_dim / 8 / lanes` float4 of each K and
/// Q plane row and `head_dim / 4 / lanes` float4 of each V row. At the default
/// of one key in flight the whole simdgroup holds one score, so the online
/// softmax state is uniform: no per-block `simd_max`/`simd_sum`, no staged
/// scores, no per-block threadgroup round trip of the V accumulator, and each
/// K/V load instruction reads one contiguous 512 B line. Q is read from
/// device memory once per simdgroup into registers; the loads of
/// `keys_per_batch` keys (K planes and V row) are issued before any of them is
/// consumed, so a simdgroup pays one memory round trip per batch instead of
/// one per K-plane loop trip.
///
/// Composes the block-staged body `render_cached_attention`'s single-range
/// path renders (`TreeReduce`, `NumericRewrite` admitted by the form's
/// classification), with `query_groups` moved out of the threadgroup into the
/// grid -- the per-query-head regime `cached_attention_per_query_head_grid`
/// already names below its knee. `splits` and `chunks` are runtime uniforms,
/// so one compiled kernel serves every `kv-capacity-bucket`.
pub(super) fn render_cached_attention_decode_split(
    resolved: &BoundOp,
    entry: &str,
    (cached_key_codec, cached_kv_codec): (Option<Codec>, Option<Codec>),
) -> Result<String, EmitError> {
    let BoundOpKind::CachedAttention {
        kv_heads,
        query_groups,
        head_dim,
        rotary_dim,
        scale,
        cached_lower_inclusive,
        new_upper_inclusive,
        new_key_rows,
        attention_sink,
        planes,
        ..
    } = &resolved.kind
    else {
        return Err(EmitError::RenderKindMismatch {
            node: resolved.node,
            expected: "cached_attention_decode_split",
            found: resolved.kind.name(),
        });
    };
    let whole = *planes == ScorePlanes::Whole;
    let pass_present = rotary_dim < head_dim;
    let pass_dim = head_dim.saturating_sub(*rotary_dim);
    if whole && pass_present {
        return Err(EmitError::CachedAttentionWholePlanesNotSupported {
            node: resolved.node,
        });
    }
    if whole && (cached_key_codec.is_some() || cached_kv_codec.is_some()) {
        return Err(EmitError::CachedAttentionKvCodecNotSupported {
            node: resolved.node,
            reason: "a whole plane has no cached range, so there is no cache codec to read",
        });
    }
    validate_attention_split_limit(resolved.node, crate::sized::ATTENTION_SPLIT_MAX)?;
    let element_type = type_token(resolved.node, resolved.dtype)?;
    let (index_type, literal_suffix) = decode_index_tokens(&resolved.kind);
    let cached_lower = index_literal(*cached_lower_inclusive, index_type, literal_suffix);
    let new_upper = index_literal(*new_upper_inclusive, index_type, literal_suffix);
    let key_block = cached_key_codec.as_ref().and_then(readable_block_layout);
    let value_block = cached_kv_codec.as_ref().and_then(readable_block_layout);
    let scalar_cache = cached_kv_codec.as_ref().and_then(scalar_cache_read);
    let scalar_helper_name = scalar_cache.as_ref().map(|read| read.load.clone()).unwrap_or_default();
    let scalar_helper = scalar_cache.as_ref().map(|read| read.helper.clone()).unwrap_or_default();
    if key_block.is_none() && cached_key_codec != cached_kv_codec {
        return Err(EmitError::CachedAttentionKvCodecNotSupported {
            node: resolved.node,
            reason: "the decode split reads a K cache that is a block layout or the same codec as V",
        });
    }
    let (cached_kv_type, mut split) = match cached_kv_codec {
        None => (element_type, None),
        Some(_) if scalar_cache.is_some() => (
            scalar_cache.as_ref().map_or("", |read| read.storage),
            Some((SCALAR_KEY_POINTERS, SCALAR_VALUE_POINTERS, SCALAR_KEY_LOAD, SCALAR_VALUE_LOAD)),
        ),
        Some(_) if value_block.is_some() => {
            if *head_dim % u64::from(value_block.map_or(1, |layout| layout.elements)) != 0 {
                return Err(EmitError::CachedAttentionKvCodecNotSupported {
                    node: resolved.node,
                    reason: "a block V cache needs a head row of head_dim elements to be whole blocks",
                });
            }
            (
                "uchar",
                Some((BLOCK_KEY_POINTERS, BLOCK_VALUE_POINTERS, BLOCK_KEY_LOAD, BLOCK_VALUE_LOAD)),
            )
        }
        Some(_) => {
            return Err(EmitError::CachedAttentionKvCodecNotSupported {
                node: resolved.node,
                reason: "the decode split reads cached V that is plain, a scalar the kernel decodes, or a readable block layout",
            });
        }
    };
    let (key_store, key_helper, key_blocks_per_head, key_block_bytes) = match key_block {
        Some(layout) => {
            let elements = u64::from(layout.elements);
            if (*rotary_dim / 2) % elements != 0 {
                return Err(EmitError::CachedAttentionKvCodecNotSupported {
                    node: resolved.node,
                    reason: "a block K cache needs a plane row of rotary_dim / 2 elements to be whole blocks",
                });
            }
            let Some((key_pointers, _, key_load, _)) = split.as_mut() else {
                return Err(EmitError::CachedAttentionKvCodecNotSupported {
                    node: resolved.node,
                    reason: "a block K cache needs a cached V that is Float16, BFloat16, or BFloat8",
                });
            };
            *key_pointers = BLOCK_KEY_POINTERS;
            *key_load = BLOCK_KEY_LOAD;
            (
                "uchar",
                block_unpack_msl(layout, &block_helper_name("key", layout)),
                ((*rotary_dim / 2) / elements).to_string(),
                layout.block_bytes.to_string(),
            )
        }
        None => (cached_kv_type, String::new(), String::new(), String::new()),
    };
    let key_helper_name = key_block
        .map(|layout| block_helper_name("key", layout))
        .unwrap_or_default();
    let value_helper_name = value_block
        .map(|layout| block_helper_name("value", layout))
        .unwrap_or_default();
    let value_helper = value_block
        .map(|layout| block_unpack_msl(layout, &value_helper_name))
        .unwrap_or_default();
    let (value_blocks_per_head, value_block_bytes) = value_block.map_or_else(
        || (String::new(), String::new()),
        |layout| ((*head_dim / u64::from(layout.elements)).to_string(), layout.block_bytes.to_string()),
    );
    let batch_loops = match split {
        None => batch_loop(
            "batch_start < num_local_keys",
            GENERIC_STEP_SETUP,
            &format!("{PLAIN_KV_POINTERS}{POINTER_SEPARATOR}"),
            PLAIN_KEY_LOAD,
            PLAIN_VALUE_LOAD,
            PASS_MIXED_SOURCE,
        ),
        Some((key_pointers, value_pointers, key_load, value_load)) => {
            let generic_pointers = [
                key_pointers.0,
                key_pointers.1,
                value_pointers.0,
                value_pointers.1,
            ]
            .join(POINTER_SEPARATOR);
            let mixed_loop = batch_loop(
                MIXED_BATCH_CONDITION,
                GENERIC_STEP_SETUP,
                &generic_pointers,
                &branchy_load(key_load),
                &branchy_load(value_load),
                PASS_MIXED_SOURCE,
            );
            let cached_loop = batch_loop(
                CACHED_ONLY_BATCH_CONDITION,
                CACHED_ONLY_STEP_SETUP,
                &[key_pointers.0, value_pointers.0].join(POINTER_SEPARATOR),
                key_load.0,
                value_load.0,
                "pass_cached_key",
            );
            let new_loop = batch_loop(
                "batch_start < num_local_keys",
                NEW_ONLY_STEP_SETUP,
                &[key_pointers.1, value_pointers.1].join(POINTER_SEPARATOR),
                key_load.1,
                value_load.1,
                "pass_new_key",
            );
            format!("{cached_loop}{mixed_loop}{new_loop}")
        }
    };
    // a sink operand follows the ninth in operand order, so it takes buffer 9 and pushes `out` and
    // the uniforms up one; without one every token below renders the pre-sink text byte for byte
    // the pass triple follows the ninth operand and precedes the sink, so each buffer after it moves up three
    let pass_shift = if pass_present { 3 } else { 0 };
    let (sink_param, sink_merge, sink_scale, out_buffer, uniforms_buffer) =
        match (*attention_sink, whole) {
            (true, _) => (
                format!("device const @T@* in9 [[buffer({})]], ", 9 + pass_shift),
                SINK_MERGE,
                SINK_SCALE,
                10 + pass_shift,
                11 + pass_shift,
            ),
            (false, false) => (String::new(), "", "", 9 + pass_shift, 10 + pass_shift),
            (false, true) => (String::new(), "", "", 8, 9),
        };
    let pass_param = if pass_present {
        "device const @T@* pass_query [[buffer(9)]], device const @T@* pass_cached_key [[buffer(10)]], device const @T@* pass_new_key [[buffer(11)]], ".to_string()
    } else {
        String::new()
    };
    let plane = if whole { WHOLE_PLANE } else { PAIRED_PLANE };
    let (plane_width, plane_base, value_base) = if pass_present {
        let width = *rotary_dim / 2;
        (width.to_string(), rotary_dim.to_string(), format!("(kbase / {width}) * head_dim"))
    } else {
        (plane.width.to_string(), "head_dim".to_string(), plane.value_base.to_string())
    };
    let substitutions = [
        ("@CACHED_ROWS_PARAM@", plane.cached_rows_param.to_string()),
        ("@CACHED_ROWS_INIT@", plane.cached_rows_init.to_string()),
        ("@PLANE_WIDTH@", plane_width),
        ("@PLANE_BASE@", plane_base),
        ("@PLANE_VECTOR_DIV@", plane.vector_div.to_string()),
        ("@VALUE_BASE@", value_base),
        ("@PASS_PARAM@", pass_param),
        ("@PASS_DIM@", pass_dim.to_string()),
        (ODD_GUARD_TOKEN, String::new()),
        (ODD_OPEN_TOKEN, String::new()),
        (ODD_CLOSE_TOKEN, String::new()),
        (PASS_OPEN_TOKEN, String::new()),
        (PASS_CLOSE_TOKEN, String::new()),
        ("@SINK_PARAM@", sink_param),
        ("@SINK_MERGE@", sink_merge.to_string()),
        ("@SINK_SCALE@", sink_scale.to_string()),
        ("@OUT_BUFFER@", out_buffer.to_string()),
        ("@UNIFORMS_BUFFER@", uniforms_buffer.to_string()),
        ("@KEY_BLOCK_LOAD@", key_helper_name),
        (
            "@KEY_BLOCK_ELEMENTS@",
            key_block.map_or_else(String::new, |layout| layout.elements.to_string()),
        ),
        ("@SCALAR_LOAD@", format!("{scalar_helper_name}_x4")),
        ("@VALUE_BLOCK_LOAD@", value_helper_name),
        (
            "@VALUE_BLOCK_ELEMENTS@",
            value_block.map_or_else(String::new, |layout| layout.elements.to_string()),
        ),
        ("@VALUE_BLOCKS_PER_HEAD@", value_blocks_per_head),
        ("@VALUE_BLOCK_BYTES@", value_block_bytes),
        ("@KEY_BLOCKS_PER_HEAD@", key_blocks_per_head),
        ("@KEY_BLOCK_BYTES@", key_block_bytes),
        ("@KEY_STORE@", key_store.to_string()),
        ("@KV@", cached_kv_type.to_string()),
        ("@ENTRY@", entry.to_string()),
        ("@T@", element_type.to_string()),
        ("@KV_HEADS@", kv_heads.to_string()),
        ("@QUERY_GROUPS@", query_groups.to_string()),
        ("@HEAD_DIM@", head_dim.to_string()),
        ("@SCALE@", float_text(&Msl, *scale)),
        ("@CACHED_LOWER@", cached_lower),
        ("@NEW_UPPER@", new_upper),
        ("@INDEX@", index_type.to_string()),
        ("@L@", literal_suffix.to_string()),
        ("@NEW_KEY_ROWS@", new_key_rows.to_string()),
        ("@CAP@", decode_simdgroup_cap(*head_dim).to_string()),
        ("@LANES_PER_KEY@", decode_lanes_per_key().to_string()),
        (
            "@KEYS_PER_BATCH@",
            crate::sized::ATTENTION_DECODE_KEYS_PER_BATCH.to_string(),
        ),
    ];
    let mut source = String::new();
    preamble(&mut source);
    source.push_str(&key_helper);
    source.push_str(&value_helper);
    source.push_str(&scalar_helper);
    let mut body = DECODE_SPLIT_KERNEL.replace("@BATCH_LOOPS@", &batch_loops);
    body.push_str(DECODE_SPLIT_TAIL);
    if whole {
        body = without_odd_plane(&body);
    }
    if !pass_present {
        body = without_pass_plane(&body);
    }
    for (token, value) in &substitutions {
        body = body.replace(token, value);
    }
    source.push_str(&body);
    Ok(source)
}

/// The plane-layout text the kernel template takes: the paired layout is the text the kernel had
/// before a whole plane existed; a whole plane drops every odd-plane statement and the ninth operand.
struct PlaneText {
    cached_rows_param: &'static str,
    cached_rows_init: &'static str,
    width: &'static str,
    vector_div: &'static str,
    value_base: &'static str,
}

const PAIRED_PLANE: PlaneText = PlaneText {
    cached_rows_param: "device const @T@* in8 [[buffer(8)]], ",
    cached_rows_init: "@INDEX@ cached_key_rows = (@INDEX@)in8[0];",
    width: "head_dim / 2",
    vector_div: "8",
    value_base: "kbase * 2",
};

// a whole bind has eight operands and no cached range, so the cached row count is the constant 0
const WHOLE_PLANE: PlaneText = PlaneText {
    cached_rows_param: "",
    cached_rows_init: "constexpr @INDEX@ cached_key_rows = 0@L@;",
    width: "head_dim",
    vector_div: "4",
    value_base: "kbase",
};

const PASS_OPEN_TOKEN: &str = "@PASS_OPEN@";
const PASS_CLOSE_TOKEN: &str = "@PASS_CLOSE@";
const ODD_GUARD_TOKEN: &str = "@ODD_GUARD@";
const ODD_OPEN_TOKEN: &str = "@ODD_OPEN@";
const ODD_CLOSE_TOKEN: &str = "@ODD_CLOSE@";

/// The kernel text for an op with no pass plane: each span between `@PASS_OPEN@` and `@PASS_CLOSE@` reads or declares
/// the pass plane, so it is removed and the text is the pre-pass text byte for byte. A pass plane replaces the markers with
/// nothing.
fn without_pass_plane(template: &str) -> String {
    let mut text = String::with_capacity(template.len());
    let mut rest = template;
    while let Some((before, after_open)) = rest.split_once(PASS_OPEN_TOKEN) {
        text.push_str(before);
        rest = after_open
            .split_once(PASS_CLOSE_TOKEN)
            .map_or("", |(_, after_close)| after_close);
    }
    text.push_str(rest);
    text
}

/// The kernel text for one whole plane: each line guarded by `@ODD_GUARD@` and each span between
/// `@ODD_OPEN@` and `@ODD_CLOSE@` reads or declares the odd half plane, so they are removed and the
/// text holds no statement that cannot run. The paired text replaces the markers with nothing.
fn without_odd_plane(template: &str) -> String {
    let kept: String = template
        .split_inclusive('\n')
        .filter(|line| !line.contains(ODD_GUARD_TOKEN))
        .collect();
    let mut text = String::with_capacity(kept.len());
    let mut rest = kept.as_str();
    while let Some((before, after_open)) = rest.split_once(ODD_OPEN_TOKEN) {
        text.push_str(before);
        rest = after_open
            .split_once(ODD_CLOSE_TOKEN)
            .map_or("", |(_, after_close)| after_close);
    }
    text.push_str(rest);
    text
}

/// `value` as a literal of the kernel's index type: `i64::MIN`, the
/// "no lower bound" sentinel, becomes the most negative value that survives
/// negation, and a 32-bit kernel clamps to the `int` range.
pub(super) fn index_literal(value: i64, index_type: &str, literal_suffix: &str) -> String {
    let (lowest, highest) = match index_type {
        "int" => (-i64::from(i32::MAX), i64::from(i32::MAX)),
        _ => (-i64::MAX, i64::MAX),
    };
    format!("{}{literal_suffix}", value.clamp(lowest, highest))
}

// cached keys have the lowest indices, so a batch whose last key is cached has only cached keys; the
// batches are the same ones the generic loop would run, so the accumulation order is unchanged
const CACHED_ONLY_BATCH_CONDITION: &str = "batch_start < num_local_keys && slice_start + (batch_start + (@INDEX@)batch * (@INDEX@)keys_in_flight - 1@L@) * chunks < cached_key_rows";

// the cached-only loop has run every batch whose last key is cached, so a batch whose first key is still cached
// holds both ranges; the batches after it are new-only
const MIXED_BATCH_CONDITION: &str = "batch_start < num_local_keys && slice_start + batch_start * chunks < cached_key_rows";

const NEW_ONLY_STEP_SETUP: &str = "@INDEX@ local_index = batch_start + (@INDEX@)step * (@INDEX@)keys_in_flight + (@INDEX@)ty;
                @INDEX@ new_index = slice_start + local_index * chunks - cached_key_rows;
                bool live = local_index < num_local_keys;
                if (live && new_index - query_row > new_upper) { live = false; }
                valid[step] = live;
                @INDEX@ kbase = new_index * (kv_heads * (@PLANE_WIDTH@)) + kv_head * (@PLANE_WIDTH@);
                @KV_POINTERS@";

const CACHED_ONLY_STEP_SETUP: &str = "@INDEX@ local_index = batch_start + (@INDEX@)step * (@INDEX@)keys_in_flight + (@INDEX@)ty;
                @INDEX@ key = slice_start + local_index * chunks;
                bool live = local_index < num_local_keys;
                if (live && key - cached_key_rows - query_row < cached_lower) { live = false; }
                valid[step] = live;
                @INDEX@ kbase = key * (kv_heads * (@PLANE_WIDTH@)) + kv_head * (@PLANE_WIDTH@);
                @KV_POINTERS@";

const GENERIC_STEP_SETUP: &str = "@INDEX@ local_index = batch_start + (@INDEX@)step * (@INDEX@)keys_in_flight + (@INDEX@)ty;
                @INDEX@ key = slice_start + local_index * chunks;
                bool cached = key < cached_key_rows; @INDEX@ new_index = key - cached_key_rows;
                bool live = local_index < num_local_keys;
                if (live) {
                    @INDEX@ relative = (cached ? key - cached_key_rows : new_index) - query_row;
                    if (cached && relative < cached_lower) { live = false; }
                    if (!cached && relative > new_upper) { live = false; }
                }
                valid[step] = live;
                @INDEX@ kbase = (cached ? key : new_index) * (kv_heads * (@PLANE_WIDTH@)) + kv_head * (@PLANE_WIDTH@);
                @KV_POINTERS@";

/// A cache format's declaration or load as `(cached format, float new)`: the branchy loop joins both,
/// the cached-only loop takes the first alone.
type Parts = (&'static str, &'static str);

// the pass plane is stored per side like the rotary planes: the cached range in one buffer, the new range in another
const PASS_MIXED_SOURCE: &str = "(cached ? pass_cached_key : pass_new_key)";

const POINTER_SEPARATOR: &str = "\n                ";

fn batch_loop(
    condition: &str,
    step_setup: &str,
    pointers: &str,
    key_load: &str,
    value_load: &str,
    pass_source: &str,
) -> String {
    BATCH_LOOP
        .replace("@BATCH_CONDITION@", condition)
        .replace(
            "@STEP_SETUP@",
            &step_setup.replace("@KV_POINTERS@", pointers),
        )
        .replace("@KEY_LOAD@", key_load)
        .replace("@VALUE_LOAD@", value_load)
        .replace("@PASS_SOURCE@", pass_source)
}

fn branchy_load((cached, new): Parts) -> String {
    format!("if (cached) {{ {cached} }} else {{ {new} }}")
}

const PLAIN_KV_POINTERS: &str =
    "device const @T@4* kr4 = (device const @T@4*)((cached ? in2 : in4) + kbase);
                device const @T@4* ki4 = (device const @T@4*)((cached ? in3 : in5) + kbase);@ODD_GUARD@
                device const @T@4* v4 = (device const @T@4*)((cached ? in6 : in7) + @VALUE_BASE@);";

const PLAIN_KEY_LOAD: &str =
    "key_real[step][slot] = float4(kr4[index]);@ODD_OPEN@ key_imag[step][slot] = float4(ki4[index]);@ODD_CLOSE@";

const PLAIN_VALUE_LOAD: &str = "value_row[step][slot] = float4(v4[index]);";

// the cached range is stored as `@KV@` codes (`uchar`/`ushort`/`uint`, the width of the cache layout)
// and the new range is the op's own element type, so one pointer cannot select between them as the
// plain form does
const SCALAR_KEY_POINTERS: Parts = (
    "device const @KV@4* kr4_cached = (device const @KV@4*)(in2 + kbase);
                device const @KV@4* ki4_cached = (device const @KV@4*)(in3 + kbase);",
    "device const @T@4* kr4_new = (device const @T@4*)(in4 + kbase);
                device const @T@4* ki4_new = (device const @T@4*)(in5 + kbase);",
);

const SCALAR_VALUE_POINTERS: Parts = (
    "device const @KV@4* v4_cached = (device const @KV@4*)(in6 + @VALUE_BASE@);",
    "device const @T@4* v4_new = (device const @T@4*)(in7 + @VALUE_BASE@);",
);

// a block cache is addressed in whole blocks: row `key` of head `kv_head` starts at block
// (key * kv_heads + kv_head) * blocks_per_head, then the element's block and index come from its place in the head row
const BLOCK_KEY_POINTERS: Parts = (
    "device const uchar* kr_cached = in2 + (((long)key * (long)kv_heads + (long)kv_head) * @KEY_BLOCKS_PER_HEAD@L) * @KEY_BLOCK_BYTES@L;
                device const uchar* ki_cached = in3 + (((long)key * (long)kv_heads + (long)kv_head) * @KEY_BLOCKS_PER_HEAD@L) * @KEY_BLOCK_BYTES@L;",
    "device const @T@4* kr4_new = (device const @T@4*)(in4 + kbase);
                device const @T@4* ki4_new = (device const @T@4*)(in5 + kbase);",
);

const BLOCK_KEY_LOAD: Parts = (
    "uint element = (uint)index * 4u; device const uchar* kr_block = kr_cached + (element / @KEY_BLOCK_ELEMENTS@u) * @KEY_BLOCK_BYTES@u; device const uchar* ki_block = ki_cached + (element / @KEY_BLOCK_ELEMENTS@u) * @KEY_BLOCK_BYTES@u; uint within = element % @KEY_BLOCK_ELEMENTS@u; key_real[step][slot] = @KEY_BLOCK_LOAD@_run(kr_block, within); key_imag[step][slot] = @KEY_BLOCK_LOAD@_run(ki_block, within);",
    NEW_KEY_LOAD,
);

const BLOCK_VALUE_POINTERS: Parts = (
    "device const uchar* v_cached = in6 + (((long)key * (long)kv_heads + (long)kv_head) * @VALUE_BLOCKS_PER_HEAD@L) * @VALUE_BLOCK_BYTES@L;",
    "device const @T@4* v4_new = (device const @T@4*)(in7 + @VALUE_BASE@);",
);

const BLOCK_VALUE_LOAD: Parts = (
    "uint value_element = (uint)index * 4u; device const uchar* v_block = v_cached + (value_element / @VALUE_BLOCK_ELEMENTS@u) * @VALUE_BLOCK_BYTES@u; value_row[step][slot] = @VALUE_BLOCK_LOAD@_run(v_block, value_element % @VALUE_BLOCK_ELEMENTS@u);",
    NEW_VALUE_LOAD,
);

/// The helper's name is a proved name of the layout: its geometry for the reader of the kernel, and
/// an FNV-1a hash of the whole field description, so two layouts that share a geometry and differ
/// in packing, scale or code map never share a helper (`Debug` prints every field of the layout).
fn block_helper_name(role: &str, layout: &BlockLayout) -> String {
    let fingerprint = crate::identity::description_fingerprint(layout);
    format!("omega_{role}_block_{}x{}_{fingerprint}", layout.elements, layout.block_bytes)
}

// the float new range loads the same way beside every cached format
const NEW_KEY_LOAD: &str = "key_real[step][slot] = float4(kr4_new[index]); key_imag[step][slot] = float4(ki4_new[index]);";

const NEW_VALUE_LOAD: &str = "value_row[step][slot] = float4(v4_new[index]);";

const SCALAR_KEY_LOAD: Parts = (
    "key_real[step][slot] = @SCALAR_LOAD@(kr4_cached[index]); key_imag[step][slot] = @SCALAR_LOAD@(ki4_cached[index]);",
    NEW_KEY_LOAD,
);

const SCALAR_VALUE_LOAD: Parts = ("value_row[step][slot] = @SCALAR_LOAD@(v4_cached[index]);", NEW_VALUE_LOAD);

// the sink is one more key of zero value: it joins this split's maximum and its exp(sink - maximum) joins the sum, once per
// query head (split 0), so the cross-split merge sees it as part of that split's partial. llama.cpp's flash_attn_ext_vec
// reduce does the same with `sinks` on its first workgroup.
const SINK_MERGE: &str = "float sink_rescale = 1.0f;
        if (split == 0@L@) {
            float sink = (float)in9[query_head];
            float sink_max = max(merged_max, sink);
            sink_rescale = (merged_max == -INFINITY) ? 0.0f : exp(merged_max - sink_max);
            merged_sum = merged_sum * sink_rescale + ((sink == -INFINITY) ? 0.0f : exp(sink - sink_max));
            merged_max = sink_max;
        }
        ";

const SINK_SCALE: &str = "merged *= sink_rescale;
                    ";

const DECODE_SPLIT_KERNEL: &str = r#"struct Uniforms { long total_elements; long context_chunks; long splits; };

#define OMEGA_UNROLL _Pragma("clang loop unroll(full)")

kernel void @ENTRY@(device const @T@* in0 [[buffer(0)]], device const @T@* in1 [[buffer(1)]], device const @KEY_STORE@* in2 [[buffer(2)]], device const @KEY_STORE@* in3 [[buffer(3)]], device const @T@* in4 [[buffer(4)]], device const @T@* in5 [[buffer(5)]], device const @KV@* in6 [[buffer(6)]], device const @T@* in7 [[buffer(7)]], @CACHED_ROWS_PARAM@@PASS_PARAM@@SINK_PARAM@device @T@* out [[buffer(@OUT_BUFFER@)]], constant Uniforms& u [[buffer(@UNIFORMS_BUFFER@)]], uint tgid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort simdgroup_slot [[simdgroup_index_in_threadgroup]]) {
    @INDEX@ splits = (@INDEX@)u.splits;
    if ((@INDEX@)tgid >= (@INDEX@)u.total_elements * splits) { return; }
    constexpr @INDEX@ kv_heads = @KV_HEADS@; constexpr @INDEX@ query_groups = @QUERY_GROUPS@; constexpr @INDEX@ head_dim = @HEAD_DIM@; constexpr float scale = @SCALE@; constexpr @INDEX@ cached_lower = @CACHED_LOWER@; constexpr @INDEX@ new_upper = @NEW_UPPER@; constexpr @INDEX@ new_key_rows = @NEW_KEY_ROWS@; constexpr @INDEX@ cap = @CAP@;
    constexpr short lanes_per_key = @LANES_PER_KEY@; constexpr short keys_in_flight = 32 / lanes_per_key; constexpr short batch = @KEYS_PER_BATCH@;
    constexpr short plane_vectors = @PLANE_BASE@ / @PLANE_VECTOR_DIV@; constexpr short row_vectors = head_dim / 4;
    constexpr short plane_slots = (plane_vectors + lanes_per_key - 1) / lanes_per_key; constexpr short row_slots = (row_vectors + lanes_per_key - 1) / lanes_per_key;
@PASS_OPEN@    constexpr @INDEX@ pass_dim = @PASS_DIM@@L@; constexpr short pass_vectors = @PASS_DIM@ / 4; constexpr short pass_slots = (pass_vectors + lanes_per_key - 1) / lanes_per_key;
@PASS_CLOSE@    @CACHED_ROWS_INIT@
    @INDEX@ chunks = (@INDEX@)u.context_chunks;
    @INDEX@ chunk = (@INDEX@)simdgroup_slot;
    @INDEX@ split = (@INDEX@)tgid % splits;
    @INDEX@ query_head = ((@INDEX@)tgid / splits) % (kv_heads * query_groups);
    @INDEX@ query_row = (@INDEX@)tgid / (splits * kv_heads * query_groups);
    @INDEX@ kv_head = query_head / query_groups;
    @INDEX@ query_index = query_row * (kv_heads * query_groups) + query_head;
    @INDEX@ qbase = query_index * (@PLANE_WIDTH@);
    @INDEX@ last_key = cached_key_rows + new_key_rows - 1@L@;
    @INDEX@ first_key = max(0@L@, cached_key_rows + cached_lower + query_row);
    @INDEX@ band = last_key + 1@L@ - first_key;
    @INDEX@ slice_len = (band + splits - 1@L@) / splits;
    @INDEX@ lo = first_key + split * slice_len;
    @INDEX@ hi = min(lo + slice_len, last_key + 1@L@);
    threadgroup float shared_m[cap]; threadgroup float shared_l[cap]; threadgroup float4 shared_o[cap * row_vectors];
    short ty = (short)(lane / lanes_per_key); short tx = (short)(lane % lanes_per_key);
    float maximum = -INFINITY; float sum = 0.0f;
    float4 weighted[row_slots];
    OMEGA_UNROLL for (short slot = 0; slot < row_slots; slot++) { weighted[slot] = float4(0.0f); }
    if (chunk < chunks) {
        device const @T@4* qr4 = (device const @T@4*)(in0 + qbase);
        device const @T@4* qi4 = (device const @T@4*)(in1 + qbase);@ODD_GUARD@
        float4 query_real[plane_slots];@ODD_OPEN@ float4 query_imag[plane_slots];@ODD_CLOSE@
        OMEGA_UNROLL for (short slot = 0; slot < plane_slots; slot++) {
            short index = tx + slot * lanes_per_key;
            query_real[slot] = float4(0.0f);@ODD_OPEN@ query_imag[slot] = float4(0.0f);@ODD_CLOSE@
            if (index < plane_vectors) { query_real[slot] = float4(qr4[index]);@ODD_OPEN@ query_imag[slot] = float4(qi4[index]);@ODD_CLOSE@ }
        }
@PASS_OPEN@        device const @T@4* qp4 = (device const @T@4*)(pass_query + query_index * pass_dim);
        float4 query_pass[pass_slots];
        OMEGA_UNROLL for (short slot = 0; slot < pass_slots; slot++) {
            short index = tx + slot * lanes_per_key;
            query_pass[slot] = (index < pass_vectors) ? float4(qp4[index]) : float4(0.0f);
        }
@PASS_CLOSE@        @INDEX@ slice_start = lo + chunk;
        @INDEX@ num_local_keys = (slice_start < hi) ? ((hi - 1@L@ - slice_start) / chunks) + 1@L@ : 0@L@;
        @INDEX@ batch_start = 0@L@;
        @BATCH_LOOPS@
"#;

const BATCH_LOOP: &str = r#"        for (; @BATCH_CONDITION@; batch_start += (@INDEX@)batch * (@INDEX@)keys_in_flight) {
            float4 key_real[batch][plane_slots];@ODD_OPEN@ float4 key_imag[batch][plane_slots];@ODD_CLOSE@ float4 value_row[batch][row_slots];
            bool valid[batch];
@PASS_OPEN@            float4 key_pass[batch][pass_slots];
@PASS_CLOSE@            OMEGA_UNROLL for (short step = 0; step < batch; step++) {
                @STEP_SETUP@
@PASS_OPEN@                device const @T@4* pass_key_row = (device const @T@4*)(@PASS_SOURCE@ + (kbase / (@PLANE_WIDTH@)) * pass_dim);
                OMEGA_UNROLL for (short slot = 0; slot < pass_slots; slot++) {
                    short index = tx + slot * lanes_per_key;
                    key_pass[step][slot] = float4(0.0f);
                    if (live && index < pass_vectors) { key_pass[step][slot] = float4(pass_key_row[index]); }
                }
@PASS_CLOSE@                OMEGA_UNROLL for (short slot = 0; slot < plane_slots; slot++) {
                    short index = tx + slot * lanes_per_key;
                    key_real[step][slot] = float4(0.0f);@ODD_OPEN@ key_imag[step][slot] = float4(0.0f);@ODD_CLOSE@
                    if (live && index < plane_vectors) { @KEY_LOAD@ }
                }
                OMEGA_UNROLL for (short slot = 0; slot < row_slots; slot++) {
                    short index = tx + slot * lanes_per_key;
                    value_row[step][slot] = float4(0.0f);
                    if (live && index < row_vectors) { @VALUE_LOAD@ }
                }
            }
            float score[batch];
            OMEGA_UNROLL for (short step = 0; step < batch; step++) {
                float partial_score = 0.0f;
                OMEGA_UNROLL for (short slot = 0; slot < plane_slots; slot++) {
                    partial_score += dot(key_real[step][slot], query_real[slot]);
                    partial_score += dot(key_imag[step][slot], query_imag[slot]);@ODD_GUARD@
                }
@PASS_OPEN@                OMEGA_UNROLL for (short slot = 0; slot < pass_slots; slot++) {
                    partial_score += dot(key_pass[step][slot], query_pass[slot]);
                }
@PASS_CLOSE@                if (16 < lanes_per_key) { partial_score += simd_shuffle_xor(partial_score, (ushort)16); }
                if (8 < lanes_per_key) { partial_score += simd_shuffle_xor(partial_score, (ushort)8); }
                if (4 < lanes_per_key) { partial_score += simd_shuffle_xor(partial_score, (ushort)4); }
                if (2 < lanes_per_key) { partial_score += simd_shuffle_xor(partial_score, (ushort)2); }
                if (1 < lanes_per_key) { partial_score += simd_shuffle_xor(partial_score, (ushort)1); }
                score[step] = valid[step] ? partial_score * scale : -INFINITY;
            }
            float batch_max = score[0];
            OMEGA_UNROLL for (short step = 1; step < batch; step++) { batch_max = max(batch_max, score[step]); }
            if (keys_in_flight > 1) { batch_max = simd_max(batch_max); }
            float next_max = max(maximum, batch_max);
            float rescale = (maximum == -INFINITY) ? 0.0f : exp(maximum - next_max);
            sum *= rescale;
            OMEGA_UNROLL for (short slot = 0; slot < row_slots; slot++) { weighted[slot] *= rescale; }
            OMEGA_UNROLL for (short step = 0; step < batch; step++) {
                float weight = (score[step] == -INFINITY) ? 0.0f : exp(score[step] - next_max);
                sum += weight;
                OMEGA_UNROLL for (short slot = 0; slot < row_slots; slot++) { weighted[slot] += value_row[step][slot] * weight; }
            }
            maximum = next_max;
        }
"#;

const DECODE_SPLIT_TAIL: &str = r#"        if (lanes_per_key <= 8) {
            sum += simd_shuffle_xor(sum, (ushort)8);
            OMEGA_UNROLL for (short slot = 0; slot < row_slots; slot++) { weighted[slot] += simd_shuffle_xor(weighted[slot], (ushort)8); }
        }
        if (lanes_per_key <= 16) {
            sum += simd_shuffle_xor(sum, (ushort)16);
            OMEGA_UNROLL for (short slot = 0; slot < row_slots; slot++) { weighted[slot] += simd_shuffle_xor(weighted[slot], (ushort)16); }
        }
    }
    if (lane == 0) { shared_m[chunk] = maximum; shared_l[chunk] = sum; }
    if (ty == 0) {
        OMEGA_UNROLL for (short slot = 0; slot < row_slots; slot++) {
            short index = tx + slot * lanes_per_key;
            if (index < row_vectors) { shared_o[chunk * row_vectors + index] = weighted[slot]; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (chunk == 0@L@) {
        float merged_max = -INFINITY;
        for (@INDEX@ c = 0; c < chunks; c++) { merged_max = max(merged_max, shared_m[c]); }
        float chunk_scale[cap];
        float merged_sum = 0.0f;
        OMEGA_UNROLL for (@INDEX@ c = 0; c < cap; c++) {
            bool live_chunk = c < chunks && shared_m[c] != -INFINITY;
            chunk_scale[c] = live_chunk ? exp(shared_m[c] - merged_max) : 0.0f;
            merged_sum += live_chunk ? shared_l[c] * chunk_scale[c] : 0.0f;
        }
        @SINK_MERGE@device float* attn_scratch = (device float*)out;
        @INDEX@ value_base = query_index * row_vectors;
        @INDEX@ stats_index = (@INDEX@)u.total_elements * head_dim * splits + (query_index * splits + split) * 2@L@;
        if (splits != 1@L@ && lane == 0) { attn_scratch[stats_index] = merged_max; attn_scratch[stats_index + 1@L@] = merged_sum; }
        if (ty == 0) {
            OMEGA_UNROLL for (short slot = 0; slot < row_slots; slot++) {
                short index = tx + slot * lanes_per_key;
                if (index < row_vectors) {
                    float4 merged = float4(0.0f);
                    OMEGA_UNROLL for (@INDEX@ c = 0; c < cap; c++) { merged += (c < chunks) ? shared_o[c * row_vectors + index] * chunk_scale[c] : float4(0.0f); }
                    @SINK_SCALE@if (splits == 1@L@) {
                        ((device @T@4*)(out + query_index * head_dim))[index] = @T@4(merged_sum == 0.0f ? float4(0.0f) : merged / merged_sum);
                    } else {
                        ((device float4*)attn_scratch)[(value_base + index) * splits + split] = merged;
                    }
                }
            }
        }
    }
}
"#;
