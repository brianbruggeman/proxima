//! Int8 tensor-core prefill GEMM: `mma.sync.m8n8k16.s32.s8.s8.s32` over a packed weight and an
//! activation a `BlockQuantize` node already holds as `block_q8_1` bytes (one f16 scale, one f16
//! scaled sum, 32 int8 codes), read as an ordinary input binding. The weight codes are unpacked
//! to int8 into shared memory by the layout's [`BlockDot`] helpers, each 32-element chunk
//! accumulates exactly in int32 and is folded into the f32 accumulator as
//! `weight_scale * activation_scale * sum`.

use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::String;

use proxima_numeric::block_layout::BlockLayout;
use proxima_tensor::{BoundOp, BoundOpKind, ContractionTile};

use super::block_dot::{BlockDot, ChunkTerms, DOT_ELEMENTS, block_dot_i8};
use super::grouped_gemm::{GroupedRoute, push_grouped_tile_origin};
use super::mma_gemm::{MmaGemm, push_output_write, push_tile_origin};
use super::target::Target;
use super::{Codec, EmitError};

pub(super) const INT8_FEATURE_TILE: usize = 128;
pub(super) const INT8_TOKEN_TILE: usize = 64;
const INT8_THREADS: u64 = 256;
const ROW_PAD: usize = 16;

pub(super) const INT8_MMA_INSTRUCTION: &str = r#"
__device__ __forceinline__ float mma_half_scale(const unsigned char *bytes) {
    return __half2float(__ushort_as_half((unsigned short)((unsigned int)bytes[0] | ((unsigned int)bytes[1] << 8))));
}
__device__ __forceinline__ void mma_s8(int *acc, int fragment_a, int fragment_b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
        : "+r"(acc[0]), "+r"(acc[1]) : "r"(fragment_a), "r"(fragment_b));
}
"#;

/// The weight layout's int8 unpack helpers and how many 32-element chunks one staged slab spans.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Int8Gemm {
    pub(super) dot: BlockDot,
    pub(super) chunks: usize,
    pub(super) activation: BlockLayout,
}

/// The int8 gemm `lower` admitted on `resolved`: the slab chunks and weight format from the tile,
/// the activation layout from the other operand's format, and the dot rendered for the weight.
pub(super) fn int8_for_tile(
    target: Target,
    resolved: &BoundOp,
    tile: &ContractionTile,
) -> Result<Option<Int8Gemm>, EmitError> {
    let Some(chunks) = tile.int8_slab_chunks else {
        return Ok(None);
    };
    let not_spelled = || EmitError::CudaUnsupportedOpKind {
        node: resolved.node,
        kind: "contraction_tile_not_spelled",
    };
    let activation_slot = match tile.weight_slot {
        0 => 1,
        1 => 0,
        _ => return Err(not_spelled()),
    };
    let not_rendered = || EmitError::CudaUnsupportedOpKind {
        node: resolved.node,
        kind: "int8_gemm_dot_not_rendered",
    };
    let activation = resolved
        .operand_formats()
        .nth(activation_slot)
        .flatten()
        .and_then(|codec| codec.block_layout())
        .ok_or_else(not_rendered)?;
    let dot = tile
        .weight_format
        .block_layout()
        .and_then(|layout| block_dot_i8(target, &layout))
        .ok_or_else(not_rendered)?;
    let chunk_count = usize::try_from(chunks).map_err(|_| not_spelled())?;
    Ok(Some(Int8Gemm {
        chunks: chunk_count,
        dot,
        activation,
    }))
}

fn int8_dot(target: Target, codec: Codec) -> Option<BlockDot> {
    let dot = block_dot_i8(target, &codec.block_layout()?)?;
    (dot.centering.is_none() && dot.block_bytes.is_multiple_of(2)).then_some(dot)
}

/// Whether the int8 gemm unpacks a weight of this codec.
#[must_use]
pub fn is_int8_weight(target: Target, codec: Codec) -> bool {
    int8_dot(target, codec).is_some()
}

fn run_term(layout: &BlockLayout, group: &str, base: usize, next: usize) -> String {
    match layout.runs() {
        1 => format!("{base}"),
        runs => format!("{base} + (({group}) % {runs}) * {}", next - base),
    }
}

/// C expression for the byte offset of the block holding 32-element group `group`.
pub(super) fn activation_block_offset(layout: &BlockLayout, group: &str) -> String {
    format!("(({group}) / {}) * {}", layout.runs(), layout.block_bytes)
}

/// C expression for group `group`'s scale header, relative to its block.
pub(super) fn activation_scale_offset(layout: &BlockLayout, group: &str) -> String {
    run_term(layout, group, layout.run_scale_byte(0), layout.run_scale_byte(layout.runs().min(2) - 1))
}

/// C expression for group `group`'s first code, relative to its block.
pub(super) fn activation_code_offset(layout: &BlockLayout, group: &str) -> String {
    run_term(layout, group, layout.run_code_byte(0), layout.run_code_byte(layout.runs().min(2) - 1))
}

/// Whether every group's 32 codes start on a 16-byte boundary, so two `uint4` loads read them.
pub(super) fn activation_codes_are_16_byte_aligned(layout: &BlockLayout) -> bool {
    layout.block_bytes.is_multiple_of(16) && (0..layout.runs()).all(|run| layout.run_code_byte(run).is_multiple_of(16))
}

/// C statements declaring `int4 activation_low, activation_high`: the 32 int8 codes at `codes`.
pub(super) fn activation_code_words(layout: &BlockLayout, codes: &str, indent: &str) -> String {
    if activation_codes_are_16_byte_aligned(layout) {
        return format!(
            "{indent}const uint4 activation_low = ((const uint4 *){codes})[0];\n{indent}const uint4 activation_high = ((const uint4 *){codes})[1];\n"
        );
    }
    format!(
        "{indent}const unsigned int *activation_words = (const unsigned int *){codes};\n\
         {indent}const uint4 activation_low = make_uint4(activation_words[0], activation_words[1], activation_words[2], activation_words[3]);\n\
         {indent}const uint4 activation_high = make_uint4(activation_words[4], activation_words[5], activation_words[6], activation_words[7]);\n"
    )
}

fn push_term_declarations(source: &mut String, chunks: usize, terms: ChunkTerms) {
    if terms.parts > 1 {
        source.push_str(&format!("    __shared__ float weight_scales_high[{chunks}][{INT8_FEATURE_TILE}];\n"));
    }
    if terms.min {
        source.push_str(&format!(
            "    __shared__ float weight_mins[{chunks}][{INT8_FEATURE_TILE}];\n    __shared__ float act_sums[{INT8_TOKEN_TILE}][{chunks}];\n"
        ));
    }
}

fn push_declarations(source: &mut String, int8: &Int8Gemm) {
    let chunks = int8.chunks;
    if let Some(terms) = int8.dot.chunk_terms {
        push_term_declarations(source, chunks, terms);
    }
    let row = chunks * DOT_ELEMENTS + ROW_PAD;
    source.push_str(&format!(
        "    __shared__ __align__(16) signed char weight_tile[{INT8_FEATURE_TILE}][{row}];\n\
         \x20   __shared__ __align__(16) signed char act_tile[{INT8_TOKEN_TILE}][{row}];\n\
         \x20   __shared__ float weight_scales[{chunks}][{INT8_FEATURE_TILE}];\n\
         \x20   __shared__ float act_scales[{INT8_TOKEN_TILE}][{chunks}];\n\
         \x20   float flat[32];\n\
         \x20   #pragma unroll\n\
         \x20   for (int index = 0; index < 32; index++) {{ flat[index] = 0.0f; }}\n"
    ));
}

/// The statements that declare, compute and store the weight scales of one staged chunk.
fn weight_scale_statements(int8: &Int8Gemm) -> (String, String, String) {
    let name = &int8.dot.name;
    let Some(terms) = int8.dot.chunk_terms else {
        return (
            "            float block_scale = 0.0f;\n".to_owned(),
            format!("                block_scale = {name}_scale(block);\n"),
            "            weight_scales[chunk][feature_local] = block_scale;\n".to_owned(),
        );
    };
    let position = format!("(unsigned int)(element % {}) / 32u", int8.dot.elements);
    let mut declare = "            float block_scale = 0.0f;\n".to_owned();
    let mut compute = format!("                block_scale = {name}_chunk_scale(block, {position}, 0u);\n");
    let mut store = "            weight_scales[chunk][feature_local] = block_scale;\n".to_owned();
    if terms.parts > 1 {
        declare.push_str("            float block_scale_high = 0.0f;\n");
        compute.push_str(&format!("                block_scale_high = {name}_chunk_scale(block, {position}, 1u);\n"));
        store.push_str("            weight_scales_high[chunk][feature_local] = block_scale_high;\n");
    }
    if terms.min {
        declare.push_str("            float block_min = 0.0f;\n");
        compute.push_str(&format!("                block_min = {name}_chunk_min(block, {position});\n"));
        store.push_str("            weight_mins[chunk][feature_local] = block_min;\n");
    }
    (declare, compute, store)
}

/// The statements that declare, compute and store the staged chunk's activation scalar terms;
/// `scale` is the C offset of the group's `d`; the sum is recomputed exactly from the staged codes.
fn activation_term_statements(int8: &Int8Gemm, scale: &str) -> (String, String, String) {
    let scale_statements = (
        "            float step = 0.0f;\n".to_owned(),
        format!("                step = mma_half_scale(bytes + {scale});\n"),
        "            act_scales[token_local][chunk] = step;\n".to_owned(),
    );
    if !int8.dot.chunk_terms.is_some_and(|terms| terms.min) {
        return scale_statements;
    }
    let (mut declare, mut compute, mut store) = scale_statements;
    declare.push_str("            float act_sum = 0.0f;\n");
    compute.push_str("                int code_sum = 0;\n");
    for word in ["low.x", "low.y", "low.z", "low.w", "high.x", "high.y", "high.z", "high.w"] {
        compute.push_str(&format!("                code_sum = __dp4a(0x01010101, (int){word}, code_sum);\n"));
    }
    compute.push_str("                act_sum = step * (float)code_sum;\n");
    store.push_str("            act_sums[token_local][chunk] = act_sum;\n");
    (declare, compute, store)
}

fn push_stage_weight(source: &mut String, plan: &MmaGemm, int8: &Int8Gemm, route: Option<&GroupedRoute>) {
    let weight = plan.weight;
    let expert_term = route.map_or_else(String::new, |route| format!(" + grouped_expert * u.gather_element_stride[{}]", route.slot));
    let (weight_declare, weight_compute, weight_store) = weight_scale_statements(int8);
    let (name, elements, block_bytes) = (&int8.dot.name, int8.dot.elements, int8.dot.block_bytes);
    let (chunks, items) = (int8.chunks, int8.chunks * INT8_FEATURE_TILE);
    source.push_str(&format!(
        "        for (int item = tid; item < {items}; item += {INT8_THREADS}) {{\n\
         \x20           const int feature_local = item / {chunks};\n\
         \x20           const int chunk = item % {chunks};\n\
         \x20           const long long feature = feature_first + feature_local;\n\
         \x20           int words[8] = {{0, 0, 0, 0, 0, 0, 0, 0}};\n\
{weight_declare}\
         \x20           if (feature < feature_total) {{\n\
         \x20               const long long element = u.operand_base[{weight}]{expert_term} + feature * u.reduction_total + slab_first + chunk * 32;\n\
         \x20               const unsigned char *block = in{weight} + (element / {elements}) * {block_bytes};\n\
         \x20               {name}_i8x32(block, (unsigned int)(element % {elements}) / 32u, words);\n\
{weight_compute}\
         \x20           }}\n\
         \x20           uint4 *destination = (uint4 *)&weight_tile[feature_local][chunk * 32];\n\
         \x20           destination[0] = make_uint4((unsigned int)words[0], (unsigned int)words[1], (unsigned int)words[2], (unsigned int)words[3]);\n\
         \x20           destination[1] = make_uint4((unsigned int)words[4], (unsigned int)words[5], (unsigned int)words[6], (unsigned int)words[7]);\n\
{weight_store}\
         \x20       }}\n"
    ));
}

/// The C statements that bound a staged token row and declare `group`, the first 32-element group of its slab: dense rows address by token count, routed rows through the compacted list and the operand strides.
fn activation_group_statements(plan: &MmaGemm, output_axes: &[u16], route: Option<&GroupedRoute>) -> (String, String, String) {
    let activation = plan.activation;
    if route.is_none() {
        return (
            "token_first + token_local".to_owned(),
            "token_total".to_owned(),
            "                const long long group = token * (u.reduction_total / 32) + slab_first / 32 + chunk;\n".to_owned(),
        );
    }
    let mut statements = format!(
        "                long long token_rest = (long long)tile_list[token];\n                long long token_element = u.operand_base[{activation}];\n"
    );
    for &position in plan.token_positions.iter().rev() {
        let axis = output_axes[position];
        statements.push_str(&format!(
            "                token_element += (token_rest % u.output_extents[{position}]) * u.operand_strides[{activation}][{axis}]; token_rest /= u.output_extents[{position}];\n"
        ));
    }
    statements.push_str("                const long long group = (token_element + slab_first) / 32 + chunk;\n");
    ("token_local".to_owned(), "tile_count".to_owned(), statements)
}

fn push_stage_activation(source: &mut String, plan: &MmaGemm, output_axes: &[u16], int8: &Int8Gemm, route: Option<&GroupedRoute>) {
    let activation = plan.activation;
    let (token_expr, token_limit, group_statements) = activation_group_statements(plan, output_axes, route);
    let (chunks, layout) = (int8.chunks, &int8.activation);
    let items = chunks * INT8_TOKEN_TILE;
    let block = activation_block_offset(layout, "group");
    let scale = activation_scale_offset(layout, "group");
    let codes = activation_code_words(layout, &format!("(bytes + {})", activation_code_offset(layout, "group")), "                ");
    let (act_declare, act_compute, act_store) = activation_term_statements(int8, &scale);
    source.push_str(&format!(
        "        for (int item = tid; item < {items}; item += {INT8_THREADS}) {{\n\
         \x20           const int token_local = item / {chunks};\n\
         \x20           const int chunk = item % {chunks};\n\
         \x20           const long long token = {token_expr};\n\
         \x20           uint4 low = make_uint4(0u, 0u, 0u, 0u);\n\
         \x20           uint4 high = make_uint4(0u, 0u, 0u, 0u);\n\
{act_declare}\
         \x20           if (token < {token_limit}) {{\n\
{group_statements}\
         \x20               const unsigned char *bytes = in{activation} + {block};\n\
         {codes}\
         \x20               low = activation_low;\n\
         \x20               high = activation_high;\n\
{act_compute}\
         \x20           }}\n\
         \x20           uint4 *destination = (uint4 *)&act_tile[token_local][chunk * 32];\n\
         \x20           destination[0] = low;\n\
         \x20           destination[1] = high;\n\
{act_store}\
         \x20       }}\n"
    ));
}

fn push_compute(source: &mut String, chunks: usize) {
    source.push_str(&format!(
        "        #pragma unroll\n\
         \x20       for (int chunk = 0; chunk < {chunks}; chunk++) {{\n\
         \x20           int accumulators[4][4][2] = {{}};\n\
         \x20           #pragma unroll\n\
         \x20           for (int step = 0; step < 2; step++) {{\n\
         \x20               const int depth_at = chunk * 32 + step * 16 + quad * 4;\n\
         \x20               int fragment_a[4];\n\
         \x20               int fragment_b[4];\n\
         \x20               #pragma unroll\n\
         \x20               for (int tile = 0; tile < 4; tile++) {{\n\
         \x20                   fragment_a[tile] = *(const int *)&weight_tile[warp_feature * 32 + tile * 8 + group][depth_at];\n\
         \x20                   fragment_b[tile] = *(const int *)&act_tile[warp_token * 32 + tile * 8 + group][depth_at];\n\
         \x20               }}\n\
         \x20               #pragma unroll\n\
         \x20               for (int row = 0; row < 4; row++) {{\n\
         \x20                   #pragma unroll\n\
         \x20                   for (int col = 0; col < 4; col++) {{ mma_s8(accumulators[row][col], fragment_a[row], fragment_b[col]); }}\n\
         \x20               }}\n\
         \x20           }}\n\
         \x20           #pragma unroll\n\
         \x20           for (int row = 0; row < 4; row++) {{\n\
         \x20               const float weight_step = weight_scales[chunk][warp_feature * 32 + row * 8 + group];\n\
         \x20               #pragma unroll\n\
         \x20               for (int col = 0; col < 4; col++) {{\n\
         \x20                   #pragma unroll\n\
         \x20                   for (int pair = 0; pair < 2; pair++) {{\n\
         \x20                       const float scale = weight_step * act_scales[warp_token * 32 + col * 8 + quad * 2 + pair][chunk];\n\
         \x20                       flat[(row * 4 + col) * 2 + pair] += scale * (float)accumulators[row][col][pair];\n\
         \x20                   }}\n\
         \x20               }}\n\
         \x20           }}\n\
         \x20       }}\n"
    ));
}

fn mma_steps(source: &mut String, first_step: usize, last_step: usize) {
    source.push_str(&format!(
        "            #pragma unroll\n\
         \x20           for (int step = {first_step}; step < {last_step}; step++) {{\n\
         \x20               const int depth_at = chunk * 32 + step * 16 + quad * 4;\n\
         \x20               int fragment_a[4];\n\
         \x20               int fragment_b[4];\n\
         \x20               #pragma unroll\n\
         \x20               for (int tile = 0; tile < 4; tile++) {{\n\
         \x20                   fragment_a[tile] = *(const int *)&weight_tile[warp_feature * 32 + tile * 8 + group][depth_at];\n\
         \x20                   fragment_b[tile] = *(const int *)&act_tile[warp_token * 32 + tile * 8 + group][depth_at];\n\
         \x20               }}\n\
         \x20               #pragma unroll\n\
         \x20               for (int row = 0; row < 4; row++) {{\n\
         \x20                   #pragma unroll\n\
         \x20                   for (int col = 0; col < 4; col++) {{ mma_s8(accumulators[row][col], fragment_a[row], fragment_b[col]); }}\n\
         \x20               }}\n\
         \x20           }}\n"
    ));
}

fn fold_part(source: &mut String, weight_scales: &str) {
    source.push_str(&format!(
        "            #pragma unroll\n\
         \x20           for (int row = 0; row < 4; row++) {{\n\
         \x20               const float weight_step = {weight_scales}[chunk][warp_feature * 32 + row * 8 + group];\n\
         \x20               #pragma unroll\n\
         \x20               for (int col = 0; col < 4; col++) {{\n\
         \x20                   #pragma unroll\n\
         \x20                   for (int pair = 0; pair < 2; pair++) {{\n\
         \x20                       const float scale = weight_step * act_scales[warp_token * 32 + col * 8 + quad * 2 + pair][chunk];\n\
         \x20                       flat[(row * 4 + col) * 2 + pair] += scale * (float)accumulators[row][col][pair];\n\
         \x20                   }}\n\
         \x20               }}\n\
         \x20           }}\n"
    ));
}

fn fold_min(source: &mut String) {
    source.push_str(
        "            #pragma unroll\n\
         \x20           for (int row = 0; row < 4; row++) {\n\
         \x20               const float weight_minimum = weight_mins[chunk][warp_feature * 32 + row * 8 + group];\n\
         \x20               #pragma unroll\n\
         \x20               for (int col = 0; col < 4; col++) {\n\
         \x20                   #pragma unroll\n\
         \x20                   for (int pair = 0; pair < 2; pair++) {\n\
         \x20                       flat[(row * 4 + col) * 2 + pair] += weight_minimum * act_sums[warp_token * 32 + col * 8 + quad * 2 + pair][chunk];\n\
         \x20                   }\n\
         \x20               }\n\
         \x20           }\n",
    );
}

/// Each part of a chunk is its own run of mma steps folded with that part's scale, so a block
/// whose sub-blocks are shorter than a chunk keeps one exact int32 sum per scale.
fn push_compute_terms(source: &mut String, chunks: usize, terms: ChunkTerms) {
    let steps_per_part = 2 / terms.parts;
    source.push_str(&format!(
        "        #pragma unroll\n        for (int chunk = 0; chunk < {chunks}; chunk++) {{\n"
    ));
    for part in 0..terms.parts {
        source.push_str("            {\n            int accumulators[4][4][2] = {};\n");
        mma_steps(source, part * steps_per_part, (part + 1) * steps_per_part);
        fold_part(source, if part == 0 { "weight_scales" } else { "weight_scales_high" });
        source.push_str("            }\n");
    }
    if terms.min {
        fold_min(source);
    }
    source.push_str("        }\n");
}

pub(super) fn push_int8_gemm_body(
    source: &mut String,
    resolved: &BoundOp,
    plan: &MmaGemm,
    int8: &Int8Gemm,
    element_type: &str,
    route: Option<&GroupedRoute>,
) -> Result<(), EmitError> {
    let BoundOpKind::Reduce { output_axes, .. } = &resolved.kind else {
        return Err(EmitError::RenderKindMismatch {
            node: resolved.node,
            expected: "keep::reduce fold",
            found: resolved.kind.name(),
        });
    };
    push_tile_origin(source, plan, INT8_FEATURE_TILE, INT8_TOKEN_TILE);
    if let Some(route) = route {
        push_grouped_tile_origin(source, route, INT8_TOKEN_TILE);
    }
    push_declarations(source, int8);
    let slab = int8.chunks * DOT_ELEMENTS;
    source.push_str(&format!(
        "    for (long long slab_first = 0; slab_first < u.reduction_total; slab_first += {slab}) {{\n"
    ));
    push_stage_weight(source, plan, int8, route);
    push_stage_activation(source, plan, output_axes, int8, route);
    source.push_str("        __syncthreads();\n");
    match int8.dot.chunk_terms {
        Some(terms) => push_compute_terms(source, int8.chunks, terms),
        None => push_compute(source, int8.chunks),
    }
    source.push_str("        __syncthreads();\n    }\n");
    let local_token = "warp_token * 32 + col * 8 + quad * 2 + pair";
    let token_expr = if route.is_some() {
        format!("(({local_token}) < tile_count ? (long long)tile_list[{local_token}] : token_total)")
    } else {
        format!("token_first + {local_token}")
    };
    push_output_write(
        source,
        resolved,
        plan,
        element_type,
        "        const int row = index >> 3;\n        const int col = (index >> 1) & 3;\n        const int pair = index & 1;\n",
        "feature_first + warp_feature * 32 + row * 8 + group",
        &token_expr,
    )
}
