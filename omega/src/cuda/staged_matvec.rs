use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use proxima_numeric::block_layout::BlockLayout;
use proxima_tensor::{BoundOp, BoundOpKind, Executes, Keep, Layout, NodeId, ReduceInit, ScalarOp, StepArg, granted_limits};
use proxima_numeric::{DType, NumericPolicy};

use super::block_dot::{BlockDot, ChunkTerms, DOT_ELEMENTS, block_dot_i8};
use super::block_quantize::consumer_missing;
use super::target::Target;
use super::int8_gemm::{activation_block_offset, activation_code_offset, activation_code_words, activation_scale_offset};
use super::{
    EmitDevice,
    Codec, CudaGridSpec, CudaKernel, EmitError, WARP_SIZE, flat_packed_rows, gather_count, gather_slots,
    lean_gather_admissible, push_gather_fault_check, push_reduce_epilogue_write, reduction_dims,
};
use crate::lowering::Binding;

/// Warps in one block of a staged matvec.
pub(super) const STAGED_WARPS: usize = 8;


/// Threads in one block of a staged matvec.
pub(super) const STAGED_THREADS: u64 = (STAGED_WARPS * 32) as u64;

/// Largest reduction a block can stage: int8 values plus one f32 scale per
/// 32 elements must fit the 48 KiB static shared-memory limit.
pub(super) const MAX_STAGED_REDUCTION: u64 = 32_768;

/// Blocks per multiprocessor a small output should still launch so the device stays fed.
const TARGET_WAVES: u64 = 3;

fn shaped_rows(preferred: usize, output_total: u64, multiprocessors: u32) -> usize {
    let wanted = u64::from(multiprocessors) * TARGET_WAVES;
    let blocks = |rows: usize| output_total.div_ceil((STAGED_WARPS * rows) as u64);
    (1..=preferred)
        .rev()
        .find(|rows| blocks(*rows) >= wanted)
        .unwrap_or(1)
}

/// Below this many bytes of int8 plus scales a block stages in shared memory: the extra
/// launch of a global pre-pass costs more than the smem it would free.
pub(super) const SMEM_STAGE_LIMIT_BYTES: u64 = 4096;

/// Global quantized-activation words are int8 groups of 32 followed by one f32 scale each.
pub(super) fn staged_scratch_len(reduction: u64) -> usize {
    (reduction / 4 + reduction / DOT_ELEMENTS as u64) as usize
}

/// The arena slot of a node's quantized activation; counted down from the top so it cannot
/// meet a program node, which are numbered up from zero.
pub(super) fn staged_scratch_node(node: NodeId) -> NodeId {
    NodeId(u32::MAX - node.0)
}

/// `sum(packed * shared)` lowered as: the operand every output row reads at the
/// same coordinates is staged once per block in shared memory, rounded to int8
/// groups of 32, and each warp folds `BlockDot::rows_per_warp` rows against it with
/// `dp4a`. The packed operand's half comes from its [`BlockDot`], which is
/// derived from the codec's block layout, so the rule names no format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct StagedMatvec {
    pub weight_slot: usize,
    pub activation_slot: usize,
    pub reduce_dims: Vec<u16>,
    pub reduce_extents: Vec<u64>,
    pub reduction: u64,
    /// The reduced elements are one unit-stride run starting on a 16-byte boundary.
    pub contiguous_activation: bool,
    pub dot: BlockDot,
    /// Output rows one warp folds: the codec's preferred count, reduced until the launch spans
    /// `TARGET_WAVES` waves of the device's multiprocessors.
    pub rows: usize,
    /// The activation is quantized into a global scratch by a pre-pass launch instead of
    /// being staged in every block's shared memory.
    pub scratch: bool,
    /// The block layout of an activation a `BlockQuantize` already produced, so the matvec
    /// neither stages nor pre-passes it.
    pub external: Option<BlockLayout>,
    /// The gather slot of the weight operand when the rows come from a stacked product's
    /// selected expert: one fetch per output row folds into the row's block address.
    pub gather: Option<usize>,
    /// Each output row reads its own slot's quantized activation rows (a stacked product whose
    /// activation follows the weight's gather axis); only an external activation can be this, so
    /// a block never stages one slot's activation for rows of another.
    pub activation_per_slot: bool,
}

impl StagedMatvec {
    fn rows_in_shared(&self) -> bool {
        !self.scratch && self.external.is_none()
    }
}

fn is_contiguous_run(layout: &Layout, reduce_dims: &[u16], reduce_extents: &[u64]) -> bool {
    let mut expected = 1i64;
    for (dim, extent) in reduce_dims.iter().zip(reduce_extents).rev() {
        if layout.stride(*dim) != expected {
            return false;
        }
        expected *= i64::try_from(*extent).unwrap_or(i64::MAX);
    }
    layout.base.rem_euclid(4) == 0
}

fn readable_activation_layout(activation: &Codec) -> Option<BlockLayout> {
    let layout = activation.block_layout()?;
    consumer_missing(&layout).ok()?;
    Some(layout)
}

/// The output axes the activation moves along: nonzero stride over more than one coordinate.
fn varying_activation_axes(resolved: &BoundOp, output_axes: &[u16], activation: &Layout) -> Vec<u16> {
    output_axes
        .iter()
        .copied()
        .filter(|axis| activation.stride(*axis) != 0 && resolved.extents[usize::from(*axis)] != 1)
        .collect()
}

/// Whether the activation varies only along axes on which the weight's gather index also varies
/// (the slot axis), in whole quantized blocks, so every row of one slot shares one activation row
/// and a slot's activation starts on a block boundary of the pre-quantized buffer.
fn activation_follows_gather(
    resolved: &BoundOp,
    varying_axes: &[u16],
    weight_slot: usize,
    activation: &Layout,
    held: Option<&BlockLayout>,
) -> bool {
    let (Some(held), Some((_, _, Some(lookup), _))) = (held, resolved.operands().get(weight_slot)) else {
        return false;
    };
    let block_elements = i64::from(held.elements);
    varying_axes.iter().all(|axis| {
        let stride = activation.stride(*axis);
        lookup.index_layout.stride(*axis) != 0 && stride > 0 && stride % block_elements == 0
    })
}

pub(super) fn staged_matvec_plan(
    target: Target,
    resolved: &BoundOp,
    quantized: &[Option<Codec>],
    numeric_policy: NumericPolicy,
    device: EmitDevice,
    grant: &Executes,
) -> Option<StagedMatvec> {
    let limits = granted_limits(numeric_policy, grant)?;
    if resolved.dtype != DType::FLOAT32 {
        return None;
    }
    let BoundOpKind::Reduce {
        reduce_op: ScalarOp::Add,
        init: ReduceInit::Zero,
        keep: Keep::Reduce,
        output_axes,
        epilogue_broadcast_axes,
        operands,
        ..
    } = &resolved.kind
    else {
        return None;
    };
    let [only_step] = resolved.element_body().steps.as_slice() else {
        return None;
    };
    let is_product = only_step.op == ScalarOp::Multiply
        && only_step.args == [StepArg::Operand(0), StepArg::Operand(1)];
    let (weight_slot, activation_slot, codec, external) = match quantized {
        [Some(codec), None] => (0, 1, *codec, None),
        [None, Some(codec)] => (1, 0, *codec, None),
        [Some(codec), Some(activation)] if activation.is_quantized_activation() && !codec.is_quantized_activation() => {
            (0, 1, *codec, Some(readable_activation_layout(activation)?))
        }
        [Some(activation), Some(codec)] if activation.is_quantized_activation() && !codec.is_quantized_activation() => {
            (1, 0, *codec, Some(readable_activation_layout(activation)?))
        }
        _ => return None,
    };
    let dot = block_dot_i8(target, &codec.block_layout()?)?;
    let reduce_dims = reduction_dims(resolved, output_axes);
    if reduce_dims.is_empty() {
        return None;
    }
    let reduce_extents: Vec<u64> = reduce_dims
        .iter()
        .map(|dim| resolved.extents.get(usize::from(*dim)).copied())
        .collect::<Option<_>>()?;
    let reduction: u64 = reduce_extents.iter().product();
    let (_, activation_layout, _, _) = operands.get(activation_slot)?;
    let varying_axes = varying_activation_axes(resolved, output_axes, activation_layout);
    let shared_by_every_row = varying_axes.is_empty();
    let activation_per_slot = !shared_by_every_row
        && activation_follows_gather(resolved, &varying_axes, weight_slot, activation_layout, external.as_ref());
    let contiguous_activation = is_contiguous_run(activation_layout, &reduce_dims, &reduce_extents);
    let readable_activation = external.is_none() || (contiguous_activation && activation_layout.base == 0);
    let weight_only: Vec<Option<Codec>> = quantized
        .iter()
        .enumerate()
        .map(|(slot, codec)| if slot == activation_slot { None } else { *codec })
        .collect();
    let output_total: u64 = output_axes.iter().map(|axis| resolved.extents[usize::from(*axis)]).product();
    let gather = gather_slots(resolved).get(weight_slot).copied().flatten();
    let gather_served = if gather_count(resolved) == 0 {
        true
    } else {
        gather.is_some() && lean_gather_admissible(resolved, &weight_only)
    };
    let stageable = reduction > 0
        && output_total <= limits.output_total_max
        && reduction <= limits.max_reduction
        && reduction.is_multiple_of(dot.elements as u64);
    (is_product
        && stageable
        && (shared_by_every_row || activation_per_slot)
        && epilogue_broadcast_axes.is_empty()
        && readable_activation
        && gather_served
        && flat_packed_rows(resolved, &weight_only))
    .then_some(StagedMatvec {
        weight_slot,
        gather,
        activation_per_slot,
        activation_slot,
        reduce_dims,
        contiguous_activation,
        reduce_extents,
        reduction,
        scratch: external.is_none() && reduction + reduction / DOT_ELEMENTS as u64 * 4 > SMEM_STAGE_LIMIT_BYTES,
        external,
        rows: shaped_rows(dot.rows_per_warp, output_total, device.multiprocessors),
        dot,
    })
}

/// Threads to launch: one block per `STAGED_WARPS * rows_per_warp` output rows.
pub(super) fn staged_matvec_threads(resolved: &BoundOp, plan: &StagedMatvec) -> u64 {
    let output_total: u64 = match &resolved.kind {
        BoundOpKind::Reduce { output_axes, .. } => output_axes
            .iter()
            .map(|axis| resolved.extents[usize::from(*axis)])
            .product(),
        _ => 0,
    };
    let rows_per_block = (STAGED_WARPS * plan.rows) as u64;
    output_total.div_ceil(rows_per_block) * STAGED_THREADS
}

/// The kernel body after `kernel_signature`'s opening lines.
pub(super) fn push_staged_matvec_body(
    source: &mut String,
    resolved: &BoundOp,
    plan: &StagedMatvec,
) -> Result<(), EmitError> {
    let BoundOpKind::Reduce { output_axes, .. } = &resolved.kind else {
        return Err(EmitError::RenderKindMismatch {
            node: resolved.node,
            expected: "keep::reduce fold",
            found: resolved.kind.name(),
        });
    };
    source.push_str("    const unsigned int lane = threadIdx.x & 31u;\n");
    source.push_str("    const unsigned int warp = threadIdx.x >> 5u;\n");
    push_row_setup(source, resolved, plan, output_axes);
    push_stage(source, plan);
    push_direct_fold(source, plan);
    push_write(source, resolved, output_axes.len(), plan.rows);
    Ok(())
}

/// Groups of 32 one warp loads before it reduces any, so their loads overlap.
const STAGE_BATCH: usize = 8;

/// `long long act_offset = ...` for flat reduction index `flat`, walking every reduced axis.
fn activation_offset(plan: &StagedMatvec, flat: &str) -> String {
    let activation_slot = plan.activation_slot;
    let mut text = format!(
        "            long long act_offset = u.operand_base[{activation_slot}];\n            unsigned int act_rest = (unsigned int)({flat});\n"
    );
    // the extents are literals so the walk is multiply-shift, not a 64-bit divide per element
    for (dim, extent) in plan.reduce_dims.iter().zip(&plan.reduce_extents).rev() {
        text.push_str(&format!(
            "            act_offset += (long long)(act_rest % {extent}u) * u.operand_strides[{activation_slot}][{dim}];\n\
             \x20           act_rest /= {extent}u;\n"
        ));
    }
    text
}

/// Eight lanes own one group of 32 as four `float4` loads' worth, so a warp quantizes four
/// groups per pass with three shuffles each instead of one element per lane and five.
fn push_contiguous_stage(source: &mut String, plan: &StagedMatvec) {
    let activation_slot = plan.activation_slot;
    let groups = plan.reduction / DOT_ELEMENTS as u64;
    let groups_per_pass = STAGED_WARPS * 4;
    source.push_str(&format!(
        "    __shared__ __align__(16) int staged_q[{words}];\n\
         \x20   __shared__ float staged_d[{groups}];\n\
         \x20   {{\n\
         \x20       const float4 *activation_quads = (const float4 *)(in{activation_slot} + u.operand_base[{activation_slot}]);\n\
         \x20       const unsigned int quad_in_group = lane & 7u;\n\
         \x20       #pragma unroll 4\n\
         \x20       for (unsigned int first = warp * 4u; first < {groups}u; first += {groups_per_pass}u) {{\n\
         \x20           const unsigned int group = first + (lane >> 3u);\n\
         \x20           const float4 value = group < {groups}u ? activation_quads[group * 8u + quad_in_group] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n\
         \x20           float amax = fmaxf(fmaxf(fabsf(value.x), fabsf(value.y)), fmaxf(fabsf(value.z), fabsf(value.w)));\n\
         \x20           amax = fmaxf(amax, __shfl_xor_sync(PROXIMA_ALL_LANES, amax, 4));\n\
         \x20           amax = fmaxf(amax, __shfl_xor_sync(PROXIMA_ALL_LANES, amax, 2));\n\
         \x20           amax = fmaxf(amax, __shfl_xor_sync(PROXIMA_ALL_LANES, amax, 1));\n\
         \x20           if (group >= {groups}u) {{ continue; }}\n\
         \x20           const float scale = amax / 127.0f;\n\
         \x20           const float inverse = amax == 0.0f ? 0.0f : 127.0f / amax;\n\
         \x20           const int packed = (__float2int_rn(value.x * inverse) & 0xff)\n\
         \x20               | ((__float2int_rn(value.y * inverse) & 0xff) << 8)\n\
         \x20               | ((__float2int_rn(value.z * inverse) & 0xff) << 16)\n\
         \x20               | (__float2int_rn(value.w * inverse) << 24);\n\
         \x20           staged_q[group * 8u + quad_in_group] = packed;\n\
         \x20           if (quad_in_group == 0u) {{ staged_d[group] = scale; }}\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   __syncthreads();\n",
        words = plan.reduction / 4,
    ));
}

fn push_scratch_stage(source: &mut String, plan: &StagedMatvec) {
    source.push_str(&format!(
        "    const int *staged_q = staged_scratch;\n    const float *staged_d = (const float *)(staged_scratch + {});\n",
        plan.reduction / 4
    ));
}

fn push_stage(source: &mut String, plan: &StagedMatvec) {
    if plan.external.is_some() {
        source.push_str(&format!("    const unsigned char *staged_blocks = in{};\n", plan.activation_slot));
        return;
    }
    if plan.scratch {
        push_scratch_stage(source, plan);
        return;
    }
    if plan.contiguous_activation {
        push_contiguous_stage(source, plan);
        return;
    }
    let activation_slot = plan.activation_slot;
    let groups = plan.reduction / DOT_ELEMENTS as u64;
    let stride = STAGED_WARPS * STAGE_BATCH;
    let offset = activation_offset(plan, "(long long)group * 32 + lane");
    source.push_str(&format!(
        "    __shared__ __align__(16) int staged_q[{}];\n    __shared__ float staged_d[{groups}];\n",
        plan.reduction / 4
    ));
    source.push_str(&format!(
        "    for (unsigned int first = warp; first < {groups}u; first += {stride}u) {{\n\
         \x20       float values[{STAGE_BATCH}];\n\
         \x20       #pragma unroll\n\
         \x20       for (int batch = 0; batch < {STAGE_BATCH}; batch++) {{\n\
         \x20           const unsigned int group = first + batch * {STAGED_WARPS}u;\n\
         \x20           values[batch] = 0.0f;\n\
         \x20           if (group >= {groups}u) {{ continue; }}\n\
         {offset}\
         \x20           values[batch] = in{activation_slot}[act_offset];\n\
         \x20       }}\n\
         \x20       #pragma unroll\n\
         \x20       for (int batch = 0; batch < {STAGE_BATCH}; batch++) {{\n\
         \x20           const unsigned int group = first + batch * {STAGED_WARPS}u;\n\
         \x20           if (group >= {groups}u) {{ continue; }}\n\
         \x20           float amax = fabsf(values[batch]);\n\
         \x20           #pragma unroll\n\
         \x20           for (int shift = 16; shift > 0; shift >>= 1) {{ amax = fmaxf(amax, __shfl_xor_sync(PROXIMA_ALL_LANES, amax, shift)); }}\n\
         \x20           float scale = amax / 127.0f;\n\
         \x20           int level = amax == 0.0f ? 0 : __float2int_rn(values[batch] / scale);\n\
         \x20           ((signed char *)staged_q)[group * 32u + lane] = (signed char)level;\n\
         \x20           if (lane == 0u) {{ staged_d[group] = scale; }}\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   __syncthreads();\n"
    ));
}

fn push_row_setup(source: &mut String, resolved: &BoundOp, plan: &StagedMatvec, output_axes: &[u16]) {
    let rows = plan.rows;
    let weight_slot = plan.weight_slot;
    let (_, weight_layout, _, _) = &resolved.operands()[weight_slot];
    for index in 0..output_axes.len() {
        source.push_str(&format!("    long long coord{index}_rows[{rows}];\n"));
    }
    if plan.rows_in_shared() {
        source.push_str(&format!("    __shared__ long long block_row_byte[{}];\n", STAGED_WARPS * rows));
    }
    if plan.activation_per_slot {
        source.push_str(&format!("    long long act_row_byte[{rows}];\n"));
    }
    source.push_str(&format!(
        "    const long long first_row = ((long long)blockIdx.x * {STAGED_WARPS} + (long long)warp) * {rows};\n\
         \x20   long long row_block[{rows}];\n\
         \x20   long long out_offset[{rows}];\n\
         \x20   #pragma unroll\n\
         \x20   for (int row = 0; row < {rows}; row++) {{\n\
         \x20       unsigned int remaining = (unsigned int)(first_row + row);\n\
         \x20       long long packed_row = 0;\n\
         \x20       out_offset[row] = u.out_base;\n"
    ));
    for (index, axis) in output_axes.iter().enumerate().rev() {
        let extent = resolved.extents[usize::from(*axis)];
        source.push_str(&format!(
            "        long long coord{index} = (long long)(remaining % {extent}u); remaining /= {extent}u;\n\
             \x20       out_offset[row] += coord{index} * u.out_strides[{axis}];\n\
             \x20       coord{index}_rows[row] = coord{index};\n"
        ));
    }
    push_activation_row_base(source, resolved, plan, output_axes);
    for (index, axis) in output_axes.iter().enumerate() {
        if weight_layout.stride(*axis) != 0 {
            source.push_str(&format!(
                "        packed_row = packed_row * {} + coord{index};\n",
                resolved.extents[usize::from(*axis)]
            ));
        }
    }
    let gather_term = push_gather_row_base(source, plan, output_axes);
    let elements = plan.dot.elements;
    let block_bytes = plan.dot.block_bytes;
    source.push_str(&format!(
        "        const long long row_element = u.operand_base[{weight_slot}] + packed_row * {}{gather_term};\n\
         \x20       if (row_element % {elements} != 0) {{ __trap(); }}\n\
         \x20       row_block[row] = row_element / {elements};\n\
         {publish}\
         \x20   }}\n",
        plan.reduction,
        publish = if plan.rows_in_shared() {
            format!("        if (lane == 0u) {{ block_row_byte[warp * {rows} + row] = first_row + row < u.output_total ? row_block[row] * {block_bytes} : -1; }}\n")
        } else {
            String::new()
        }
    ));
    if plan.rows_in_shared() {
        source.push_str("    __syncthreads();\n");
    }
}

/// The byte offset of this row's slot inside the pre-quantized activation, the way the weight
/// row adds `gather_base`: the activation's element offset over the slot axes, in whole blocks.
fn push_activation_row_base(source: &mut String, resolved: &BoundOp, plan: &StagedMatvec, output_axes: &[u16]) {
    let Some(held) = plan.external.as_ref().filter(|_| plan.activation_per_slot) else {
        return;
    };
    let activation_slot = plan.activation_slot;
    let (_, activation_layout, _, _) = &resolved.operands()[activation_slot];
    source.push_str("        long long act_row_element = 0;\n");
    for (index, axis) in varying_activation_axes(resolved, output_axes, activation_layout)
        .iter()
        .filter_map(|axis| output_axes.iter().position(|output| output == axis).map(|index| (index, *axis)))
    {
        source.push_str(&format!(
            "        act_row_element += coord{index} * u.operand_strides[{activation_slot}][{axis}];\n"
        ));
    }
    source.push_str(&format!(
        "        act_row_byte[row] = (act_row_element / {}) * {}LL;\n",
        held.elements, held.block_bytes
    ));
}

/// Fetches the selected expert for one output row, as `push_hoisted_gather_fetch` does for the
/// lean loop: a fault is recorded only for a real row, the index is clamped, and the element
/// offset comes back as the term the row address adds. Empty when the weight is not gathered.
fn push_gather_row_base(source: &mut String, plan: &StagedMatvec, output_axes: &[u16]) -> String {
    let Some(gather_slot) = plan.gather else {
        return String::new();
    };
    let operand_index = plan.weight_slot;
    source.push_str(&format!(
        "        long long gather_off{operand_index} = u.gather_index_base[{gather_slot}];\n"
    ));
    for (index, axis) in output_axes.iter().enumerate() {
        source.push_str(&format!(
            "        gather_off{operand_index} += coord{index} * u.gather_index_strides[{gather_slot}][{axis}];\n"
        ));
    }
    source.push_str(&format!(
        "        long long fetched{operand_index} = (long long)gather_idx{gather_slot}[gather_off{operand_index}];\n\
         \x20       if (lane == 0u && first_row + row < u.output_total) {{\n"
    ));
    push_gather_fault_check(source, operand_index, gather_slot, "            ");
    source.push_str(&format!(
        "        }}\n\
         \x20       fetched{operand_index} = max((long long)0, min(fetched{operand_index}, u.gather_extent[{gather_slot}] - 1));\n\
         \x20       const long long gather_base{operand_index} = fetched{operand_index} * u.gather_element_stride[{gather_slot}];\n"
    ));
    format!(" + gather_base{operand_index}")
}

fn staged_activation_load() -> String {
    "        const int4 low = *(const int4 *)(staged_q + chunk * 8u);\n\
             const int4 high = *(const int4 *)(staged_q + chunk * 8u + 4u);\n\
             const int activation[8] = { low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w };\n\
             const float activation_scale = staged_d[chunk];\n"
        .to_owned()
}

fn external_activation_load(layout: &BlockLayout, slot_term: &str) -> String {
    let block = activation_block_offset(layout, "chunk");
    let scale = activation_scale_offset(layout, "chunk");
    let codes = activation_code_words(layout, &format!("(activation_block + {})", activation_code_offset(layout, "chunk")), "        ");
    format!(
        "        const unsigned char *activation_block = staged_blocks{slot_term} + {block};\n\
         {codes}\
         \x20       const int activation[8] = {{ (int)activation_low.x, (int)activation_low.y, (int)activation_low.z, (int)activation_low.w, (int)activation_high.x, (int)activation_high.y, (int)activation_high.z, (int)activation_high.w }};\n\
         \x20       const float activation_scale = __half2float(__ushort_as_half(*(const unsigned short *)(activation_block + {scale})));\n"
    )
}

/// Each lane folds chunks `lane, lane + 32, ...` of its warp's rows straight from global memory:
/// a warp step covers 32 consecutive chunks of every row, so the loads coalesce without a shared
/// tile, and no barrier sits between the weight stream and the dot.
fn push_direct_fold(source: &mut String, plan: &StagedMatvec) {
    let weight_slot = plan.weight_slot;
    let BlockDot {
        name,
        elements,
        block_bytes,
        centering,
        chunk_terms,
        ..
    } = &plan.dot;
    let rows = plan.rows;
    let chunks_per_block = elements / DOT_ELEMENTS;
    let total_chunks = plan.reduction / DOT_ELEMENTS as u64;
    let (activation_sum, centered) = match chunk_terms {
        Some(terms) => (term_activation_sum(*terms), String::new()),
        None => centering_text(*centering),
    };
    let row_base = if plan.rows_in_shared() {
        format!("block_row_byte[warp * {rows} + row]")
    } else {
        format!("first_row + row < u.output_total ? row_block[row] * {block_bytes} : -1")
    };
    let slot_term = if plan.activation_per_slot { " + act_row_byte[row]" } else { "" };
    let activation_load = plan
        .external
        .as_ref()
        .map_or_else(staged_activation_load, |layout| external_activation_load(layout, slot_term));
    let activation_text = format!("{activation_load}{activation_sum}");
    let (shared_activation, row_activation) = if plan.activation_per_slot {
        (String::new(), activation_text)
    } else {
        (activation_text, String::new())
    };
    let position = if 32 % chunks_per_block == 0 { format!("lane % {chunks_per_block}u") } else { format!("chunk % {chunks_per_block}u") };
    let row_fold = row_fold_text(name, &position, *chunk_terms, &centered);
    source.push_str(&format!(
        "    const unsigned char *row_start[{rows}];\n\
         \x20   float accumulator[{rows}];\n\
         \x20   #pragma unroll\n\
         \x20   for (int row = 0; row < {rows}; row++) {{\n\
         \x20       const long long base = {row_base};\n\
         \x20       row_start[row] = base < 0 ? (const unsigned char *)0 : in{weight_slot} + base;\n\
         \x20       accumulator[row] = 0.0f;\n\
         \x20   }}\n\
         \x20   #pragma unroll 2\n\
         \x20   for (unsigned int chunk = lane; chunk < {total_chunks}u; chunk += 32u) {{\n\
{shared_activation}\
         \x20       const unsigned int block_offset = (chunk / {chunks_per_block}u) * {block_bytes}u;\n\
         \x20       #pragma unroll\n\
         \x20       for (int row = 0; row < {rows}; row++) {{\n\
         \x20           if (row_start[row] == 0) {{ continue; }}\n\
         \x20           const unsigned char *block = row_start[row] + block_offset;\n\
         {row_activation}\
         \x20           int words[8];\n\
         \x20           {name}_i8x32(block, {position}, words);\n\
{row_fold}\
         \x20       }}\n\
         \x20   }}\n"
    ));
}

const DP4A_ROW: &str = "            #pragma unroll\n            for (int word = 0; word < 8; word++) { dot = __dp4a(words[word], activation[word], dot); }\n";

/// The exact int32 sum of the chunk's activation codes, which the min term multiplies by the
/// activation scale.
fn term_activation_sum(terms: ChunkTerms) -> String {
    if !terms.min {
        return String::new();
    }
    "        int activation_sum = 0;\n        #pragma unroll\n        for (int word = 0; word < 8; word++) { activation_sum = __dp4a(0x01010101, activation[word], activation_sum); }\n".to_owned()
}

fn term_row_fold(name: &str, position: &str, terms: ChunkTerms) -> String {
    let scale = |part: usize| format!("{name}_chunk_scale(block, {position}, {part}u)");
    let mut text = if terms.parts == 1 {
        format!("            int dot = 0;\n{DP4A_ROW}            float contribution = {} * (float)dot;\n", scale(0))
    } else {
        format!(
            "            int dot_low = 0;\n            int dot_high = 0;\n            #pragma unroll\n            for (int word = 0; word < 4; word++) {{ dot_low = __dp4a(words[word], activation[word], dot_low); dot_high = __dp4a(words[4 + word], activation[4 + word], dot_high); }}\n            float contribution = {} * (float)dot_low + {} * (float)dot_high;\n",
            scale(0),
            scale(1)
        )
    };
    text.push_str("            accumulator[row] += activation_scale * contribution;\n");
    if terms.min {
        text.push_str(&format!(
            "            accumulator[row] += {name}_chunk_min(block, {position}) * activation_scale * (float)activation_sum;\n"
        ));
    }
    text
}

fn row_fold_text(name: &str, position: &str, chunk_terms: Option<ChunkTerms>, centered: &str) -> String {
    match chunk_terms {
        Some(terms) => term_row_fold(name, position, terms),
        None => format!(
            "            int dot = 0;\n{DP4A_ROW}{centered}            accumulator[row] += {name}_scale(block) * activation_scale * (float)dot;\n"
        ),
    }
}

fn prepass_warps(plan: &StagedMatvec) -> u64 {
    let groups = plan.reduction / DOT_ELEMENTS as u64;
    if plan.contiguous_activation { groups.div_ceil(4) } else { groups }
}

fn contiguous_prepass_body(plan: &StagedMatvec) -> String {
    let activation_slot = plan.activation_slot;
    let groups = plan.reduction / DOT_ELEMENTS as u64;
    format!(
        "    const unsigned int lane = threadIdx.x & 31u;\n\
         \x20   const unsigned int quad_in_group = lane & 7u;\n\
         \x20   const unsigned int group = (blockIdx.x * {STAGED_WARPS}u + (threadIdx.x >> 5u)) * 4u + (lane >> 3u);\n\
         \x20   const float4 *activation_quads = (const float4 *)(in{activation_slot} + u.operand_base[{activation_slot}]);\n\
         \x20   const float4 value = group < {groups}u ? activation_quads[group * 8u + quad_in_group] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n\
         \x20   float amax = fmaxf(fmaxf(fabsf(value.x), fabsf(value.y)), fmaxf(fabsf(value.z), fabsf(value.w)));\n\
         \x20   amax = fmaxf(amax, __shfl_xor_sync(PROXIMA_ALL_LANES, amax, 4));\n\
         \x20   amax = fmaxf(amax, __shfl_xor_sync(PROXIMA_ALL_LANES, amax, 2));\n\
         \x20   amax = fmaxf(amax, __shfl_xor_sync(PROXIMA_ALL_LANES, amax, 1));\n\
         \x20   if (group >= {groups}u) {{ return; }}\n\
         \x20   const float scale = amax / 127.0f;\n\
         \x20   const float inverse = amax == 0.0f ? 0.0f : 127.0f / amax;\n\
         \x20   const int packed = (__float2int_rn(value.x * inverse) & 0xff)\n\
         \x20       | ((__float2int_rn(value.y * inverse) & 0xff) << 8)\n\
         \x20       | ((__float2int_rn(value.z * inverse) & 0xff) << 16)\n\
         \x20       | (__float2int_rn(value.w * inverse) << 24);\n\
         \x20   staged_scratch[group * 8u + quad_in_group] = packed;\n\
         \x20   if (quad_in_group == 0u) {{ ((float *)staged_scratch)[{words}u + group] = scale; }}\n",
        words = plan.reduction / 4,
    )
}

fn strided_prepass_body(plan: &StagedMatvec) -> String {
    let activation_slot = plan.activation_slot;
    let groups = plan.reduction / DOT_ELEMENTS as u64;
    let offset = activation_offset(plan, "(long long)group * 32 + lane");
    format!(
        "    const unsigned int lane = threadIdx.x & 31u;\n\
         \x20   const unsigned int group = blockIdx.x * {STAGED_WARPS}u + (threadIdx.x >> 5u);\n\
         \x20   float value = 0.0f;\n\
         \x20   if (group < {groups}u) {{\n\
         {offset}\
         \x20       value = in{activation_slot}[act_offset];\n\
         \x20   }}\n\
         \x20   float amax = fabsf(value);\n\
         \x20   #pragma unroll\n\
         \x20   for (int shift = 16; shift > 0; shift >>= 1) {{ amax = fmaxf(amax, __shfl_xor_sync(PROXIMA_ALL_LANES, amax, shift)); }}\n\
         \x20   if (group >= {groups}u) {{ return; }}\n\
         \x20   const float scale = amax / 127.0f;\n\
         \x20   const int level = amax == 0.0f ? 0 : __float2int_rn(value / scale);\n\
         \x20   ((signed char *)staged_scratch)[group * 32u + lane] = (signed char)level;\n\
         \x20   if (lane == 0u) {{ ((float *)staged_scratch)[{words}u + group] = scale; }}\n",
        words = plan.reduction / 4,
    )
}

pub(super) fn staged_prepass_grid(plan: &StagedMatvec, node: NodeId) -> Result<CudaGridSpec, EmitError> {
    CudaGridSpec::launch(
        node,
        prepass_warps(plan) * WARP_SIZE,
        Some(STAGED_THREADS),
        "staged_matvec_prepass",
    )
}

/// The launch that fills the global quantized activation before the matvec reads it. It shares
/// the matvec's `Uniforms` and helper preamble, taken from `main_source` up to its signature.
pub(super) fn staged_prepass(
    resolved: &BoundOp,
    plan: &StagedMatvec,
    entry: &str,
    main_source: &str,
) -> Result<CudaKernel, EmitError> {
    let prefix_end = main_source.find("extern \"C\"").ok_or(EmitError::RenderKindMismatch {
        node: resolved.node,
        expected: "kernel signature",
        found: "source without an extern entry",
    })?;
    let (activation_node, _, _, _) = &resolved.operands()[plan.activation_slot];
    let activation_slot = plan.activation_slot;
    let body = if plan.contiguous_activation { contiguous_prepass_body(plan) } else { strided_prepass_body(plan) };
    let source = format!(
        "{}extern \"C\" __global__ void __launch_bounds__({STAGED_THREADS}) {entry}_prepass(\n\
         \x20   const float* __restrict__ in{activation_slot},\n\
         \x20   int* __restrict__ staged_scratch,\n\
         \x20   const Uniforms* __restrict__ u_ptr\n\
         ) {{\n\
         \x20   const Uniforms u = *u_ptr;\n\
         {body}}}\n",
        &main_source[..prefix_end]
    );
    Ok(CudaKernel {
        source,
        entry: format!("{entry}_prepass"),
        bindings: vec![
            Binding::Input(*activation_node),
            Binding::Output(staged_scratch_node(resolved.node)),
            Binding::Uniforms,
        ],
        grid: staged_prepass_grid(plan, resolved.node)?,
        extra_outputs: Vec::new(),
        prologue: Vec::new(),
        route_compaction_words: 0,
        reduce_path: "",
    })
}

// words carry raw codes so recentering is one subtraction per chunk, not a per-word swar sub
fn centering_text(centering: Option<(i16, i16)>) -> (String, String) {
    let Some((multiplier, bias)) = centering else {
        return (String::new(), String::new());
    };
    let sum = if bias == 0 {
        String::new()
    } else {
        "        int activation_sum = 0;\n        #pragma unroll\n        for (int word = 0; word < 8; word++) { activation_sum = __dp4a(0x01010101, activation[word], activation_sum); }\n".to_owned()
    };
    let centered = if bias == 0 {
        format!("            dot = {multiplier} * dot;\n")
    } else {
        format!("            dot = {multiplier} * dot - {bias} * activation_sum;\n")
    };
    (sum, centered)
}

fn push_write(source: &mut String, resolved: &BoundOp, output_rank: usize, rows: usize) {
    source.push_str(&format!(
        "    #pragma unroll\n\
         \x20   for (int row = 0; row < {rows}; row++) {{\n\
         \x20       float total = accumulator[row];\n\
         \x20       #pragma unroll\n\
         \x20       for (int shift = 16; shift > 0; shift >>= 1) {{ total += __shfl_down_sync(PROXIMA_ALL_LANES, total, shift); }}\n\
         \x20       if (lane == 0u && first_row + row < u.output_total) {{\n"
    ));
    if let BoundOpKind::Reduce {
        epilogue_body,
        epilogue_operands,
        ..
    } = &resolved.kind
    {
        push_reduce_epilogue_write(
            source,
            epilogue_body,
            epilogue_operands,
            output_rank,
            "float",
            "            ",
            |dim| format!("coord{dim}_rows[row]"),
            "total",
            "out_offset[row]",
        );
    }
    source.push_str("        }\n    }\n");
}

#[cfg(test)]
#[allow(clippy::expect_used)] // a fixture that fails to bind is the test failing
mod tests {
    use proxima_numeric::int8_dot::int8_dot_shape;
    use proxima_tensor::{AxisTerm, Extent, IndexMap, Op, Reduce, append, bind, infer, map};

    use super::*;
    use crate::cuda::executes_on;
    use crate::fixture_format::reading_packed;
    use crate::lowering::lower;

    const MULTIPROCESSORS: u32 = 108;

    fn float_input(program: &mut Vec<Op>, shape: &[u32]) -> NodeId {
        let shape = shape.iter().map(|extent| Extent::Static(*extent)).collect();
        append(
            program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape,
                name: None,
            },
        )
    }

    fn sum_of_products(
        program: &mut Vec<Op>,
        operands: Vec<(NodeId, IndexMap)>,
        rank: u16,
        out: &[u16],
    ) -> BoundOp {
        let all: Vec<u16> = (0..rank).collect();
        let product = append(
            program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands,
                name: None,
            },
        );
        append(
            program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: product,
                in_map: IndexMap::Affine(map::projection(rank, &all)),
                out_map: IndexMap::Affine(map::projection(rank, out)),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        let shapes = infer(program, &[]).expect("fixture infers");
        let last = NodeId((program.len() - 1) as u32);
        bind(program, &shapes, &[last], NumericPolicy::default())
            .expect("fixture binds")
            .into_iter()
            .next()
            .expect("one bound op")
    }

    fn matvec(rows: u32, depth: u32, weight_first: bool) -> BoundOp {
        let mut program = Vec::new();
        let weight = float_input(&mut program, &[rows, depth]);
        let activation = float_input(&mut program, &[depth]);
        let weight_map = IndexMap::Affine(map::projection(2, &[0, 1]));
        let activation_map = IndexMap::Affine(map::projection(2, &[1]));
        let operands = if weight_first {
            vec![(weight, weight_map), (activation, activation_map)]
        } else {
            vec![(activation, activation_map), (weight, weight_map)]
        };
        sum_of_products(&mut program, operands, 2, &[0])
    }

    fn stacked(experts: u32, rows: u32, depth: u32, slots: u32, per_slot: bool) -> BoundOp {
        let mut program = Vec::new();
        let weight = float_input(&mut program, &[experts, rows, depth]);
        let ids = append(
            &mut program,
            Op::Input {
                dtype: DType::INT32,
                shape: vec![Extent::Static(slots)],
                name: None,
            },
        );
        let activation = float_input(
            &mut program,
            &if per_slot {
                vec![slots, depth]
            } else {
                vec![depth]
            },
        );
        let activation_axes: &[u16] = if per_slot { &[0, 2] } else { &[2] };
        let axis = |dim: u16| map::AxisIndex {
            terms: vec![AxisTerm::projection(dim)].into(),
            offset: 0,
            len: None,
        };
        let gathered = IndexMap::Computed {
            indices: ids,
            index_map: map::projection(3, &[0]),
            base: map::IndexPattern {
                iter_rank: 3,
                axes: vec![map::AxisIndex::default(), axis(1), axis(2)],
            },
            gathered_dim: 0,
        };
        let operands = vec![
            (weight, gathered),
            (
                activation,
                IndexMap::Affine(map::projection(3, activation_axes)),
            ),
        ];
        sum_of_products(&mut program, operands, 3, &[0, 1])
    }

    fn dot_formats() -> Vec<Codec> {
        Codec::ALL
            .into_iter()
            .filter(|format| !format.is_quantized_activation())
            .filter(|format| {
                format
                    .block_layout()
                    .is_some_and(|layout| int8_dot_shape(&layout).is_some())
            })
            .collect()
    }

    fn activation_formats() -> Vec<Codec> {
        Codec::ALL
            .into_iter()
            .filter(Codec::is_quantized_activation)
            .collect()
    }

    fn cases() -> Vec<BoundOp> {
        let mut ops = Vec::new();
        for format in dot_formats() {
            for (rows, depth) in [
                (0, 64),
                (1, 256),
                (8, 64),
                (8, 1024),
                (200, 2048),
                (4, 8192),
                (3, 40960),
            ] {
                for weight_first in [true, false] {
                    let dense = matvec(rows, depth, weight_first);
                    let slot = usize::from(!weight_first);
                    ops.push(reading_packed(
                        dense.clone(),
                        dense.operands()[slot].0,
                        format,
                    ));
                    for activation in activation_formats() {
                        let held = reading_packed(dense.clone(), dense.operands()[slot].0, format);
                        ops.push(reading_packed(
                            held.clone(),
                            held.operands()[1 - slot].0,
                            activation,
                        ));
                    }
                }
            }
            for (slots, depth, per_slot) in [
                (8, 1024, false),
                (8, 1024, true),
                (8, 4096, false),
                (8, 4096, true),
            ] {
                let dense = stacked(32, 64, depth, slots, per_slot);
                let weight = reading_packed(dense.clone(), dense.operands()[0].0, format);
                ops.push(weight.clone());
                for activation in activation_formats() {
                    ops.push(reading_packed(
                        weight.clone(),
                        weight.operands()[1].0,
                        activation,
                    ));
                }
            }
        }
        ops
    }

    #[test]
    fn lowered_staged_matvec_schedule_equals_the_cuda_plan_over_every_packed_format() {
        let policy = NumericPolicy::default().with_activation_quantization(true);
        let (mut admitted, mut declined, mut in_group, mut scratch, mut per_slot) = (0, 0, 0, 0, 0);
        let mut compared = 0;
        for device in [
            EmitDevice {
                multiprocessors: MULTIPROCESSORS,
            },
            EmitDevice::default(),
        ] {
            let grant = executes_on(&Target::CUDA, device);
            for op in cases() {
                let mut lowered = [op.clone()];
                lower(&mut lowered, policy, &grant);
                let [lowered] = lowered;
                let quantized: Vec<Option<Codec>> = op.operand_formats().collect();
                let plan =
                    staged_matvec_plan(Target::CUDA, &lowered, &quantized, policy, device, &grant);
                compared += 1;
                match plan {
                    Some(plan) => {
                        admitted += 1;
                        in_group += usize::from(plan.rows_in_shared());
                        scratch += usize::from(plan.scratch);
                        per_slot += usize::from(plan.activation_per_slot);
                        assert_eq!(
                            lowered.staged_matvec_rows,
                            u32::try_from(plan.rows).ok(),
                            "{:?}",
                            op.operands()
                        );
                        assert_eq!(
                            lowered.staged_matvec_in_group_memory,
                            plan.rows_in_shared(),
                            "{:?}",
                            op.operands()
                        );
                        assert_eq!(
                            lowered.staged_matvec_per_gather_slot,
                            plan.activation_per_slot,
                            "{:?}",
                            op.operands()
                        );
                    }
                    None => {
                        declined += 1;
                        assert_eq!(lowered.staged_matvec_rows, None, "{:?}", op.operands());
                        assert!(
                            !lowered.staged_matvec_in_group_memory
                                && !lowered.staged_matvec_per_gather_slot
                        );
                    }
                }
            }
        }
        assert!(
            admitted > 0 && declined > 0 && in_group > 0 && scratch > 0 && per_slot > 0,
            "{admitted} {declined} {in_group} {scratch} {per_slot}"
        );
        assert_eq!(compared, admitted + declined);
        std::eprintln!(
            "staged schedule cases compared: {compared} admitted {admitted} declined {declined} in_group {in_group} scratch {scratch} per_slot {per_slot}"
        );
    }
}
