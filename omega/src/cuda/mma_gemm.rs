//! Tensor-core prefill GEMM for packed weights: `mma.sync.m16n8k8` (sm_75).
//!
//! A packed format stores `value = scale * level + term` with `level` a small
//! integer, so `level` is exact in fp16 when `proxima_numeric::level_exact_in` holds and the
//! per-run `scale`/`term` stay outside the multiply-accumulate. Each 16-element half-stage
//! accumulates `sum(level * activation)` into a scratch fragment that is folded into the f32
//! accumulator as `scale * scratch + term * activation_sum`. A format whose level the operand
//! cannot hold takes the decoded value split into a high and a low half. The activation
//! is split into an fp16 high and low part so the product keeps f32 accuracy.
//! The integer-times-scale split is the idea behind llama.cpp's MMQ kernels
//! (ggml-cuda/mmq.cuh); this body was written from the codec layouts in
//! `crate::cuda` and the token/feature axis ownership split of
//! `crate::msl::split_token_feature_axes`, not ported from that source.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_numeric::NumericFormat::{self, Scalar};
use proxima_numeric::{DType, NumericPolicy, NumericRewrite, admit, level_exact_in};
use proxima_tensor::{
    BoundOp, BoundOpKind, ContractionForm, ContractionLimits, Executes, Form, Keep,
    ProductContraction, ReduceInit, ScalarOp, contraction_form, granted_limits,
    unit_batched_product_contraction,
};

use super::grouped_gemm::{GroupedRoute, push_grouped_tile_origin};
use super::int8_gemm::{
    INT8_FEATURE_TILE, INT8_TOKEN_TILE, Int8Gemm, int8_gemm_plan, push_int8_gemm_body,
};
use super::{
    Codec, EmitError, Target, flat_packed_rows, packed_accessor_name, packed_reduction_in_order,
    push_reduce_epilogue_write, reduction_dims,
};
use crate::backend::cuda::dialect::Cuda;
use crate::render::{self, HardwareScalar, RunLevelOutputs};

pub(super) const FEATURE_TILE: usize = 64;
pub(super) const TOKEN_TILE: usize = 128;
const ACT_REPS: usize = TOKEN_TILE / FEATURE_TILE;
const WARP_TOKENS: usize = TOKEN_TILE / 2;
const WARP_TILES: usize = WARP_TOKENS / 8;
const _: () = assert!(WARP_TILES == 8 && WARP_TOKENS == 64 && ACT_REPS == 2);
pub(super) const GEMM_THREADS: u64 = 256;
const STAGE_K: usize = 32;
const WHOLE_SEGMENT: u64 = 8;
const STAGE_PAD: usize = 40;
/// Elements one thread stages per segment, the run `render::run` decodes for it.
const SEGMENT: u16 = 8;
/// Elements one scale, one min and one activation sum cover in the tile: a half-stage.
const HALF_STAGE: u16 = 16;
/// Bytes of one staged element: the tile's shared fragments are 16-bit halves.
const STAGED_ELEMENT_BYTES: u16 = 2;
const RUN_NAME: &str = "mma_run";

/// How the tile reads its weight into the half fragments the multiply takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Staging {
    /// The stored element already is the device's mma operand: copied, never decoded.
    Raw,
    /// Integer levels exact in the operand (`proxima_numeric::level_exact_in`): the scale and the
    /// min term stay outside the multiply-accumulate.
    Levels,
    /// The decoded value, split into an operand high part and a low part so the product keeps f32
    /// accuracy at the cost of a second multiply.
    Values,
}

/// The structure a packed matmul must have for the tensor-core body: which
/// operand is the packed weight and which output positions it owns.
pub(super) struct MmaGemm {
    pub(super) target: Target,
    pub(super) weight: usize,
    pub(super) activation: usize,
    pub(super) codec: Codec,
    pub(super) staging: Staging,
    /// The weight is an unpacked float operand read straight from its buffer; `codec` then only
    /// names the staging granule.
    pub(super) plain_weight: bool,
    pub(super) single_activation: bool,
    pub(super) int8: Option<Int8Gemm>,
    pub(super) feature_positions: Vec<usize>,
    pub(super) token_positions: Vec<usize>,
}

impl MmaGemm {
    fn decodes_packed_runs(&self) -> bool {
        self.int8.is_none() && !self.plain_weight && !matches!(self.codec, Scalar(_))
    }
}

/// Whether the tensor-core gemm stages a weight of `format` under `grant`, read from the
/// description alone: the tiled contraction is granted, and the weight is a scalar the lowering
/// renders or a packed format whose [`HALF_STAGE`]-element run stays inside one scale unit and one
/// sub-block (`render::run_admits`) under a grant of the packed position tiling.
#[must_use]
pub fn mma_admits(format: &NumericFormat, grant: &Executes) -> bool {
    grant.forms.contains(Form::TiledContraction)
        && match format {
            Scalar(_) => render::lowers(format),
            _ => {
                grant.forms.contains(Form::PositionTiledPacked)
                    && render::run_admits(format, HALF_STAGE)
            }
        }
}

/// Which route stages `format`, read against the device's mma operand (target data): a scalar equal
/// to the operand is copied, a block whose levels the operand holds exactly keeps its scale outside
/// the multiply, anything else is decoded and split.
fn staging_for(format: &NumericFormat, operand: Option<&NumericFormat>) -> Staging {
    let stored_as_operand = operand == Some(format)
        && format.packed_bytes() == STAGED_ELEMENT_BYTES * format.packed_elements();
    if stored_as_operand && matches!(format, Scalar(_)) {
        Staging::Raw
    } else if operand.is_some_and(|operand| level_exact_in(format, operand)) {
        Staging::Levels
    } else {
        Staging::Values
    }
}

/// Elements a weight row's base must be a multiple of: whole blocks of the format and whole stages.
fn weight_alignment(format: &NumericFormat) -> i64 {
    let unit = i64::from(format.packed_elements()).max(1);
    let stage = STAGE_K as i64;
    let (mut high, mut low) = (unit.max(stage), unit.min(stage));
    while low > 0 {
        (high, low) = (low, high % low);
    }
    unit / high * stage
}

fn bytes_per_element(format: &NumericFormat) -> u16 {
    format.packed_bytes() / format.packed_elements().max(1)
}

/// The contraction grant of the tensor-core path, shared by `mma_gemm_plan` and `crate::cuda::executes`.
/// The grouped form rides with it: the driver launches the route prepass ahead of the grouped kernel.
pub(super) const fn mma_contraction_grant(base: Executes) -> Executes {
    grouped_contraction_grant(base)
}

/// What the grouped emitter plans against: the tiled grant plus [`Form::GroupedContraction`] at `[contraction] grouped_min_tokens`.
pub(super) const fn grouped_contraction_grant(base: Executes) -> Executes {
    base.with(Form::TiledContraction)
        .with(Form::PositionTiledPacked)
        .with(Form::GroupedContraction)
        .with_contraction(ContractionLimits {
            tiled_min_tokens: crate::sized::CUDA_TILED_CONTRACTION_MIN_TOKENS,
            grouped_min_tokens: crate::sized::CUDA_GROUPED_CONTRACTION_MIN_TOKENS,
        })
}

/// `Some` when this reduce is a plain `weight * activation` sum with more than
/// one token row. A single token row keeps the matvec body.
pub(super) fn mma_gemm_plan(
    target: Target,
    resolved: &BoundOp,
    quantized: &[Option<Codec>],
    numeric_policy: NumericPolicy,
    grant: &Executes,
) -> Option<MmaGemm> {
    mma_gemm_plan_for(
        target,
        resolved,
        quantized,
        numeric_policy,
        grant,
        ContractionForm::Tiled,
    )
}

/// [`mma_gemm_plan`] for the contraction `form` that `grant` decides for this op.
pub(super) fn mma_gemm_plan_for(
    target: Target,
    resolved: &BoundOp,
    quantized: &[Option<Codec>],
    numeric_policy: NumericPolicy,
    grant: &Executes,
    form: ContractionForm,
) -> Option<MmaGemm> {
    let BoundOpKind::Reduce {
        keep: Keep::Reduce,
        reduce_op: ScalarOp::Add,
        init: ReduceInit::Zero,
        output_axes,
        epilogue_broadcast_axes,
        ..
    } = &resolved.kind
    else {
        return None;
    };
    let [first, second] = quantized else {
        return None;
    };
    let operands = resolved.operands();
    let (weight, codec, prequantized, plain_weight) = match weight_slot(*first, *second) {
        Some((weight, codec, prequantized)) => (weight, codec, prequantized, false),
        None if form == ContractionForm::Tiled && first.is_none() && second.is_none() => {
            let weight = plain_weight_slot(resolved, output_axes)?;
            (weight, target.mma_operand_codec()?, None, true)
        }
        None => return None,
    };
    let mut weights_only = [*first, *second];
    weights_only[1 - weight] = None;
    let quantized = &weights_only[..];
    if !plain_weight && !mma_admits(&codec, grant) {
        return None;
    }
    let operand = target.mma_operand_codec();
    let staging = if plain_weight {
        Staging::Values
    } else {
        staging_for(&codec, operand.as_ref())
    };
    let activation = 1 - weight;
    let contraction = unit_batched_product_contraction(resolved, weight)?;
    let weight_layout = &operands[weight].1;
    let reduction_granule = if codec.packed_elements() == 1 {
        WHOLE_SEGMENT
    } else {
        STAGE_K as u64
    };
    let eligible = resolved.dtype == DType::FLOAT32
        && epilogue_broadcast_axes.is_empty()
        && (contraction.gathered_operands == 0) == (form == ContractionForm::Tiled)
        && (form == ContractionForm::Tiled
            || (contraction.gathered_operands == 1 && contraction.weight_gathered))
        && flat_packed_rows(resolved, quantized)
        && resolved.reduce_folds_as_tree
        && !reduction_dims(resolved, output_axes).is_empty()
        && contraction
            .reduction_extent
            .is_multiple_of(reduction_granule)
        && weight_layout.base.rem_euclid(weight_alignment(&codec)) == 0;
    if !eligible {
        return None;
    }
    let activation_layout = &operands[activation].1;
    let tiled = contraction_form(&contraction, grant) == form;
    let ProductContraction {
        feature_positions,
        token_positions,
        ..
    } = contraction;
    let int8 = granted_limits(numeric_policy, grant).and_then(|_| {
        int8_gemm_plan(
            target,
            resolved,
            codec,
            activation_layout,
            output_axes,
            prequantized,
        )
    });
    let served = prequantized.is_none() || int8.is_some();
    let tiled_form = form == ContractionForm::Tiled;
    let several_tokens = tiled || (tiled_form && prequantized.is_some());
    (served && !feature_positions.is_empty() && !token_positions.is_empty() && several_tokens)
        .then_some(MmaGemm {
            target,
            weight,
            activation,
            codec,
            staging,
            plain_weight,
            single_activation: admit(numeric_policy, NumericRewrite::InputRounding).is_ok(),
            int8,
            feature_positions,
            token_positions,
        })
}

/// The operand an activation-by-constant contraction reads as its weight: the slot whose rows
/// the tile can stage, one flat reduction run per feature row at a row stride of the reduction
/// total. The other operand keeps its strides (conv1's overlapping windows); the staging loop
/// walks them coordinate by coordinate.
fn plain_weight_slot(resolved: &BoundOp, output_axes: &[u16]) -> Option<usize> {
    let operands = resolved.operands();
    [0usize, 1].into_iter().find(|&slot| {
        let Some(facts) = unit_batched_product_contraction(resolved, slot) else {
            return false;
        };
        let layout = &operands[slot].1;
        let mut expected = facts.reduction_extent as i64;
        let rows_flat = facts.feature_positions.iter().rev().all(|&position| {
            let axis = output_axes[position];
            let matches = layout.stride(axis) == expected;
            expected *= resolved.extents[axis as usize] as i64;
            matches
        });
        rows_flat && packed_reduction_in_order(layout, output_axes, resolved)
    })
}

/// The weight slot, its codec, and whether the other slot is an activation a `BlockQuantize`
/// already produced (a `Q8_1` byte operand beside a non-`Q8_1` weight).
pub(super) fn weight_slot(
    first: Option<Codec>,
    second: Option<Codec>,
) -> Option<(usize, Codec, Option<Codec>)> {
    match (first, second) {
        (Some(codec), None) => Some((0, codec, None)),
        (None, Some(codec)) => Some((1, codec, None)),
        (Some(codec), Some(activation))
            if activation.is_quantized_activation() && !codec.is_quantized_activation() =>
        {
            Some((0, codec, Some(activation)))
        }
        (Some(activation), Some(codec))
            if activation.is_quantized_activation() && !codec.is_quantized_activation() =>
        {
            Some((1, codec, Some(activation)))
        }
        _ => None,
    }
}

/// Whether the operand slots pair a packed weight with a pre-quantized activation, which only
/// the int8 gemm can read.
pub(super) fn reads_prequantized_activation(quantized: &[Option<Codec>]) -> bool {
    matches!(quantized, [first, second] if weight_slot(*first, *second).is_some_and(|(_, _, prequantized)| prequantized.is_some()))
}

fn axes_product(resolved: &BoundOp, output_axes: &[u16], positions: &[usize]) -> u64 {
    positions
        .iter()
        .map(|&position| resolved.extents[output_axes[position] as usize])
        .product()
}

pub(super) fn gemm_tiles(plan: &MmaGemm) -> (usize, usize) {
    if plan.int8.is_some() {
        (INT8_FEATURE_TILE, INT8_TOKEN_TILE)
    } else {
        (FEATURE_TILE, TOKEN_TILE)
    }
}

/// Thread count for the launch: one 256-thread block per feature by token
/// tile of the plan's body.
pub(super) fn mma_gemm_threads(resolved: &BoundOp, plan: &MmaGemm) -> u64 {
    let BoundOpKind::Reduce { output_axes, .. } = &resolved.kind else {
        return 0;
    };
    let (feature_tile, token_tile) = gemm_tiles(plan);
    let feature_tiles =
        axes_product(resolved, output_axes, &plan.feature_positions).div_ceil(feature_tile as u64);
    let token_tiles =
        axes_product(resolved, output_axes, &plan.token_positions).div_ceil(token_tile as u64);
    feature_tiles * token_tiles * GEMM_THREADS
}

pub(crate) const MMA_INSTRUCTION: &str = r#"
__device__ __forceinline__ void mma_m16n8k8(float *c, unsigned int a0, unsigned int a1, unsigned int b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
}
"#;

/// The `render::run` functions the tile calls to decode one thread's [`SEGMENT`] elements, for a
/// plan that stages a packed weight by levels or values; nothing for a raw or scalar weight, whose
/// accessor the kernel preamble already carries.
pub(super) fn push_mma_runs(source: &mut String, plan: &MmaGemm) -> Result<(), EmitError> {
    if !plan.decodes_packed_runs() || plan.staging == Staging::Raw {
        return Ok(());
    }
    let dialect = Cuda {
        target: plan.target,
    };
    let wide = HardwareScalar::widest(&dialect).ok_or(EmitError::CudaLayoutRefused {
        refusal: render::Refusal::NoWideScalar,
    })?;
    let text = render::run(&dialect, wide, &plan.codec, "block", RUN_NAME, SEGMENT)
        .map_err(|refusal| EmitError::CudaLayoutRefused { refusal })?;
    source.push_str(&text);
    source.push('\n');
    Ok(())
}

pub(super) fn push_mma_gemm_body(
    source: &mut String,
    resolved: &BoundOp,
    plan: &MmaGemm,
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
    if let Some(int8) = &plan.int8 {
        return push_int8_gemm_body(source, resolved, plan, int8, element_type, route);
    }
    let weight = plan.weight;
    let activation = plan.activation;
    let reduce_dims = reduction_dims(resolved, output_axes);
    let reduce_rank = reduce_dims.len();
    let levels = plan.staging == Staging::Levels;
    let has_minimum = levels
        && plan
            .codec
            .block_layout()
            .is_some_and(|layout| layout.min.is_some());
    let direct = !levels && route.is_none();
    let prefetch_weight = direct && plan.staging == Staging::Raw && plan.single_activation;
    let accumulator = if direct { "acc" } else { "scratch" };
    let single = plan.single_activation;
    let plain = plan.staging == Staging::Values;
    let stage_weight = weight_stage_text(resolved, plan, element_type);

    push_tile_origin(source, plan, FEATURE_TILE, TOKEN_TILE);
    let first = if route.is_some() { "0" } else { "token_first" };
    let limit = if route.is_some() {
        "tile_count"
    } else {
        "token_total"
    };
    if let Some(route) = route {
        push_grouped_tile_origin(source, route, TOKEN_TILE);
    }
    source.push_str(
        "    const int load_row = tid >> 2;
",
    );
    source.push_str(
        "    const int load_segment = (tid & 3) * 8;
",
    );
    source.push_str(
        "    const long long load_feature = feature_first + load_row;
",
    );
    source.push_str(
        "    const bool feature_ok = load_feature < feature_total;
",
    );
    for rep in 0..ACT_REPS {
        let token_source = if route.is_some() {
            format!("(long long)tile_list[load_token{rep}]")
        } else {
            format!("load_token{rep}")
        };
        source.push_str(&format!(
            "    const long long load_token{rep} = {first} + load_row + {};
    const bool token_ok{rep} = load_token{rep} < {limit};
    long long token_offset{rep} = u.operand_base[{activation}];
    if (token_ok{rep}) {{
        long long token_rest = {token_source};
",
            rep * FEATURE_TILE
        ));
        for &position in plan.token_positions.iter().rev() {
            let axis = output_axes[position];
            source.push_str(&format!(
                "        token_offset{rep} += (token_rest % u.output_extents[{position}]) * u.operand_strides[{activation}][{axis}]; token_rest /= u.output_extents[{position}];
"
            ));
        }
        source.push_str(
            "    }
",
        );
    }
    let expert_term = route.map_or_else(String::new, |route| {
        format!(
            " + grouped_expert * u.gather_element_stride[{}]",
            route.slot
        )
    });
    source.push_str(&format!(
        "    const long long weight_row = u.operand_base[{weight}]{expert_term} + load_feature * u.reduction_total;\n"
    ));

    source.push_str(&format!(
        "    __shared__ __align__(16) __half weight_q[{FEATURE_TILE}][{STAGE_PAD}];\n"
    ));
    if plain {
        source.push_str(&format!(
            "    __shared__ __align__(16) __half weight_lo[{FEATURE_TILE}][{STAGE_PAD}];\n"
        ));
    }
    source.push_str(&format!(
        "    __shared__ __align__(16) __half act_high[{TOKEN_TILE}][{STAGE_PAD}];\n"
    ));
    if !single {
        source.push_str(&format!(
            "    __shared__ __align__(16) __half act_low[{TOKEN_TILE}][{STAGE_PAD}];\n"
        ));
    }
    if !direct {
        source.push_str(&format!(
            "    __shared__ float weight_scale[{FEATURE_TILE}][2];\n"
        ));
    }
    if has_minimum {
        source.push_str(&format!(
            "    __shared__ float weight_term[{FEATURE_TILE}][2];\n"
        ));
        source.push_str(&format!("    __shared__ float act_sum[{TOKEN_TILE}][2];\n"));
    }
    for tile in 0..WARP_TILES {
        source.push_str(&format!(
            "    float acc{tile}[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n"
        ));
    }

    if prefetch_weight {
        source.push_str("    uint4 weight_next;\n");
        push_weight_load(source, plan, "0");
    }
    for rep in 0..ACT_REPS {
        source.push_str(&format!("    float act_values{rep}[8];\n"));
        push_act_load(source, plan, &reduce_dims, reduce_rank, rep, "0");
    }
    source.push_str(&format!(
        "    for (long long stage_first = 0; stage_first < u.reduction_total; stage_first += {STAGE_K}) {{\n"
    ));
    if prefetch_weight {
        source.push_str("        *(uint4 *)&weight_q[load_row][load_segment] = weight_next;\n");
    } else {
        source.push_str("        float scale = 0.0f, term = 0.0f;\n");
        source.push_str("        __align__(16) __half2 weight_pairs[4];\n");
        source.push_str("        #pragma unroll\n        for (int pair = 0; pair < 4; pair++) { weight_pairs[pair] = __float2half2_rn(0.0f); }\n");
        if plain {
            source.push_str("        __align__(16) __half2 weight_low_pairs[4];\n");
            source.push_str("        #pragma unroll\n        for (int pair = 0; pair < 4; pair++) { weight_low_pairs[pair] = __float2half2_rn(0.0f); }\n");
        }
        source.push_str(
            "        if (feature_ok && stage_first + load_segment < u.reduction_total) {\n",
        );
        source
            .push_str("            long long element = weight_row + stage_first + load_segment;\n");
        source.push_str(&stage_weight);
        source.push_str("        }\n");
        source.push_str(
            "        *(uint4 *)&weight_q[load_row][load_segment] = *(const uint4 *)weight_pairs;\n",
        );
        if plain {
            source.push_str("        *(uint4 *)&weight_lo[load_row][load_segment] = *(const uint4 *)weight_low_pairs;\n");
        }
    }
    if !direct {
        source.push_str("        if ((load_segment & 15) == 0) {\n");
        source.push_str("            weight_scale[load_row][load_segment >> 4] = scale;\n");
        if has_minimum {
            source.push_str("            weight_term[load_row][load_segment >> 4] = term;\n");
        }
        source.push_str("        }\n");
    }

    for rep in 0..ACT_REPS {
        let row = format!("load_row + {}", rep * FEATURE_TILE);
        source.push_str(
            "        {
",
        );
        source.push_str(
            "        __align__(16) __half2 high_pairs[4];
",
        );
        if !single {
            source.push_str(
                "        __align__(16) __half2 low_pairs[4];
",
            );
        }
        if has_minimum {
            source.push_str(
                "        float half_sum = 0.0f;
",
            );
        }
        source.push_str(
            "        #pragma unroll
        for (int pair = 0; pair < 4; pair++) {
",
        );
        source.push_str(&format!(
            "            __half high_a = __float2half_rn(act_values{rep}[2 * pair]);
"
        ));
        source.push_str(&format!(
            "            __half high_b = __float2half_rn(act_values{rep}[2 * pair + 1]);
"
        ));
        source.push_str(
            "            high_pairs[pair] = __halves2half2(high_a, high_b);
",
        );
        if !single {
            source.push_str(&format!("            low_pairs[pair] = __halves2half2(__float2half_rn(act_values{rep}[2 * pair] - __half2float(high_a)), __float2half_rn(act_values{rep}[2 * pair + 1] - __half2float(high_b)));
"));
        }
        if has_minimum && single {
            source.push_str(
                "            half_sum += __half2float(high_a) + __half2float(high_b);
",
            );
        } else if has_minimum {
            source.push_str(&format!(
                "            half_sum += act_values{rep}[2 * pair] + act_values{rep}[2 * pair + 1];
"
            ));
        }
        source.push_str(
            "        }
",
        );
        source.push_str(&format!(
            "        *(uint4 *)&act_high[{row}][load_segment] = *(const uint4 *)high_pairs;
"
        ));
        if !single {
            source.push_str(&format!(
                "        *(uint4 *)&act_low[{row}][load_segment] = *(const uint4 *)low_pairs;
"
            ));
        }
        if has_minimum {
            source.push_str(
                "        half_sum += __shfl_xor_sync(PROXIMA_ALL_LANES, half_sum, 1);
",
            );
            source.push_str(&format!(
                "        if ((load_segment & 15) == 0) {{ act_sum[{row}][load_segment >> 4] = half_sum; }}
"
            ));
        }
        source.push_str(
            "        }
",
        );
    }
    source.push_str("        __syncthreads();\n");
    source.push_str(&format!(
        "        if (stage_first + {STAGE_K} < u.reduction_total) {{\n"
    ));
    if prefetch_weight {
        push_weight_load(source, plan, &format!("stage_first + {STAGE_K}"));
    }
    for rep in 0..ACT_REPS {
        push_act_load(
            source,
            plan,
            &reduce_dims,
            reduce_rank,
            rep,
            &format!("stage_first + {STAGE_K}"),
        );
    }
    source.push_str("        }\n");

    for half_index in 0..2usize {
        source.push_str(
            "        {
",
        );
        for tile in (0..WARP_TILES).filter(|_| !direct) {
            source.push_str(&format!(
                "            float scratch{tile}[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
"
            ));
        }
        for step in 0..2usize {
            let k_base = format!("{} + quad * 2", half_index * 16 + step * 8);
            source.push_str(&format!(
                "            {{
                const unsigned int a_low = *(const unsigned int *)&weight_q[warp_feature * 16 + group][{k_base}];
                const unsigned int a_high = *(const unsigned int *)&weight_q[warp_feature * 16 + group + 8][{k_base}];
"
            ));
            if plain {
                source.push_str(&format!(
                    "                const unsigned int w_low_a = *(const unsigned int *)&weight_lo[warp_feature * 16 + group][{k_base}];
                const unsigned int w_low_b = *(const unsigned int *)&weight_lo[warp_feature * 16 + group + 8][{k_base}];
"
                ));
            }
            let low_activation = if single {
                String::new()
            } else {
                format!(
                    "                    mma_m16n8k8({accumulator}{{tile}}, a_low, a_high, *(const unsigned int *)&act_low[token_row][{k_base}]);\n"
                )
            };
            let low_weight = if plain {
                format!(
                    "                    mma_m16n8k8({accumulator}{{tile}}, w_low_a, w_low_b, *(const unsigned int *)&act_high[token_row][{k_base}]);\n"
                )
            } else {
                String::new()
            };
            let low_mma = format!("{low_activation}{low_weight}");
            for tile in 0..WARP_TILES {
                source.push_str(&format!(
                    "                if ({first} + warp_token * {WARP_TOKENS} + {} < {limit}) {{
                    const int token_row = warp_token * {WARP_TOKENS} + {} + group;
                    mma_m16n8k8({accumulator}{tile}, a_low, a_high, *(const unsigned int *)&act_high[token_row][{k_base}]);
{}                }}
",
                    tile * 8,
                    tile * 8,
                    low_mma.replace("{tile}", &tile.to_string())
                ));
            }
            source.push_str(
                "            }
",
            );
        }
        if !direct {
            source.push_str(&format!(
                "            const float scale_low = weight_scale[warp_feature * 16 + group][{half_index}];
            const float scale_high = weight_scale[warp_feature * 16 + group + 8][{half_index}];
"
            ));
        }
        if has_minimum {
            source.push_str(&format!(
                "            const float term_low = weight_term[warp_feature * 16 + group][{half_index}];
            const float term_high = weight_term[warp_feature * 16 + group + 8][{half_index}];
"
            ));
        }
        for tile in (0..WARP_TILES).filter(|_| !direct) {
            source.push_str(&format!(
                "            if ({first} + warp_token * {WARP_TOKENS} + {} < {limit}) {{
",
                tile * 8
            ));
            if has_minimum {
                source.push_str(&format!(
                    "                const int token_column = warp_token * {WARP_TOKENS} + {} + quad * 2;
                const float sum_a = act_sum[token_column][{half_index}];
                const float sum_b = act_sum[token_column + 1][{half_index}];
                acc{tile}[0] += scale_low * scratch{tile}[0] + term_low * sum_a;
                acc{tile}[1] += scale_low * scratch{tile}[1] + term_low * sum_b;
                acc{tile}[2] += scale_high * scratch{tile}[2] + term_high * sum_a;
                acc{tile}[3] += scale_high * scratch{tile}[3] + term_high * sum_b;
",
                    tile * 8
                ));
            } else {
                source.push_str(&format!(
                    "                acc{tile}[0] += scale_low * scratch{tile}[0];
                acc{tile}[1] += scale_low * scratch{tile}[1];
                acc{tile}[2] += scale_high * scratch{tile}[2];
                acc{tile}[3] += scale_high * scratch{tile}[3];
"
                ));
            }
            source.push_str(
                "            }
",
            );
        }
        source.push_str(
            "        }
",
        );
    }
    source.push_str(
        "        __syncthreads();
    }
",
    );

    source.push_str(
        "    float flat[32];
",
    );
    for tile in 0..WARP_TILES {
        for slot in 0..4usize {
            source.push_str(&format!(
                "    flat[{}] = acc{tile}[{slot}];
",
                tile * 4 + slot
            ));
        }
    }
    let local_token = "warp_token * 64 + tile * 8 + quad * 2 + (slot & 1)";
    let token_expr = if route.is_some() {
        format!(
            "(({local_token}) < tile_count ? (long long)tile_list[{local_token}] : token_total)"
        )
    } else {
        format!("token_first + {local_token}")
    };
    push_output_write(
        source,
        resolved,
        plan,
        element_type,
        "        const int tile = index >> 2;\n        const int slot = index & 3;\n",
        "feature_first + warp_feature * 16 + group + (slot >> 1) * 8",
        &token_expr,
    )
}

fn raw_copy(plan: &MmaGemm, target: &str) -> String {
    let (weight, bytes) = (plan.weight, bytes_per_element(&plan.codec));
    format!(
        "*(uint4 *){target} = *(const uint4 *)((const unsigned char *)in{weight} + element * {bytes});"
    )
}

fn push_weight_load(source: &mut String, plan: &MmaGemm, stage: &str) {
    let copy = raw_copy(plan, "&weight_next");
    source.push_str(&format!(
        "        weight_next = make_uint4(0u, 0u, 0u, 0u);
        if (feature_ok && {stage} + load_segment < u.reduction_total) {{
            long long element = weight_row + {stage} + load_segment;
            {copy}
        }}
"
    ));
}

fn indented(text: &str) -> String {
    text.lines()
        .map(|line| format!("            {line}\n"))
        .collect()
}

/// The statements that fill `weight_pairs` (and `weight_low_pairs` for a split weight) and set
/// `scale` and `term` for the segment at `element`, by the plan's staging.
fn weight_stage_text(resolved: &BoundOp, plan: &MmaGemm, element_type: &str) -> String {
    let weight = plan.weight;
    let dialect = Cuda {
        target: plan.target,
    };
    let buffer = format!("in{weight}");
    match plan.staging {
        Staging::Raw => format!(
            "{}            scale = 1.0f;\n",
            indented(&raw_copy(plan, "weight_pairs"))
        ),
        Staging::Levels => {
            let outputs = RunLevelOutputs {
                levels: "weight_levels",
                scale: "scale",
                term: "term",
            };
            let call = render::run_levels_call(
                &dialect,
                &plan.codec,
                &buffer,
                "element",
                RUN_NAME,
                SEGMENT,
                &outputs,
            );
            format!(
                "            {element_type} weight_levels[8];\n{}            #pragma unroll\n            for (int pair = 0; pair < 4; pair++) {{ weight_pairs[pair] = __halves2half2(__float2half_rn(weight_levels[2 * pair]), __float2half_rn(weight_levels[2 * pair + 1])); }}\n",
                indented(&call)
            )
        }
        Staging::Values => {
            let fill = if plan.plain_weight {
                format!(
                    "            #pragma unroll\n            for (int slot = 0; slot < 8; slot++) {{ weight_values[slot] = {buffer}[element + slot]; }}\n"
                )
            } else if matches!(plan.codec, Scalar(_)) {
                let quantized = resolved.operand_formats().collect::<Vec<_>>();
                let name = packed_accessor_name(&quantized, &plan.codec);
                let read = render::read(&dialect, &plan.codec, &buffer, "element + slot", &name);
                format!(
                    "            #pragma unroll\n            for (int slot = 0; slot < 8; slot++) {{ weight_values[slot] = {read}; }}\n"
                )
            } else {
                indented(&render::run_call(
                    &dialect,
                    &plan.codec,
                    &buffer,
                    "element",
                    RUN_NAME,
                    SEGMENT,
                    "weight_values",
                ))
            };
            format!(
                "            {element_type} weight_values[8];\n{fill}            scale = 1.0f;
            #pragma unroll
            for (int pair = 0; pair < 4; pair++) {{
                const __half high_a = __float2half_rn(weight_values[2 * pair]);
                const __half high_b = __float2half_rn(weight_values[2 * pair + 1]);
                weight_pairs[pair] = __halves2half2(high_a, high_b);
                weight_low_pairs[pair] = __halves2half2(__float2half_rn(weight_values[2 * pair] - __half2float(high_a)), __float2half_rn(weight_values[2 * pair + 1] - __half2float(high_b)));
            }}
"
            )
        }
    }
}

fn push_act_load(
    source: &mut String,
    plan: &MmaGemm,
    reduce_dims: &[u16],
    reduce_rank: usize,
    rep: usize,
    stage: &str,
) {
    let activation = plan.activation;
    source.push_str(&format!(
        "        #pragma unroll
        for (int slot = 0; slot < 8; slot++) {{ act_values{rep}[slot] = 0.0f; }}
        if (token_ok{rep} && {stage} + load_segment < u.reduction_total) {{
            long long reduce_rest = {stage} + load_segment;
            long long reduce_coord[{reduce_rank}];
            long long reduce_offset = 0;
"
    ));
    for (index, dim) in reduce_dims.iter().enumerate().rev() {
        source.push_str(&format!(
            "            reduce_coord[{index}] = reduce_rest % u.reduction_extents[{index}]; reduce_rest /= u.reduction_extents[{index}];
            reduce_offset += reduce_coord[{index}] * u.operand_strides[{activation}][{dim}];
"
        ));
    }
    let last = reduce_rank - 1;
    let inner = reduce_dims[last];
    source.push_str(&format!(
        "            const long long segment_index = token_offset{rep} + reduce_offset;
            if (u.operand_strides[{activation}][{inner}] == 1 && (u.reduction_extents[{last}] & 7) == 0 && (segment_index & 3) == 0) {{
                const float4 first = *(const float4 *)(in{activation} + segment_index);
                const float4 second = *(const float4 *)(in{activation} + segment_index + 4);
                act_values{rep}[0] = first.x; act_values{rep}[1] = first.y; act_values{rep}[2] = first.z; act_values{rep}[3] = first.w;
                act_values{rep}[4] = second.x; act_values{rep}[5] = second.y; act_values{rep}[6] = second.z; act_values{rep}[7] = second.w;
            }} else {{
            #pragma unroll
            for (int slot = 0; slot < 8; slot++) {{
                act_values{rep}[slot] = in{activation}[token_offset{rep} + reduce_offset];
                reduce_coord[{last}]++; reduce_offset += u.operand_strides[{activation}][{inner}];
"
    ));
    for index in (1..reduce_rank).rev() {
        source.push_str(&format!(
            "                if (reduce_coord[{index}] == u.reduction_extents[{index}]) {{ reduce_offset -= reduce_coord[{index}] * u.operand_strides[{activation}][{}]; reduce_coord[{index}] = 0; reduce_coord[{prev}]++; reduce_offset += u.operand_strides[{activation}][{}]; }}
",
            reduce_dims[index],
            reduce_dims[index - 1],
            prev = index - 1
        ));
    }
    source.push_str(
        "            }
            }
        }
",
    );
}

pub(super) fn push_tile_origin(
    source: &mut String,
    plan: &MmaGemm,
    feature_tile: usize,
    token_tile: usize,
) {
    source.push_str("    const int tid = (int)threadIdx.x;\n    const int warp = tid >> 5;\n");
    source.push_str("    const int lane = tid & 31;\n    const int group = lane >> 2;\n");
    source.push_str("    const int quad = lane & 3;\n    const int warp_feature = warp & 3;\n");
    source.push_str("    const int warp_token = warp >> 2;\n    long long feature_total = 1;\n");
    for &position in &plan.feature_positions {
        source.push_str(&format!(
            "    feature_total *= u.output_extents[{position}];\n"
        ));
    }
    source.push_str("    long long token_total = 1;\n");
    for &position in &plan.token_positions {
        source.push_str(&format!(
            "    token_total *= u.output_extents[{position}];\n"
        ));
    }
    source.push_str(&format!(
        "    const long long feature_tiles = (feature_total + {feature_tile} - 1) / {feature_tile};\n\
         \x20   const long long feature_first = ((long long)blockIdx.x % feature_tiles) * {feature_tile};\n\
         \x20   const long long token_first = ((long long)blockIdx.x / feature_tiles) * {token_tile};\n"
    ));
}

pub(super) fn push_output_write(
    source: &mut String,
    resolved: &BoundOp,
    plan: &MmaGemm,
    element_type: &str,
    index_setup: &str,
    feature_expr: &str,
    token_expr: &str,
) -> Result<(), EmitError> {
    let BoundOpKind::Reduce {
        output_axes,
        epilogue_body,
        epilogue_operands,
        ..
    } = &resolved.kind
    else {
        return Err(EmitError::RenderKindMismatch {
            node: resolved.node,
            expected: "keep::reduce fold",
            found: resolved.kind.name(),
        });
    };
    let output_rank = output_axes.len();
    source.push_str(&format!(
        "    #pragma unroll 1\n    for (int index = 0; index < 32; index++) {{\n{index_setup}\
         \x20       const long long feature = {feature_expr};\n\
         \x20       const long long token = {token_expr};\n\
         \x20       if (feature >= feature_total || token >= token_total) {{ continue; }}\n\
         \x20       long long output_coord[{output_rank}] = {{0}};\n\
         \x20       long long feature_rest = feature;\n\
         \x20       long long token_rest = token;\n"
    ));
    for &position in plan.feature_positions.iter().rev() {
        source.push_str(&format!(
            "        output_coord[{position}] = feature_rest % u.output_extents[{position}]; feature_rest /= u.output_extents[{position}];\n"
        ));
    }
    for &position in plan.token_positions.iter().rev() {
        source.push_str(&format!(
            "        output_coord[{position}] = token_rest % u.output_extents[{position}]; token_rest /= u.output_extents[{position}];\n"
        ));
    }
    source.push_str("        long long out_offset = u.out_base;\n");
    for (position, axis) in output_axes.iter().enumerate() {
        source.push_str(&format!(
            "        out_offset += output_coord[{position}] * u.out_strides[{axis}];\n"
        ));
    }
    push_reduce_epilogue_write(
        source,
        epilogue_body,
        epilogue_operands,
        output_rank,
        element_type,
        "        ",
        |dim| format!("output_coord[{dim}]"),
        "flat[index]",
        "out_offset",
    );
    source.push_str("    }\n");
    Ok(())
}
