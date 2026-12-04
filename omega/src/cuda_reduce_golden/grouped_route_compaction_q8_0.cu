#include <cuda_fp16.h>
#define PROXIMA_ALL_LANES 0xffffffffu











__device__ __forceinline__ void mma_m16n8k8(float *c, unsigned int a0, unsigned int a1, unsigned int b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ float mma_run_scale_scale(unsigned int code) {
    return (float)__ushort_as_half((unsigned short)code);
}

__device__ __forceinline__ float mma_run_scale(const unsigned char *block, unsigned int base, unsigned int index) {
    float scale = mma_run_scale_scale((((unsigned int)block[base + 0u + 0u] << 0u) | ((unsigned int)block[base + 0u + 1u] << 8u)));
    return scale;
}


__device__ __forceinline__ unsigned short mma_run_codes_0_0(const unsigned char *block, unsigned int base, unsigned int index) {
    unsigned int address = (16u + ((index % 32u) * 8u));
    return *(const unsigned short *)(block + (base + address / 8u + 0u));
}


__device__ __forceinline__ unsigned short mma_run_codes_0_1(const unsigned char *block, unsigned int base, unsigned int index) {
    unsigned int address = (16u + ((index % 32u) * 8u));
    return *(const unsigned short *)(block + (base + address / 8u + 2u));
}


__device__ __forceinline__ unsigned short mma_run_codes_0_2(const unsigned char *block, unsigned int base, unsigned int index) {
    unsigned int address = (16u + ((index % 32u) * 8u));
    return *(const unsigned short *)(block + (base + address / 8u + 4u));
}


__device__ __forceinline__ unsigned short mma_run_codes_0_3(const unsigned char *block, unsigned int base, unsigned int index) {
    unsigned int address = (16u + ((index % 32u) * 8u));
    return *(const unsigned short *)(block + (base + address / 8u + 6u));
}


__device__ __forceinline__ unsigned int mma_run_phase_0(const unsigned char *block, unsigned int base, unsigned int index) {
    unsigned int address = (16u + ((index % 32u) * 8u));
    return address % 8u;
}


__device__ __forceinline__ float mma_run_level_code(unsigned int code) {
    unsigned int mantissa = code & 0x7fu;
    return ((float)((int)mantissa - (int)(((code >> 7u) & 1u) << 7u))) * 1e0f;
}

__device__ __forceinline__ float mma_run_level(const unsigned char *block, unsigned int base, unsigned int index, unsigned short codes_0_0, unsigned short codes_0_1, unsigned short codes_0_2, unsigned short codes_0_3, unsigned int phase_0, unsigned int lane) {
    unsigned int lane_index = index + lane;
    unsigned int code_low_position = phase_0 + lane * 8u;
    unsigned int code_low_unit = code_low_position / 16u;
    unsigned int code_low_shift = code_low_position % 16u;
    unsigned int code_low = ((unsigned int)((code_low_unit == 0u ? codes_0_0 : (code_low_unit == 1u ? codes_0_1 : (code_low_unit == 2u ? codes_0_2 : codes_0_3))) >> code_low_shift) | (code_low_shift + 8u > 16u ? (unsigned int)(code_low_unit == 0u ? codes_0_1 : (code_low_unit == 1u ? codes_0_2 : codes_0_3)) << (16u - code_low_shift) : 0u)) & 0xffu;
    unsigned int code = code_low;
    float level = mma_run_level_code(code) * (1.0f) - (0.0f);
    return level;
}


struct Uniforms {
    long long output_total;
    long long reduction_total;
    long long output_extents[2];
    long long reduction_extents[1];
    long long operand_base[2];
    long long operand_strides[2][3];
    long long out_base;
    long long out_strides[3];
    long long gather_index_base[1];
    long long gather_index_strides[1][3];
    long long gather_element_stride[1];
    long long gather_extent[1];
};

extern "C" __global__ void __launch_bounds__(256, 2) omega_cuda_reduce_r3_ax0_1_n2_multiply_add_zero_g10_wide_cYf1bd9f1260701f3bf_gid64c8_lg1_grp1(
    const unsigned char* __restrict__ in0,
    const float* __restrict__ in1,
    const float* __restrict__ gather_idx0,
    float* __restrict__ out,
    const Uniforms* __restrict__ u_ptr,
    unsigned int* __restrict__ fault,
    const unsigned int* __restrict__ route_compaction
) {
    const Uniforms u = *u_ptr;
    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int quad = lane & 3;
    const int warp_feature = warp & 3;
    const int warp_token = warp >> 2;
    long long feature_total = 1;
    feature_total *= u.output_extents[1];
    long long token_total = 1;
    token_total *= u.output_extents[0];
    const long long feature_tiles = (feature_total + 64 - 1) / 64;
    const long long feature_first = ((long long)blockIdx.x % feature_tiles) * 64;
    const long long token_first = ((long long)blockIdx.x / feature_tiles) * 128;
    const long long experts = u.gather_extent[0];
    const long long list_base = 1ll + 2ll * experts;
    const long long tile_start_base = list_base + token_total;
    const long long tile_expert_base = tile_start_base + experts;
    if ((long long)route_compaction[0] != token_total) {
        if (tid == 0) { atomicMax(&fault[0], 4294967295u); }
        return;
    }
    const long long tile_index = token_first / 128;
    const long long last_expert = experts - 1;
    const long long tile_total = (long long)route_compaction[tile_start_base + last_expert] + ((long long)route_compaction[1ll + last_expert] + 128 - 1) / 128;
    if (tile_index >= tile_total) { return; }
    const long long grouped_expert = (long long)route_compaction[tile_expert_base + tile_index];
    const long long expert_tile = tile_index - (long long)route_compaction[tile_start_base + grouped_expert];
    const long long expert_rows = (long long)route_compaction[1ll + grouped_expert];
    const long long tile_count = min((long long)128, expert_rows - expert_tile * 128);
    const unsigned int *tile_list = route_compaction + list_base + route_compaction[1ll + experts + grouped_expert] + expert_tile * 128;
    const int load_row = tid >> 2;
    const int load_segment = (tid & 3) * 8;
    const long long load_feature = feature_first + load_row;
    const bool feature_ok = load_feature < feature_total;
    const long long load_token0 = 0 + load_row + 0;
    const bool token_ok0 = load_token0 < tile_count;
    long long token_offset0 = u.operand_base[1];
    if (token_ok0) {
        long long token_rest = (long long)tile_list[load_token0];
        token_offset0 += (token_rest % u.output_extents[0]) * u.operand_strides[1][0]; token_rest /= u.output_extents[0];
    }
    const long long load_token1 = 0 + load_row + 64;
    const bool token_ok1 = load_token1 < tile_count;
    long long token_offset1 = u.operand_base[1];
    if (token_ok1) {
        long long token_rest = (long long)tile_list[load_token1];
        token_offset1 += (token_rest % u.output_extents[0]) * u.operand_strides[1][0]; token_rest /= u.output_extents[0];
    }
    const long long weight_row = u.operand_base[0] + grouped_expert * u.gather_element_stride[0] + load_feature * u.reduction_total;
    __shared__ __align__(16) __half weight_q[64][40];
    __shared__ __align__(16) __half act_high[128][40];
    __shared__ __align__(16) __half act_low[128][40];
    __shared__ float weight_scale[64][2];
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc5[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc6[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc7[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float act_values0[8];
        #pragma unroll
        for (int slot = 0; slot < 8; slot++) { act_values0[slot] = 0.0f; }
        if (token_ok0 && 0 + load_segment < u.reduction_total) {
            long long reduce_rest = 0 + load_segment;
            long long reduce_coord[1];
            long long reduce_offset = 0;
            reduce_coord[0] = reduce_rest % u.reduction_extents[0]; reduce_rest /= u.reduction_extents[0];
            reduce_offset += reduce_coord[0] * u.operand_strides[1][2];
            const long long segment_index = token_offset0 + reduce_offset;
            if (u.operand_strides[1][2] == 1 && (u.reduction_extents[0] & 7) == 0 && (segment_index & 3) == 0) {
                const float4 first = *(const float4 *)(in1 + segment_index);
                const float4 second = *(const float4 *)(in1 + segment_index + 4);
                act_values0[0] = first.x; act_values0[1] = first.y; act_values0[2] = first.z; act_values0[3] = first.w;
                act_values0[4] = second.x; act_values0[5] = second.y; act_values0[6] = second.z; act_values0[7] = second.w;
            } else {
            #pragma unroll
            for (int slot = 0; slot < 8; slot++) {
                act_values0[slot] = in1[token_offset0 + reduce_offset];
                reduce_coord[0]++; reduce_offset += u.operand_strides[1][2];
            }
            }
        }
    float act_values1[8];
        #pragma unroll
        for (int slot = 0; slot < 8; slot++) { act_values1[slot] = 0.0f; }
        if (token_ok1 && 0 + load_segment < u.reduction_total) {
            long long reduce_rest = 0 + load_segment;
            long long reduce_coord[1];
            long long reduce_offset = 0;
            reduce_coord[0] = reduce_rest % u.reduction_extents[0]; reduce_rest /= u.reduction_extents[0];
            reduce_offset += reduce_coord[0] * u.operand_strides[1][2];
            const long long segment_index = token_offset1 + reduce_offset;
            if (u.operand_strides[1][2] == 1 && (u.reduction_extents[0] & 7) == 0 && (segment_index & 3) == 0) {
                const float4 first = *(const float4 *)(in1 + segment_index);
                const float4 second = *(const float4 *)(in1 + segment_index + 4);
                act_values1[0] = first.x; act_values1[1] = first.y; act_values1[2] = first.z; act_values1[3] = first.w;
                act_values1[4] = second.x; act_values1[5] = second.y; act_values1[6] = second.z; act_values1[7] = second.w;
            } else {
            #pragma unroll
            for (int slot = 0; slot < 8; slot++) {
                act_values1[slot] = in1[token_offset1 + reduce_offset];
                reduce_coord[0]++; reduce_offset += u.operand_strides[1][2];
            }
            }
        }
    for (long long stage_first = 0; stage_first < u.reduction_total; stage_first += 32) {
        float scale = 0.0f, term = 0.0f;
        __align__(16) __half2 weight_pairs[4];
        #pragma unroll
        for (int pair = 0; pair < 4; pair++) { weight_pairs[pair] = __float2half2_rn(0.0f); }
        if (feature_ok && stage_first + load_segment < u.reduction_total) {
            long long element = weight_row + stage_first + load_segment;
            float weight_levels[8];
            {
            unsigned int run_base = (unsigned int)(((element) / 32u) * 34u);
            unsigned int run_index = (unsigned int)((element) % 32u);
            unsigned short run_codes_0_0 = mma_run_codes_0_0(in0, run_base, run_index);
            unsigned short run_codes_0_1 = mma_run_codes_0_1(in0, run_base, run_index);
            unsigned short run_codes_0_2 = mma_run_codes_0_2(in0, run_base, run_index);
            unsigned short run_codes_0_3 = mma_run_codes_0_3(in0, run_base, run_index);
            unsigned int run_phase_0 = mma_run_phase_0(in0, run_base, run_index);
            float run_scale = mma_run_scale(in0, run_base, run_index);
            weight_levels[0] = mma_run_level(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_codes_0_2, run_codes_0_3, run_phase_0, 0u);
            weight_levels[1] = mma_run_level(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_codes_0_2, run_codes_0_3, run_phase_0, 1u);
            weight_levels[2] = mma_run_level(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_codes_0_2, run_codes_0_3, run_phase_0, 2u);
            weight_levels[3] = mma_run_level(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_codes_0_2, run_codes_0_3, run_phase_0, 3u);
            weight_levels[4] = mma_run_level(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_codes_0_2, run_codes_0_3, run_phase_0, 4u);
            weight_levels[5] = mma_run_level(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_codes_0_2, run_codes_0_3, run_phase_0, 5u);
            weight_levels[6] = mma_run_level(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_codes_0_2, run_codes_0_3, run_phase_0, 6u);
            weight_levels[7] = mma_run_level(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_codes_0_2, run_codes_0_3, run_phase_0, 7u);
            scale = run_scale;
            }
            #pragma unroll
            for (int pair = 0; pair < 4; pair++) { weight_pairs[pair] = __halves2half2(__float2half_rn(weight_levels[2 * pair]), __float2half_rn(weight_levels[2 * pair + 1])); }
        }
        *(uint4 *)&weight_q[load_row][load_segment] = *(const uint4 *)weight_pairs;
        if ((load_segment & 15) == 0) {
            weight_scale[load_row][load_segment >> 4] = scale;
        }
        {
        __align__(16) __half2 high_pairs[4];
        __align__(16) __half2 low_pairs[4];
        #pragma unroll
        for (int pair = 0; pair < 4; pair++) {
            __half high_a = __float2half_rn(act_values0[2 * pair]);
            __half high_b = __float2half_rn(act_values0[2 * pair + 1]);
            high_pairs[pair] = __halves2half2(high_a, high_b);
            low_pairs[pair] = __halves2half2(__float2half_rn(act_values0[2 * pair] - __half2float(high_a)), __float2half_rn(act_values0[2 * pair + 1] - __half2float(high_b)));
        }
        *(uint4 *)&act_high[load_row + 0][load_segment] = *(const uint4 *)high_pairs;
        *(uint4 *)&act_low[load_row + 0][load_segment] = *(const uint4 *)low_pairs;
        }
        {
        __align__(16) __half2 high_pairs[4];
        __align__(16) __half2 low_pairs[4];
        #pragma unroll
        for (int pair = 0; pair < 4; pair++) {
            __half high_a = __float2half_rn(act_values1[2 * pair]);
            __half high_b = __float2half_rn(act_values1[2 * pair + 1]);
            high_pairs[pair] = __halves2half2(high_a, high_b);
            low_pairs[pair] = __halves2half2(__float2half_rn(act_values1[2 * pair] - __half2float(high_a)), __float2half_rn(act_values1[2 * pair + 1] - __half2float(high_b)));
        }
        *(uint4 *)&act_high[load_row + 64][load_segment] = *(const uint4 *)high_pairs;
        *(uint4 *)&act_low[load_row + 64][load_segment] = *(const uint4 *)low_pairs;
        }
        __syncthreads();
        if (stage_first + 32 < u.reduction_total) {
        #pragma unroll
        for (int slot = 0; slot < 8; slot++) { act_values0[slot] = 0.0f; }
        if (token_ok0 && stage_first + 32 + load_segment < u.reduction_total) {
            long long reduce_rest = stage_first + 32 + load_segment;
            long long reduce_coord[1];
            long long reduce_offset = 0;
            reduce_coord[0] = reduce_rest % u.reduction_extents[0]; reduce_rest /= u.reduction_extents[0];
            reduce_offset += reduce_coord[0] * u.operand_strides[1][2];
            const long long segment_index = token_offset0 + reduce_offset;
            if (u.operand_strides[1][2] == 1 && (u.reduction_extents[0] & 7) == 0 && (segment_index & 3) == 0) {
                const float4 first = *(const float4 *)(in1 + segment_index);
                const float4 second = *(const float4 *)(in1 + segment_index + 4);
                act_values0[0] = first.x; act_values0[1] = first.y; act_values0[2] = first.z; act_values0[3] = first.w;
                act_values0[4] = second.x; act_values0[5] = second.y; act_values0[6] = second.z; act_values0[7] = second.w;
            } else {
            #pragma unroll
            for (int slot = 0; slot < 8; slot++) {
                act_values0[slot] = in1[token_offset0 + reduce_offset];
                reduce_coord[0]++; reduce_offset += u.operand_strides[1][2];
            }
            }
        }
        #pragma unroll
        for (int slot = 0; slot < 8; slot++) { act_values1[slot] = 0.0f; }
        if (token_ok1 && stage_first + 32 + load_segment < u.reduction_total) {
            long long reduce_rest = stage_first + 32 + load_segment;
            long long reduce_coord[1];
            long long reduce_offset = 0;
            reduce_coord[0] = reduce_rest % u.reduction_extents[0]; reduce_rest /= u.reduction_extents[0];
            reduce_offset += reduce_coord[0] * u.operand_strides[1][2];
            const long long segment_index = token_offset1 + reduce_offset;
            if (u.operand_strides[1][2] == 1 && (u.reduction_extents[0] & 7) == 0 && (segment_index & 3) == 0) {
                const float4 first = *(const float4 *)(in1 + segment_index);
                const float4 second = *(const float4 *)(in1 + segment_index + 4);
                act_values1[0] = first.x; act_values1[1] = first.y; act_values1[2] = first.z; act_values1[3] = first.w;
                act_values1[4] = second.x; act_values1[5] = second.y; act_values1[6] = second.z; act_values1[7] = second.w;
            } else {
            #pragma unroll
            for (int slot = 0; slot < 8; slot++) {
                act_values1[slot] = in1[token_offset1 + reduce_offset];
                reduce_coord[0]++; reduce_offset += u.operand_strides[1][2];
            }
            }
        }
        }
        {
            float scratch0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float scratch1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float scratch2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float scratch3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float scratch4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float scratch5[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float scratch6[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float scratch7[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            {
                const unsigned int a_low = *(const unsigned int *)&weight_q[warp_feature * 16 + group][0 + quad * 2];
                const unsigned int a_high = *(const unsigned int *)&weight_q[warp_feature * 16 + group + 8][0 + quad * 2];
                if (0 + warp_token * 64 + 0 < tile_count) {
                    const int token_row = warp_token * 64 + 0 + group;
                    mma_m16n8k8(scratch0, a_low, a_high, *(const unsigned int *)&act_high[token_row][0 + quad * 2]);
                    mma_m16n8k8(scratch0, a_low, a_high, *(const unsigned int *)&act_low[token_row][0 + quad * 2]);
                }
                if (0 + warp_token * 64 + 8 < tile_count) {
                    const int token_row = warp_token * 64 + 8 + group;
                    mma_m16n8k8(scratch1, a_low, a_high, *(const unsigned int *)&act_high[token_row][0 + quad * 2]);
                    mma_m16n8k8(scratch1, a_low, a_high, *(const unsigned int *)&act_low[token_row][0 + quad * 2]);
                }
                if (0 + warp_token * 64 + 16 < tile_count) {
                    const int token_row = warp_token * 64 + 16 + group;
                    mma_m16n8k8(scratch2, a_low, a_high, *(const unsigned int *)&act_high[token_row][0 + quad * 2]);
                    mma_m16n8k8(scratch2, a_low, a_high, *(const unsigned int *)&act_low[token_row][0 + quad * 2]);
                }
                if (0 + warp_token * 64 + 24 < tile_count) {
                    const int token_row = warp_token * 64 + 24 + group;
                    mma_m16n8k8(scratch3, a_low, a_high, *(const unsigned int *)&act_high[token_row][0 + quad * 2]);
                    mma_m16n8k8(scratch3, a_low, a_high, *(const unsigned int *)&act_low[token_row][0 + quad * 2]);
                }
                if (0 + warp_token * 64 + 32 < tile_count) {
                    const int token_row = warp_token * 64 + 32 + group;
                    mma_m16n8k8(scratch4, a_low, a_high, *(const unsigned int *)&act_high[token_row][0 + quad * 2]);
                    mma_m16n8k8(scratch4, a_low, a_high, *(const unsigned int *)&act_low[token_row][0 + quad * 2]);
                }
                if (0 + warp_token * 64 + 40 < tile_count) {
                    const int token_row = warp_token * 64 + 40 + group;
                    mma_m16n8k8(scratch5, a_low, a_high, *(const unsigned int *)&act_high[token_row][0 + quad * 2]);
                    mma_m16n8k8(scratch5, a_low, a_high, *(const unsigned int *)&act_low[token_row][0 + quad * 2]);
                }
                if (0 + warp_token * 64 + 48 < tile_count) {
                    const int token_row = warp_token * 64 + 48 + group;
                    mma_m16n8k8(scratch6, a_low, a_high, *(const unsigned int *)&act_high[token_row][0 + quad * 2]);
                    mma_m16n8k8(scratch6, a_low, a_high, *(const unsigned int *)&act_low[token_row][0 + quad * 2]);
                }
                if (0 + warp_token * 64 + 56 < tile_count) {
                    const int token_row = warp_token * 64 + 56 + group;
                    mma_m16n8k8(scratch7, a_low, a_high, *(const unsigned int *)&act_high[token_row][0 + quad * 2]);
                    mma_m16n8k8(scratch7, a_low, a_high, *(const unsigned int *)&act_low[token_row][0 + quad * 2]);
                }
            }
            {
                const unsigned int a_low = *(const unsigned int *)&weight_q[warp_feature * 16 + group][8 + quad * 2];
                const unsigned int a_high = *(const unsigned int *)&weight_q[warp_feature * 16 + group + 8][8 + quad * 2];
                if (0 + warp_token * 64 + 0 < tile_count) {
                    const int token_row = warp_token * 64 + 0 + group;
                    mma_m16n8k8(scratch0, a_low, a_high, *(const unsigned int *)&act_high[token_row][8 + quad * 2]);
                    mma_m16n8k8(scratch0, a_low, a_high, *(const unsigned int *)&act_low[token_row][8 + quad * 2]);
                }
                if (0 + warp_token * 64 + 8 < tile_count) {
                    const int token_row = warp_token * 64 + 8 + group;
                    mma_m16n8k8(scratch1, a_low, a_high, *(const unsigned int *)&act_high[token_row][8 + quad * 2]);
                    mma_m16n8k8(scratch1, a_low, a_high, *(const unsigned int *)&act_low[token_row][8 + quad * 2]);
                }
                if (0 + warp_token * 64 + 16 < tile_count) {
                    const int token_row = warp_token * 64 + 16 + group;
                    mma_m16n8k8(scratch2, a_low, a_high, *(const unsigned int *)&act_high[token_row][8 + quad * 2]);
                    mma_m16n8k8(scratch2, a_low, a_high, *(const unsigned int *)&act_low[token_row][8 + quad * 2]);
                }
                if (0 + warp_token * 64 + 24 < tile_count) {
                    const int token_row = warp_token * 64 + 24 + group;
                    mma_m16n8k8(scratch3, a_low, a_high, *(const unsigned int *)&act_high[token_row][8 + quad * 2]);
                    mma_m16n8k8(scratch3, a_low, a_high, *(const unsigned int *)&act_low[token_row][8 + quad * 2]);
                }
                if (0 + warp_token * 64 + 32 < tile_count) {
                    const int token_row = warp_token * 64 + 32 + group;
                    mma_m16n8k8(scratch4, a_low, a_high, *(const unsigned int *)&act_high[token_row][8 + quad * 2]);
                    mma_m16n8k8(scratch4, a_low, a_high, *(const unsigned int *)&act_low[token_row][8 + quad * 2]);
                }
                if (0 + warp_token * 64 + 40 < tile_count) {
                    const int token_row = warp_token * 64 + 40 + group;
                    mma_m16n8k8(scratch5, a_low, a_high, *(const unsigned int *)&act_high[token_row][8 + quad * 2]);
                    mma_m16n8k8(scratch5, a_low, a_high, *(const unsigned int *)&act_low[token_row][8 + quad * 2]);
                }
                if (0 + warp_token * 64 + 48 < tile_count) {
                    const int token_row = warp_token * 64 + 48 + group;
                    mma_m16n8k8(scratch6, a_low, a_high, *(const unsigned int *)&act_high[token_row][8 + quad * 2]);
                    mma_m16n8k8(scratch6, a_low, a_high, *(const unsigned int *)&act_low[token_row][8 + quad * 2]);
                }
                if (0 + warp_token * 64 + 56 < tile_count) {
                    const int token_row = warp_token * 64 + 56 + group;
                    mma_m16n8k8(scratch7, a_low, a_high, *(const unsigned int *)&act_high[token_row][8 + quad * 2]);
                    mma_m16n8k8(scratch7, a_low, a_high, *(const unsigned int *)&act_low[token_row][8 + quad * 2]);
                }
            }
            const float scale_low = weight_scale[warp_feature * 16 + group][0];
            const float scale_high = weight_scale[warp_feature * 16 + group + 8][0];
            if (0 + warp_token * 64 + 0 < tile_count) {
                acc0[0] += scale_low * scratch0[0];
                acc0[1] += scale_low * scratch0[1];
                acc0[2] += scale_high * scratch0[2];
                acc0[3] += scale_high * scratch0[3];
            }
            if (0 + warp_token * 64 + 8 < tile_count) {
                acc1[0] += scale_low * scratch1[0];
                acc1[1] += scale_low * scratch1[1];
                acc1[2] += scale_high * scratch1[2];
                acc1[3] += scale_high * scratch1[3];
            }
            if (0 + warp_token * 64 + 16 < tile_count) {
                acc2[0] += scale_low * scratch2[0];
                acc2[1] += scale_low * scratch2[1];
                acc2[2] += scale_high * scratch2[2];
                acc2[3] += scale_high * scratch2[3];
            }
            if (0 + warp_token * 64 + 24 < tile_count) {
                acc3[0] += scale_low * scratch3[0];
                acc3[1] += scale_low * scratch3[1];
                acc3[2] += scale_high * scratch3[2];
                acc3[3] += scale_high * scratch3[3];
            }
            if (0 + warp_token * 64 + 32 < tile_count) {
                acc4[0] += scale_low * scratch4[0];
                acc4[1] += scale_low * scratch4[1];
                acc4[2] += scale_high * scratch4[2];
                acc4[3] += scale_high * scratch4[3];
            }
            if (0 + warp_token * 64 + 40 < tile_count) {
                acc5[0] += scale_low * scratch5[0];
                acc5[1] += scale_low * scratch5[1];
                acc5[2] += scale_high * scratch5[2];
                acc5[3] += scale_high * scratch5[3];
            }
            if (0 + warp_token * 64 + 48 < tile_count) {
                acc6[0] += scale_low * scratch6[0];
                acc6[1] += scale_low * scratch6[1];
                acc6[2] += scale_high * scratch6[2];
                acc6[3] += scale_high * scratch6[3];
            }
            if (0 + warp_token * 64 + 56 < tile_count) {
                acc7[0] += scale_low * scratch7[0];
                acc7[1] += scale_low * scratch7[1];
                acc7[2] += scale_high * scratch7[2];
                acc7[3] += scale_high * scratch7[3];
            }
        }
        {
            float scratch0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float scratch1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float scratch2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float scratch3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float scratch4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float scratch5[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float scratch6[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float scratch7[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            {
                const unsigned int a_low = *(const unsigned int *)&weight_q[warp_feature * 16 + group][16 + quad * 2];
                const unsigned int a_high = *(const unsigned int *)&weight_q[warp_feature * 16 + group + 8][16 + quad * 2];
                if (0 + warp_token * 64 + 0 < tile_count) {
                    const int token_row = warp_token * 64 + 0 + group;
                    mma_m16n8k8(scratch0, a_low, a_high, *(const unsigned int *)&act_high[token_row][16 + quad * 2]);
                    mma_m16n8k8(scratch0, a_low, a_high, *(const unsigned int *)&act_low[token_row][16 + quad * 2]);
                }
                if (0 + warp_token * 64 + 8 < tile_count) {
                    const int token_row = warp_token * 64 + 8 + group;
                    mma_m16n8k8(scratch1, a_low, a_high, *(const unsigned int *)&act_high[token_row][16 + quad * 2]);
                    mma_m16n8k8(scratch1, a_low, a_high, *(const unsigned int *)&act_low[token_row][16 + quad * 2]);
                }
                if (0 + warp_token * 64 + 16 < tile_count) {
                    const int token_row = warp_token * 64 + 16 + group;
                    mma_m16n8k8(scratch2, a_low, a_high, *(const unsigned int *)&act_high[token_row][16 + quad * 2]);
                    mma_m16n8k8(scratch2, a_low, a_high, *(const unsigned int *)&act_low[token_row][16 + quad * 2]);
                }
                if (0 + warp_token * 64 + 24 < tile_count) {
                    const int token_row = warp_token * 64 + 24 + group;
                    mma_m16n8k8(scratch3, a_low, a_high, *(const unsigned int *)&act_high[token_row][16 + quad * 2]);
                    mma_m16n8k8(scratch3, a_low, a_high, *(const unsigned int *)&act_low[token_row][16 + quad * 2]);
                }
                if (0 + warp_token * 64 + 32 < tile_count) {
                    const int token_row = warp_token * 64 + 32 + group;
                    mma_m16n8k8(scratch4, a_low, a_high, *(const unsigned int *)&act_high[token_row][16 + quad * 2]);
                    mma_m16n8k8(scratch4, a_low, a_high, *(const unsigned int *)&act_low[token_row][16 + quad * 2]);
                }
                if (0 + warp_token * 64 + 40 < tile_count) {
                    const int token_row = warp_token * 64 + 40 + group;
                    mma_m16n8k8(scratch5, a_low, a_high, *(const unsigned int *)&act_high[token_row][16 + quad * 2]);
                    mma_m16n8k8(scratch5, a_low, a_high, *(const unsigned int *)&act_low[token_row][16 + quad * 2]);
                }
                if (0 + warp_token * 64 + 48 < tile_count) {
                    const int token_row = warp_token * 64 + 48 + group;
                    mma_m16n8k8(scratch6, a_low, a_high, *(const unsigned int *)&act_high[token_row][16 + quad * 2]);
                    mma_m16n8k8(scratch6, a_low, a_high, *(const unsigned int *)&act_low[token_row][16 + quad * 2]);
                }
                if (0 + warp_token * 64 + 56 < tile_count) {
                    const int token_row = warp_token * 64 + 56 + group;
                    mma_m16n8k8(scratch7, a_low, a_high, *(const unsigned int *)&act_high[token_row][16 + quad * 2]);
                    mma_m16n8k8(scratch7, a_low, a_high, *(const unsigned int *)&act_low[token_row][16 + quad * 2]);
                }
            }
            {
                const unsigned int a_low = *(const unsigned int *)&weight_q[warp_feature * 16 + group][24 + quad * 2];
                const unsigned int a_high = *(const unsigned int *)&weight_q[warp_feature * 16 + group + 8][24 + quad * 2];
                if (0 + warp_token * 64 + 0 < tile_count) {
                    const int token_row = warp_token * 64 + 0 + group;
                    mma_m16n8k8(scratch0, a_low, a_high, *(const unsigned int *)&act_high[token_row][24 + quad * 2]);
                    mma_m16n8k8(scratch0, a_low, a_high, *(const unsigned int *)&act_low[token_row][24 + quad * 2]);
                }
                if (0 + warp_token * 64 + 8 < tile_count) {
                    const int token_row = warp_token * 64 + 8 + group;
                    mma_m16n8k8(scratch1, a_low, a_high, *(const unsigned int *)&act_high[token_row][24 + quad * 2]);
                    mma_m16n8k8(scratch1, a_low, a_high, *(const unsigned int *)&act_low[token_row][24 + quad * 2]);
                }
                if (0 + warp_token * 64 + 16 < tile_count) {
                    const int token_row = warp_token * 64 + 16 + group;
                    mma_m16n8k8(scratch2, a_low, a_high, *(const unsigned int *)&act_high[token_row][24 + quad * 2]);
                    mma_m16n8k8(scratch2, a_low, a_high, *(const unsigned int *)&act_low[token_row][24 + quad * 2]);
                }
                if (0 + warp_token * 64 + 24 < tile_count) {
                    const int token_row = warp_token * 64 + 24 + group;
                    mma_m16n8k8(scratch3, a_low, a_high, *(const unsigned int *)&act_high[token_row][24 + quad * 2]);
                    mma_m16n8k8(scratch3, a_low, a_high, *(const unsigned int *)&act_low[token_row][24 + quad * 2]);
                }
                if (0 + warp_token * 64 + 32 < tile_count) {
                    const int token_row = warp_token * 64 + 32 + group;
                    mma_m16n8k8(scratch4, a_low, a_high, *(const unsigned int *)&act_high[token_row][24 + quad * 2]);
                    mma_m16n8k8(scratch4, a_low, a_high, *(const unsigned int *)&act_low[token_row][24 + quad * 2]);
                }
                if (0 + warp_token * 64 + 40 < tile_count) {
                    const int token_row = warp_token * 64 + 40 + group;
                    mma_m16n8k8(scratch5, a_low, a_high, *(const unsigned int *)&act_high[token_row][24 + quad * 2]);
                    mma_m16n8k8(scratch5, a_low, a_high, *(const unsigned int *)&act_low[token_row][24 + quad * 2]);
                }
                if (0 + warp_token * 64 + 48 < tile_count) {
                    const int token_row = warp_token * 64 + 48 + group;
                    mma_m16n8k8(scratch6, a_low, a_high, *(const unsigned int *)&act_high[token_row][24 + quad * 2]);
                    mma_m16n8k8(scratch6, a_low, a_high, *(const unsigned int *)&act_low[token_row][24 + quad * 2]);
                }
                if (0 + warp_token * 64 + 56 < tile_count) {
                    const int token_row = warp_token * 64 + 56 + group;
                    mma_m16n8k8(scratch7, a_low, a_high, *(const unsigned int *)&act_high[token_row][24 + quad * 2]);
                    mma_m16n8k8(scratch7, a_low, a_high, *(const unsigned int *)&act_low[token_row][24 + quad * 2]);
                }
            }
            const float scale_low = weight_scale[warp_feature * 16 + group][1];
            const float scale_high = weight_scale[warp_feature * 16 + group + 8][1];
            if (0 + warp_token * 64 + 0 < tile_count) {
                acc0[0] += scale_low * scratch0[0];
                acc0[1] += scale_low * scratch0[1];
                acc0[2] += scale_high * scratch0[2];
                acc0[3] += scale_high * scratch0[3];
            }
            if (0 + warp_token * 64 + 8 < tile_count) {
                acc1[0] += scale_low * scratch1[0];
                acc1[1] += scale_low * scratch1[1];
                acc1[2] += scale_high * scratch1[2];
                acc1[3] += scale_high * scratch1[3];
            }
            if (0 + warp_token * 64 + 16 < tile_count) {
                acc2[0] += scale_low * scratch2[0];
                acc2[1] += scale_low * scratch2[1];
                acc2[2] += scale_high * scratch2[2];
                acc2[3] += scale_high * scratch2[3];
            }
            if (0 + warp_token * 64 + 24 < tile_count) {
                acc3[0] += scale_low * scratch3[0];
                acc3[1] += scale_low * scratch3[1];
                acc3[2] += scale_high * scratch3[2];
                acc3[3] += scale_high * scratch3[3];
            }
            if (0 + warp_token * 64 + 32 < tile_count) {
                acc4[0] += scale_low * scratch4[0];
                acc4[1] += scale_low * scratch4[1];
                acc4[2] += scale_high * scratch4[2];
                acc4[3] += scale_high * scratch4[3];
            }
            if (0 + warp_token * 64 + 40 < tile_count) {
                acc5[0] += scale_low * scratch5[0];
                acc5[1] += scale_low * scratch5[1];
                acc5[2] += scale_high * scratch5[2];
                acc5[3] += scale_high * scratch5[3];
            }
            if (0 + warp_token * 64 + 48 < tile_count) {
                acc6[0] += scale_low * scratch6[0];
                acc6[1] += scale_low * scratch6[1];
                acc6[2] += scale_high * scratch6[2];
                acc6[3] += scale_high * scratch6[3];
            }
            if (0 + warp_token * 64 + 56 < tile_count) {
                acc7[0] += scale_low * scratch7[0];
                acc7[1] += scale_low * scratch7[1];
                acc7[2] += scale_high * scratch7[2];
                acc7[3] += scale_high * scratch7[3];
            }
        }
        __syncthreads();
    }
    float flat[32];
    flat[0] = acc0[0];
    flat[1] = acc0[1];
    flat[2] = acc0[2];
    flat[3] = acc0[3];
    flat[4] = acc1[0];
    flat[5] = acc1[1];
    flat[6] = acc1[2];
    flat[7] = acc1[3];
    flat[8] = acc2[0];
    flat[9] = acc2[1];
    flat[10] = acc2[2];
    flat[11] = acc2[3];
    flat[12] = acc3[0];
    flat[13] = acc3[1];
    flat[14] = acc3[2];
    flat[15] = acc3[3];
    flat[16] = acc4[0];
    flat[17] = acc4[1];
    flat[18] = acc4[2];
    flat[19] = acc4[3];
    flat[20] = acc5[0];
    flat[21] = acc5[1];
    flat[22] = acc5[2];
    flat[23] = acc5[3];
    flat[24] = acc6[0];
    flat[25] = acc6[1];
    flat[26] = acc6[2];
    flat[27] = acc6[3];
    flat[28] = acc7[0];
    flat[29] = acc7[1];
    flat[30] = acc7[2];
    flat[31] = acc7[3];
    #pragma unroll 1
    for (int index = 0; index < 32; index++) {
        const int tile = index >> 2;
        const int slot = index & 3;
        const long long feature = feature_first + warp_feature * 16 + group + (slot >> 1) * 8;
        const long long token = ((warp_token * 64 + tile * 8 + quad * 2 + (slot & 1)) < tile_count ? (long long)tile_list[warp_token * 64 + tile * 8 + quad * 2 + (slot & 1)] : token_total);
        if (feature >= feature_total || token >= token_total) { continue; }
        long long output_coord[2] = {0};
        long long feature_rest = feature;
        long long token_rest = token;
        output_coord[1] = feature_rest % u.output_extents[1]; feature_rest /= u.output_extents[1];
        output_coord[0] = token_rest % u.output_extents[0]; token_rest /= u.output_extents[0];
        long long out_offset = u.out_base;
        out_offset += output_coord[0] * u.out_strides[0];
        out_offset += output_coord[1] * u.out_strides[1];
        out[out_offset] = flat[index];
    }
}

extern "C" __global__ void omega_cuda_reduce_r3_ax0_1_n2_multiply_add_zero_g10_wide_cYf1bd9f1260701f3bf_gid64c8_lg1_grp1_route_prepass(
    const float* __restrict__ gather_idx0,
    const Uniforms* __restrict__ u_ptr,
    unsigned int* __restrict__ fault,
    unsigned int* __restrict__ route_compaction
) {
    const Uniforms u = *u_ptr;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warps = (int)(blockDim.x >> 5);
    long long tokens = 1;
    tokens *= u.output_extents[0];
    const long long experts = u.gather_extent[0];
    const long long list_base = 1ll + 2ll * experts;
    const long long tile_start_base = list_base + tokens;
    const long long tile_expert_base = tile_start_base + experts;
    for (long long expert = warp; expert < experts; expert += warps) {
        unsigned int tally = 0u;
        for (long long base = 0; base < tokens; base += 32) {
            const long long entry = base + lane;
            const bool live = entry < tokens;
            long long rest = entry;
            long long gather_off = u.gather_index_base[0];
            gather_off += (rest % u.output_extents[0]) * u.gather_index_strides[0][0]; rest /= u.output_extents[0];
            long long fetched0 = live ? (long long)gather_idx0[gather_off] : -1ll;
            if (expert == 0 && live) {
                if (fetched0 < 0 || fetched0 >= u.gather_extent[0]) {
                    atomicExch(&fault[0], (unsigned int)fetched0);
                }
            }
            fetched0 = live ? max((long long)0, min(fetched0, u.gather_extent[0] - 1)) : -1ll;
            tally += __popc(__ballot_sync(PROXIMA_ALL_LANES, fetched0 == expert));
        }
        if (lane == 0) { route_compaction[1ll + expert] = tally; }
    }
    __syncthreads();
    if (tid == 0) {
        unsigned int running = 0u;
        unsigned int tile_running = 0u;
        for (long long expert = 0; expert < experts; ++expert) {
            const unsigned int rows = route_compaction[1ll + expert];
            const unsigned int expert_tiles = (rows + 128u - 1u) / 128u;
            route_compaction[1ll + experts + expert] = running;
            route_compaction[tile_start_base + expert] = tile_running;
            for (unsigned int tile = 0u; tile < expert_tiles; ++tile) { route_compaction[tile_expert_base + tile_running + tile] = (unsigned int)expert; }
            tile_running += expert_tiles;
            running += rows;
        }
        route_compaction[0] = running;
    }
    __syncthreads();
    for (long long expert = warp; expert < experts; expert += warps) {
        unsigned int placed = 0u;
        const unsigned int offset = route_compaction[1ll + experts + expert];
        for (long long base = 0; base < tokens; base += 32) {
            const long long entry = base + lane;
            const bool live = entry < tokens;
            long long rest = entry;
            long long gather_off = u.gather_index_base[0];
            gather_off += (rest % u.output_extents[0]) * u.gather_index_strides[0][0]; rest /= u.output_extents[0];
            long long fetched0 = live ? (long long)gather_idx0[gather_off] : -1ll;
            fetched0 = live ? max((long long)0, min(fetched0, u.gather_extent[0] - 1)) : -1ll;
            const bool hit = fetched0 == expert;
            const unsigned int votes = __ballot_sync(PROXIMA_ALL_LANES, hit);
            if (hit) { route_compaction[list_base + offset + placed + __popc(votes & ((1u << lane) - 1u))] = (unsigned int)entry; }
            placed += __popc(votes);
        }
    }
}
