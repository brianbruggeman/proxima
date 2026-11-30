#include <cuda_fp16.h>
#define PROXIMA_ALL_LANES 0xffffffffu


__device__ __forceinline__ float packed_element_0_code(unsigned int code) {
    unsigned int mantissa = code & 0x3u;
    return ((float)mantissa) * 1e0f;
}

__device__ __forceinline__ float packed_element_0_scale(unsigned int code) {
    return (float)__ushort_as_half((unsigned short)code);
}

__device__ __forceinline__ float packed_element_0_sub_scale(unsigned int code) {
    unsigned int mantissa = code & 0xfu;
    return ((float)mantissa) * 1e0f;
}

__device__ __forceinline__ float packed_element_0_minimum(unsigned int code) {
    return (float)__ushort_as_half((unsigned short)code);
}

__device__ __forceinline__ float packed_element_0_sub_min(unsigned int code) {
    unsigned int mantissa = code & 0xfu;
    return ((float)mantissa) * 1e0f;
}

__device__ __forceinline__ float packed_element_0(const unsigned char *block, unsigned int base, unsigned int index) {
    unsigned int code_low_address = (128u + ((index % 16u) * 8u) + (((index / 16u) % 2u) * 128u) + (((index / 32u) % 4u) * 2u) + (((index / 128u) % 2u) * 256u));
    unsigned int code_low = (((unsigned int)block[base + code_low_address / 8u]) >> (code_low_address % 8u)) & 0x3u;
    unsigned int code = code_low;
    float level = packed_element_0_code(code) * (1.0f) - (0.0f);
    float scale = packed_element_0_scale((((unsigned int)block[base + 80u + 0u] << 0u) | ((unsigned int)block[base + 80u + 1u] << 8u)));
    unsigned int sub_block = index / 16u;
    unsigned int sub_scale_code_low_address = (0u + ((sub_block % 16u) * 8u));
    unsigned int sub_scale_code_low = (((unsigned int)block[base + sub_scale_code_low_address / 8u]) >> (sub_scale_code_low_address % 8u)) & 0xfu;
    unsigned int sub_scale_code = sub_scale_code_low;
    float sub_scale = packed_element_0_sub_scale(sub_scale_code) * (1.0f) - (0.0f);
    float effective_scale = scale * sub_scale;
    float minimum = packed_element_0_minimum((((unsigned int)block[base + 82u + 0u] << 0u) | ((unsigned int)block[base + 82u + 1u] << 8u)));
    unsigned int sub_min_code_low_address = (4u + ((sub_block % 16u) * 8u));
    unsigned int sub_min_code_low = (((unsigned int)block[base + sub_min_code_low_address / 8u]) >> (sub_min_code_low_address % 8u)) & 0xfu;
    unsigned int sub_min_code = sub_min_code_low;
    float sub_min = packed_element_0_sub_min(sub_min_code) * (1.0f) - (0.0f);
    float effective_min = (-minimum) * sub_min;
    float term = (1.0f) * effective_min;
    float value = fma(effective_scale, level, term);
    return value;
}


__device__ __forceinline__ float packed_run_0_scale_scale(unsigned int code) {
    return (float)__ushort_as_half((unsigned short)code);
}

__device__ __forceinline__ float packed_run_0_scale_sub_scale(unsigned int code) {
    unsigned int mantissa = code & 0xfu;
    return ((float)mantissa) * 1e0f;
}

__device__ __forceinline__ float packed_run_0_scale(const unsigned char *block, unsigned int base, unsigned int index) {
    float scale = packed_run_0_scale_scale((((unsigned int)block[base + 80u + 0u] << 0u) | ((unsigned int)block[base + 80u + 1u] << 8u)));
    unsigned int sub_block = index / 16u;
    unsigned int sub_scale_code_low_address = (0u + ((sub_block % 16u) * 8u));
    unsigned int sub_scale_code_low = (((unsigned int)block[base + sub_scale_code_low_address / 8u]) >> (sub_scale_code_low_address % 8u)) & 0xfu;
    unsigned int sub_scale_code = sub_scale_code_low;
    float sub_scale = packed_run_0_scale_sub_scale(sub_scale_code) * (1.0f) - (0.0f);
    float effective_scale = scale * sub_scale;
    return effective_scale;
}


__device__ __forceinline__ float packed_run_0_term_minimum(unsigned int code) {
    return (float)__ushort_as_half((unsigned short)code);
}

__device__ __forceinline__ float packed_run_0_term_sub_min(unsigned int code) {
    unsigned int mantissa = code & 0xfu;
    return ((float)mantissa) * 1e0f;
}

__device__ __forceinline__ float packed_run_0_term(const unsigned char *block, unsigned int base, unsigned int index) {
    unsigned int sub_block = index / 16u;
    float minimum = packed_run_0_term_minimum((((unsigned int)block[base + 82u + 0u] << 0u) | ((unsigned int)block[base + 82u + 1u] << 8u)));
    unsigned int sub_min_code_low_address = (4u + ((sub_block % 16u) * 8u));
    unsigned int sub_min_code_low = (((unsigned int)block[base + sub_min_code_low_address / 8u]) >> (sub_min_code_low_address % 8u)) & 0xfu;
    unsigned int sub_min_code = sub_min_code_low;
    float sub_min = packed_run_0_term_sub_min(sub_min_code) * (1.0f) - (0.0f);
    float effective_min = (-minimum) * sub_min;
    float term = (1.0f) * effective_min;
    return term;
}


__device__ __forceinline__ unsigned int packed_run_0_codes_0_0(const unsigned char *block, unsigned int base, unsigned int index) {
    unsigned int address = (128u + ((index % 16u) * 8u) + (((index / 16u) % 2u) * 128u) + (((index / 32u) % 4u) * 2u) + (((index / 128u) % 2u) * 256u));
    return *(const unsigned int *)(block + (base + address / 8u + 0u));
}


__device__ __forceinline__ unsigned int packed_run_0_codes_0_1(const unsigned char *block, unsigned int base, unsigned int index) {
    unsigned int address = (128u + ((index % 16u) * 8u) + (((index / 16u) % 2u) * 128u) + (((index / 32u) % 4u) * 2u) + (((index / 128u) % 2u) * 256u));
    return *(const unsigned int *)(block + (base + address / 8u + 4u));
}


__device__ __forceinline__ unsigned int packed_run_0_phase_0(const unsigned char *block, unsigned int base, unsigned int index) {
    unsigned int address = (128u + ((index % 16u) * 8u) + (((index / 16u) % 2u) * 128u) + (((index / 32u) % 4u) * 2u) + (((index / 128u) % 2u) * 256u));
    return address % 8u;
}


__device__ __forceinline__ float packed_run_0_level_code(unsigned int code) {
    unsigned int mantissa = code & 0x3u;
    return ((float)mantissa) * 1e0f;
}

__device__ __forceinline__ float packed_run_0_level(const unsigned char *block, unsigned int base, unsigned int index, unsigned int codes_0_0, unsigned int codes_0_1, unsigned int phase_0, unsigned int lane) {
    unsigned int lane_index = index + lane;
    unsigned int code_low_position = phase_0 + lane * 8u;
    unsigned int code_low_unit = code_low_position / 32u;
    unsigned int code_low_shift = code_low_position % 32u;
    unsigned int code_low = ((unsigned int)((code_low_unit == 0u ? codes_0_0 : codes_0_1) >> code_low_shift) | (code_low_shift + 2u > 32u ? (unsigned int)codes_0_1 << (32u - code_low_shift) : 0u)) & 0x3u;
    unsigned int code = code_low;
    float level = packed_run_0_level_code(code) * (1.0f) - (0.0f);
    return level;
}


__device__ __forceinline__ float packed_run_0_lane(const unsigned char *block, unsigned int base, unsigned int index, unsigned int codes_0_0, unsigned int codes_0_1, unsigned int phase_0, unsigned int lane, float run_scale, float term) {
    float level = packed_run_0_level(block, base, index, codes_0_0, codes_0_1, phase_0, lane);
    float value = fma(run_scale, level, term);
    return value;
}

struct Uniforms {
    long long output_total;
    long long reduction_total;
    long long output_extents[1];
    long long reduction_extents[1];
    long long operand_base[2];
    long long operand_strides[2][2];
    long long out_base;
    long long out_strides[2];
};

extern "C" __global__ void omega_cuda_reduce_r2_ax0_n2_multiply_add_zero_wide_cY85d76a19efdb1cd3f_gid64c8(
    const unsigned char* __restrict__ in0,
    const float* __restrict__ in1,
    float* __restrict__ out,
    const Uniforms* __restrict__ u_ptr
) {
    const Uniforms u = *u_ptr;
    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long output_index = gid / 32;
    if (output_index >= u.output_total) { return; }
    unsigned int lane = (unsigned int)(gid % 32);
    long long full_coord[2];
    full_coord[0] = 0;
    full_coord[1] = 0;
    long long output_coord[1];
    long long remaining = output_index;
    output_coord[0] = remaining % u.output_extents[0]; remaining /= u.output_extents[0];
    full_coord[0] = output_coord[0];
    float accumulator;
    bool seeded;
    if (lane == 0u) {
        accumulator = 0.0f;
        seeded = true;
    } else {
        accumulator = 0.0f;
        seeded = true;
    }
    long long packed_row0 = 0;
    packed_row0 = packed_row0 * 4 + full_coord[0];
    const long long row0 = u.operand_base[0] + packed_row0 * u.reduction_total;
    long long lane_base1 = u.operand_base[1];
    lane_base1 += full_coord[0] * u.operand_strides[1][0];
    lane_base1 += full_coord[1] * u.operand_strides[1][1];
    const long long lane_step1 = u.operand_strides[1][1];
    long long start = 0;
    if (((row0 & 7) == 0) && ((lane_base1 & 3) == 0 && lane_step1 == 1)) {
        for (; start + 1024 <= u.reduction_total; start += 1024) {
            const long long chunk0 = start + 0 + (long long)lane * 8;
            const long long off0_0 = row0 + chunk0;
            float packed_chunk0_0[8];
            {
            unsigned int run_base = (unsigned int)(((off0_0) / 256u) * 84u);
            unsigned int run_index = (unsigned int)((off0_0) % 256u);
            unsigned int run_codes_0_0 = packed_run_0_codes_0_0(in0, run_base, run_index);
            unsigned int run_codes_0_1 = packed_run_0_codes_0_1(in0, run_base, run_index);
            unsigned int run_phase_0 = packed_run_0_phase_0(in0, run_base, run_index);
            float run_scale = packed_run_0_scale(in0, run_base, run_index);
            float run_term = packed_run_0_term(in0, run_base, run_index);
            packed_chunk0_0[0] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 0u, run_scale, run_term);
            packed_chunk0_0[1] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 1u, run_scale, run_term);
            packed_chunk0_0[2] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 2u, run_scale, run_term);
            packed_chunk0_0[3] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 3u, run_scale, run_term);
            packed_chunk0_0[4] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 4u, run_scale, run_term);
            packed_chunk0_0[5] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 5u, run_scale, run_term);
            packed_chunk0_0[6] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 6u, run_scale, run_term);
            packed_chunk0_0[7] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 7u, run_scale, run_term);
            }
            float plain_chunk1_0[8];
            {
                const float4 low = __ldg((const float4 *)(in1 + lane_base1 + chunk0));
                const float4 high = __ldg((const float4 *)(in1 + lane_base1 + chunk0 + 4));
                plain_chunk1_0[0] = low.x; plain_chunk1_0[1] = low.y;
                plain_chunk1_0[2] = low.z; plain_chunk1_0[3] = low.w;
                plain_chunk1_0[4] = high.x; plain_chunk1_0[5] = high.y;
                plain_chunk1_0[6] = high.z; plain_chunk1_0[7] = high.w;
            }
            const long long chunk1 = start + 256 + (long long)lane * 8;
            const long long off0_1 = row0 + chunk1;
            float packed_chunk0_1[8];
            {
            unsigned int run_base = (unsigned int)(((off0_1) / 256u) * 84u);
            unsigned int run_index = (unsigned int)((off0_1) % 256u);
            unsigned int run_codes_0_0 = packed_run_0_codes_0_0(in0, run_base, run_index);
            unsigned int run_codes_0_1 = packed_run_0_codes_0_1(in0, run_base, run_index);
            unsigned int run_phase_0 = packed_run_0_phase_0(in0, run_base, run_index);
            float run_scale = packed_run_0_scale(in0, run_base, run_index);
            float run_term = packed_run_0_term(in0, run_base, run_index);
            packed_chunk0_1[0] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 0u, run_scale, run_term);
            packed_chunk0_1[1] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 1u, run_scale, run_term);
            packed_chunk0_1[2] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 2u, run_scale, run_term);
            packed_chunk0_1[3] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 3u, run_scale, run_term);
            packed_chunk0_1[4] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 4u, run_scale, run_term);
            packed_chunk0_1[5] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 5u, run_scale, run_term);
            packed_chunk0_1[6] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 6u, run_scale, run_term);
            packed_chunk0_1[7] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 7u, run_scale, run_term);
            }
            float plain_chunk1_1[8];
            {
                const float4 low = __ldg((const float4 *)(in1 + lane_base1 + chunk1));
                const float4 high = __ldg((const float4 *)(in1 + lane_base1 + chunk1 + 4));
                plain_chunk1_1[0] = low.x; plain_chunk1_1[1] = low.y;
                plain_chunk1_1[2] = low.z; plain_chunk1_1[3] = low.w;
                plain_chunk1_1[4] = high.x; plain_chunk1_1[5] = high.y;
                plain_chunk1_1[6] = high.z; plain_chunk1_1[7] = high.w;
            }
            const long long chunk2 = start + 512 + (long long)lane * 8;
            const long long off0_2 = row0 + chunk2;
            float packed_chunk0_2[8];
            {
            unsigned int run_base = (unsigned int)(((off0_2) / 256u) * 84u);
            unsigned int run_index = (unsigned int)((off0_2) % 256u);
            unsigned int run_codes_0_0 = packed_run_0_codes_0_0(in0, run_base, run_index);
            unsigned int run_codes_0_1 = packed_run_0_codes_0_1(in0, run_base, run_index);
            unsigned int run_phase_0 = packed_run_0_phase_0(in0, run_base, run_index);
            float run_scale = packed_run_0_scale(in0, run_base, run_index);
            float run_term = packed_run_0_term(in0, run_base, run_index);
            packed_chunk0_2[0] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 0u, run_scale, run_term);
            packed_chunk0_2[1] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 1u, run_scale, run_term);
            packed_chunk0_2[2] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 2u, run_scale, run_term);
            packed_chunk0_2[3] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 3u, run_scale, run_term);
            packed_chunk0_2[4] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 4u, run_scale, run_term);
            packed_chunk0_2[5] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 5u, run_scale, run_term);
            packed_chunk0_2[6] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 6u, run_scale, run_term);
            packed_chunk0_2[7] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 7u, run_scale, run_term);
            }
            float plain_chunk1_2[8];
            {
                const float4 low = __ldg((const float4 *)(in1 + lane_base1 + chunk2));
                const float4 high = __ldg((const float4 *)(in1 + lane_base1 + chunk2 + 4));
                plain_chunk1_2[0] = low.x; plain_chunk1_2[1] = low.y;
                plain_chunk1_2[2] = low.z; plain_chunk1_2[3] = low.w;
                plain_chunk1_2[4] = high.x; plain_chunk1_2[5] = high.y;
                plain_chunk1_2[6] = high.z; plain_chunk1_2[7] = high.w;
            }
            const long long chunk3 = start + 768 + (long long)lane * 8;
            const long long off0_3 = row0 + chunk3;
            float packed_chunk0_3[8];
            {
            unsigned int run_base = (unsigned int)(((off0_3) / 256u) * 84u);
            unsigned int run_index = (unsigned int)((off0_3) % 256u);
            unsigned int run_codes_0_0 = packed_run_0_codes_0_0(in0, run_base, run_index);
            unsigned int run_codes_0_1 = packed_run_0_codes_0_1(in0, run_base, run_index);
            unsigned int run_phase_0 = packed_run_0_phase_0(in0, run_base, run_index);
            float run_scale = packed_run_0_scale(in0, run_base, run_index);
            float run_term = packed_run_0_term(in0, run_base, run_index);
            packed_chunk0_3[0] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 0u, run_scale, run_term);
            packed_chunk0_3[1] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 1u, run_scale, run_term);
            packed_chunk0_3[2] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 2u, run_scale, run_term);
            packed_chunk0_3[3] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 3u, run_scale, run_term);
            packed_chunk0_3[4] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 4u, run_scale, run_term);
            packed_chunk0_3[5] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 5u, run_scale, run_term);
            packed_chunk0_3[6] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 6u, run_scale, run_term);
            packed_chunk0_3[7] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 7u, run_scale, run_term);
            }
            float plain_chunk1_3[8];
            {
                const float4 low = __ldg((const float4 *)(in1 + lane_base1 + chunk3));
                const float4 high = __ldg((const float4 *)(in1 + lane_base1 + chunk3 + 4));
                plain_chunk1_3[0] = low.x; plain_chunk1_3[1] = low.y;
                plain_chunk1_3[2] = low.z; plain_chunk1_3[3] = low.w;
                plain_chunk1_3[4] = high.x; plain_chunk1_3[5] = high.y;
                plain_chunk1_3[6] = high.z; plain_chunk1_3[7] = high.w;
            }
            {
                #pragma unroll
                for (int inner = 0; inner < 8; inner++) {
            long long r = chunk0 + inner;
            float scratch[2];
            scratch[0] = packed_chunk0_0[inner];
            scratch[1] = plain_chunk1_0[inner];
            float step0 = (scratch[0] * scratch[1]);
            float value = step0;
            accumulator = seeded ? (accumulator + value) : value;
            seeded = true;
                }
            }
            {
                #pragma unroll
                for (int inner = 0; inner < 8; inner++) {
            long long r = chunk1 + inner;
            float scratch[2];
            scratch[0] = packed_chunk0_1[inner];
            scratch[1] = plain_chunk1_1[inner];
            float step0 = (scratch[0] * scratch[1]);
            float value = step0;
            accumulator = seeded ? (accumulator + value) : value;
            seeded = true;
                }
            }
            {
                #pragma unroll
                for (int inner = 0; inner < 8; inner++) {
            long long r = chunk2 + inner;
            float scratch[2];
            scratch[0] = packed_chunk0_2[inner];
            scratch[1] = plain_chunk1_2[inner];
            float step0 = (scratch[0] * scratch[1]);
            float value = step0;
            accumulator = seeded ? (accumulator + value) : value;
            seeded = true;
                }
            }
            {
                #pragma unroll
                for (int inner = 0; inner < 8; inner++) {
            long long r = chunk3 + inner;
            float scratch[2];
            scratch[0] = packed_chunk0_3[inner];
            scratch[1] = plain_chunk1_3[inner];
            float step0 = (scratch[0] * scratch[1]);
            float value = step0;
            accumulator = seeded ? (accumulator + value) : value;
            seeded = true;
                }
            }
        }
    }
    for (long long chunk = start + (long long)lane * 8; chunk < u.reduction_total; chunk += 256) {
        long long r = chunk;
        long long off0 = row0 + r;
        float packed_chunk0[8];
        if ((off0 & 7) == 0 && chunk + 8 <= u.reduction_total) {
            {
            unsigned int run_base = (unsigned int)(((off0) / 256u) * 84u);
            unsigned int run_index = (unsigned int)((off0) % 256u);
            unsigned int run_codes_0_0 = packed_run_0_codes_0_0(in0, run_base, run_index);
            unsigned int run_codes_0_1 = packed_run_0_codes_0_1(in0, run_base, run_index);
            unsigned int run_phase_0 = packed_run_0_phase_0(in0, run_base, run_index);
            float run_scale = packed_run_0_scale(in0, run_base, run_index);
            float run_term = packed_run_0_term(in0, run_base, run_index);
            packed_chunk0[0] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 0u, run_scale, run_term);
            packed_chunk0[1] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 1u, run_scale, run_term);
            packed_chunk0[2] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 2u, run_scale, run_term);
            packed_chunk0[3] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 3u, run_scale, run_term);
            packed_chunk0[4] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 4u, run_scale, run_term);
            packed_chunk0[5] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 5u, run_scale, run_term);
            packed_chunk0[6] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 6u, run_scale, run_term);
            packed_chunk0[7] = packed_run_0_lane(in0, run_base, run_index, run_codes_0_0, run_codes_0_1, run_phase_0, 7u, run_scale, run_term);
            }
        } else {
            for (int slot = 0; slot < 8 && chunk + slot < u.reduction_total; slot++) {
                packed_chunk0[slot] = packed_element_0(in0, (unsigned int)((((off0 + slot)) / 256u) * 84u), (unsigned int)(((off0 + slot)) % 256u));
            }
        }
        for (long long inner = 0; inner < 8 && chunk + inner < u.reduction_total; inner++) {
            long long r = chunk + inner;
            long long off1 = lane_base1 + r * lane_step1;
            float scratch[2];
            scratch[0] = packed_chunk0[inner];
            scratch[1] = in1[off1];
            float step0 = (scratch[0] * scratch[1]);
            float value = step0;
            accumulator = seeded ? (accumulator + value) : value;
            seeded = true;
        }
    }
    #pragma unroll
    for (int shift = 16; shift > 0; shift >>= 1) {
        float shuffled = __shfl_down_sync(PROXIMA_ALL_LANES, accumulator, shift);
        accumulator = accumulator + shuffled;
    }
    if (lane != 0u) { return; }
    long long out_offset = u.out_base;
    out_offset += full_coord[0] * u.out_strides[0];
    out_offset += full_coord[1] * u.out_strides[1];
    out[out_offset] = accumulator;
}
