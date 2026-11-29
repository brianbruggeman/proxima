#include <cuda_fp16.h>
#define PROXIMA_ALL_LANES 0xffffffffu
__device__ __forceinline__ void omega_q8_1_quantize_block(const float *in, float *out, long long group, unsigned int lane, bool live) {
    float x = in[group * 32 + lane];
    float amax = fabsf(x);
    for (int offset = 16; offset > 0; offset >>= 1) { amax = fmaxf(amax, __shfl_xor_sync(PROXIMA_ALL_LANES, amax, offset)); }
    float d = amax / 127.0f;
    float d_inv = d == 0.0f ? 0.0f : 1.0f / d;
    int q = (int)roundf(x * d_inv);
    int qsum = q;
    for (int offset = 16; offset > 0; offset >>= 1) { qsum += __shfl_xor_sync(PROXIMA_ALL_LANES, qsum, offset); }
    if (!live) { return; }
    unsigned char *bytes = (unsigned char *)out + (group / 4) * 144;
    const long long run = group % 4;
    unsigned char *header = bytes + 0 + run * 4;
    if (lane == 0) {
        unsigned short d_bits = __half_as_ushort(__float2half(d));
        unsigned short s_bits = __half_as_ushort(__float2half(d * (float)qsum));
        header[0] = (unsigned char)(d_bits & 0xffu);
        header[1] = (unsigned char)(d_bits >> 8);
        header[2] = (unsigned char)(s_bits & 0xffu);
        header[3] = (unsigned char)(s_bits >> 8);
    }
    bytes[16 + run * 32 + lane] = (unsigned char)(signed char)q;
}

struct Uniforms { long long groups; };

extern "C" __global__ void __launch_bounds__(256) omega_cuda_block_quantize_e128_b144_wide_gid64c8(
    const float* __restrict__ in0,
    float* __restrict__ out,
    const Uniforms* __restrict__ u_ptr
) {
    const Uniforms u = *u_ptr;
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long group = gid / 32;
    const bool live = group < u.groups;
    omega_q8_1_quantize_block(in0, out, live ? group : u.groups - 1, (unsigned int)(gid & 31), live);
}
#include <cuda_fp16.h>
#define PROXIMA_ALL_LANES 0xffffffffu

















__device__ __forceinline__ float blockdot_e256_b176_c4ur0_at384_m1_z0_s5x10at0_sb1mh1_scale_code(unsigned int code) {
    return (float)__ushort_as_half((unsigned short)code);
}
__device__ __forceinline__ float blockdot_e256_b176_c4ur0_at384_m1_z0_s5x10at0_sb1mh1_scale(const unsigned char *block) {
    return blockdot_e256_b176_c4ur0_at384_m1_z0_s5x10at0_sb1mh1_scale_code((unsigned int)*(const unsigned short *)(block + 0u));
}
__device__ __forceinline__ void blockdot_e256_b176_c4ur0_at384_m1_z0_s5x10at0_sb1mh1_i8x32(const unsigned char *block, unsigned int chunk, int *words) {
    const unsigned int low_shift = (unsigned int)(((((chunk) >> 2u) == 0u ? 0x4000000040000ull : 0x4000000040000ull) >> (((chunk) & 3u) * 16u)) & 0xffffull);
    const unsigned short *low_halves = (const unsigned short *)(block + (unsigned int)(((((chunk) >> 2u) == 0u ? 0x50005000300030ull : 0x90009000700070ull) >> (((chunk) & 3u) * 16u)) & 0xffffull));
    const unsigned int high_shift = (unsigned int)(((((chunk) >> 2u) == 0u ? 0x3000200010000ull : 0x7000600050004ull) >> (((chunk) & 3u) * 16u)) & 0xffffull);
    const unsigned short *high_halves = (const unsigned short *)(block + (unsigned int)(((((chunk) >> 2u) == 0u ? 0x10001000100010ull : 0x10001000100010ull) >> (((chunk) & 3u) * 16u)) & 0xffffull));
    #pragma unroll
    for (int word = 0; word < 8; word++) {
        unsigned int code = (((unsigned int)low_halves[2 * word] | ((unsigned int)low_halves[2 * word + 1] << 16)) >> low_shift) & 0x0f0f0f0fu;
        code |= ((((unsigned int)high_halves[2 * word] | ((unsigned int)high_halves[2 * word + 1] << 16)) >> high_shift) & 0x01010101u) << 4u;
        words[word] = code;
    }
}
__device__ __forceinline__ int blockdot_e256_b176_c4ur0_at384_m1_z0_s5x10at0_sb1mh1_sub_scale(const unsigned char *block, unsigned int sub) {
    const unsigned int low_bit = (unsigned int)(((((sub) >> 2u) == 0u ? 0x38003000280020ull : 0x78007000680060ull) >> (((sub) & 3u) * 16u)) & 0xffffull);
    const unsigned int low_value = ((unsigned int)block[low_bit >> 3u] >> (low_bit & 7u)) & 0xfu;
    const unsigned int high_bit = (unsigned int)(((((sub) >> 2u) == 0u ? 0x3c0034002c0024ull : 0x3e0036002e0026ull) >> (((sub) & 3u) * 16u)) & 0xffffull);
    const unsigned int high_value = ((unsigned int)block[high_bit >> 3u] >> (high_bit & 7u)) & 0x3u;
    return (int)(low_value | (high_value << 4u)) - (0);
}
__device__ __forceinline__ float blockdot_e256_b176_c4ur0_at384_m1_z0_s5x10at0_sb1mh1_chunk_scale(const unsigned char *block, unsigned int chunk, unsigned int part) {
    return blockdot_e256_b176_c4ur0_at384_m1_z0_s5x10at0_sb1mh1_scale(block) * (float)blockdot_e256_b176_c4ur0_at384_m1_z0_s5x10at0_sb1mh1_sub_scale(block, chunk * 1u + part);
}
__device__ __forceinline__ int blockdot_e256_b176_c4ur0_at384_m1_z0_s5x10at0_sb1mh1_sub_min(const unsigned char *block, unsigned int sub) {
    const unsigned int low_bit = (unsigned int)(((((sub) >> 2u) == 0u ? 0x58005000480040ull : 0x7c0074006c0064ull) >> (((sub) & 3u) * 16u)) & 0xffffull);
    const unsigned int low_value = ((unsigned int)block[low_bit >> 3u] >> (low_bit & 7u)) & 0xfu;
    const unsigned int high_bit = (unsigned int)(((((sub) >> 2u) == 0u ? 0x5c0054004c0044ull : 0x5e0056004e0046ull) >> (((sub) & 3u) * 16u)) & 0xffffull);
    const unsigned int high_value = ((unsigned int)block[high_bit >> 3u] >> (high_bit & 7u)) & 0x3u;
    return (int)(low_value | (high_value << 4u)) - (0);
}

__device__ __forceinline__ float blockdot_e256_b176_c4ur0_at384_m1_z0_s5x10at0_sb1mh1_min_code(unsigned int code) {
    return (float)__ushort_as_half((unsigned short)code);
}
__device__ __forceinline__ float blockdot_e256_b176_c4ur0_at384_m1_z0_s5x10at0_sb1mh1_chunk_min(const unsigned char *block, unsigned int chunk) {
    return -1.0f * blockdot_e256_b176_c4ur0_at384_m1_z0_s5x10at0_sb1mh1_min_code((unsigned int)*(const unsigned short *)(block + 2u)) * (float)blockdot_e256_b176_c4ur0_at384_m1_z0_s5x10at0_sb1mh1_sub_min(block, chunk);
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
};

extern "C" __global__ void __launch_bounds__(256) omega_cuda_reduce_r3_ax0_1_n2_multiply_add_zero_wide_cY080df7a738f67e0aY85c66a19efcca9a0_smv8x4q_gid64c9(
    const unsigned char* __restrict__ in0,
    const unsigned char* __restrict__ in1,
    float* __restrict__ out,
    const Uniforms* __restrict__ u_ptr
) {
    const Uniforms u = *u_ptr;
    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp = threadIdx.x >> 5u;
    long long coord0_rows[4];
    long long coord1_rows[4];
    const long long first_row = ((long long)blockIdx.x * 8 + (long long)warp) * 4;
    long long row_block[4];
    long long out_offset[4];
    #pragma unroll
    for (int row = 0; row < 4; row++) {
        unsigned int remaining = (unsigned int)(first_row + row);
        long long packed_row = 0;
        out_offset[row] = u.out_base;
        long long coord1 = (long long)(remaining % 8u); remaining /= 8u;
        out_offset[row] += coord1 * u.out_strides[1];
        coord1_rows[row] = coord1;
        long long coord0 = (long long)(remaining % 1u); remaining /= 1u;
        out_offset[row] += coord0 * u.out_strides[0];
        coord0_rows[row] = coord0;
        packed_row = packed_row * 8 + coord1;
        const long long row_element = u.operand_base[1] + packed_row * 512;
        if (row_element % 256 != 0) { __trap(); }
        row_block[row] = row_element / 256;
    }
    const unsigned char *staged_blocks = in0;
    const unsigned char *row_start[4];
    float accumulator[4];
    #pragma unroll
    for (int row = 0; row < 4; row++) {
        const long long base = first_row + row < u.output_total ? row_block[row] * 176 : -1;
        row_start[row] = base < 0 ? (const unsigned char *)0 : in1 + base;
        accumulator[row] = 0.0f;
    }
    #pragma unroll 2
    for (unsigned int chunk = lane; chunk < 16u; chunk += 32u) {
        const unsigned char *activation_block = staged_blocks + ((chunk) / 4) * 144;
        const uint4 activation_low = ((const uint4 *)(activation_block + 16 + ((chunk) % 4) * 32))[0];
        const uint4 activation_high = ((const uint4 *)(activation_block + 16 + ((chunk) % 4) * 32))[1];
        const int activation[8] = { (int)activation_low.x, (int)activation_low.y, (int)activation_low.z, (int)activation_low.w, (int)activation_high.x, (int)activation_high.y, (int)activation_high.z, (int)activation_high.w };
        const float activation_scale = __half2float(__ushort_as_half(*(const unsigned short *)(activation_block + 0 + ((chunk) % 4) * 4)));
        int activation_sum = 0;
        #pragma unroll
        for (int word = 0; word < 8; word++) { activation_sum = __dp4a(0x01010101, activation[word], activation_sum); }
        const unsigned int block_offset = (chunk / 8u) * 176u;
        #pragma unroll
        for (int row = 0; row < 4; row++) {
            if (row_start[row] == 0) { continue; }
            const unsigned char *block = row_start[row] + block_offset;
            int words[8];
            blockdot_e256_b176_c4ur0_at384_m1_z0_s5x10at0_sb1mh1_i8x32(block, lane % 8u, words);
            int dot = 0;
            #pragma unroll
            for (int word = 0; word < 8; word++) { dot = __dp4a(words[word], activation[word], dot); }
            float contribution = blockdot_e256_b176_c4ur0_at384_m1_z0_s5x10at0_sb1mh1_chunk_scale(block, lane % 8u, 0u) * (float)dot;
            accumulator[row] += activation_scale * contribution;
            accumulator[row] += blockdot_e256_b176_c4ur0_at384_m1_z0_s5x10at0_sb1mh1_chunk_min(block, lane % 8u) * activation_scale * (float)activation_sum;
        }
    }
    #pragma unroll
    for (int row = 0; row < 4; row++) {
        float total = accumulator[row];
        #pragma unroll
        for (int shift = 16; shift > 0; shift >>= 1) { total += __shfl_down_sync(PROXIMA_ALL_LANES, total, shift); }
        if (lane == 0u && first_row + row < u.output_total) {
            out[out_offset[row]] = total;
        }
    }
}
