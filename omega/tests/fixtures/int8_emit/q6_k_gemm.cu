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






















__device__ __forceinline__ float mma_half_scale(const unsigned char *bytes) {
    return __half2float(__ushort_as_half((unsigned short)((unsigned int)bytes[0] | ((unsigned int)bytes[1] << 8))));
}
__device__ __forceinline__ void mma_s8(int *acc, int fragment_a, int fragment_b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
        : "+r"(acc[0]), "+r"(acc[1]) : "r"(fragment_a), "r"(fragment_b));
}

__device__ __forceinline__ float blockdot_e256_b210_c4ur0_at0_m1_z32_s5x10at208_sb2nh2_scale_code(unsigned int code) {
    return (float)__ushort_as_half((unsigned short)code);
}
__device__ __forceinline__ float blockdot_e256_b210_c4ur0_at0_m1_z32_s5x10at208_sb2nh2_scale(const unsigned char *block) {
    return blockdot_e256_b210_c4ur0_at0_m1_z32_s5x10at208_sb2nh2_scale_code((unsigned int)*(const unsigned short *)(block + 208u));
}
__device__ __forceinline__ void blockdot_e256_b210_c4ur0_at0_m1_z32_s5x10at208_sb2nh2_i8x32(const unsigned char *block, unsigned int chunk, int *words) {
    const unsigned int low_shift = (unsigned int)(((((chunk) >> 2u) == 0u ? 0x4000400000000ull : 0x4000400000000ull) >> (((chunk) & 3u) * 16u)) & 0xffffull);
    const unsigned short *low_halves = (const unsigned short *)(block + (unsigned int)(((((chunk) >> 2u) == 0u ? 0x20000000200000ull : 0x60004000600040ull) >> (((chunk) & 3u) * 16u)) & 0xffffull));
    const unsigned int high_shift = (unsigned int)(((((chunk) >> 2u) == 0u ? 0x6000400020000ull : 0x6000400020000ull) >> (((chunk) & 3u) * 16u)) & 0xffffull);
    const unsigned short *high_halves = (const unsigned short *)(block + (unsigned int)(((((chunk) >> 2u) == 0u ? 0x80008000800080ull : 0xa000a000a000a0ull) >> (((chunk) & 3u) * 16u)) & 0xffffull));
    #pragma unroll
    for (int word = 0; word < 8; word++) {
        unsigned int code = (((unsigned int)low_halves[2 * word] | ((unsigned int)low_halves[2 * word + 1] << 16)) >> low_shift) & 0x0f0f0f0fu;
        code |= ((((unsigned int)high_halves[2 * word] | ((unsigned int)high_halves[2 * word + 1] << 16)) >> high_shift) & 0x03030303u) << 4u;
        words[word] = (int)__vsub4((unsigned int)(code) * 1u, 0x20202020u);
    }
}
__device__ __forceinline__ int blockdot_e256_b210_c4ur0_at0_m1_z32_s5x10at208_sb2nh2_sub_scale(const unsigned char *block, unsigned int sub) {
    const unsigned int low_bit = (unsigned int)(((((sub) >> 2u) == 0u ? 0x618061006080600ull : ((sub) >> 2u) == 1u ? 0x638063006280620ull : ((sub) >> 2u) == 2u ? 0x658065006480640ull : 0x678067006680660ull) >> (((sub) & 3u) * 16u)) & 0xffffull);
    const unsigned int low_value = ((unsigned int)block[low_bit >> 3u] >> (low_bit & 7u)) & 0xffu;
    return ((int)(low_value << 24u)) >> 24 - (0);
}
__device__ __forceinline__ float blockdot_e256_b210_c4ur0_at0_m1_z32_s5x10at208_sb2nh2_chunk_scale(const unsigned char *block, unsigned int chunk, unsigned int part) {
    return blockdot_e256_b210_c4ur0_at0_m1_z32_s5x10at208_sb2nh2_scale(block) * (float)blockdot_e256_b210_c4ur0_at0_m1_z32_s5x10at208_sb2nh2_sub_scale(block, chunk * 2u + part);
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

extern "C" __global__ void __launch_bounds__(256, 2) omega_cuda_reduce_r3_ax0_1_n2_multiply_add_zero_wide_cY080df7a738f67e0aY85c95219efceb6af_mma8x8x16s8c4_gid64c9(
    const unsigned char* __restrict__ in0,
    const unsigned char* __restrict__ in1,
    float* __restrict__ out,
    const Uniforms* __restrict__ u_ptr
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
    const long long feature_tiles = (feature_total + 128 - 1) / 128;
    const long long feature_first = ((long long)blockIdx.x % feature_tiles) * 128;
    const long long token_first = ((long long)blockIdx.x / feature_tiles) * 64;
    __shared__ float weight_scales_high[4][128];
    __shared__ __align__(16) signed char weight_tile[128][144];
    __shared__ __align__(16) signed char act_tile[64][144];
    __shared__ float weight_scales[4][128];
    __shared__ float act_scales[64][4];
    float flat[32];
    #pragma unroll
    for (int index = 0; index < 32; index++) { flat[index] = 0.0f; }
    for (long long slab_first = 0; slab_first < u.reduction_total; slab_first += 128) {
        for (int item = tid; item < 512; item += 256) {
            const int feature_local = item / 4;
            const int chunk = item % 4;
            const long long feature = feature_first + feature_local;
            int words[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float block_scale = 0.0f;
            float block_scale_high = 0.0f;
            if (feature < feature_total) {
                const long long element = u.operand_base[1] + feature * u.reduction_total + slab_first + chunk * 32;
                const unsigned char *block = in1 + (element / 256) * 210;
                blockdot_e256_b210_c4ur0_at0_m1_z32_s5x10at208_sb2nh2_i8x32(block, (unsigned int)(element % 256) / 32u, words);
                block_scale = blockdot_e256_b210_c4ur0_at0_m1_z32_s5x10at208_sb2nh2_chunk_scale(block, (unsigned int)(element % 256) / 32u, 0u);
                block_scale_high = blockdot_e256_b210_c4ur0_at0_m1_z32_s5x10at208_sb2nh2_chunk_scale(block, (unsigned int)(element % 256) / 32u, 1u);
            }
            uint4 *destination = (uint4 *)&weight_tile[feature_local][chunk * 32];
            destination[0] = make_uint4((unsigned int)words[0], (unsigned int)words[1], (unsigned int)words[2], (unsigned int)words[3]);
            destination[1] = make_uint4((unsigned int)words[4], (unsigned int)words[5], (unsigned int)words[6], (unsigned int)words[7]);
            weight_scales[chunk][feature_local] = block_scale;
            weight_scales_high[chunk][feature_local] = block_scale_high;
        }
        for (int item = tid; item < 256; item += 256) {
            const int token_local = item / 4;
            const int chunk = item % 4;
            const long long token = token_first + token_local;
            uint4 low = make_uint4(0u, 0u, 0u, 0u);
            uint4 high = make_uint4(0u, 0u, 0u, 0u);
            float step = 0.0f;
            if (token < token_total) {
                const long long group = token * (u.reduction_total / 32) + slab_first / 32 + chunk;
                const unsigned char *bytes = in0 + ((group) / 4) * 144;
                const uint4 activation_low = ((const uint4 *)(bytes + 16 + ((group) % 4) * 32))[0];
                const uint4 activation_high = ((const uint4 *)(bytes + 16 + ((group) % 4) * 32))[1];
                low = activation_low;
                high = activation_high;
                step = mma_half_scale(bytes + 0 + ((group) % 4) * 4);
            }
            uint4 *destination = (uint4 *)&act_tile[token_local][chunk * 32];
            destination[0] = low;
            destination[1] = high;
            act_scales[token_local][chunk] = step;
        }
        __syncthreads();
        #pragma unroll
        for (int chunk = 0; chunk < 4; chunk++) {
            {
            int accumulators[4][4][2] = {};
            #pragma unroll
            for (int step = 0; step < 1; step++) {
                const int depth_at = chunk * 32 + step * 16 + quad * 4;
                int fragment_a[4];
                int fragment_b[4];
                #pragma unroll
                for (int tile = 0; tile < 4; tile++) {
                    fragment_a[tile] = *(const int *)&weight_tile[warp_feature * 32 + tile * 8 + group][depth_at];
                    fragment_b[tile] = *(const int *)&act_tile[warp_token * 32 + tile * 8 + group][depth_at];
                }
                #pragma unroll
                for (int row = 0; row < 4; row++) {
                    #pragma unroll
                    for (int col = 0; col < 4; col++) { mma_s8(accumulators[row][col], fragment_a[row], fragment_b[col]); }
                }
            }
            #pragma unroll
            for (int row = 0; row < 4; row++) {
                const float weight_step = weight_scales[chunk][warp_feature * 32 + row * 8 + group];
                #pragma unroll
                for (int col = 0; col < 4; col++) {
                    #pragma unroll
                    for (int pair = 0; pair < 2; pair++) {
                        const float scale = weight_step * act_scales[warp_token * 32 + col * 8 + quad * 2 + pair][chunk];
                        flat[(row * 4 + col) * 2 + pair] += scale * (float)accumulators[row][col][pair];
                    }
                }
            }
            }
            {
            int accumulators[4][4][2] = {};
            #pragma unroll
            for (int step = 1; step < 2; step++) {
                const int depth_at = chunk * 32 + step * 16 + quad * 4;
                int fragment_a[4];
                int fragment_b[4];
                #pragma unroll
                for (int tile = 0; tile < 4; tile++) {
                    fragment_a[tile] = *(const int *)&weight_tile[warp_feature * 32 + tile * 8 + group][depth_at];
                    fragment_b[tile] = *(const int *)&act_tile[warp_token * 32 + tile * 8 + group][depth_at];
                }
                #pragma unroll
                for (int row = 0; row < 4; row++) {
                    #pragma unroll
                    for (int col = 0; col < 4; col++) { mma_s8(accumulators[row][col], fragment_a[row], fragment_b[col]); }
                }
            }
            #pragma unroll
            for (int row = 0; row < 4; row++) {
                const float weight_step = weight_scales_high[chunk][warp_feature * 32 + row * 8 + group];
                #pragma unroll
                for (int col = 0; col < 4; col++) {
                    #pragma unroll
                    for (int pair = 0; pair < 2; pair++) {
                        const float scale = weight_step * act_scales[warp_token * 32 + col * 8 + quad * 2 + pair][chunk];
                        flat[(row * 4 + col) * 2 + pair] += scale * (float)accumulators[row][col][pair];
                    }
                }
            }
            }
        }
        __syncthreads();
    }
    #pragma unroll 1
    for (int index = 0; index < 32; index++) {
        const int row = index >> 3;
        const int col = (index >> 1) & 3;
        const int pair = index & 1;
        const long long feature = feature_first + warp_feature * 32 + row * 8 + group;
        const long long token = token_first + warp_token * 32 + col * 8 + quad * 2 + pair;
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
