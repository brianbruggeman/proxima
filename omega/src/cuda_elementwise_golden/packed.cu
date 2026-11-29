#include <cuda_fp16.h>
#define PROXIMA_ALL_LANES 0xffffffffu


__device__ __forceinline__ float packed_element_0_code(unsigned int code) {
    unsigned int mantissa = code & 0xfu;
    return ((float)mantissa) * 1e0f;
}

__device__ __forceinline__ float packed_element_0_scale(unsigned int code) {
    return (float)__ushort_as_half((unsigned short)code);
}

__device__ __forceinline__ float packed_element_0_sub_scale(unsigned int code) {
    unsigned int mantissa = code & 0x3fu;
    return ((float)mantissa) * 1e0f;
}

__device__ __forceinline__ float packed_element_0_minimum(unsigned int code) {
    return (float)__ushort_as_half((unsigned short)code);
}

__device__ __forceinline__ float packed_element_0_sub_min(unsigned int code) {
    unsigned int mantissa = code & 0x3fu;
    return ((float)mantissa) * 1e0f;
}

__device__ __forceinline__ float packed_element_0(const unsigned char *block, unsigned int base, unsigned int index) {
    unsigned int code_low_address = (128u + ((index % 32u) * 8u) + (((index / 32u) % 2u) * 4u) + (((index / 64u) % 4u) * 256u));
    unsigned int code_low = (((unsigned int)block[base + code_low_address / 8u]) >> (code_low_address % 8u)) & 0xfu;
    unsigned int code = code_low;
    float level = packed_element_0_code(code) * (1.0f) - (0.0f);
    float scale = packed_element_0_scale((((unsigned int)block[base + 0u + 0u] << 0u) | ((unsigned int)block[base + 0u + 1u] << 8u)));
    unsigned int sub_block = index / 32u;
    unsigned int sub_scale_code_low_address = (32u + ((sub_block % 4u) * 8u) + (((sub_block / 4u) % 2u) * 64u));
    unsigned int sub_scale_code_low = (((unsigned int)block[base + sub_scale_code_low_address / 8u]) >> (sub_scale_code_low_address % 8u)) & 0xfu;
    unsigned int sub_scale_code_high_address = (36u + ((sub_block % 4u) * 8u) + (((sub_block / 4u) % 2u) * 2u));
    unsigned int sub_scale_code_high = (((unsigned int)block[base + sub_scale_code_high_address / 8u]) >> (sub_scale_code_high_address % 8u)) & 0x3u;
    unsigned int sub_scale_code = (sub_scale_code_low | (sub_scale_code_high << 4u));
    float sub_scale = packed_element_0_sub_scale(sub_scale_code) * (1.0f) - (0.0f);
    float effective_scale = scale * sub_scale;
    float minimum = packed_element_0_minimum((((unsigned int)block[base + 2u + 0u] << 0u) | ((unsigned int)block[base + 2u + 1u] << 8u)));
    unsigned int sub_min_code_low_address = (64u + ((sub_block % 4u) * 8u) + (((sub_block / 4u) % 2u) * 36u));
    unsigned int sub_min_code_low = (((unsigned int)block[base + sub_min_code_low_address / 8u]) >> (sub_min_code_low_address % 8u)) & 0xfu;
    unsigned int sub_min_code_high_address = (68u + ((sub_block % 4u) * 8u) + (((sub_block / 4u) % 2u) * 2u));
    unsigned int sub_min_code_high = (((unsigned int)block[base + sub_min_code_high_address / 8u]) >> (sub_min_code_high_address % 8u)) & 0x3u;
    unsigned int sub_min_code = (sub_min_code_low | (sub_min_code_high << 4u));
    float sub_min = packed_element_0_sub_min(sub_min_code) * (1.0f) - (0.0f);
    float effective_min = (-minimum) * sub_min;
    float term = (1.0f) * effective_min;
    float value = fma(effective_scale, level, term);
    return value;
}

struct Uniforms {
    long long total_elements;
    long long extents[1];
    long long operand_base[1];
    long long operand_strides[1][1];
};

extern "C" __global__ void omega_cuda_elementwise_r1_n1_identity_wide_cY85c28a19efc8f729_gid64c8(
    const unsigned char* __restrict__ in0,
    float* __restrict__ out,
    const Uniforms* __restrict__ u_ptr
) {
    const Uniforms u = *u_ptr;
    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (gid >= u.total_elements) { return; }
    long long coord[1];
    long long remaining = gid;
    coord[0] = remaining % u.extents[0]; remaining /= u.extents[0];
    long long off0 = u.operand_base[0];
    off0 += coord[0] * u.operand_strides[0][0];
    float scratch[1];
    scratch[0] = packed_element_0(in0, (unsigned int)(((off0) / 256u) * 144u), (unsigned int)((off0) % 256u));
    float step0 = scratch[0];
    out[gid] = step0;
}
