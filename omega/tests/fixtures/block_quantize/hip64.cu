#include <hip/hip_fp16.h>
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 64
#error "omega HIP text built for 64-lane waves"
#endif
#define PROXIMA_ALL_LANES 0xffffffffffffffffull
__device__ __forceinline__ void omega_q8_1_quantize_block(const float *in, float *out, long long group, unsigned int lane, bool live) {
    float x = in[group * 32 + lane];
    float amax = fabsf(x);
    for (int offset = 16; offset > 0; offset >>= 1) { amax = fmaxf(amax, __shfl_xor_sync(PROXIMA_ALL_LANES, amax, offset)); }
    float d = amax / 127.0f;
    int q = amax == 0.0f ? 0 : (int)roundf(x / d);
    int qsum = q;
    for (int offset = 16; offset > 0; offset >>= 1) { qsum += __shfl_xor_sync(PROXIMA_ALL_LANES, qsum, offset); }
    if (!live) { return; }
    unsigned char *bytes = (unsigned char *)out + (group / 1) * 36;
    const long long run = group % 1;
    unsigned char *header = bytes + 0 + run * 0;
    if (lane == 0) {
        unsigned short d_bits = __half_as_ushort(__float2half(d));
        unsigned short s_bits = __half_as_ushort(__float2half(d * (float)qsum));
        header[0] = (unsigned char)(d_bits & 0xffu);
        header[1] = (unsigned char)(d_bits >> 8);
        header[2] = (unsigned char)(s_bits & 0xffu);
        header[3] = (unsigned char)(s_bits >> 8);
    }
    bytes[4 + run * 0 + lane] = (unsigned char)(signed char)q;
}

struct Uniforms { long long groups; };

extern "C" __global__ void __launch_bounds__(256) omega_hip_block_quantize_e32_b36_wide_hip_gid64c8(
    const float* __restrict__ in0,
    float* __restrict__ out,
    const Uniforms* __restrict__ u_ptr
) {
    const Uniforms u = *u_ptr;
    if (warpSize != 64) { __builtin_trap(); }
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long group = gid / 32;
    const bool live = group < u.groups;
    omega_q8_1_quantize_block(in0, out, live ? group : u.groups - 1, (unsigned int)(gid & 31), live);
}
