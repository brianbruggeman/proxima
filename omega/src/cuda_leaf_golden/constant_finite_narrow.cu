#include <cuda_fp16.h>
#define PROXIMA_ALL_LANES 0xffffffffu

struct Uniforms { long long total_elements; };

extern "C" __global__ void omega_cuda_constant_r1_v3f000000_half_gid64c8(
    __half* __restrict__ out,
    const Uniforms* __restrict__ u_ptr
) {
    const Uniforms u = *u_ptr;
    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (gid >= u.total_elements) { return; }
    out[gid] = (__half)0.5f;
}
