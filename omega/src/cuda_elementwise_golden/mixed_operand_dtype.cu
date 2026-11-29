#include <cuda_fp16.h>
#define PROXIMA_ALL_LANES 0xffffffffu

struct Uniforms {
    long long total_elements;
    long long extents[1];
    long long operand_base[1];
    long long operand_strides[1][1];
};

extern "C" __global__ void omega_cuda_elementwise_r1_n1_tanh_half_gid64c8_rd_float(
    const float* __restrict__ in0,
    __half* __restrict__ out,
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
    __half scratch[1];
    scratch[0] = (__half)in0[off0];
    __half step0 = tanhf(scratch[0]);
    out[gid] = step0;
}
