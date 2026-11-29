#define PROXIMA_ALL_LANES 0xffffffffu

struct Uniforms {
    long long total_elements;
    long long extents[1];
    long long operand_base[1];
    long long operand_strides[1][1];
};

extern "C" __global__ void omega_cuda_elementwise_r0_n1_tanh_wide_gid64c8(
    const float* __restrict__ in0,
    float* __restrict__ out,
    const Uniforms* __restrict__ u_ptr
) {
    const Uniforms u = *u_ptr;
    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (gid >= u.total_elements) { return; }
    long long off0 = u.operand_base[0];
    float scratch[1];
    scratch[0] = in0[off0];
    float step0 = tanhf(scratch[0]);
    out[gid] = step0;
}
