#define PROXIMA_ALL_LANES 0xffffffffu

struct Uniforms { long long total_elements; };

extern "C" __global__ void omega_cuda_constant_r1_vff800000_wide_gid64c8(
    float* __restrict__ out,
    const Uniforms* __restrict__ u_ptr
) {
    const Uniforms u = *u_ptr;
    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (gid >= u.total_elements) { return; }
    out[gid] = (float)-__int_as_float(0x7f800000);
}
