#define PROXIMA_ALL_LANES 0xffffffffu

struct Uniforms {
    long long total_elements;
    long long extents[2];
    long long operand_base[2];
    long long operand_strides[2][2];
};

extern "C" __global__ void omega_cuda_elementwise_r2_n2_add_wide_gid64c8(
    const float* __restrict__ in0,
    const float* __restrict__ in1,
    float* __restrict__ out,
    const Uniforms* __restrict__ u_ptr
) {
    const Uniforms u = *u_ptr;
    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (gid >= u.total_elements) { return; }
    long long coord[2];
    long long remaining = gid;
    coord[1] = remaining % u.extents[1]; remaining /= u.extents[1];
    coord[0] = remaining % u.extents[0]; remaining /= u.extents[0];
    long long off0 = u.operand_base[0];
    off0 += coord[0] * u.operand_strides[0][0];
    off0 += coord[1] * u.operand_strides[0][1];
    long long off1 = u.operand_base[1];
    off1 += coord[0] * u.operand_strides[1][0];
    off1 += coord[1] * u.operand_strides[1][1];
    float scratch[2];
    scratch[0] = in0[off0];
    scratch[1] = in1[off1];
    float step0 = (scratch[0] + scratch[1]);
    out[gid] = step0;
}
