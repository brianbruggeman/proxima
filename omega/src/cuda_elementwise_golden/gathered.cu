#define PROXIMA_ALL_LANES 0xffffffffu

struct Uniforms {
    long long total_elements;
    long long extents[2];
    long long operand_base[1];
    long long operand_strides[1][2];
    long long gather_index_base[1];
    long long gather_index_strides[1][2];
    long long gather_element_stride[1];
    long long gather_extent[1];
};

extern "C" __global__ void omega_cuda_elementwise_r2_n1_identity_g1_wide_gid64c8(
    const float* __restrict__ in0,
    const float* __restrict__ gather_idx0,
    float* __restrict__ out,
    const Uniforms* __restrict__ u_ptr,
    unsigned int* __restrict__ fault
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
    long long gather_off0 = u.gather_index_base[0];
    gather_off0 += coord[0] * u.gather_index_strides[0][0];
    gather_off0 += coord[1] * u.gather_index_strides[0][1];
    long long fetched0 = (long long)gather_idx0[gather_off0];
    if (fetched0 < 0 || fetched0 >= u.gather_extent[0]) {
        atomicExch(&fault[0], (unsigned int)fetched0);
    }
    fetched0 = max((long long)0, min(fetched0, u.gather_extent[0] - 1));
    off0 += fetched0 * u.gather_element_stride[0];
    float scratch[1];
    scratch[0] = in0[off0];
    float step0 = scratch[0];
    out[gid] = step0;
}
