#define PROXIMA_ALL_LANES 0xffffffffu

struct Uniforms {
    long long output_total;
    long long reduction_total;
    long long output_extents[1];
    long long reduction_extents[1];
    long long operand_base[1];
    long long operand_strides[1][2];
    long long out_base;
    long long out_strides[2];
    long long gather_index_base[1];
    long long gather_index_strides[1][2];
    long long gather_element_stride[1];
    long long gather_extent[1];
};

extern "C" __global__ void omega_cuda_reduce_r2_ax0_n1_identity_add_zero_g1_wide_gid64c8(
    const float* __restrict__ in0,
    const float* __restrict__ gather_idx0,
    float* __restrict__ out,
    const Uniforms* __restrict__ u_ptr,
    unsigned int* __restrict__ fault
) {
    const Uniforms u = *u_ptr;
    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (gid >= u.output_total) { return; }
    long long full_coord[2];
    full_coord[0] = 0;
    full_coord[1] = 0;
    long long output_coord[1];
    long long remaining = gid;
    output_coord[0] = remaining % u.output_extents[0]; remaining /= u.output_extents[0];
    full_coord[0] = output_coord[0];
    float accumulator = 0.0f;
    bool seeded = true;
    for (long long r = 0; r < u.reduction_total; r++) {
        long long reduction_coord[1];
        long long remaining_r = r;
        reduction_coord[0] = remaining_r % u.reduction_extents[0]; remaining_r /= u.reduction_extents[0];
        full_coord[1] = reduction_coord[0];
        long long off0 = u.operand_base[0];
        off0 += full_coord[0] * u.operand_strides[0][0];
        off0 += full_coord[1] * u.operand_strides[0][1];
    long long gather_off0 = u.gather_index_base[0];
    gather_off0 += full_coord[0] * u.gather_index_strides[0][0];
    gather_off0 += full_coord[1] * u.gather_index_strides[0][1];
    long long fetched0 = (long long)gather_idx0[gather_off0];
    if (fetched0 < 0 || fetched0 >= u.gather_extent[0]) {
        atomicExch(&fault[0], (unsigned int)fetched0);
    }
    fetched0 = max((long long)0, min(fetched0, u.gather_extent[0] - 1));
    off0 += fetched0 * u.gather_element_stride[0];
        float scratch[1];
        scratch[0] = in0[off0];
        float step0 = scratch[0];
        float value = step0;
        accumulator = seeded ? (accumulator + value) : value;
        seeded = true;
    }
    long long out_offset = u.out_base;
    out_offset += full_coord[0] * u.out_strides[0];
    out_offset += full_coord[1] * u.out_strides[1];
    out[out_offset] = accumulator;
}
