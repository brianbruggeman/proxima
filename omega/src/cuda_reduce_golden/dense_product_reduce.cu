#define PROXIMA_ALL_LANES 0xffffffffu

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

extern "C" __global__ void omega_cuda_reduce_r3_ax0_1_n2_multiply_add_zero_wide_gid64c8(
    const float* __restrict__ in0,
    const float* __restrict__ in1,
    float* __restrict__ out,
    const Uniforms* __restrict__ u_ptr
) {
    const Uniforms u = *u_ptr;
    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (gid >= u.output_total) { return; }
    long long full_coord[3];
    full_coord[0] = 0;
    full_coord[1] = 0;
    full_coord[2] = 0;
    long long output_coord[2];
    long long remaining = gid;
    output_coord[1] = remaining % u.output_extents[1]; remaining /= u.output_extents[1];
    output_coord[0] = remaining % u.output_extents[0]; remaining /= u.output_extents[0];
    full_coord[0] = output_coord[0];
    full_coord[1] = output_coord[1];
    float accumulator = 0.0f;
    bool seeded = true;
    for (long long r = 0; r < u.reduction_total; r++) {
        long long reduction_coord[1];
        long long remaining_r = r;
        reduction_coord[0] = remaining_r % u.reduction_extents[0]; remaining_r /= u.reduction_extents[0];
        full_coord[2] = reduction_coord[0];
        long long off0 = u.operand_base[0];
        off0 += full_coord[0] * u.operand_strides[0][0];
        off0 += full_coord[1] * u.operand_strides[0][1];
        off0 += full_coord[2] * u.operand_strides[0][2];
        long long off1 = u.operand_base[1];
        off1 += full_coord[0] * u.operand_strides[1][0];
        off1 += full_coord[1] * u.operand_strides[1][1];
        off1 += full_coord[2] * u.operand_strides[1][2];
        float scratch[2];
        scratch[0] = in0[off0];
        scratch[1] = in1[off1];
        float step0 = (scratch[0] * scratch[1]);
        float value = step0;
        accumulator = seeded ? (accumulator + value) : value;
        seeded = true;
    }
    long long out_offset = u.out_base;
    out_offset += full_coord[0] * u.out_strides[0];
    out_offset += full_coord[1] * u.out_strides[1];
    out_offset += full_coord[2] * u.out_strides[2];
    out[out_offset] = accumulator;
}
