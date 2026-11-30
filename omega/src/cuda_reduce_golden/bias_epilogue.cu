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
    long long epilogue_operand_base[1];
    long long epilogue_operand_strides[1][1];
};

extern "C" __global__ void omega_cuda_reduce_r2_ax0_n1_identity_add_zero_epi1_fused_identity_o1__add_s0_o0_wide_gid64c8(
    const float* __restrict__ in0,
    const float* __restrict__ epi0,
    float* __restrict__ out,
    const Uniforms* __restrict__ u_ptr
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
    float epi_scratch[2];
    long long epi_off0 = u.epilogue_operand_base[0];
    epi_off0 += output_coord[0] * u.epilogue_operand_strides[0][0];
    epi_scratch[0] = epi0[epi_off0];
    epi_scratch[1] = accumulator;
    float epi_step0 = epi_scratch[1];
    float epi_step1 = (epi_step0 + epi_scratch[0]);
    out[out_offset] = epi_step1;
}
