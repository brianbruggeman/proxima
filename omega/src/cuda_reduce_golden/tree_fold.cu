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
};

extern "C" __global__ void omega_cuda_reduce_r2_ax0_n1_identity_add_zero_wide_gid64c8(
    const float* __restrict__ in0,
    float* __restrict__ out,
    const Uniforms* __restrict__ u_ptr
) {
    const Uniforms u = *u_ptr;
    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long output_index = gid / 32;
    if (output_index >= u.output_total) { return; }
    unsigned int lane = (unsigned int)(gid % 32);
    long long full_coord[2];
    full_coord[0] = 0;
    full_coord[1] = 0;
    long long output_coord[1];
    long long remaining = output_index;
    output_coord[0] = remaining % u.output_extents[0]; remaining /= u.output_extents[0];
    full_coord[0] = output_coord[0];
    float accumulator;
    bool seeded;
    if (lane == 0u) {
        accumulator = 0.0f;
        seeded = true;
    } else {
        accumulator = 0.0f;
        seeded = true;
    }
    long long off_base0 = u.operand_base[0];
    off_base0 += full_coord[0] * u.operand_strides[0][0];
    #pragma unroll 8
    for (unsigned int r = lane; r < (unsigned int)u.reduction_total; r += 32u) {
        long long off0 = off_base0 + (long long)r * u.operand_strides[0][1];
        float scratch[1];
        scratch[0] = in0[off0];
        float step0 = scratch[0];
        float value = step0;
        accumulator = seeded ? (accumulator + value) : value;
        seeded = true;
    }
    #pragma unroll
    for (int shift = 16; shift > 0; shift >>= 1) {
        float shuffled = __shfl_down_sync(PROXIMA_ALL_LANES, accumulator, shift);
        accumulator = accumulator + shuffled;
    }
    if (lane != 0u) { return; }
    long long out_offset = u.out_base;
    out_offset += full_coord[0] * u.out_strides[0];
    out_offset += full_coord[1] * u.out_strides[1];
    out[out_offset] = accumulator;
}
