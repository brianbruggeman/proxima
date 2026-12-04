#define PROXIMA_ALL_LANES 0xffffffffu

struct Uniforms {
    long long outer_total;
    long long inner_len;
    long long outer_extents[1];
    long long operand_base[1];
    long long operand_strides[1][1];
    long long out_base;
    long long out_strides[1];
};

extern "C" __global__ void omega_cuda_scan_r1_ax0_n1_identity_add_zero_wide_gid64c8(
    const float* __restrict__ in0,
    float* __restrict__ out,
    const Uniforms* __restrict__ u_ptr
) {
    const Uniforms u = *u_ptr;
    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (gid != 0) { return; }
    for (long long outer = 0; outer < u.outer_total; outer++) {
        float accumulator = 0.0f;
        bool seeded = true;
        long long running0 = u.operand_base[0];
        long long out_running = u.out_base;
        for (long long step = 0; step < u.inner_len; step++) {
            float scratch[1];
            scratch[0] = in0[running0];
            running0 += u.operand_strides[0][0];
            float step0 = scratch[0];
            float value = step0;
            accumulator = seeded ? (accumulator + value) : value;
            seeded = true;
            out[out_running] = accumulator;
            out_running += u.out_strides[0];
        }
    }
}
