fn proxima_erf(x: f32) -> f32 {
    let sign: f32 = select(1.0, -1.0, x < 0.0);
    let magnitude: f32 = abs(x);
    let t: f32 = 1.0 / fma(0.3275911, magnitude, 1.0);
    let poly: f32 = t * fma(fma(fma(fma(1.061405429, t, -1.453152027), t, 1.421413741), t, -0.284496736), t, 0.254829592);
    return sign * fma(poly, -exp(-magnitude * magnitude), 1.0);
}

struct Uniforms {
    outer_total: i32,
    inner_len: i32,
    outer_extents: array<i32, 1>,
    operand_base: array<i32, 1>,
    operand_strides: array<array<i32, 1>, 1>,
    out_base: i32,
    out_strides: array<i32, 1>,
};

@group(0) @binding(0) var<storage, read> in0: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read> u: Uniforms;

@compute @workgroup_size(64)
fn omega_wgsl_scan_r1_ax0_n1_identity_add_zero_wide(@builtin(global_invocation_id) global_id: vec3<u32>, @builtin(num_workgroups) num_workgroups: vec3<u32>) {
    let gid: i32 = i32(global_id.x + global_id.y * num_workgroups.x * 64u);
    if (gid != 0) { return; }
    for (var outer: i32 = 0; outer < u.outer_total; outer = outer + 1) {
        var accumulator: f32 = 0.0;
        var seeded: bool = true;
        var running0: i32 = u.operand_base[0];
        var out_running: i32 = u.out_base;
        for (var step: i32 = 0; step < u.inner_len; step = step + 1) {
            var scratch: array<f32, 1>;
            scratch[0] = in0[running0];
            running0 += u.operand_strides[0][0];
            let step0: f32 = scratch[0];
            let value: f32 = step0;
            accumulator = select(value, (accumulator + value), seeded);
            seeded = true;
            out[out_running] = accumulator;
            out_running += u.out_strides[0];
        }
    }
}
