fn proxima_erf(x: f32) -> f32 {
    let sign: f32 = select(1.0, -1.0, x < 0.0);
    let magnitude: f32 = abs(x);
    let t: f32 = 1.0 / fma(0.3275911, magnitude, 1.0);
    let poly: f32 = t * fma(fma(fma(fma(1.061405429, t, -1.453152027), t, 1.421413741), t, -0.284496736), t, 0.254829592);
    return sign * fma(poly, -exp(-magnitude * magnitude), 1.0);
}

struct Uniforms {
    output_total: i32,
    reduction_total: i32,
    output_extents: array<i32, 1>,
    reduction_extents: array<i32, 1>,
    operand_base: array<i32, 1>,
    operand_strides: array<array<i32, 2>, 1>,
    out_base: i32,
    out_strides: array<i32, 2>,
    epilogue_operand_base: array<i32, 1>,
    epilogue_operand_strides: array<array<i32, 1>, 1>,
};

@group(0) @binding(0) var<storage, read> in0: array<f32>;
@group(0) @binding(1) var<storage, read> epi0: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<storage, read> u: Uniforms;

@compute @workgroup_size(64)
fn omega_wgsl_reduce_r2_ax0_n1_identity_add_zero_epi1_fused_identity_o1__add_s0_o0_wide(@builtin(global_invocation_id) global_id: vec3<u32>, @builtin(num_workgroups) num_workgroups: vec3<u32>) {
    let gid: i32 = i32(global_id.x + global_id.y * num_workgroups.x * 64u);
    if (gid >= u.output_total) { return; }
    var full_coord: array<i32, 2>;
    full_coord[0] = 0;
    full_coord[1] = 0;
    var output_coord: array<i32, 1>;
    var remaining: i32 = gid;
    output_coord[0] = remaining % u.output_extents[0]; remaining = remaining / u.output_extents[0];
    full_coord[0] = output_coord[0];
    var accumulator: f32 = 0.0;
    var seeded: bool = true;
    for (var r: i32 = 0; r < u.reduction_total; r = r + 1) {
        var reduction_coord: array<i32, 1>;
        var remaining_r: i32 = r;
        reduction_coord[0] = remaining_r % u.reduction_extents[0]; remaining_r = remaining_r / u.reduction_extents[0];
        full_coord[1] = reduction_coord[0];
        var off0: i32 = u.operand_base[0];
        off0 += full_coord[0] * u.operand_strides[0][0];
        off0 += full_coord[1] * u.operand_strides[0][1];
        var scratch: array<f32, 1>;
        scratch[0] = in0[off0];
        let step0: f32 = scratch[0];
        let value: f32 = step0;
        accumulator = select(value, (accumulator + value), seeded);
        seeded = true;
    }
    var out_offset: i32 = u.out_base;
    out_offset += full_coord[0] * u.out_strides[0];
    out_offset += full_coord[1] * u.out_strides[1];
    var epi_scratch: array<f32, 2>;
    var epi_off0: i32 = u.epilogue_operand_base[0];
    epi_off0 += output_coord[0] * u.epilogue_operand_strides[0][0];
    epi_scratch[0] = epi0[epi_off0];
    epi_scratch[1] = accumulator;
    let epi_step0: f32 = epi_scratch[1];
    let epi_step1: f32 = (epi_step0 + epi_scratch[0]);
    out[out_offset] = epi_step1;
}
