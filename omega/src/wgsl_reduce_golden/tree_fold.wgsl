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
};

@group(0) @binding(0) var<storage, read> in0: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read> u: Uniforms;

@compute @workgroup_size(32)
fn omega_wgsl_reduce_r2_ax0_n1_identity_add_zero_wide(@builtin(global_invocation_id) global_id: vec3<u32>, @builtin(num_workgroups) num_workgroups: vec3<u32>, @builtin(subgroup_invocation_id) lane: u32) {
    let gid: i32 = i32(global_id.x + global_id.y * num_workgroups.x * 32u);
    let output_index: i32 = gid / 32;
    if (output_index >= u.output_total) { return; }
    var full_coord: array<i32, 2>;
    full_coord[0] = 0;
    full_coord[1] = 0;
    var output_coord: array<i32, 1>;
    var remaining: i32 = output_index;
    output_coord[0] = remaining % u.output_extents[0]; remaining = remaining / u.output_extents[0];
    full_coord[0] = output_coord[0];
    var accumulator: f32;
    var seeded: bool;
    if (lane == 0u) {
        accumulator = 0.0;
        seeded = true;
    } else {
        accumulator = 0.0;
        seeded = true;
    }
    for (var r: i32 = i32(lane); r < u.reduction_total; r = r + 32) {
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
    let shuffled_16: f32 = subgroupShuffleDown(accumulator, 16u);
    accumulator = accumulator + shuffled_16;
    let shuffled_8: f32 = subgroupShuffleDown(accumulator, 8u);
    accumulator = accumulator + shuffled_8;
    let shuffled_4: f32 = subgroupShuffleDown(accumulator, 4u);
    accumulator = accumulator + shuffled_4;
    let shuffled_2: f32 = subgroupShuffleDown(accumulator, 2u);
    accumulator = accumulator + shuffled_2;
    let shuffled_1: f32 = subgroupShuffleDown(accumulator, 1u);
    accumulator = accumulator + shuffled_1;
    let reduced: f32 = accumulator;
    if (lane == 0u) {
        var out_offset: i32 = u.out_base;
        out_offset += full_coord[0] * u.out_strides[0];
        out_offset += full_coord[1] * u.out_strides[1];
        out[out_offset] = reduced;
    }
}
