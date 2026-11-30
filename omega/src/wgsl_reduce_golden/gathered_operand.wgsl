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
    gather_index_base: array<i32, 1>,
    gather_index_strides: array<array<i32, 2>, 1>,
    gather_element_stride: array<i32, 1>,
    gather_extent: array<i32, 1>,
};

@group(0) @binding(0) var<storage, read> in0: array<f32>;
@group(0) @binding(1) var<storage, read> gather_idx0: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<storage, read> u: Uniforms;
@group(0) @binding(4) var<storage, read_write> fault: array<atomic<u32>>;

@compute @workgroup_size(64)
fn omega_wgsl_reduce_r2_ax0_n1_identity_add_zero_g1_wide(@builtin(global_invocation_id) global_id: vec3<u32>, @builtin(num_workgroups) num_workgroups: vec3<u32>) {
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
    var gather_off0: i32 = u.gather_index_base[0];
    gather_off0 += full_coord[0] * u.gather_index_strides[0][0];
    gather_off0 += full_coord[1] * u.gather_index_strides[0][1];
    var fetched0: i32 = i32(gather_idx0[gather_off0]);
    if (fetched0 < 0 || fetched0 >= u.gather_extent[0]) {
        atomicMax(&fault[0], u32(max(fetched0, 0)) + 1u);
    }
    fetched0 = max(0, min(fetched0, u.gather_extent[0] - 1));
    off0 += fetched0 * u.gather_element_stride[0];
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
    out[out_offset] = accumulator;
}
