fn proxima_erf(x: f32) -> f32 {
    let sign: f32 = select(1.0, -1.0, x < 0.0);
    let magnitude: f32 = abs(x);
    let t: f32 = 1.0 / fma(0.3275911, magnitude, 1.0);
    let poly: f32 = t * fma(fma(fma(fma(1.061405429, t, -1.453152027), t, 1.421413741), t, -0.284496736), t, 0.254829592);
    return sign * fma(poly, -exp(-magnitude * magnitude), 1.0);
}

struct Uniforms {
    total_elements: i32,
    extents: array<i32, 2>,
    operand_base: array<i32, 1>,
    operand_strides: array<array<i32, 2>, 1>,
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
fn omega_wgsl_elementwise_r2_n1_identity_g1_wide(@builtin(global_invocation_id) global_id: vec3<u32>, @builtin(num_workgroups) num_workgroups: vec3<u32>) {
    let gid: i32 = i32(global_id.x + global_id.y * num_workgroups.x * 64u);
    if (gid >= u.total_elements) { return; }
    var coord: array<i32, 2>;
    var remaining: i32 = gid;
    coord[1] = remaining % u.extents[1]; remaining = remaining / u.extents[1];
    coord[0] = remaining % u.extents[0]; remaining = remaining / u.extents[0];
    var off0: i32 = u.operand_base[0];
    off0 += coord[0] * u.operand_strides[0][0];
    off0 += coord[1] * u.operand_strides[0][1];
    var gather_off0: i32 = u.gather_index_base[0];
    gather_off0 += coord[0] * u.gather_index_strides[0][0];
    gather_off0 += coord[1] * u.gather_index_strides[0][1];
    var fetched0: i32 = i32(gather_idx0[gather_off0]);
    if (fetched0 < 0 || fetched0 >= u.gather_extent[0]) {
        atomicMax(&fault[0], u32(max(fetched0, 0)) + 1u);
    }
    fetched0 = max(0, min(fetched0, u.gather_extent[0] - 1));
    off0 += fetched0 * u.gather_element_stride[0];
    var scratch: array<f32, 1>;
    scratch[0] = in0[off0];
    let step0: f32 = scratch[0];
    out[gid] = step0;
}
