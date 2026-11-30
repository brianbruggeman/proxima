fn proxima_erf(x: f32) -> f32 {
    let sign: f32 = select(1.0, -1.0, x < 0.0);
    let magnitude: f32 = abs(x);
    let t: f32 = 1.0 / fma(0.3275911, magnitude, 1.0);
    let poly: f32 = t * fma(fma(fma(fma(1.061405429, t, -1.453152027), t, 1.421413741), t, -0.284496736), t, 0.254829592);
    return sign * fma(poly, -exp(-magnitude * magnitude), 1.0);
}


fn packed_element_0_code(code: u32) -> f32 {
    let mantissa: u32 = code & 0x3u;
    return (f32(mantissa)) * 1e0;
}

fn packed_element_0_scale_scaled_bits(significand: u32, scale: i32) -> u32 {
    if (significand == 0u) {
        return 0u;
    }
    let lead: i32 = 31 - i32(countLeadingZeros(significand));
    let biased: i32 = lead + scale + 127;
    if (biased >= 255) {
        return 0x7f800000u;
    }
    if (biased >= 1) {
        return (u32(biased) << 23u) | ((significand << u32((23 - lead))) & 0x7fffffu);
    }
    let shift: i32 = scale + 149;
    if (shift >= 0) {
        return significand << u32(shift);
    }
    return select(significand >> u32((-shift)), 0u, -shift >= 32);
}

fn packed_element_0_scale(code: u32) -> f32 {
    let mantissa: u32 = code & 0x3ffu;
    let exponent: u32 = (code >> 10u) & 0x1fu;
    let sign: u32 = ((code >> 15u) & 1u) << 31u;
    if (exponent == 0x1fu) {
        return bitcast<f32>(sign | 0x7f800000u | (select((0x400000u | (mantissa << 13u)), 0u, mantissa == 0u)));
    }
    let significand: u32 = select((0x400u | mantissa), mantissa, exponent == 0u);
    let scale: i32 = select((i32(exponent) - (15) - 10), (1 - (15) - 10), exponent == 0u);
    return bitcast<f32>(sign | packed_element_0_scale_scaled_bits(significand, scale));
}

fn packed_element_0_sub_scale(code: u32) -> f32 {
    let mantissa: u32 = code & 0xfu;
    return (f32(mantissa)) * 1e0;
}

fn packed_element_0_minimum_scaled_bits(significand: u32, scale: i32) -> u32 {
    if (significand == 0u) {
        return 0u;
    }
    let lead: i32 = 31 - i32(countLeadingZeros(significand));
    let biased: i32 = lead + scale + 127;
    if (biased >= 255) {
        return 0x7f800000u;
    }
    if (biased >= 1) {
        return (u32(biased) << 23u) | ((significand << u32((23 - lead))) & 0x7fffffu);
    }
    let shift: i32 = scale + 149;
    if (shift >= 0) {
        return significand << u32(shift);
    }
    return select(significand >> u32((-shift)), 0u, -shift >= 32);
}

fn packed_element_0_minimum(code: u32) -> f32 {
    let mantissa: u32 = code & 0x3ffu;
    let exponent: u32 = (code >> 10u) & 0x1fu;
    let sign: u32 = ((code >> 15u) & 1u) << 31u;
    if (exponent == 0x1fu) {
        return bitcast<f32>(sign | 0x7f800000u | (select((0x400000u | (mantissa << 13u)), 0u, mantissa == 0u)));
    }
    let significand: u32 = select((0x400u | mantissa), mantissa, exponent == 0u);
    let scale: i32 = select((i32(exponent) - (15) - 10), (1 - (15) - 10), exponent == 0u);
    return bitcast<f32>(sign | packed_element_0_minimum_scaled_bits(significand, scale));
}

fn packed_element_0_sub_min(code: u32) -> f32 {
    let mantissa: u32 = code & 0xfu;
    return (f32(mantissa)) * 1e0;
}

fn packed_element_0(base: u32, index: u32) -> f32 {
    let code_low_address: u32 = (128u + ((index % 16u) * 8u) + (((index / 16u) % 2u) * 128u) + (((index / 32u) % 4u) * 2u) + (((index / 128u) % 2u) * 256u));
    let code_low: u32 = ((u32(((in0[(base + code_low_address / 8u) / 4u] >> (((base + code_low_address / 8u) % 4u) * 8u)) & 0xffu))) >> (code_low_address % 8u)) & 0x3u;
    let code: u32 = code_low;
    let level: f32 = packed_element_0_code(code) * (1.0) - (0.0);
    let scale: f32 = packed_element_0_scale(((u32(((in0[(base + 80u + 0u) / 4u] >> (((base + 80u + 0u) % 4u) * 8u)) & 0xffu)) << 0u) | (u32(((in0[(base + 80u + 1u) / 4u] >> (((base + 80u + 1u) % 4u) * 8u)) & 0xffu)) << 8u)));
    let sub_block: u32 = index / 16u;
    let sub_scale_code_low_address: u32 = (0u + ((sub_block % 16u) * 8u));
    let sub_scale_code_low: u32 = ((u32(((in0[(base + sub_scale_code_low_address / 8u) / 4u] >> (((base + sub_scale_code_low_address / 8u) % 4u) * 8u)) & 0xffu))) >> (sub_scale_code_low_address % 8u)) & 0xfu;
    let sub_scale_code: u32 = sub_scale_code_low;
    let sub_scale: f32 = packed_element_0_sub_scale(sub_scale_code) * (1.0) - (0.0);
    let effective_scale: f32 = scale * sub_scale;
    let minimum: f32 = packed_element_0_minimum(((u32(((in0[(base + 82u + 0u) / 4u] >> (((base + 82u + 0u) % 4u) * 8u)) & 0xffu)) << 0u) | (u32(((in0[(base + 82u + 1u) / 4u] >> (((base + 82u + 1u) % 4u) * 8u)) & 0xffu)) << 8u)));
    let sub_min_code_low_address: u32 = (4u + ((sub_block % 16u) * 8u));
    let sub_min_code_low: u32 = ((u32(((in0[(base + sub_min_code_low_address / 8u) / 4u] >> (((base + sub_min_code_low_address / 8u) % 4u) * 8u)) & 0xffu))) >> (sub_min_code_low_address % 8u)) & 0xfu;
    let sub_min_code: u32 = sub_min_code_low;
    let sub_min: f32 = packed_element_0_sub_min(sub_min_code) * (1.0) - (0.0);
    let effective_min: f32 = (-minimum) * sub_min;
    let term: f32 = (1.0) * effective_min;
    let value: f32 = fma(effective_scale, level, term);
    return value;
}

struct Uniforms {
    output_total: i32,
    reduction_total: i32,
    output_extents: array<i32, 1>,
    reduction_extents: array<i32, 1>,
    operand_base: array<i32, 2>,
    operand_strides: array<array<i32, 2>, 2>,
    packed_row_count: array<i32, 2>,
    packed_contraction_width: array<i32, 2>,
    out_base: i32,
    out_strides: array<i32, 2>,
};

@group(0) @binding(0) var<storage, read> in0: array<u32>;
@group(0) @binding(1) var<storage, read> in1: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<storage, read> u: Uniforms;

@compute @workgroup_size(64)
fn omega_wgsl_reduce_r2_ax0_n2_multiply_add_zero_wide_cY85d76a19efdb1cd3f(@builtin(global_invocation_id) global_id: vec3<u32>, @builtin(num_workgroups) num_workgroups: vec3<u32>) {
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
        var off1: i32 = u.operand_base[1];
        off1 += full_coord[0] * u.operand_strides[1][0];
        off1 += full_coord[1] * u.operand_strides[1][1];
        var scratch: array<f32, 2>;
        let off0_physical: i32 = (off0 % u.packed_row_count[0]) * u.packed_contraction_width[0] + off0 / u.packed_row_count[0];
        scratch[0] = packed_element_0(u32((((u32(off0_physical)) / 256u) * 84u)), u32(((u32(off0_physical)) % 256u)));
        scratch[1] = in1[off1];
        let step0: f32 = (scratch[0] * scratch[1]);
        let value: f32 = step0;
        accumulator = select(value, (accumulator + value), seeded);
        seeded = true;
    }
    var out_offset: i32 = u.out_base;
    out_offset += full_coord[0] * u.out_strides[0];
    out_offset += full_coord[1] * u.out_strides[1];
    out[out_offset] = accumulator;
}
