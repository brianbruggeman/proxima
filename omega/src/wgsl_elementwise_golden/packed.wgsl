fn proxima_erf(x: f32) -> f32 {
    let sign: f32 = select(1.0, -1.0, x < 0.0);
    let magnitude: f32 = abs(x);
    let t: f32 = 1.0 / fma(0.3275911, magnitude, 1.0);
    let poly: f32 = t * fma(fma(fma(fma(1.061405429, t, -1.453152027), t, 1.421413741), t, -0.284496736), t, 0.254829592);
    return sign * fma(poly, -exp(-magnitude * magnitude), 1.0);
}


fn packed_element_0_code(code: u32) -> f32 {
    let mantissa: u32 = code & 0xfu;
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
    let mantissa: u32 = code & 0x3fu;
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
    let mantissa: u32 = code & 0x3fu;
    return (f32(mantissa)) * 1e0;
}

fn packed_element_0(base: u32, index: u32) -> f32 {
    let code_low_address: u32 = (128u + ((index % 32u) * 8u) + (((index / 32u) % 2u) * 4u) + (((index / 64u) % 4u) * 256u));
    let code_low: u32 = ((u32(((in0[(base + code_low_address / 8u) / 4u] >> (((base + code_low_address / 8u) % 4u) * 8u)) & 0xffu))) >> (code_low_address % 8u)) & 0xfu;
    let code: u32 = code_low;
    let level: f32 = packed_element_0_code(code) * (1.0) - (0.0);
    let scale: f32 = packed_element_0_scale(((u32(((in0[(base + 0u + 0u) / 4u] >> (((base + 0u + 0u) % 4u) * 8u)) & 0xffu)) << 0u) | (u32(((in0[(base + 0u + 1u) / 4u] >> (((base + 0u + 1u) % 4u) * 8u)) & 0xffu)) << 8u)));
    let sub_block: u32 = index / 32u;
    let sub_scale_code_low_address: u32 = (32u + ((sub_block % 4u) * 8u) + (((sub_block / 4u) % 2u) * 64u));
    let sub_scale_code_low: u32 = ((u32(((in0[(base + sub_scale_code_low_address / 8u) / 4u] >> (((base + sub_scale_code_low_address / 8u) % 4u) * 8u)) & 0xffu))) >> (sub_scale_code_low_address % 8u)) & 0xfu;
    let sub_scale_code_high_address: u32 = (36u + ((sub_block % 4u) * 8u) + (((sub_block / 4u) % 2u) * 2u));
    let sub_scale_code_high: u32 = ((u32(((in0[(base + sub_scale_code_high_address / 8u) / 4u] >> (((base + sub_scale_code_high_address / 8u) % 4u) * 8u)) & 0xffu))) >> (sub_scale_code_high_address % 8u)) & 0x3u;
    let sub_scale_code: u32 = (sub_scale_code_low | (sub_scale_code_high << 4u));
    let sub_scale: f32 = packed_element_0_sub_scale(sub_scale_code) * (1.0) - (0.0);
    let effective_scale: f32 = scale * sub_scale;
    let minimum: f32 = packed_element_0_minimum(((u32(((in0[(base + 2u + 0u) / 4u] >> (((base + 2u + 0u) % 4u) * 8u)) & 0xffu)) << 0u) | (u32(((in0[(base + 2u + 1u) / 4u] >> (((base + 2u + 1u) % 4u) * 8u)) & 0xffu)) << 8u)));
    let sub_min_code_low_address: u32 = (64u + ((sub_block % 4u) * 8u) + (((sub_block / 4u) % 2u) * 36u));
    let sub_min_code_low: u32 = ((u32(((in0[(base + sub_min_code_low_address / 8u) / 4u] >> (((base + sub_min_code_low_address / 8u) % 4u) * 8u)) & 0xffu))) >> (sub_min_code_low_address % 8u)) & 0xfu;
    let sub_min_code_high_address: u32 = (68u + ((sub_block % 4u) * 8u) + (((sub_block / 4u) % 2u) * 2u));
    let sub_min_code_high: u32 = ((u32(((in0[(base + sub_min_code_high_address / 8u) / 4u] >> (((base + sub_min_code_high_address / 8u) % 4u) * 8u)) & 0xffu))) >> (sub_min_code_high_address % 8u)) & 0x3u;
    let sub_min_code: u32 = (sub_min_code_low | (sub_min_code_high << 4u));
    let sub_min: f32 = packed_element_0_sub_min(sub_min_code) * (1.0) - (0.0);
    let effective_min: f32 = (-minimum) * sub_min;
    let term: f32 = (1.0) * effective_min;
    let value: f32 = fma(effective_scale, level, term);
    return value;
}

struct Uniforms {
    total_elements: i32,
    extents: array<i32, 1>,
    operand_base: array<i32, 1>,
    operand_strides: array<array<i32, 1>, 1>,
    packed_row_count: array<i32, 1>,
    packed_contraction_width: array<i32, 1>,
};

@group(0) @binding(0) var<storage, read> in0: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read> u: Uniforms;

@compute @workgroup_size(64)
fn omega_wgsl_elementwise_r1_n1_identity_wide_cY85c28a19efc8f729(@builtin(global_invocation_id) global_id: vec3<u32>, @builtin(num_workgroups) num_workgroups: vec3<u32>) {
    let gid: i32 = i32(global_id.x + global_id.y * num_workgroups.x * 64u);
    if (gid >= u.total_elements) { return; }
    var coord: array<i32, 1>;
    var remaining: i32 = gid;
    coord[0] = remaining % u.extents[0]; remaining = remaining / u.extents[0];
    var off0: i32 = u.operand_base[0];
    off0 += coord[0] * u.operand_strides[0][0];
    var scratch: array<f32, 1>;
    let off0_physical: i32 = (off0 % u.packed_row_count[0]) * u.packed_contraction_width[0] + off0 / u.packed_row_count[0];
    scratch[0] = packed_element_0(u32((((u32(off0_physical)) / 256u) * 144u)), u32(((u32(off0_physical)) % 256u)));
    let step0: f32 = scratch[0];
    out[gid] = step0;
}
