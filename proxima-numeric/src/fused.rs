//! The one target rule for the two multiply-add shapes a block decode has: fused exactly where
//! llama.cpp's compiler fuses them, so a decode computes the expression the incumbent's build of
//! the same target runs.
//!
//! llama.cpp writes `x * d + m` (`ggml-quants.c` `dequantize_row_q4_1`, `_q5_1`) and
//! `d1 * q - m1` with `m1 = min * sub_min` (`_q2_K`, `_q4_K`, `_q5_K`) as plain C, and clang
//! contracts a multiply and an add into one `fma` wherever the target has an FMA instruction. For
//! the K formats the contracted multiply is `d1 * q`, and the min's product is negated before it
//! is multiplied: `fma(d1, q, (-min) * sub_min)`. The cross-check against the incumbent's own
//! `dequantize_row_*` fixes that form: a NaN min comes out sign-flipped, an infinite min times a
//! zero sub-min comes out as the default NaN (`0x7fc00000`, not its negation), and when `d1` and
//! the min are both NaN the min's wins, which the hardware's addend-first NaN priority gives only
//! when the min's product is the addend. Every product of a code and a scale is exact in `f32`,
//! so fused and unfused agree on every finite value; they differ only in the payload and sign of
//! a NaN.
//!
//! The rule is fused when the target has a hardware FMA and `f32::mul_add` exists: `aarch64`
//! always has `fmadd`; `x86` and `x86_64` have it only with `target_feature = "fma"` (a generic
//! x86-64 build emits `mulps` + `addps`, as the incumbent's does). `mul_add` is a `std` method,
//! so the `no_std` tier is unfused: it mirrors a build that cannot emit an `fma`, never a software
//! `fma` that would be slower than the mul and add it replaces.
//!
//! The encoder does not take this target rule: [`fma`] is one correctly rounded multiply-add on
//! every host, so the bytes the encoder writes do not depend on the build target.
//!
//! Teaching pointer: [`crate::block_codec`] applies [`mul_add`] to every layout with a min, and
//! `proxima-gguf`'s `q4_1`, `q5_1` dequantizers apply it too; `q2_k`, `q4_k`, `q5_k` compute
//! [`min_term`] once per sub-block and [`scaled_sub`] per element. The incumbent ports and the
//! layout codec share the rule, so they cannot drift apart on it.

#[cfg(all(
    feature = "std",
    any(
        target_arch = "aarch64",
        all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "fma")
    )
))]
mod rule {
    use core::hint::black_box;

    pub const FUSED: bool = true;

    #[inline(always)]
    pub fn mul_add(factor: f32, scale: f32, min: f32) -> f32 {
        factor.mul_add(scale, min)
    }

    #[inline(always)]
    pub fn min_term(min: f32, sub_min: f32) -> f32 {
        // llvm commutes a negate-then-multiply into multiply-then-negate, which turns the default
        // nan of an infinite min times a zero sub-min into its negation; the opaque negation keeps
        // the incumbent's order, once per sub-block
        black_box(-min) * sub_min
    }

    #[inline(always)]
    pub fn scaled_sub(scale: f32, code: f32, term: f32) -> f32 {
        scale.mul_add(code, term)
    }
}

#[cfg(not(all(
    feature = "std",
    any(
        target_arch = "aarch64",
        all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "fma")
    )
)))]
mod rule {
    pub const FUSED: bool = false;

    #[inline(always)]
    pub fn mul_add(factor: f32, scale: f32, min: f32) -> f32 {
        factor * scale + min
    }

    #[inline(always)]
    pub fn min_term(min: f32, sub_min: f32) -> f32 {
        min * sub_min
    }

    #[inline(always)]
    pub fn scaled_sub(scale: f32, code: f32, term: f32) -> f32 {
        scale * code - term
    }
}

/// `true` when this build computes a multiply and an add as one rounding, as llama.cpp's build of
/// the same target does.
pub const FUSED: bool = rule::FUSED;

/// `factor * scale + min`, in llama.cpp's operand order, fused where its compiler fuses it.
#[inline(always)]
pub fn mul_add(factor: f32, scale: f32, min: f32) -> f32 {
    rule::mul_add(factor, scale, min)
}

/// The encoder's multiply-add: `factor * scale + min` with one rounding on every target and in every
/// feature tier, where [`mul_add`] is the decode's target rule.
///
/// The encode's reference is one build (llama.cpp f1ea2062, clang -O3 on aarch64), whose fused sites
/// are `fmadd`. A host with no FMA instruction still computes that expression: `libm::fmaf`
/// (rust-lang/libm, MIT, a port of musl's round-to-odd `fmaf`) is correctly rounded, takes `fmadd`
/// on aarch64 and `vfmadd` where x86 reports FMA at run time, and is `core`-only, so the `no_std`
/// tier encodes the same bytes. Encode is offline quantization: a software path costs time, not bytes.
pub use libm::fmaf as fma;

/// `total + factor * scale`, never fused: the in-order sum of a product that llama.cpp's loop
/// vectorizer turns into a vector multiply and a scalar add per lane.
///
/// `make_qkx2_quants` (ggml-quants.c:799) accumulates `best_error += w * diff` over the whole
/// sub-block (:833), and `sum_l += w*l`, `sum_l2 += w*l*l`, `sum_xl += w*l*x[i]` (:847-849). The
/// shipped build vectorizes those loops (`fmul.4s` of the products, then one `fadd` per element in
/// element order, in `quantize_row_q4_K_ref` of `libggml-base`), so no `fmadd` ever sees them, while
/// the loops it leaves scalar (`sum_x2`, `sum_x`, the refit's `cur_error`) keep theirs and take
/// [`mul_add`]. Written with the operators, not with a spelled scalar, so it is the same on every
/// target, fused or not.
#[inline(always)]
pub fn accumulate<Real>(total: Real, factor: Real, scale: Real) -> Real
where
    Real: core::ops::Mul<Output = Real> + core::ops::Add<Output = Real>,
{
    total + factor * scale
}

/// The K formats' `m1 = min * sub_min`, once per sub-block, in the form [`scaled_sub`] consumes:
/// negated before the multiply where fused, so a NaN min is sign-flipped and an infinite min times
/// a zero sub-min is the default NaN, as the incumbent's contracted code produces.
#[inline(always)]
pub fn min_term(min: f32, sub_min: f32) -> f32 {
    rule::min_term(min, sub_min)
}

/// `scale * code - m1`, per element, given the sub-block's [`min_term`]: `scale * code` fused into
/// the subtract where llama.cpp's compiler fuses it.
#[inline(always)]
pub fn scaled_sub(scale: f32, code: f32, term: f32) -> f32 {
    rule::scaled_sub(scale, code, term)
}

#[cfg(test)]
mod tests {
    use core::hint::black_box;

    use super::*;

    fn decode(scale: f32, code: f32, min: f32, sub_min: f32) -> f32 {
        scaled_sub(scale, code, min_term(min, sub_min))
    }

    #[test]
    fn finite_values_agree_with_the_unfused_expression() {
        let scale = half::f16::from_bits(0x3555).to_f32();
        let min = half::f16::from_bits(0xb2aa).to_f32();
        for code in 0..32u8 {
            let factor = f32::from(code);
            assert_eq!(mul_add(factor, scale, min).to_bits(), (factor * scale + min).to_bits());
            assert_eq!(
                decode(scale, factor, min, f32::from(code)).to_bits(),
                (scale * factor - min * f32::from(code)).to_bits()
            );
        }
    }

    #[test]
    fn zero_times_infinity_against_a_nan_min_is_the_default_nan_where_fused() {
        let nan_min = f32::from_bits(0x7fc0_1234);
        let result = mul_add(black_box(0.0), black_box(f32::INFINITY), black_box(nan_min));
        assert!(result.is_nan());
        if FUSED && cfg!(target_arch = "aarch64") {
            assert_eq!(result.to_bits(), 0x7fc0_0000);
        }
    }

    #[test]
    fn a_nan_min_comes_out_of_the_k_decode_sign_flipped_where_fused() {
        let nan_min = f32::from_bits(0x7fc4_e000);
        let result = decode(black_box(3.0), black_box(5.0), black_box(nan_min), black_box(2.0));
        assert!(result.is_nan());
        if FUSED && cfg!(target_arch = "aarch64") {
            assert_eq!(result.to_bits(), 0xffc4_e000);
        }
    }

    #[test]
    fn an_infinite_min_times_a_zero_sub_min_is_the_default_nan_not_its_negation_where_fused() {
        for min in [f32::INFINITY, f32::NEG_INFINITY] {
            let result = decode(black_box(3.0), black_box(5.0), black_box(min), black_box(0.0));
            assert!(result.is_nan());
            if FUSED && cfg!(target_arch = "aarch64") {
                assert_eq!(result.to_bits(), 0x7fc0_0000, "min {min}");
            }
        }
    }

    #[test]
    fn a_nan_min_beats_a_nan_scale_where_fused() {
        let nan_scale = f32::from_bits(0x7fe9_8000);
        let nan_min = f32::from_bits(0x7fed_c000);
        let result = decode(black_box(nan_scale), black_box(5.0), black_box(nan_min), black_box(2.0));
        assert!(result.is_nan());
        if FUSED && cfg!(target_arch = "aarch64") {
            assert_eq!(result.to_bits(), 0xffed_c000);
        }
    }

    #[test]
    fn accumulate_rounds_the_product_first_where_mul_add_does_not_on_a_fused_target() {
        let factor = black_box(1.000_244_1);
        let total = black_box(-1.000_488_3);
        let accumulated = accumulate(total, factor, factor);
        let contracted = mul_add(factor, factor, total);
        assert_eq!(accumulated.to_bits(), 0);
        if FUSED {
            assert_eq!(contracted.to_bits(), 0x3380_0000);
        }
    }

    #[test]
    fn the_encoder_multiply_add_rounds_once_where_the_split_form_rounds_twice() {
        let factor = black_box(1.000_244_1);
        let total = black_box(-1.000_488_3);
        assert_eq!(fma(factor, factor, total).to_bits(), 0x3380_0000);
        assert_eq!(accumulate(total, factor, factor).to_bits(), 0);
    }

    #[test]
    fn the_encoder_multiply_add_equals_the_std_fma_on_ties_subnormals_overflow_nan_and_signed_zero() {
        let zero = black_box(0.0);
        let edges = [
            zero,
            -zero,
            1.0,
            -1.0,
            0.5,
            3.0,
            1.175_494_4e-38,
            1.0e-45,
            -1.0e-45,
            5.6e-45,
            3.402_823_5e38,
            -3.402_823_5e38,
            1.192_092_9e-7,
            1.0 + 1.192_092_9e-7,
            16_777_217.0,
            1.0 / zero,
            -1.0 / zero,
            zero / zero,
            1.000_244_1,
            -1.000_488_3,
            5.960_464_5e-8,
            -5.960_464_5e-8,
        ];
        let mut compared = 0;
        for &factor in &edges {
            for &scale in &edges {
                for &min in &edges {
                    let ours = fma(black_box(factor), black_box(scale), black_box(min));
                    let reference = factor.mul_add(scale, min);
                    let both_nan = ours.is_nan() && reference.is_nan();
                    assert!(both_nan || ours.to_bits() == reference.to_bits(), "{factor} {scale} {min}");
                    compared += 1;
                }
            }
        }
        assert_eq!(compared, edges.len().pow(3));
    }

    #[test]
    fn aarch64_with_std_is_fused() {
        let fused = black_box(FUSED);
        if cfg!(all(feature = "std", target_arch = "aarch64")) {
            assert!(fused);
        }
        if cfg!(not(feature = "std")) {
            assert!(!fused);
        }
    }
}
