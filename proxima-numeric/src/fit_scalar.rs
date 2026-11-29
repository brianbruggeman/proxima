//! The operations a sub-block fit needs of its element type beyond the field operators, handed to
//! `crate::symmetric_fit` and `crate::two_level::encode_symmetric` by the one call site that
//! names the host element, so neither is written against a spelled scalar.
//!
//! Teaching pointer: the same idea as `dyadic<Out>` in `format.rs` (the float type is inferred from
//! the caller, never spelled in the algorithm), with the four non-operator operations passed as
//! function items instead of a trait, because a trait needs an `impl` that names the type.
//! [`crate::encode::encode_blocks`] builds the one value from the shared rules: [`crate::fused::fma`]
//! for the encoder's one correctly rounded multiply-add, and ggml's `nearest_int` from [`crate::range_fit`].

/// The element type's non-operator operations, as plain function pointers (no allocation, no
/// dynamic dispatch).
#[derive(Debug, Clone, Copy)]
pub struct FitOps<Real> {
    /// ggml's `GROUP_MAX_EPS` (ggml-quants.c:20): a sub-block whose peak is below it fits to zero.
    pub group_max_eps: Real,
    /// `a * b + c` with one rounding, on every host.
    pub mul_add: fn(Real, Real, Real) -> Real,
    /// The magnitude.
    pub magnitude: fn(Real) -> Real,
    /// ggml `nearest_int`: round half to even.
    pub nearest: fn(Real) -> i32,
    /// Whether the value is neither NaN nor infinite.
    pub is_number: fn(&Real) -> bool,
}
