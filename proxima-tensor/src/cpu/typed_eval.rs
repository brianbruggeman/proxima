use super::row_elementwise::{RowRun, WordOperands, run_row_elementwise};
use super::*;
use crate::op::ConstantLiteral;
use crate::{BFloat8, ConstantValue};
use proxima_numeric::float_layout_codec::layout_supported;
use proxima_numeric::{NumericError, NumericFormat, Overflow, Rounding, narrow_to_format};

// ---------------------------------------------------------------------
// Typed elementwise evaluator: every dtype `reject_non_float32` used to
// reject outright, restricted to elementwise-only programs.
//
// `evaluate`/`evaluate_parallel` stay f32-only by construction (their
// buffers, width-tiling, and dot-fold kernels are `Vec<f32>` end to end);
// regeneralizing that pipeline to every width is the "generic element
// parameter threaded through every kernel" option this module's author
// considered and did not take, for the reason `dtype.rs`'s own doc already
// gives for keeping `DType` a runtime field: a single node can mix several
// dtypes (quantized matmul is `i8 x i8 -> i32`), which one `T` cannot
// describe, and threading a type parameter through every SIMD/dot-fold
// kernel here would monomorphize each one per width — compile time and
// code size scale with the ~13-way product, for kernels most callers never
// invoke at most of those widths.
//
// What follows instead is the other option: one runtime-dispatched
// [`TypedBuffer`] enum, matched once at the entry point
// ([`evaluate_typed_with_binder`]) to pick a monomorphized [`Element`] instantiation —
// same shape `DType` itself already uses. Every match arm still hands the
// kernel one contiguous `&[T]`/`Vec<T>`, never a per-element tag or a boxed
// scalar, which is what lets a future NEON kernel specialize per width
// later without changing how a buffer is stored: a 128-bit register packs
// 16 `i8` lanes, 8 `i16`, 4 `i32`, or 2 `i64`; `i128`/`u128` have no NEON
// lane width and would run scalar-only even with a kernel written. No SIMD
// kernel is written here — every op below is a scalar loop — this only
// leaves the representation ready for one.
// ---------------------------------------------------------------------

/// A CPU-native scalar [`evaluate_typed_with_binder`] can execute: every operand and
/// every output is one contiguous `[Self]`, matching what [`TypedBuffer`]
/// stores. `apply` is fallible, not merely a closed match: an integer dtype
/// genuinely cannot execute a transcendental (`exp`/`ln`/`sqrt`/`tanh`/
/// `reciprocal`), an unsigned dtype cannot negate, and integer division has
/// a real undefined case (zero divisor, or `T::MIN / -1`) — each is a named
/// [`TensorError`] at the node it was found, not a panic or a silently wrong
/// answer.
///
/// `'static` is what lets [`run_reduce_typed`]/[`run_scan_typed`] compare
/// `TypeId::of::<T>()` against `TypeId::of::<f32>()` and, on a match,
/// reinterpret this evaluator's `Vec<T>` buffers as the `Vec<f32>` the
/// existing NEON reduce/scan (`run_reduce`/`run_scan`) already take — the
/// specialization that keeps the fast path a single implementation instead
/// of a second copy of the reduction nest.
///
/// Not a pipe, and not converted to one. `DTYPE` is a type-level fact, not
/// a transformation -- it is read only as an ordinary runtime struct field
/// (`dtype: Self::DTYPE` at the two `UnsupportedScalarOp` sites above),
/// never in a const item, array length, match pattern, or `const fn` body
/// anywhere in this workspace, so today the "a `Pipe` impl can't be const"
/// objection is theoretical, not load-bearing. The real reason `Element`
/// stays a trait: `unwrap_block`/`apply`/`reduce_seed`/`from_index` are a
/// per-type dispatch table the 11 `T: Element`-bound functions below
/// (`run_typed_program` through `run_scan_generic`) select at monomorphize
/// time, not a stream of values flowing through combinators -- each is
/// called once per site with its arguments already in hand, nothing is
/// composed. Splitting `apply` out as a pipe would still need a trait
/// bound naming that pipe per `T`, i.e. the same trait under a new name.
pub(super) trait Element: Copy + Default + 'static {
    const DTYPE: DType;

    fn unwrap_block(buffer: &TypedBuffer) -> Option<&[Self]>;
    fn wrap(data: Vec<Self>) -> TypedBuffer;
    fn unwrap_owned(buffer: TypedBuffer) -> Result<Vec<Self>, TypedBuffer>;

    /// The backing `Vec` capacity of a buffer of this element's dtype, `None`
    /// for any other dtype — the mixed-dtype pool's best-fit axis, read
    /// without naming a variant.
    fn block_capacity(buffer: &TypedBuffer) -> Option<usize>;

    fn apply(node: NodeId, op: ScalarOp, args: &[Self]) -> Result<Self, TensorError>;

    /// The reduce seed for `init`, in this element's own type — the typed
    /// counterpart of [`initial_value`]. `None` for [`ReduceInit::FirstElement`],
    /// same as [`initial_value`]: there is no synthetic identity, the first
    /// element visited seeds the accumulator instead.
    fn reduce_seed(init: ReduceInit) -> Option<Self>;

    /// [`BoundOpKind::Iota`]'s output value at position `index`, in this
    /// element's own type — the typed counterpart of [`run_iota`]'s
    /// `index as f32`.
    fn from_index(index: usize) -> Self;

    /// [`BoundOpKind::Constant`]'s literal in this element's own type — the
    /// typed counterpart of [`run_constant`]'s bare `f32`. An integer
    /// element truncates toward zero, the same `as` conversion
    /// [`Element::from_index`] uses in the other direction.
    fn from_literal(value: f32) -> Self;

    /// This value as a gather row index: `Some` when it is an exact integer that fits `i64`,
    /// `None` otherwise (a fractional or out-of-range float, an integer wider than `i64`).
    fn to_index(self) -> Option<i64>;

    /// [`BoundOpKind::Constant`]'s exact value in this element's own type: the
    /// bits [`ConstantValue`] holds in its dtype, decoded without a trip
    /// through single precision.
    fn from_value(value: ConstantValue) -> Self;

    /// The inverse of [`Element::from_value`]: this element's own bits as a
    /// [`ConstantValue`], so every row encodes and decodes through its own type.
    fn to_value(self) -> ConstantValue;

    /// This value as the evaluator's word, the inverse of [`Element::from_literal`] for any
    /// value the row holds exactly.
    fn to_word(self) -> ConstantLiteral;

    /// One element read from its little-endian bytes through [`Element::from_value`], `None` when
    /// `chunk` is not exactly one element wide or the element is wider than [`ConstantValue`]
    /// holds. The integer rows override it with their own byte reader.
    fn from_le_chunk(chunk: &[u8]) -> Option<Self> {
        let width = core::mem::size_of::<Self>();
        let mut bytes = [0u8; 8];
        let held = bytes.get_mut(..chunk.len())?;
        held.copy_from_slice(chunk);
        (chunk.len() == width)
            .then(|| Self::from_value(ConstantValue::from_bits(u64::from_le_bytes(bytes))))
    }

    /// A word stored into this row: `NotRepresentable` at `node` when the row cannot hold it
    /// exactly, so a stored value always reads back as the word that produced it.
    fn from_word(node: NodeId, word: ConstantLiteral) -> Result<Self, TensorError> {
        let stored = Self::from_literal(word);
        let reads_back = stored.to_word() == word || (word.is_nan() && stored.to_word().is_nan());
        reads_back
            .then_some(stored)
            .ok_or(TensorError::NotRepresentable {
                node,
                dtype: Self::DTYPE,
            })
    }

    /// `exp(self)` to a bounded relative error, for a caller whose plan grants
    /// `NumericPolicy::approx_functions`. An element with no cheaper formulation
    /// keeps its exact [`Element::apply`] exponential.
    fn exp_approximation(self) -> Self {
        Self::apply(NodeId(0), ScalarOp::Exponential, &[self]).unwrap_or_default()
    }
}

fn refuse_bitwise(node: NodeId, body: ScalarOp, dtype: DType) -> Result<(), TensorError> {
    if body.runs_only_in_exact_row() {
        return Err(TensorError::UnsupportedScalarOp {
            node,
            op: body,
            dtype,
        });
    }
    Ok(())
}

macro_rules! impl_element_signed_integer {
    ($ty:ty, $dtype:expr, $variant:ident) => {
        impl Element for $ty {
            const DTYPE: DType = $dtype;

            fn unwrap_block(buffer: &TypedBuffer) -> Option<&[Self]> {
                match buffer {
                    TypedBuffer::$variant(data) => Some(data.as_slice()),
                    _ => None,
                }
            }

            fn wrap(data: Vec<Self>) -> TypedBuffer {
                TypedBuffer::$variant(data)
            }

            fn unwrap_owned(buffer: TypedBuffer) -> Result<Vec<Self>, TypedBuffer> {
                match buffer {
                    TypedBuffer::$variant(data) => Ok(data),
                    other => Err(other),
                }
            }

            fn block_capacity(buffer: &TypedBuffer) -> Option<usize> {
                match buffer {
                    TypedBuffer::$variant(data) => Some(data.capacity()),
                    _ => None,
                }
            }

            fn apply(node: NodeId, op: ScalarOp, args: &[Self]) -> Result<Self, TensorError> {
                Ok(match op {
                    ScalarOp::Identity => args[0],
                    ScalarOp::Add => args[0].wrapping_add(args[1]),
                    ScalarOp::Subtract => args[0].wrapping_sub(args[1]),
                    ScalarOp::Multiply => args[0].wrapping_mul(args[1]),
                    ScalarOp::Divide => {
                        return args[0]
                            .checked_div(args[1])
                            .ok_or(TensorError::CheckedDivisionFailed { node });
                    }
                    ScalarOp::Maximum => args[0].max(args[1]),
                    ScalarOp::Minimum => args[0].min(args[1]),
                    ScalarOp::Negate => args[0].wrapping_neg(),
                    ScalarOp::Greater => Self::from(args[0] > args[1]),
                    ScalarOp::Equal => Self::from(args[0] == args[1]),
                    ScalarOp::Select => {
                        if args[0] != 0 {
                            args[1]
                        } else {
                            args[2]
                        }
                    }
                    ScalarOp::And => args[0] & args[1],
                    ScalarOp::Or => args[0] | args[1],
                    ScalarOp::Xor => args[0] ^ args[1],
                    ScalarOp::Not => !args[0],
                    ScalarOp::ShiftLeft => u32::try_from(args[1])
                        .ok()
                        .and_then(|amount| args[0].checked_shl(amount))
                        .unwrap_or_default(),
                    ScalarOp::ShiftRight => u32::try_from(args[1])
                        .ok()
                        .and_then(|amount| args[0].checked_shr(amount))
                        .unwrap_or((args[0] >> (<$ty>::BITS - 1)) >> 1),
                    ScalarOp::Reciprocal
                    | ScalarOp::Exponential
                    | ScalarOp::Logarithm
                    | ScalarOp::SquareRoot
                    | ScalarOp::Tanh
                    | ScalarOp::Erf
                    | ScalarOp::Floor
                    | ScalarOp::Ceil
                    | ScalarOp::RoundEven
                    | ScalarOp::Trunc
                    | ScalarOp::Sin
                    | ScalarOp::Cos
                    | ScalarOp::Tan
                    | ScalarOp::Asin
                    | ScalarOp::Acos
                    | ScalarOp::Atan
                    | ScalarOp::Sinh
                    | ScalarOp::Cosh
                    | ScalarOp::Asinh
                    | ScalarOp::Acosh
                    | ScalarOp::Atanh
                    | ScalarOp::BitCast => {
                        return Err(TensorError::UnsupportedScalarOp {
                            node,
                            op,
                            dtype: Self::DTYPE,
                        });
                    }
                })
            }

            fn reduce_seed(init: ReduceInit) -> Option<Self> {
                match init {
                    ReduceInit::Zero => Some(0),
                    ReduceInit::One => Some(1),
                    ReduceInit::NegativeInfinity => Some(Self::MIN),
                    ReduceInit::PositiveInfinity => Some(Self::MAX),
                    ReduceInit::FirstElement => None,
                }
            }

            fn from_index(index: usize) -> Self {
                index as $ty
            }

            fn from_literal(value: f32) -> Self {
                value as $ty
            }

            fn to_index(self) -> Option<i64> {
                self.try_into().ok()
            }

            fn from_value(value: ConstantValue) -> Self {
                value.bits() as i64 as $ty
            }

            fn to_value(self) -> ConstantValue {
                ConstantValue::from_bits(self as i64 as u64)
            }

            fn to_word(self) -> ConstantLiteral {
                self as ConstantLiteral
            }

            fn from_le_chunk(chunk: &[u8]) -> Option<Self> {
                chunk.try_into().ok().map(<$ty>::from_le_bytes)
            }
        }
    };
}

macro_rules! impl_element_unsigned_integer {
    ($ty:ty, $dtype:expr, $variant:ident) => {
        impl Element for $ty {
            const DTYPE: DType = $dtype;

            fn unwrap_block(buffer: &TypedBuffer) -> Option<&[Self]> {
                match buffer {
                    TypedBuffer::$variant(data) => Some(data.as_slice()),
                    _ => None,
                }
            }

            fn wrap(data: Vec<Self>) -> TypedBuffer {
                TypedBuffer::$variant(data)
            }

            fn unwrap_owned(buffer: TypedBuffer) -> Result<Vec<Self>, TypedBuffer> {
                match buffer {
                    TypedBuffer::$variant(data) => Ok(data),
                    other => Err(other),
                }
            }

            fn block_capacity(buffer: &TypedBuffer) -> Option<usize> {
                match buffer {
                    TypedBuffer::$variant(data) => Some(data.capacity()),
                    _ => None,
                }
            }

            fn apply(node: NodeId, op: ScalarOp, args: &[Self]) -> Result<Self, TensorError> {
                Ok(match op {
                    ScalarOp::Identity => args[0],
                    ScalarOp::Add => args[0].wrapping_add(args[1]),
                    ScalarOp::Subtract => args[0].wrapping_sub(args[1]),
                    ScalarOp::Multiply => args[0].wrapping_mul(args[1]),
                    ScalarOp::Divide => {
                        return args[0]
                            .checked_div(args[1])
                            .ok_or(TensorError::CheckedDivisionFailed { node });
                    }
                    ScalarOp::Maximum => args[0].max(args[1]),
                    ScalarOp::Minimum => args[0].min(args[1]),
                    ScalarOp::Greater => Self::from(args[0] > args[1]),
                    ScalarOp::Equal => Self::from(args[0] == args[1]),
                    ScalarOp::Select => {
                        if args[0] != 0 {
                            args[1]
                        } else {
                            args[2]
                        }
                    }
                    ScalarOp::And => args[0] & args[1],
                    ScalarOp::Or => args[0] | args[1],
                    ScalarOp::Xor => args[0] ^ args[1],
                    ScalarOp::Not => !args[0],
                    ScalarOp::ShiftLeft => u32::try_from(args[1])
                        .ok()
                        .and_then(|amount| args[0].checked_shl(amount))
                        .unwrap_or_default(),
                    ScalarOp::ShiftRight => u32::try_from(args[1])
                        .ok()
                        .and_then(|amount| args[0].checked_shr(amount))
                        .unwrap_or((args[0] >> (<$ty>::BITS - 1)) >> 1),
                    ScalarOp::Negate
                    | ScalarOp::Reciprocal
                    | ScalarOp::Exponential
                    | ScalarOp::Logarithm
                    | ScalarOp::SquareRoot
                    | ScalarOp::Tanh
                    | ScalarOp::Erf
                    | ScalarOp::Floor
                    | ScalarOp::Ceil
                    | ScalarOp::RoundEven
                    | ScalarOp::Trunc
                    | ScalarOp::Sin
                    | ScalarOp::Cos
                    | ScalarOp::Tan
                    | ScalarOp::Asin
                    | ScalarOp::Acos
                    | ScalarOp::Atan
                    | ScalarOp::Sinh
                    | ScalarOp::Cosh
                    | ScalarOp::Asinh
                    | ScalarOp::Acosh
                    | ScalarOp::Atanh
                    | ScalarOp::BitCast => {
                        return Err(TensorError::UnsupportedScalarOp {
                            node,
                            op,
                            dtype: Self::DTYPE,
                        });
                    }
                })
            }

            fn reduce_seed(init: ReduceInit) -> Option<Self> {
                match init {
                    ReduceInit::Zero | ReduceInit::NegativeInfinity => Some(0),
                    ReduceInit::One => Some(1),
                    ReduceInit::PositiveInfinity => Some(Self::MAX),
                    ReduceInit::FirstElement => None,
                }
            }

            fn from_index(index: usize) -> Self {
                index as $ty
            }

            fn from_literal(value: f32) -> Self {
                value as $ty
            }

            fn to_index(self) -> Option<i64> {
                self.try_into().ok()
            }

            fn from_value(value: ConstantValue) -> Self {
                value.bits() as $ty
            }

            fn to_value(self) -> ConstantValue {
                ConstantValue::from_bits(self as u64)
            }

            fn to_word(self) -> ConstantLiteral {
                self as ConstantLiteral
            }

            fn from_le_chunk(chunk: &[u8]) -> Option<Self> {
                chunk.try_into().ok().map(<$ty>::from_le_bytes)
            }
        }
    };
}

impl_element_signed_integer!(i8, DType::INT8, Int8);
impl_element_signed_integer!(i16, DType::INT16, Int16);
impl_element_signed_integer!(i32, DType::INT32, Int32);
impl_element_signed_integer!(i64, DType::INT64, Int64);
impl_element_signed_integer!(i128, DType::INT128, Int128);

impl_element_unsigned_integer!(u8, DType::UINT8, UInt8);
impl_element_unsigned_integer!(u16, DType::UINT16, UInt16);
impl_element_unsigned_integer!(u32, DType::UINT32, UInt32);
impl_element_unsigned_integer!(u64, DType::UINT64, UInt64);
impl_element_unsigned_integer!(u128, DType::UINT128, UInt128);

macro_rules! impl_buffer_access {
    ($variant:ident) => {
        fn unwrap_block(buffer: &TypedBuffer) -> Option<&[Self]> {
            match buffer {
                TypedBuffer::$variant(data) => Some(data.as_slice()),
                _ => None,
            }
        }

        fn wrap(data: Vec<Self>) -> TypedBuffer {
            TypedBuffer::$variant(data)
        }

        fn unwrap_owned(buffer: TypedBuffer) -> Result<Vec<Self>, TypedBuffer> {
            match buffer {
                TypedBuffer::$variant(data) => Ok(data),
                other => Err(other),
            }
        }

        fn block_capacity(buffer: &TypedBuffer) -> Option<usize> {
            match buffer {
                TypedBuffer::$variant(data) => Some(data.capacity()),
                _ => None,
            }
        }
    };
}

impl Element for f32 {
    const DTYPE: DType = DType::FLOAT32;

    impl_buffer_access!(Float32);

    fn apply(node: NodeId, op: ScalarOp, args: &[Self]) -> Result<Self, TensorError> {
        refuse_bitwise(node, op, Self::DTYPE)?;
        Ok(apply_scalar_op(op, args))
    }

    fn reduce_seed(init: ReduceInit) -> Option<Self> {
        initial_value(init)
    }

    fn from_index(index: usize) -> Self {
        index as Self
    }

    fn from_literal(value: f32) -> Self {
        value as Self
    }

    fn to_index(self) -> Option<i64> {
        (self.fract() == 0.0 && self >= i64::MIN as Self && self < -(i64::MIN as Self))
            .then_some(self as i64)
    }

    fn from_value(value: ConstantValue) -> Self {
        Self::from_bits(value.bits() as u32)
    }

    fn to_value(self) -> ConstantValue {
        ConstantValue::from_bits(u64::from(self.to_bits()))
    }

    fn to_word(self) -> ConstantLiteral {
        self
    }

    /// The incumbent's polynomial: ggml's `ggml_v_expf` (ARM optimized-routines
    /// `expf`, `ggml-cpu/vec.h:1148-1150`, "maximum error is 1.45358 plus 0.5
    /// ulps") with the same range reduction and coefficients. `exp(x) = k + k*j`
    /// where `k = 2^n`, `n = round(x * log2(e))`, `j` the degree-5 polynomial in
    /// `b = x - n * ln 2`. Only multiplies, adds, a round, a convert and selects,
    /// so a loop over a contiguous row vectorizes. 0 below -87.33, inf above 88.37
    /// (ggml flushes above 88.38), NaN in gives NaN out.
    #[inline(always)]
    fn exp_approximation(self) -> Self {
        let rounded = (self + self * 0.442_695).round();
        let reduced = (self - rounded * 0.693_145_75) - rounded * 1.428_606_8e-6;
        let square = reduced * reduced;
        let polynomial = 0.999_999_4 * reduced
            + (0.499_991_27
                + 0.166_683_96 * reduced
                + (0.041_899_77 + 0.008_247_39 * reduced) * square)
                * square;
        let exponent = (rounded as i32).clamp(-126, 127) + 127;
        let power_of_two = Self::from_bits((exponent as u32) << 23);
        if self < -87.336_55 {
            0.0
        } else if self > 88.37 {
            Self::INFINITY
        } else {
            power_of_two + power_of_two * polynomial
        }
    }
}

impl Element for f64 {
    const DTYPE: DType = DType::FLOAT64;

    impl_buffer_access!(Float64);

    fn apply(node: NodeId, op: ScalarOp, args: &[Self]) -> Result<Self, TensorError> {
        Ok(match op {
            ScalarOp::Identity => args[0],
            ScalarOp::Add => args[0] + args[1],
            ScalarOp::Subtract => args[0] - args[1],
            ScalarOp::Multiply => args[0] * args[1],
            ScalarOp::Divide => args[0] / args[1],
            ScalarOp::Maximum => args[0].max(args[1]),
            ScalarOp::Minimum => args[0].min(args[1]),
            ScalarOp::Negate => -args[0],
            ScalarOp::Reciprocal => 1.0 / args[0],
            ScalarOp::Exponential => args[0].exp(),
            ScalarOp::Logarithm => args[0].ln(),
            ScalarOp::SquareRoot => args[0].sqrt(),
            ScalarOp::Tanh => args[0].tanh(),
            ScalarOp::Erf => erf_f64(args[0]),
            ScalarOp::Floor => args[0].floor(),
            ScalarOp::Ceil => args[0].ceil(),
            ScalarOp::RoundEven => args[0].round_ties_even(),
            ScalarOp::Trunc => args[0].trunc(),
            ScalarOp::Sin => args[0].sin(),
            ScalarOp::Cos => args[0].cos(),
            ScalarOp::Tan => args[0].tan(),
            ScalarOp::Asin => args[0].asin(),
            ScalarOp::Acos => args[0].acos(),
            ScalarOp::Atan => args[0].atan(),
            ScalarOp::Sinh => args[0].sinh(),
            ScalarOp::Cosh => args[0].cosh(),
            ScalarOp::Asinh => args[0].asinh(),
            ScalarOp::Acosh => args[0].acosh(),
            ScalarOp::Atanh => args[0].atanh(),
            ScalarOp::Greater => f64::from(u8::from(args[0] > args[1])),
            ScalarOp::Equal => f64::from(u8::from(exactly_equal(args[0], args[1]))),
            ScalarOp::Select => {
                if args[0] != 0.0 {
                    args[1]
                } else {
                    args[2]
                }
            }
            ScalarOp::And
            | ScalarOp::Or
            | ScalarOp::Xor
            | ScalarOp::Not
            | ScalarOp::ShiftLeft
            | ScalarOp::ShiftRight
            | ScalarOp::BitCast => {
                return Err(TensorError::UnsupportedScalarOp {
                    node,
                    op,
                    dtype: Self::DTYPE,
                });
            }
        })
    }

    fn reduce_seed(init: ReduceInit) -> Option<Self> {
        match init {
            ReduceInit::Zero => Some(0.0),
            ReduceInit::One => Some(1.0),
            ReduceInit::NegativeInfinity => Some(f64::NEG_INFINITY),
            ReduceInit::PositiveInfinity => Some(f64::INFINITY),
            ReduceInit::FirstElement => None,
        }
    }

    fn from_index(index: usize) -> Self {
        index as Self
    }

    fn from_literal(value: f32) -> Self {
        value as Self
    }

    fn to_index(self) -> Option<i64> {
        (self.fract() == 0.0 && self >= i64::MIN as Self && self < -(i64::MIN as Self))
            .then_some(self as i64)
    }

    fn from_value(value: ConstantValue) -> Self {
        Self::from_bits(value.bits())
    }

    fn to_value(self) -> ConstantValue {
        ConstantValue::from_bits(self.to_bits())
    }

    fn to_word(self) -> ConstantLiteral {
        self as ConstantLiteral
    }
}

/// Shared body for the narrow-float [`Element`] impls: widen operands to
/// `f32`, run the scalar table ([`apply_scalar_op`]), then narrow through
/// each type's own conversion and rounding rules. Each op rounds once; a
/// reduction that needs wider accumulation uses a separate accumulator type.
macro_rules! impl_element_narrow_float {
    ($ty:ty, $dtype:expr, $variant:ident) => {
        impl Element for $ty {
            const DTYPE: DType = $dtype;

            fn unwrap_block(buffer: &TypedBuffer) -> Option<&[Self]> {
                match buffer {
                    TypedBuffer::$variant(data) => Some(data.as_slice()),
                    _ => None,
                }
            }

            fn wrap(data: Vec<Self>) -> TypedBuffer {
                TypedBuffer::$variant(data)
            }

            fn unwrap_owned(buffer: TypedBuffer) -> Result<Vec<Self>, TypedBuffer> {
                match buffer {
                    TypedBuffer::$variant(data) => Ok(data),
                    other => Err(other),
                }
            }

            fn block_capacity(buffer: &TypedBuffer) -> Option<usize> {
                match buffer {
                    TypedBuffer::$variant(data) => Some(data.capacity()),
                    _ => None,
                }
            }

            fn apply(node: NodeId, op: ScalarOp, args: &[Self]) -> Result<Self, TensorError> {
                refuse_bitwise(node, op, Self::DTYPE)?;
                let mut widened = [0.0f32; 3];
                for (slot, value) in widened.iter_mut().zip(args) {
                    *slot = value.to_f32();
                }
                let result = apply_scalar_op(op, &widened[..args.len()]);
                Ok(Self::from_f32(result))
            }

            fn reduce_seed(init: ReduceInit) -> Option<Self> {
                initial_value(init).map(Self::from_f32)
            }

            fn from_index(index: usize) -> Self {
                Self::from_literal(index as f32)
            }

            fn from_literal(value: f32) -> Self {
                Self::from_f32(value)
            }

            fn to_index(self) -> Option<i64> {
                self.to_word().to_index()
            }

            fn from_value(value: ConstantValue) -> Self {
                Self::from_bits(value.bits() as _)
            }

            fn to_value(self) -> ConstantValue {
                ConstantValue::from_bits(u64::from(self.to_bits()))
            }

            fn to_word(self) -> ConstantLiteral {
                self.to_f32()
            }
        }
    };
}

impl_element_narrow_float!(f16, DType::FLOAT16, Float16);
impl_element_narrow_float!(bf16, DType::BFLOAT16, BFloat16);
impl_element_narrow_float!(BFloat8, DType::BFLOAT8, BFloat8);

/// One contiguous typed buffer, tagged by which native type backs it — the
/// storage half of [`evaluate_typed_with_binder`]'s runtime dispatch. Every variant is a
/// plain `Vec<T>`: a whole buffer is tagged, never a scalar, which is what
/// keeps every operand a contiguous, SIMD-ready slice once a kernel is
/// written for it (see this module's typed-evaluator doc). `Bool` is one
/// byte per element, the size `DType::size_bytes` already fixes for it.
/// `Float16`/`BFloat16`/`BFloat8` route each
/// arithmetic op through `f32` and narrow through their scalar contract.
#[derive(Debug, Clone, PartialEq)]
pub enum TypedBuffer {
    Int8(Vec<i8>),
    UInt8(Vec<u8>),
    Int16(Vec<i16>),
    UInt16(Vec<u16>),
    Int32(Vec<i32>),
    UInt32(Vec<u32>),
    Int64(Vec<i64>),
    UInt64(Vec<u64>),
    Int128(Vec<i128>),
    UInt128(Vec<u128>),
    Float16(Vec<f16>),
    BFloat16(Vec<bf16>),
    BFloat8(Vec<BFloat8>),
    Float32(Vec<f32>),
    Float64(Vec<f64>),
    Bool(Vec<bool>),
    /// The one row of every scalar layout with no row of its own: each word is exactly a value
    /// of `dtype`'s layout, rounded through [`narrow_to_format`] on store. The layout is read
    /// at run time from `dtype`, so a new layout is data, never a new variant.
    Layout {
        dtype: DType,
        words: Vec<ConstantLiteral>,
    },
}

impl Element for bool {
    const DTYPE: DType = DType::Bool;

    impl_buffer_access!(Bool);

    fn apply(node: NodeId, op: ScalarOp, args: &[Self]) -> Result<Self, TensorError> {
        match op {
            ScalarOp::Identity => Ok(args[0]),
            ScalarOp::Add | ScalarOp::Maximum => Ok(args[0] | args[1]),
            ScalarOp::Multiply | ScalarOp::Minimum => Ok(args[0] & args[1]),
            ScalarOp::Greater => Ok(args[0] & !args[1]),
            ScalarOp::Equal => Ok(args[0] == args[1]),
            ScalarOp::Select => Ok(if args[0] { args[1] } else { args[2] }),
            _ => Err(TensorError::UnsupportedScalarOp {
                node,
                op,
                dtype: Self::DTYPE,
            }),
        }
    }

    fn reduce_seed(init: ReduceInit) -> Option<Self> {
        match init {
            ReduceInit::Zero | ReduceInit::NegativeInfinity => Some(false),
            ReduceInit::One | ReduceInit::PositiveInfinity => Some(true),
            ReduceInit::FirstElement => None,
        }
    }

    fn from_index(index: usize) -> Self {
        index >= usize::from(true)
    }

    fn from_literal(value: ConstantLiteral) -> Self {
        value != ConstantLiteral::default()
    }

    fn to_index(self) -> Option<i64> {
        Some(i64::from(self))
    }

    fn from_value(value: ConstantValue) -> Self {
        value.bits() >= u64::from(true)
    }

    fn to_value(self) -> ConstantValue {
        ConstantValue::from_bits(u64::from(self))
    }

    fn to_word(self) -> ConstantLiteral {
        ConstantLiteral::from(u8::from(self))
    }
}

fn dtype_of<T: Element>(_data: &[T]) -> DType {
    T::DTYPE
}

impl TypedBuffer {
    #[must_use]
    pub fn dtype(&self) -> DType {
        match self {
            Self::Int8(data) => dtype_of(data),
            Self::UInt8(data) => dtype_of(data),
            Self::Int16(data) => dtype_of(data),
            Self::UInt16(data) => dtype_of(data),
            Self::Int32(data) => dtype_of(data),
            Self::UInt32(data) => dtype_of(data),
            Self::Int64(data) => dtype_of(data),
            Self::UInt64(data) => dtype_of(data),
            Self::Int128(data) => dtype_of(data),
            Self::UInt128(data) => dtype_of(data),
            Self::Float16(data) => dtype_of(data),
            Self::BFloat16(data) => dtype_of(data),
            Self::BFloat8(data) => dtype_of(data),
            Self::Float32(data) => dtype_of(data),
            Self::Float64(data) => dtype_of(data),
            Self::Bool(data) => dtype_of(data),
            Self::Layout { dtype, .. } => *dtype,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Int8(data) => data.len(),
            Self::UInt8(data) => data.len(),
            Self::Int16(data) => data.len(),
            Self::UInt16(data) => data.len(),
            Self::Int32(data) => data.len(),
            Self::UInt32(data) => data.len(),
            Self::Int64(data) => data.len(),
            Self::UInt64(data) => data.len(),
            Self::Int128(data) => data.len(),
            Self::UInt128(data) => data.len(),
            Self::Float16(data) => data.len(),
            Self::BFloat16(data) => data.len(),
            Self::BFloat8(data) => data.len(),
            Self::Float32(data) => data.len(),
            Self::Float64(data) => data.len(),
            Self::Bool(data) => data.len(),
            Self::Layout { words, .. } => words.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// A buffer of `dtype` read from little-endian element bytes, through the element row of that
    /// dtype; `None` when no integer row backs the dtype or `bytes` is not whole elements.
    #[must_use]
    pub fn from_le_bytes(dtype: DType, bytes: &[u8]) -> Option<Self> {
        ELEMENT_ROWS
            .iter()
            .find(|element| element.dtype == dtype)
            .and_then(|element| (element.from_le)(bytes))
    }

    /// Whether every element reads back as the same integer through the evaluator's word, so a
    /// word reader and this buffer agree; false past the word's significand width.
    #[must_use]
    pub fn words_are_exact(&self) -> bool {
        let dtype = self.dtype();
        ELEMENT_ROWS
            .iter()
            .find(|element| element.dtype == dtype)
            .is_some_and(|element| (element.words_exact)(self))
    }

    /// Each element as the bits its row stores (the element's own bit encoding); `None` when no row backs
    /// the dtype.
    #[must_use]
    pub fn bit_values(&self) -> Option<Vec<ConstantValue>> {
        let dtype = self.dtype();
        ELEMENT_ROWS
            .iter()
            .find(|element| element.dtype == dtype)
            .and_then(|element| (element.bits)(self))
    }

    /// A buffer of `dtype` whose elements read `bits` (the element's own bit decoding); `None` when no
    /// row backs the dtype. A bitcast reads one buffer's [`TypedBuffer::bit_values`] into another
    /// dtype's row this way, so no value passes through a word.
    #[must_use]
    pub fn from_bit_values(dtype: DType, bits: &[ConstantValue]) -> Option<Self> {
        ELEMENT_ROWS
            .iter()
            .find(|element| element.dtype == dtype)
            .map(|element| (element.from_bits)(bits))
    }

    /// The first element this buffer and `other` hold differently, each side as the bits its
    /// element row stores, compared without a trip through the evaluator's word; `None` when
    /// they agree over their common length or no row backs the dtype.
    #[must_use]
    pub fn first_difference(&self, other: &Self) -> Option<(usize, ConstantValue, ConstantValue)> {
        let dtype = self.dtype();
        ELEMENT_ROWS
            .iter()
            .find(|element| element.dtype == dtype)
            .and_then(|element| (element.difference)(self, other))
    }

    /// Every element as the evaluator's word, read through the element row of this buffer's
    /// dtype (`Element::to_word`); `None` when no row backs the dtype.
    #[must_use]
    pub fn to_words(&self) -> Option<Vec<ConstantLiteral>> {
        if let Self::Layout { words, .. } = self {
            return Some(words.clone());
        }
        let dtype = self.dtype();
        ELEMENT_ROWS
            .iter()
            .find(|element| element.dtype == dtype)
            .and_then(|element| (element.words)(self))
    }
}

/// [`typed_program_plan`]'s answer: either every node in the program shares
/// one dtype (the only shape this evaluator supported before mixed
/// precision), or exactly one dtype change occurs, and only at a
/// [`Op::Reduce`] node's own accumulator — the quantized-accumulate shape
/// (`i8` operand folded into an `i32` accumulator) that a single uniform
/// dtype cannot express. See [`typed_program_plan`]'s own doc for the
/// structural check that produces this.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TypedPlan {
    Uniform(DType),
    Widened { operand: DType, accumulator: DType },
}

/// Validates a program is executable by [`evaluate_typed_with_binder`] and returns its
/// [`TypedPlan`].
///
/// A THIRD role sits alongside the operand/accumulator pair below: a
/// gather's `indices` node ([`index_node_ids`], the same structural
/// detection [`reject_non_float32`]'s f32 pipeline already uses to exempt
/// gather indices from its own uniform-dtype rule). An index node is
/// exempt from the uniform/widened dtype check entirely — it may carry any
/// [`DType::is_integer`] dtype regardless of what the rest of the program
/// runs at — but a non-integer index dtype (a float, or `Bool`) is an
/// honest `NotLowerable`, never silently coerced. [`run_typed_program`] and
/// [`run_widened_program`] execute this role for real: [`canonical_index_buffers`]
/// widens every index node's caller-supplied buffer into one canonical
/// `i64` table once, up front, and [`fill_gather_cursors_typed`] reads a
/// gathered operand's fetched index from that table instead of the
/// compute-dtype operand table — the plan only had to stop rejecting the
/// shape at the door once that table existed to back it.
///
/// Two shapes pass beyond that, everything else is
/// [`TensorError::NotLowerable`]:
///
/// - **uniform** — every non-index node shares one dtype. This is the
///   whole-program restriction this function always enforced; it is
///   unchanged for any program that never mixes dtypes, which is what keeps
///   the existing f32 NEON fast path (`run_reduce_typed`/`run_scan_typed`'s
///   `T = f32` specialization) reachable exactly as before.
/// - **widened** — every non-index node up to some position shares one
///   dtype (`operand`), the node at that position is an [`Op::Reduce`]
///   whose own dtype differs (`accumulator`), and every node from there on
///   shares `accumulator`. A `Reduce`'s `operand: NodeId` field only ever
///   points backwards (this crate's own SSA invariant — see [`Op::append`]'s
///   doc), so the dtype that changed at that node is provably the fold's
///   operand dtype widening into its accumulator, not an unrelated node
///   happening to differ. [`evaluate_typed_with_binder`] dispatches this shape to
///   [`run_widened_program`], scoped to the pairs it ships a [`Convert`]
///   [`Pipe`] for — see that function's own doc.
///
/// Any dtype change outside those shapes (a third distinct non-index dtype,
/// or a change at a non-`Reduce` node) is rejected with an honest
/// `NotLowerable` rather than silently picked apart. `Bool` is out at any
/// non-index position — see [`TypedBuffer`]'s doc; `BFloat16`/`Float16`/
/// `BFloat8` are typed elements, but BF8 reductions require an F32
/// accumulator rather than a BF8 fold.
pub(super) fn typed_program_plan(program: &[Op]) -> Result<TypedPlan, TensorError> {
    let index_nodes = index_node_ids(program);
    let base_dtype = program
        .iter()
        .enumerate()
        .find(|(position, _)| !index_nodes.contains(&NodeId(*position as u32)))
        .map(|(_, expr)| expr.dtype())
        .ok_or(TensorError::Empty)?;
    let mut widen_at: Option<(usize, DType)> = None;
    for (position, expr) in program.iter().enumerate() {
        let node = NodeId(position as u32);
        let dtype = expr.dtype();
        if index_nodes.contains(&node) {
            if !dtype.is_integer() {
                return Err(TensorError::NotLowerable {
                    node,
                    reason: "a gather index node must carry an integer dtype",
                });
            }
            continue;
        }
        if dtype == DType::FP6_E3_M2 {
            return Err(TensorError::NotLowerable {
                node,
                reason: "fp6 e3m2 is a block codec and has no typed scalar element",
            });
        }
        if dtype == DType::BFLOAT8 && matches!(expr, Op::Reduce(_)) {
            return Err(TensorError::NotLowerable {
                node,
                reason: "bfloat8 reductions require an f32 accumulator",
            });
        }
        if dtype == base_dtype {
            continue;
        }
        match widen_at {
            None => widen_at = Some((position, dtype)),
            Some((_, accumulator)) if accumulator == dtype => {}
            Some(_) => {
                return Err(TensorError::NotLowerable {
                    node,
                    reason: "the typed evaluator supports at most one dtype change per program",
                });
            }
        }
    }
    match widen_at {
        None => Ok(TypedPlan::Uniform(base_dtype)),
        Some((position, accumulator)) => {
            if !matches!(program[position], Op::Reduce(_)) {
                return Err(TensorError::NotLowerable {
                    node: NodeId(position as u32),
                    reason: "a dtype change may only occur at a Reduce node's own accumulator",
                });
            }
            Ok(TypedPlan::Widened {
                operand: base_dtype,
                accumulator,
            })
        }
    }
}

/// One requested output's node, shape, and data — [`evaluate_typed_with_binder`]'s
/// per-dtype row, and [`run_typed_program`]'s own before it is wrapped into
/// a [`TypedBuffer`].
pub(super) type TypedRow<Data> = (NodeId, Vec<u64>, Data);

/// Run an elementwise-or-reduce tensor program against a caller-chosen
/// non-f32 (or f64) dtype — the full-width counterpart of [`evaluate_with_binder`] for
/// the programs `reject_non_float32` used to reject outright. See
/// `typed_program_plan` for exactly which programs qualify, and for the
/// uniform case, `DType::FLOAT32` dispatches `run_typed_program` the same as
/// every other width, but that function's own [`Op::Reduce`] handling
/// specializes straight back to the existing NEON `run_reduce`/`run_scan`
/// for `T = f32` — see `run_reduce_typed`'s doc. A `TypedPlan::Widened`
/// program dispatches to `run_widened_program` instead, over the
/// `(operand, accumulator)` pairs that section ships a [`Convert`] for.
pub fn evaluate_typed_with_binder(
    program: &[Op],
    symbols: &[u64],
    blocks: &[TypedBuffer],
    outputs: &[NodeId],
    binder: StageBinder,
) -> Result<Vec<TypedRow<TypedBuffer>>, TensorError> {
    match typed_program_plan(program)? {
        TypedPlan::Uniform(dtype) => {
            evaluate_uniform_typed(dtype, program, symbols, blocks, outputs, binder)
        }
        TypedPlan::Widened {
            operand,
            accumulator,
        } => evaluate_widened_typed(
            operand,
            accumulator,
            program,
            symbols,
            blocks,
            outputs,
            binder,
        ),
    }
}

type ProgramRunner = fn(
    &[Op],
    &[u64],
    &[TypedBuffer],
    &[NodeId],
    StageBinder,
) -> Result<Vec<TypedRow<TypedBuffer>>, TensorError>;

/// One typed element's entry in [`ELEMENT_ROWS`]: its `DType` read from
/// [`Element::DTYPE`] and its whole-program runner.
pub(super) struct ElementRow {
    pub(super) dtype: DType,
    program: ProgramRunner,
    pub(super) store: WordStore,
    words: WordsReader,
    pub(super) own: RowRunner,
    from_le: LeReader,
    words_exact: WordsExact,
    difference: Difference,
    bits: BitsReader,
    from_bits: BitsWriter,
}

type LeReader = fn(&[u8]) -> Option<TypedBuffer>;

type WordsExact = fn(&TypedBuffer) -> bool;

type BitsReader = fn(&TypedBuffer) -> Option<Vec<ConstantValue>>;

type BitsWriter = fn(&[ConstantValue]) -> TypedBuffer;

// each element as the bits its row stores, the form a bitcast hands to another row
fn buffer_bits<T: Element>(buffer: &TypedBuffer) -> Option<Vec<ConstantValue>> {
    T::unwrap_block(buffer).map(|data| data.iter().map(|&value| value.to_value()).collect())
}

fn buffer_from_bits<T: Element>(bits: &[ConstantValue]) -> TypedBuffer {
    T::wrap(bits.iter().map(|&value| T::from_value(value)).collect())
}

type Difference = fn(&TypedBuffer, &TypedBuffer) -> Option<(usize, ConstantValue, ConstantValue)>;

// the first element two buffers of this row disagree on, each side as the bits its row holds
fn buffer_difference<T: Element>(
    left: &TypedBuffer,
    right: &TypedBuffer,
) -> Option<(usize, ConstantValue, ConstantValue)> {
    let (left, right) = (T::unwrap_block(left)?, T::unwrap_block(right)?);
    left.iter()
        .zip(right)
        .map(|(&held, &other)| (held.to_value(), other.to_value()))
        .enumerate()
        .find(|(_, (held, other))| held != other)
        .map(|(index, (held, other))| (index, held, other))
}

fn buffer_from_le<T: Element>(bytes: &[u8]) -> Option<TypedBuffer> {
    let width = core::mem::size_of::<T>();
    if !bytes.len().is_multiple_of(width) {
        return None;
    }
    bytes
        .chunks_exact(width)
        .map(T::from_le_chunk)
        .collect::<Option<Vec<T>>>()
        .map(T::wrap)
}

fn buffer_words_exact<T: Element>(buffer: &TypedBuffer) -> bool {
    T::unwrap_block(buffer).is_some_and(|data| {
        data.iter()
            .all(|&value| exact_integer_word::<T>(NodeId(0), value.to_word()).is_ok())
    })
}

pub(super) type RowRunner = fn(
    &BoundOp,
    &WordOperands<'_>,
    &mut [Option<TypedBuffer>],
    &mut Vec<TypedBuffer>,
    &mut Vec<ConstantLiteral>,
) -> Result<RowRun, TensorError>;

type WordsReader = fn(&TypedBuffer) -> Option<Vec<ConstantLiteral>>;

fn buffer_words<T: Element>(buffer: &TypedBuffer) -> Option<Vec<ConstantLiteral>> {
    T::unwrap_block(buffer).map(|data| data.iter().map(|&value| value.to_word()).collect())
}

pub(super) type WordStore =
    fn(NodeId, &mut [ConstantLiteral], &mut Option<TypedBuffer>) -> Result<(), TensorError>;

/// A non-float row takes a word only while the word can still name its integer: past the word
/// layout's significand width a sum has already rounded to a neighbouring integer, so the row
/// refuses at `node` instead of storing the rounded value.
pub(super) fn exact_integer_word<T: Element>(
    node: NodeId,
    word: ConstantLiteral,
) -> Result<ConstantLiteral, TensorError> {
    let NumericFormat::Scalar(layout) = <ConstantLiteral as Element>::DTYPE.numeric_format() else {
        return Ok(word);
    };
    let limit = 1_u64 << (u32::from(layout.mantissa_bits) + 1);
    (word.abs() < limit as ConstantLiteral || word.is_nan())
        .then_some(word)
        .ok_or(TensorError::PastExactLimit {
            node,
            dtype: T::DTYPE,
            limit,
        })
}

/// A word as this row holds it: a float row rounds through the format codec (nearest, ties to
/// even, the format's own overflow policy), every other row takes the word as is and refuses
/// in [`Element::from_word`] when it cannot hold it exactly.
fn rounded_word<T: Element>(
    node: NodeId,
    word: ConstantLiteral,
) -> Result<ConstantLiteral, TensorError> {
    if !T::DTYPE.is_float() {
        return exact_integer_word::<T>(node, word);
    }
    narrow_word(T::DTYPE, word).map_err(|_| TensorError::NotRepresentable {
        node,
        dtype: T::DTYPE,
    })
}

fn narrow_word(dtype: DType, word: ConstantLiteral) -> Result<ConstantLiteral, NumericError> {
    narrow_to_format(
        word,
        &dtype.numeric_format(),
        Rounding::NearestTiesEven,
        Overflow::Format,
    )
}

/// A word as the layout row holds it: a float layout rounds, an integer layout takes only a
/// word it holds exactly (the codec clamps and rounds, so a changed word is a refused one).
fn layout_word(
    node: NodeId,
    dtype: DType,
    word: ConstantLiteral,
) -> Result<ConstantLiteral, TensorError> {
    let narrowed = narrow_word(dtype, word).map_err(TensorError::Numeric)?;
    (dtype.is_float() || narrowed == word)
        .then_some(narrowed)
        .ok_or(TensorError::NotRepresentable { node, dtype })
}

/// [`store_words`] for the layout row: `words` become `dtype`'s own values in `slot`, reusing
/// the slot's vector when it already holds this layout.
pub(super) fn store_layout_words(
    node: NodeId,
    dtype: DType,
    words: &mut [ConstantLiteral],
    slot: &mut Option<TypedBuffer>,
) -> Result<(), TensorError> {
    let mut data = match slot.take() {
        Some(TypedBuffer::Layout { dtype: held, words }) if held == dtype => words,
        _ => Vec::new(),
    };
    data.clear();
    data.reserve(words.len());
    for word in words.iter_mut() {
        *word = layout_word(node, dtype, *word)?;
        data.push(*word);
    }
    *slot = Some(TypedBuffer::Layout { dtype, words: data });
    Ok(())
}

/// Whether `dtype`, which has no row of its own, is a scalar layout the codec narrows to: the
/// lookup that picks the layout row, with the codec's own refusal when it is not.
pub(super) fn layout_row_check(dtype: DType) -> Result<(), NumericError> {
    match dtype.numeric_format() {
        NumericFormat::Scalar(layout) => layout_supported(&layout),
        other => Err(NumericError::NoDecoder {
            format: other.name().unwrap_or("unnamed"),
        }),
    }
}

/// Converts `words` into `slot` as this row's elements, then rewrites each word as the row's
/// own value, so a word reader reads exactly what the row holds. The slot's own vector is
/// reused, so a steady-state store allocates nothing.
fn store_words<T: Element>(
    node: NodeId,
    words: &mut [ConstantLiteral],
    slot: &mut Option<TypedBuffer>,
) -> Result<(), TensorError> {
    let mut data = slot
        .take()
        .and_then(|held| T::unwrap_owned(held).ok())
        .unwrap_or_default();
    data.clear();
    data.reserve(words.len());
    for word in words.iter_mut() {
        let stored = T::from_word(node, rounded_word::<T>(node, *word)?)?;
        *word = stored.to_word();
        data.push(stored);
    }
    *slot = Some(T::wrap(data));
    Ok(())
}

const fn row<T: Element>() -> ElementRow {
    ElementRow {
        dtype: T::DTYPE,
        program: run_wrapped_program::<T>,
        store: store_words::<T>,
        words: buffer_words::<T>,
        own: run_row_elementwise::<T>,
        from_le: buffer_from_le::<T>,
        words_exact: buffer_words_exact::<T>,
        difference: buffer_difference::<T>,
        bits: buffer_bits::<T>,
        from_bits: buffer_from_bits::<T>,
    }
}

pub(super) const ELEMENT_ROWS: [ElementRow; 16] = [
    row::<bool>(),
    row::<f16>(),
    row::<bf16>(),
    row::<f32>(),
    row::<BFloat8>(),
    row::<i8>(),
    row::<u8>(),
    row::<i16>(),
    row::<u16>(),
    row::<i32>(),
    row::<u32>(),
    row::<i64>(),
    row::<u64>(),
    row::<i128>(),
    row::<u128>(),
    row::<f64>(),
];

fn run_wrapped_program<T: Element>(
    program: &[Op],
    symbols: &[u64],
    blocks: &[TypedBuffer],
    outputs: &[NodeId],
    binder: StageBinder,
) -> Result<Vec<TypedRow<TypedBuffer>>, TensorError> {
    let rows = run_typed_program::<T>(program, symbols, blocks, outputs, binder)?;
    Ok(rows
        .into_iter()
        .map(|(node, shape, data)| (node, shape, T::wrap(data)))
        .collect())
}

/// [`evaluate_typed_with_binder`]'s [`TypedPlan::Uniform`] arm: the whole-program,
/// single-dtype lookup through [`ELEMENT_ROWS`].
pub(super) fn evaluate_uniform_typed(
    dtype: DType,
    program: &[Op],
    symbols: &[u64],
    blocks: &[TypedBuffer],
    outputs: &[NodeId],
    binder: StageBinder,
) -> Result<Vec<TypedRow<TypedBuffer>>, TensorError> {
    let Some(element) = ELEMENT_ROWS.iter().find(|element| element.dtype == dtype) else {
        let position = program
            .iter()
            .position(|expr| expr.dtype() == dtype)
            .unwrap_or_default();
        return Err(TensorError::NotLowerable {
            node: NodeId(position as u32),
            reason: "this dtype has no typed scalar element",
        });
    };
    (element.program)(program, symbols, blocks, outputs, binder)
}

/// [`evaluate_typed_with_binder`]'s [`TypedPlan::Widened`] arm — the `(operand,
/// accumulator)` dispatch table. Scoped to the pairs actually shipped, not
/// the full `DType x DType` cross product: `(Int8, Int32)` (the
/// quantized-accumulate case `typed_program_plan`'s doc names), `(Int16,
/// Int64)` and `(UInt8, UInt32)` (the same accumulation-overflow shape at
/// other integer widths), and `(Float16, Float32)`/`(BFloat16, Float32)`/
/// `(BFloat8, Float32)` (narrow float operands folded into an f32
/// accumulator). Any other pair is an
/// honest [`TensorError::NotLowerable`] — never a silent wrong result from
/// picking the nearer-available width.
pub(super) fn evaluate_widened_typed(
    operand: DType,
    accumulator: DType,
    program: &[Op],
    symbols: &[u64],
    blocks: &[TypedBuffer],
    outputs: &[NodeId],
    binder: StageBinder,
) -> Result<Vec<TypedRow<TypedBuffer>>, TensorError> {
    match (operand, accumulator) {
        (DType::INT8, DType::INT32) => Ok(run_widened_program::<i8, i32>(
            program, symbols, blocks, outputs, binder,
        )?
        .into_iter()
        .map(|(node, shape, data)| (node, shape, TypedBuffer::Int32(data)))
        .collect()),
        (DType::INT16, DType::INT64) => Ok(run_widened_program::<i16, i64>(
            program, symbols, blocks, outputs, binder,
        )?
        .into_iter()
        .map(|(node, shape, data)| (node, shape, TypedBuffer::Int64(data)))
        .collect()),
        (DType::UINT8, DType::UINT32) => Ok(run_widened_program::<u8, u32>(
            program, symbols, blocks, outputs, binder,
        )?
        .into_iter()
        .map(|(node, shape, data)| (node, shape, TypedBuffer::UInt32(data)))
        .collect()),
        _ if operand == DType::FLOAT16 && accumulator == DType::FLOAT32 => Ok(
            run_widened_program::<f16, f32>(program, symbols, blocks, outputs, binder)?
                .into_iter()
                .map(|(node, shape, data)| (node, shape, TypedBuffer::Float32(data)))
                .collect(),
        ),
        _ if operand == DType::BFLOAT16 && accumulator == DType::FLOAT32 => Ok(
            run_widened_program::<bf16, f32>(program, symbols, blocks, outputs, binder)?
                .into_iter()
                .map(|(node, shape, data)| (node, shape, TypedBuffer::Float32(data)))
                .collect(),
        ),
        _ if operand == DType::BFLOAT8 && accumulator == DType::FLOAT32 => Ok(
            run_widened_program::<BFloat8, f32>(program, symbols, blocks, outputs, binder)?
                .into_iter()
                .map(|(node, shape, data)| (node, shape, TypedBuffer::Float32(data)))
                .collect(),
        ),
        _ => Err(TensorError::NotLowerable {
            node: NodeId(0),
            reason: "the typed evaluator does not ship a mixed-precision reduce pair for this \
                     operand/accumulator combination",
        }),
    }
}

/// Widens one caller-supplied index block into [`GatherCursor`]'s canonical
/// `i64` width, matching the same lossy `raw as i64` truncation
/// [`GatherCursor::fetch_and_advance`]'s f32 sibling already performs at
/// every element read (`i128`/`u128`/`u64` values past `i64::MAX` truncate
/// exactly as they would there) — paid once per index buffer here instead
/// of once per gathered element. A non-integer `TypedBuffer` variant is an
/// honest `NotLowerable`: [`typed_program_plan`] already rejected a
/// non-integer index node's *declared* dtype, this rejects the buffer the
/// caller actually handed over disagreeing with that at the same gate.
pub(super) fn typed_buffer_to_index(
    node: NodeId,
    buffer: &TypedBuffer,
) -> Result<Vec<i64>, TensorError> {
    match buffer {
        TypedBuffer::Int8(data) => Ok(data.iter().map(|&value| i64::from(value)).collect()),
        TypedBuffer::UInt8(data) => Ok(data.iter().map(|&value| i64::from(value)).collect()),
        TypedBuffer::Int16(data) => Ok(data.iter().map(|&value| i64::from(value)).collect()),
        TypedBuffer::UInt16(data) => Ok(data.iter().map(|&value| i64::from(value)).collect()),
        TypedBuffer::Int32(data) => Ok(data.iter().map(|&value| i64::from(value)).collect()),
        TypedBuffer::UInt32(data) => Ok(data.iter().map(|&value| i64::from(value)).collect()),
        TypedBuffer::Int64(data) => Ok(data.clone()),
        TypedBuffer::UInt64(data) => Ok(data.iter().map(|&value| value as i64).collect()),
        TypedBuffer::Int128(data) => Ok(data.iter().map(|&value| value as i64).collect()),
        TypedBuffer::UInt128(data) => Ok(data.iter().map(|&value| value as i64).collect()),
        TypedBuffer::Float16(_)
        | TypedBuffer::BFloat16(_)
        | TypedBuffer::BFloat8(_)
        | TypedBuffer::Float32(_)
        | TypedBuffer::Float64(_)
        | TypedBuffer::Bool(_)
        | TypedBuffer::Layout { .. } => Err(TensorError::NotLowerable {
            node,
            reason: "a gather index buffer must carry an integer dtype",
        }),
    }
}

/// Builds [`fill_gather_cursors_typed`]'s canonical `i64` index-buffer
/// table, one entry per [`index_node_ids`] member, from the same
/// caller-supplied `blocks` [`run_typed_program`]/[`run_widened_program`]
/// bind their own compute-dtype operand table from — every index node this
/// evaluator supports is a caller-supplied [`Op::Input`] leaf, the shape
/// [`crate::spec`]'s `Gather` table construction and every differential
/// gather test in this module actually produce. A computed index node
/// (derived through `Elementwise`/`Reduce`/`Iota`/`Constant` instead of
/// supplied as a block) is an honest `NotLowerable` rather than a second,
/// unexercised execution nest guessed at without a test to prove it right —
/// see [`TensorError::NotLowerable`]'s own doc on preferring a named gap
/// over a silently wrong result.
pub(super) fn canonical_index_buffers(
    program: &[Op],
    shapes: &shape::Shapes,
    block_nodes: &[NodeId],
    blocks: &[TypedBuffer],
) -> Result<Vec<Option<Vec<i64>>>, TensorError> {
    let index_nodes = index_node_ids(program);
    let mut index_buffers: Vec<Option<Vec<i64>>> = vec![None; program.len()];
    for (node, buffer) in block_nodes.iter().zip(blocks.iter()) {
        if !index_nodes.contains(node) {
            continue;
        }
        let data = typed_buffer_to_index(*node, buffer)?;
        let expected = element_count(shapes.of(*node));
        if data.len() != expected {
            return Err(TensorError::InputSizeMismatch {
                node: *node,
                expected,
                found: data.len(),
            });
        }
        index_buffers[node.0 as usize] = Some(data);
    }
    for node in &index_nodes {
        if index_buffers[node.0 as usize].is_none() {
            return Err(TensorError::NotLowerable {
                node: *node,
                reason: "a gather index node must be a caller-supplied input; a computed index \
                         node is not supported yet",
            });
        }
    }
    Ok(index_buffers)
}

/// The monomorphic body [`evaluate_typed_with_binder`] dispatches into per dtype: shape
/// inference, block binding, and a scalar-or-`T=f32`-specialized walk of
/// every resolved node — the same three stages [`prepare`]/[`evaluate_pooled`]
/// run for f32, minus chunk splitting (this evaluator does not parallelize
/// yet).
///
/// Buffer handling mirrors [`prepare`]/[`evaluate_pooled`] rather than
/// forking it: an input block is held as `Cow::Borrowed` (no per-call copy
/// of the caller's data — the `data.to_vec()` this replaced copied every
/// input block on every call regardless of whether the program even used
/// it), a computed node's output comes from [`typed_take_or_allocate`]
/// (reusing a retired buffer's storage instead of a fresh `vec![..]` per
/// node), and [`node_retirement`] — already generic over the buffer type,
/// unmodified here — decides when a buffer is done being read and goes back
/// to the pool via [`typed_retire_into`].
pub(super) fn run_typed_program<T: Element>(
    program: &[Op],
    symbols: &[u64],
    blocks: &[TypedBuffer],
    outputs: &[NodeId],
    binder: StageBinder,
) -> Result<Vec<TypedRow<Vec<T>>>, TensorError> {
    let shapes = shape::infer(program, symbols)?;

    let root = program
        .len()
        .checked_sub(1)
        .map(|last| NodeId(last as u32))
        .ok_or(TensorError::Empty)?;
    for output in outputs {
        if output.0 as usize >= program.len() {
            return Err(TensorError::UnknownOutput(*output));
        }
    }
    let effective_outputs: Vec<NodeId> = if outputs.is_empty() {
        vec![root]
    } else {
        outputs.to_vec()
    };

    let block_nodes = block_node_ids(program);
    if blocks.len() != block_nodes.len() {
        return Err(TensorError::InputCountMismatch {
            expected: block_nodes.len(),
            found: blocks.len(),
        });
    }

    let index_nodes = index_node_ids(program);
    let index_buffers = canonical_index_buffers(program, &shapes, &block_nodes, blocks)?;

    let mut buffers: Vec<Option<Cow<'_, [T]>>> = vec![None; program.len()];
    for (node, buffer) in block_nodes.iter().zip(blocks.iter()) {
        if index_nodes.contains(node) {
            continue;
        }
        let data = T::unwrap_block(buffer).ok_or(TensorError::NotLowerable {
            node: *node,
            reason: "typed evaluator input dtype does not match the program's uniform dtype",
        })?;
        let expected = element_count(shapes.of(*node));
        if data.len() != expected {
            return Err(TensorError::InputSizeMismatch {
                node: *node,
                expected,
                found: data.len(),
            });
        }
        buffers[node.0 as usize] = Some(Cow::Borrowed(data));
    }

    let resolved = bind_step(
        program,
        symbols,
        &effective_outputs,
        &bind::LeafFormats::none(),
        binder,
    )?;

    let retires = node_retirement(&resolved, &effective_outputs);
    let mut free_buffers: Vec<Vec<T>> = Vec::new();
    for (position, node) in resolved.iter().enumerate() {
        let mut output = typed_take_or_allocate(&mut free_buffers, node.output_len());
        match &node.kind {
            BoundOpKind::CachedAttention { .. } => {
                return Err(TensorError::NotLowerable {
                    node: node.node,
                    reason: "cached attention binding is not wired into the typed executor",
                });
            }
            BoundOpKind::CachedSoftmaxWeights { .. } => {
                return Err(TensorError::NotLowerable {
                    node: node.node,
                    reason: "cached softmax weights binding is not wired into the typed executor",
                });
            }
            BoundOpKind::GatedDeltaNet { .. } => {
                return Err(TensorError::NotLowerable {
                    node: node.node,
                    reason: "gated delta net binding is not wired into the typed executor",
                });
            }
            BoundOpKind::MoeTopK { .. } => {
                return Err(TensorError::NotLowerable {
                    node: node.node,
                    reason: "moe top-k binding is not wired into the typed executor",
                });
            }
            BoundOpKind::ElementwiseTwin { .. } => {
                return Err(TensorError::NotLowerable {
                    node: node.node,
                    reason: "elementwise twin binding is not wired into the typed executor",
                });
            }
            BoundOpKind::TopFractionSelect { .. } => {
                return Err(TensorError::NotLowerable {
                    node: node.node,
                    reason: "top-fraction select binding is not wired into the typed executor",
                });
            }
            BoundOpKind::Elementwise { .. } => {
                run_elementwise_typed(node, &buffers, &index_buffers, &mut output)?
            }
            BoundOpKind::Reduce {
                keep: Keep::Reduce, ..
            } => {
                run_reduce_typed(node, &buffers, &index_buffers, &mut output)?;
            }
            BoundOpKind::Reduce {
                keep: Keep::Scan, ..
            } => {
                run_scan_typed(node, &buffers, &index_buffers, &mut output)?;
            }
            BoundOpKind::RoundBatchedReduce { .. } => {
                return Err(TensorError::NotLowerable {
                    node: node.node,
                    reason: "round-batched reduce binding is not wired into the typed executor",
                });
            }
            BoundOpKind::BlockQuantize { .. } => {
                return Err(TensorError::NotLowerable {
                    node: node.node,
                    reason: "block quantize binding runs on the f32 executor only",
                });
            }
            BoundOpKind::Iota => run_iota_typed(&mut output),
            BoundOpKind::Constant { value } => run_constant_typed(*value, &mut output),
        }
        buffers[node.node.0 as usize] = Some(Cow::Owned(output));
        for retired in &retires[position] {
            typed_retire_into(&mut buffers, *retired, &mut free_buffers);
        }
    }

    Ok(effective_outputs
        .iter()
        .map(|node| {
            let shape = shapes.of(*node).to_vec();
            let data = buffers[node.0 as usize]
                .clone()
                .map(Cow::into_owned)
                .unwrap_or_default();
            (*node, shape, data)
        })
        .collect())
}

/// [`run_typed_program`]'s two-dtype sibling: every node up to a
/// [`Op::Reduce`] runs in `TIn` (the operand width), the `Reduce` node
/// itself and everything downstream of it runs in `TAcc` (the accumulator
/// width) — [`typed_program_plan`]'s `Widened` shape, executed. This is the
/// case a single generic parameter structurally could not express: an `i8`
/// operand folded into an `i32` accumulator needs the accumulator to
/// actually be `i32`-wide in memory, not `i8` wrapped on overflow.
///
/// Two buffer tables instead of one (`buffers_in: [TIn]`, `buffers_out:
/// [TAcc]`), each indexed by [`NodeId`] exactly like [`run_typed_program`]'s
/// single table. A node's own dtype (`BoundOp::dtype`, mirroring
/// [`Op::dtype`]) decides which table it writes into. The one new step is
/// the crossing itself: immediately before running the `Reduce` node (or any
/// node reading a `TIn`-dtype operand from `TAcc` context), that operand's
/// buffer is widened once, elementwise, through [`Convert`]`<TIn,
/// TAcc>`::`call` (the same [`Pipe`] [`crate::convert`] ships for every
/// other conversion in this crate — no bespoke fold, the algebra already had
/// this piece) and the converted copy is stashed into `buffers_out` at that
/// same node id, so every downstream reader (including the `Reduce` itself)
/// sees an ordinary same-type `TAcc` operand from then on.
pub(super) fn run_widened_program<TIn, TAcc>(
    program: &[Op],
    symbols: &[u64],
    blocks: &[TypedBuffer],
    outputs: &[NodeId],
    binder: StageBinder,
) -> Result<Vec<TypedRow<Vec<TAcc>>>, TensorError>
where
    TIn: Element,
    TAcc: Element,
    Convert<TIn, TAcc>: Pipe<In = TIn, Out = TAcc, Err = core::convert::Infallible>,
{
    let shapes = shape::infer(program, symbols)?;

    let root = program
        .len()
        .checked_sub(1)
        .map(|last| NodeId(last as u32))
        .ok_or(TensorError::Empty)?;
    for output in outputs {
        if output.0 as usize >= program.len() {
            return Err(TensorError::UnknownOutput(*output));
        }
    }
    let effective_outputs: Vec<NodeId> = if outputs.is_empty() {
        vec![root]
    } else {
        outputs.to_vec()
    };

    let block_nodes = block_node_ids(program);
    if blocks.len() != block_nodes.len() {
        return Err(TensorError::InputCountMismatch {
            expected: block_nodes.len(),
            found: blocks.len(),
        });
    }

    let index_nodes = index_node_ids(program);
    let index_buffers = canonical_index_buffers(program, &shapes, &block_nodes, blocks)?;

    let mut buffers_in: Vec<Option<Cow<'_, [TIn]>>> = vec![None; program.len()];
    let mut buffers_out: Vec<Option<Cow<'_, [TAcc]>>> = vec![None; program.len()];
    for (node, buffer) in block_nodes.iter().zip(blocks.iter()) {
        if index_nodes.contains(node) {
            continue;
        }
        let expected = element_count(shapes.of(*node));
        if program[node.0 as usize].dtype() == TIn::DTYPE {
            let data = TIn::unwrap_block(buffer).ok_or(TensorError::NotLowerable {
                node: *node,
                reason: "typed evaluator input dtype does not match its node's own dtype",
            })?;
            if data.len() != expected {
                return Err(TensorError::InputSizeMismatch {
                    node: *node,
                    expected,
                    found: data.len(),
                });
            }
            buffers_in[node.0 as usize] = Some(Cow::Borrowed(data));
        } else {
            let data = TAcc::unwrap_block(buffer).ok_or(TensorError::NotLowerable {
                node: *node,
                reason: "typed evaluator input dtype does not match its node's own dtype",
            })?;
            if data.len() != expected {
                return Err(TensorError::InputSizeMismatch {
                    node: *node,
                    expected,
                    found: data.len(),
                });
            }
            buffers_out[node.0 as usize] = Some(Cow::Borrowed(data));
        }
    }

    let resolved = bind_step(
        program,
        symbols,
        &effective_outputs,
        &bind::LeafFormats::none(),
        binder,
    )?;

    let retires = node_retirement(&resolved, &effective_outputs);
    let mut free_in: Vec<Vec<TIn>> = Vec::new();
    let mut free_out: Vec<Vec<TAcc>> = Vec::new();
    let converter = Convert::<TIn, TAcc>::new();

    for (position, node) in resolved.iter().enumerate() {
        if node.dtype == TIn::DTYPE {
            let mut output = typed_take_or_allocate(&mut free_in, node.output_len());
            match &node.kind {
                BoundOpKind::CachedAttention { .. } => {
                    return Err(TensorError::NotLowerable {
                        node: node.node,
                        reason: "cached attention binding is not wired into the widened executor",
                    });
                }
                BoundOpKind::CachedSoftmaxWeights { .. } => {
                    return Err(TensorError::NotLowerable {
                        node: node.node,
                        reason: "cached softmax weights binding is not wired into the widened executor",
                    });
                }
                BoundOpKind::GatedDeltaNet { .. } => {
                    return Err(TensorError::NotLowerable {
                        node: node.node,
                        reason: "gated delta net binding is not wired into the widened executor",
                    });
                }
                BoundOpKind::MoeTopK { .. } => {
                    return Err(TensorError::NotLowerable {
                        node: node.node,
                        reason: "moe top-k binding is not wired into the widened executor",
                    });
                }
                BoundOpKind::ElementwiseTwin { .. } => {
                    return Err(TensorError::NotLowerable {
                        node: node.node,
                        reason: "elementwise twin binding is not wired into the widened executor",
                    });
                }
                BoundOpKind::TopFractionSelect { .. } => {
                    return Err(TensorError::NotLowerable {
                        node: node.node,
                        reason: "top-fraction select binding is not wired into the widened executor",
                    });
                }
                BoundOpKind::Elementwise { .. } => {
                    run_elementwise_typed(node, &buffers_in, &index_buffers, &mut output)?;
                }
                BoundOpKind::Reduce {
                    keep: Keep::Reduce, ..
                } => {
                    run_reduce_typed(node, &buffers_in, &index_buffers, &mut output)?;
                }
                BoundOpKind::Reduce {
                    keep: Keep::Scan, ..
                } => {
                    run_scan_typed(node, &buffers_in, &index_buffers, &mut output)?;
                }
                BoundOpKind::RoundBatchedReduce { .. } => {
                    return Err(TensorError::NotLowerable {
                        node: node.node,
                        reason: "round-batched reduce binding is not wired into the widened executor",
                    });
                }
                BoundOpKind::BlockQuantize { .. } => {
                    return Err(TensorError::NotLowerable {
                        node: node.node,
                        reason: "block quantize binding runs on the f32 executor only",
                    });
                }
                BoundOpKind::Iota => run_iota_typed(&mut output),
                BoundOpKind::Constant { value } => run_constant_typed(*value, &mut output),
            }
            buffers_in[node.node.0 as usize] = Some(Cow::Owned(output));
        } else {
            for (source, _, _, _) in node.operands() {
                let needs_widening = buffers_out[source.0 as usize].is_none()
                    && buffers_in[source.0 as usize].is_some();
                if needs_widening {
                    let narrow = buffers_in[source.0 as usize]
                        .as_deref()
                        .ok_or(TensorError::SlotMissing { node: *source })?;
                    let mut widened: Vec<TAcc> = Vec::with_capacity(narrow.len());
                    for value in narrow {
                        widened.push(match block_on(converter.call(*value)) {
                            Ok(value) => value,
                            Err(never) => match never {},
                        });
                    }
                    buffers_out[source.0 as usize] = Some(Cow::Owned(widened));
                }
            }
            let mut output = typed_take_or_allocate(&mut free_out, node.output_len());
            match &node.kind {
                BoundOpKind::CachedAttention { .. } => {
                    return Err(TensorError::NotLowerable {
                        node: node.node,
                        reason: "cached attention binding is not wired into the widened executor",
                    });
                }
                BoundOpKind::CachedSoftmaxWeights { .. } => {
                    return Err(TensorError::NotLowerable {
                        node: node.node,
                        reason: "cached softmax weights binding is not wired into the widened executor",
                    });
                }
                BoundOpKind::GatedDeltaNet { .. } => {
                    return Err(TensorError::NotLowerable {
                        node: node.node,
                        reason: "gated delta net binding is not wired into the widened executor",
                    });
                }
                BoundOpKind::MoeTopK { .. } => {
                    return Err(TensorError::NotLowerable {
                        node: node.node,
                        reason: "moe top-k binding is not wired into the widened executor",
                    });
                }
                BoundOpKind::ElementwiseTwin { .. } => {
                    return Err(TensorError::NotLowerable {
                        node: node.node,
                        reason: "elementwise twin binding is not wired into the widened executor",
                    });
                }
                BoundOpKind::TopFractionSelect { .. } => {
                    return Err(TensorError::NotLowerable {
                        node: node.node,
                        reason: "top-fraction select binding is not wired into the widened executor",
                    });
                }
                BoundOpKind::Elementwise { .. } => {
                    run_elementwise_typed(node, &buffers_out, &index_buffers, &mut output)?;
                }
                BoundOpKind::Reduce {
                    keep: Keep::Reduce, ..
                } => {
                    run_reduce_typed(node, &buffers_out, &index_buffers, &mut output)?;
                }
                BoundOpKind::Reduce {
                    keep: Keep::Scan, ..
                } => {
                    run_scan_typed(node, &buffers_out, &index_buffers, &mut output)?;
                }
                BoundOpKind::RoundBatchedReduce { .. } => {
                    return Err(TensorError::NotLowerable {
                        node: node.node,
                        reason: "round-batched reduce binding is not wired into the widened executor",
                    });
                }
                BoundOpKind::BlockQuantize { .. } => {
                    return Err(TensorError::NotLowerable {
                        node: node.node,
                        reason: "block quantize binding runs on the f32 executor only",
                    });
                }
                BoundOpKind::Iota => run_iota_typed(&mut output),
                BoundOpKind::Constant { value } => run_constant_typed(*value, &mut output),
            }
            buffers_out[node.node.0 as usize] = Some(Cow::Owned(output));
        }
        for retired in &retires[position] {
            typed_retire_into(&mut buffers_in, *retired, &mut free_in);
            typed_retire_into(&mut buffers_out, *retired, &mut free_out);
        }
    }

    Ok(effective_outputs
        .iter()
        .map(|node| {
            let shape = shapes.of(*node).to_vec();
            let data = buffers_out[node.0 as usize]
                .clone()
                .map(Cow::into_owned)
                .unwrap_or_default();
            (*node, shape, data)
        })
        .collect())
}

/// The typed counterpart of [`take_or_allocate`]: same best-fit-by-capacity
/// pool search, generic over [`Element`] instead of hardcoded to `f32`.
pub(super) fn typed_take_or_allocate<T: Element>(
    pool: &mut Vec<Vec<T>>,
    required: usize,
) -> Vec<T> {
    let best_fit = pool
        .iter()
        .enumerate()
        .filter(|(_, buffer)| buffer.capacity() >= required)
        .min_by_key(|(_, buffer)| buffer.capacity())
        .map(|(index, _)| index);

    match best_fit {
        Some(index) => {
            let mut buffer = pool.swap_remove(index);
            buffer.resize(required, T::default());
            buffer
        }
        None => vec![T::default(); required],
    }
}

/// The typed counterpart of [`retire_into`]: same take-and-stash, generic
/// over [`Element`].
pub(super) fn typed_retire_into<T: Element>(
    buffers: &mut [Option<Cow<'_, [T]>>],
    node: NodeId,
    pool: &mut Vec<Vec<T>>,
) {
    if let Some(Cow::Owned(buffer)) = buffers[node.0 as usize].take() {
        pool.push(buffer);
    }
}

/// The typed counterpart of [`operand_buffers`]: every node kind
/// ([`run_elementwise_typed`], [`run_reduce_generic`], [`run_scan_generic`])
/// reads its operands' physical buffers the same way, so this is the one
/// place that walk is written.
pub(super) fn typed_operand_buffers<'a, T: Element>(
    resolved: &BoundOp,
    buffers: &'a [Option<Cow<'_, [T]>>],
) -> Result<Vec<&'a [T]>, TensorError> {
    resolved
        .operands()
        .iter()
        .map(|(source, _, _, _)| {
            buffers[source.0 as usize]
                .as_deref()
                .ok_or(TensorError::NotLowerable {
                    node: *source,
                    reason: "operand buffer missing at evaluation time",
                })
        })
        .collect()
}

/// The typed counterpart of [`run_iota`]: `output[i] = T::from_index(i)`, at
/// whichever width `T` calls for rather than only f32.
pub(super) fn run_iota_typed<T: Element>(output: &mut [T]) {
    for (index, slot) in output.iter_mut().enumerate() {
        *slot = T::from_index(index);
    }
}

/// The typed counterpart of [`run_constant`].
pub(super) fn run_constant_typed<T: Element>(value: f32, output: &mut [T]) {
    output.fill(T::from_literal(value));
}

/// The typed counterpart of [`run_elementwise`]: same coordinate walk
/// (`fill_running_offsets`/`unflatten_into`/`split_innermost` are pure
/// geometry over `&[u64]`/[`bind::Layout`], with no f32 dependence, so they
/// are shared verbatim) and the same [`GatherCursor`]/[`fill_gather_cursors_typed`]
/// gather step [`run_elementwise`]'s own generic loop uses, sourced from
/// `index_buffers` instead of `buffers` — no width-tile SIMD fast path,
/// which is still f32-only (see [`run_typed_program`]'s doc).
pub(super) fn run_elementwise_typed<T: Element>(
    resolved: &BoundOp,
    buffers: &[Option<Cow<'_, [T]>>],
    index_buffers: &[Option<Vec<i64>>],
    output: &mut [T],
) -> Result<(), TensorError> {
    let (outer_extents, inner_len) = split_innermost(&resolved.extents);
    let innermost_dim = outer_extents.len() as u16;
    let raw = typed_operand_buffers(resolved, buffers)?;
    let body = resolved.element_body();
    let mut operand_values = vec![T::default(); raw.len()];
    let mut step_values = vec![T::default(); body.steps.len()];
    let strides: Vec<i64> = resolved
        .operands()
        .iter()
        .map(|(_, view, _, _)| view.stride(innermost_dim))
        .collect();
    let mut running: Vec<i64> = vec![0; raw.len()];
    let mut gather_cursors: Vec<Option<GatherCursor<'_, i64>>> =
        (0..raw.len()).map(|_| None).collect();
    let mut outer_coordinate = vec![0u64; outer_extents.len()];

    for outer_position in 0..odometer_len(outer_extents) as usize {
        unflatten_into(outer_position as u64, outer_extents, &mut outer_coordinate);
        fill_running_offsets(resolved, &outer_coordinate, &mut running);
        fill_gather_cursors_typed(
            resolved,
            index_buffers,
            &outer_coordinate,
            Some(innermost_dim),
            &mut gather_cursors,
        )?;
        let out_base = outer_position * inner_len;

        for step in 0..inner_len {
            for (index, data) in raw.iter().enumerate() {
                let mut offset = running[index];
                if let Some(cursor) = gather_cursors[index].as_mut() {
                    offset += cursor.fetch_and_advance(resolved.node)?;
                }
                operand_values[index] = data[offset as usize];
                running[index] += strides[index];
            }
            output[out_base + step] =
                eval_body_typed(resolved.node, body, &operand_values, &mut step_values)?;
        }
    }
    Ok(())
}

/// The typed counterpart of [`apply_body`]: same fused-step walk, fallible
/// per [`Element::apply`] instead of the f32 body's infallible one.
pub(super) fn eval_body_typed<T: Element>(
    node: NodeId,
    body: &ComposedBody,
    operand_values: &[T],
    step_values: &mut [T],
) -> Result<T, TensorError> {
    for (index, step) in body.steps.iter().enumerate() {
        let mut args = [T::default(); 3];
        for (slot, arg) in step.args.iter().enumerate() {
            args[slot] = match arg {
                StepArg::Operand(operand_index) => operand_values[*operand_index as usize],
                StepArg::Step(step_index) => step_values[*step_index as usize],
            };
        }
        step_values[index] = T::apply(node, step.op, &args[..step.args.len()])?;
    }
    Ok(step_values[body.steps.len() - 1])
}

/// Reinterprets a `&[T]` as `&[f32]` with no copy.
///
/// # Safety
/// The caller must have already confirmed `TypeId::of::<T>() ==
/// TypeId::of::<f32>()`; only then are `T` and `f32` provably the same type,
/// which is what makes this pointer reinterpretation sound.
pub(super) unsafe fn reinterpret_slice<T: 'static>(slice: &[T]) -> &[f32] {
    // SAFETY: forwarded from this function's own contract.
    unsafe { core::slice::from_raw_parts(slice.as_ptr().cast::<f32>(), slice.len()) }
}

/// The `&mut` counterpart of [`reinterpret_slice`]; same contract.
///
/// # Safety
/// See [`reinterpret_slice`].
pub(super) unsafe fn reinterpret_slice_mut<T: 'static>(slice: &mut [T]) -> &mut [f32] {
    // SAFETY: forwarded from this function's own contract.
    unsafe { core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<f32>(), slice.len()) }
}

/// [`Op::Reduce`] with `Keep::Reduce`, at any width [`Element`] covers.
///
/// This is the specialization point the module doc promises: for `T = f32`
/// with no gathered operand, it does not run a second reduction nest at all
/// — it reinterprets the typed evaluator's own `Vec<f32>` buffers as the
/// `&[f32]` the existing NEON-tiled [`run_reduce`] already takes (sound
/// because [`Element`]'s `'static` bound lets [`TypeId`] prove `T` really is
/// `f32` first) and calls that function directly, so the GEMM tiling,
/// dot-fold, and width-fast paths all still fire exactly as they do for
/// [`evaluate_with_binder`]. A gathered operand skips this specialization even at `T =
/// f32`: [`run_reduce`]'s own [`fill_gather_cursors`] reads an index node's
/// value out of the *same* `&[f32]` buffer table its operands live in, but
/// the typed evaluator's index nodes live in the separate `index_buffers`
/// table [`canonical_index_buffers`] builds — reinterpreting `buffers` alone
/// would leave `run_reduce` unable to see them. Every other width, and every
/// gathered node regardless of width, falls through to
/// [`run_reduce_generic`].
pub(super) fn run_reduce_typed<T: Element>(
    resolved: &BoundOp,
    buffers: &[Option<Cow<'_, [T]>>],
    index_buffers: &[Option<Vec<i64>>],
    output: &mut [T],
) -> Result<(), TensorError> {
    // Scatter is `f32`-only for now: `run_reduce_scatter` (the only
    // execution path this crate ships for a data-dependent `out_map`) reads
    // straight out of the `evaluate`/`evaluate_parallel` `&[f32]` buffer
    // table, not `evaluate_typed`'s per-width `Cow<'_, [T]>` one. Named,
    // never a silent fallback to a wrong (non-scatter) reduction.
    if let BoundOpKind::Reduce {
        out_scatter: Some(_),
        ..
    } = &resolved.kind
    {
        return Err(TensorError::NotLowerable {
            node: resolved.node,
            reason: "scatter is not yet supported by the typed (non-f32) evaluator",
        });
    }
    let has_gather = resolved
        .operands()
        .iter()
        .any(|(_, _, lookup, _)| lookup.is_some());
    if !has_gather && TypeId::of::<T>() == TypeId::of::<f32>() {
        let buffers_f32: Vec<Option<&[f32]>> = buffers
            .iter()
            .map(|slot| {
                slot.as_ref().map(|data| {
                    // SAFETY: the `TypeId` check above proves `T == f32`.
                    unsafe { reinterpret_slice(&data[..]) }
                })
            })
            .collect();
        // SAFETY: the `TypeId` check above proves `T == f32`.
        let output_f32 = unsafe { reinterpret_slice_mut(output) };
        return run_reduce(
            resolved,
            &buffers_f32,
            &[],
            output_f32,
            None,
            UNPLANNED_KERNEL_POLICY,
        );
    }
    run_reduce_generic(resolved, buffers, index_buffers, output)
}

/// The scalar reduction nest generic over every [`Element`] width — the
/// same (leading, reduction) coordinate walk [`run_reduce`]'s own generic
/// fallback runs (its NEON/width-tile/dot-fold fast paths stay f32-only, so
/// this has no equivalent of them to port), rewritten against
/// [`Element::apply`]/[`eval_body_typed`] instead of `apply_scalar_op`/
/// `eval_body_shape` so it type-checks for every width, and fallible where
/// [`Element::apply`] is (an unsupported op, or an integer division that has
/// no representable result). Same [`GatherCursor`]/[`fill_gather_cursors_typed`]
/// step [`run_reduce`]'s own generic fallback uses, sourced from
/// `index_buffers`.
pub(super) fn run_reduce_generic<T: Element>(
    resolved: &BoundOp,
    buffers: &[Option<Cow<'_, [T]>>],
    index_buffers: &[Option<Vec<i64>>],
    output: &mut [T],
) -> Result<(), TensorError> {
    let BoundOpKind::Reduce {
        reduce_op,
        init,
        output_axes,
        out_layout,
        ..
    } = &resolved.kind
    else {
        unreachable!("run_reduce_generic is only called for a Keep::Reduce fold")
    };
    let raw = typed_operand_buffers(resolved, buffers)?;
    let body = resolved.element_body();
    let mut operand_values = vec![T::default(); raw.len()];
    let mut step_values = vec![T::default(); body.steps.len()];

    let reduction_dims: Vec<u16> = (0..resolved.extents.len() as u16)
        .filter(|dim| !output_axes.as_slice().contains(dim))
        .collect();
    let (leading_output_axes, last_output_dim) = output_axes_split(output_axes.as_slice());
    let leading_extents: Vec<u64> = leading_output_axes
        .iter()
        .map(|dim| resolved.extents[*dim as usize])
        .collect();
    let reduction_extents: Vec<u64> = reduction_dims
        .iter()
        .map(|dim| resolved.extents[*dim as usize])
        .collect();
    let width = last_output_dim.map_or(1, |dim| resolved.extents[dim as usize] as usize);

    let strides: Vec<i64> = resolved
        .operands()
        .iter()
        .map(|(_, view, _, _)| last_output_dim.map_or(0, |dim| view.stride(dim)))
        .collect();
    let mut running: Vec<i64> = vec![0; raw.len()];
    let mut gather_cursors: Vec<Option<GatherCursor<'_, i64>>> =
        (0..raw.len()).map(|_| None).collect();
    let mut leading_coordinate = vec![0u64; leading_extents.len()];
    let mut reduction_coordinate = vec![0u64; reduction_extents.len()];
    let mut full_coordinate = vec![0u64; resolved.extents.len()];
    let reduction_total = odometer_len(&reduction_extents);
    let leading_total = odometer_len(&leading_extents);

    let seed = T::reduce_seed(*init).unwrap_or_default();
    let mut accumulator = vec![seed; width];

    for leading_flat in 0..leading_total {
        unflatten_into(leading_flat, &leading_extents, &mut leading_coordinate);
        accumulator.fill(seed);
        let mut seeded = !matches!(init, ReduceInit::FirstElement);

        for reduction_flat in 0..reduction_total {
            unflatten_into(
                reduction_flat,
                &reduction_extents,
                &mut reduction_coordinate,
            );
            merge_coordinates_into(
                leading_output_axes,
                &leading_coordinate,
                &reduction_dims,
                &reduction_coordinate,
                &mut full_coordinate,
            );
            fill_running_offsets(resolved, &full_coordinate, &mut running);
            fill_gather_cursors_typed(
                resolved,
                index_buffers,
                &full_coordinate,
                last_output_dim,
                &mut gather_cursors,
            )?;

            for slot in &mut accumulator {
                for (index, data) in raw.iter().enumerate() {
                    let mut offset = running[index];
                    if let Some(cursor) = gather_cursors[index].as_mut() {
                        offset += cursor.fetch_and_advance(resolved.node)?;
                    }
                    operand_values[index] = data[offset as usize];
                    running[index] += strides[index];
                }
                let value =
                    eval_body_typed(resolved.node, body, &operand_values, &mut step_values)?;
                *slot = if seeded {
                    T::apply(resolved.node, *reduce_op, &[*slot, value])?
                } else {
                    value
                };
            }
            seeded = true;
        }

        merge_coordinates_into(
            leading_output_axes,
            &leading_coordinate,
            &[],
            &[],
            &mut full_coordinate,
        );
        let out_prefix = out_layout.offset_of(&full_coordinate);
        let out_stride = last_output_dim.map_or(0, |dim| out_layout.stride(dim));
        for (slot, value) in accumulator.iter().enumerate() {
            output[(out_prefix + out_stride * slot as i64) as usize] = *value;
        }
    }
    Ok(())
}

/// [`Op::Reduce`] with `Keep::Scan`, at any width [`Element`] covers — the
/// scan counterpart of [`run_reduce_typed`], same `T = f32`, gather-free
/// specialization down to the existing NEON-aware [`run_scan`] (see
/// [`run_reduce_typed`]'s own doc for why a gathered operand skips it).
pub(super) fn run_scan_typed<T: Element>(
    resolved: &BoundOp,
    buffers: &[Option<Cow<'_, [T]>>],
    index_buffers: &[Option<Vec<i64>>],
    output: &mut [T],
) -> Result<(), TensorError> {
    let has_gather = resolved
        .operands()
        .iter()
        .any(|(_, _, lookup, _)| lookup.is_some());
    if !has_gather && TypeId::of::<T>() == TypeId::of::<f32>() {
        let buffers_f32: Vec<Option<&[f32]>> = buffers
            .iter()
            .map(|slot| {
                slot.as_ref().map(|data| {
                    // SAFETY: the `TypeId` check above proves `T == f32`.
                    unsafe { reinterpret_slice(&data[..]) }
                })
            })
            .collect();
        // SAFETY: the `TypeId` check above proves `T == f32`.
        let output_f32 = unsafe { reinterpret_slice_mut(output) };
        return run_scan(resolved, &buffers_f32, &[], output_f32);
    }
    run_scan_generic(resolved, buffers, index_buffers, output)
}

/// The scalar scan nest generic over every [`Element`] width — [`run_scan`]'s
/// generic fallback (its width-fast SIMD path stays f32-only), rewritten
/// against [`Element::apply`]/[`eval_body_typed`] the same way
/// [`run_reduce_generic`] rewrites [`run_reduce`]'s, including the same
/// [`GatherCursor`]/[`fill_gather_cursors_typed`] step.
pub(super) fn run_scan_generic<T: Element>(
    resolved: &BoundOp,
    buffers: &[Option<Cow<'_, [T]>>],
    index_buffers: &[Option<Vec<i64>>],
    output: &mut [T],
) -> Result<(), TensorError> {
    let BoundOpKind::Reduce {
        reduce_op,
        init,
        out_layout,
        ..
    } = &resolved.kind
    else {
        unreachable!("run_scan_generic is only called for a Keep::Scan fold")
    };
    let raw = typed_operand_buffers(resolved, buffers)?;
    let (outer_extents, inner_len) = split_innermost(&resolved.extents);
    let innermost_dim = outer_extents.len() as u16;
    let body = resolved.element_body();
    let mut operand_values = vec![T::default(); raw.len()];
    let mut step_values = vec![T::default(); body.steps.len()];
    let strides: Vec<i64> = resolved
        .operands()
        .iter()
        .map(|(_, view, _, _)| view.stride(innermost_dim))
        .collect();
    let mut running: Vec<i64> = vec![0; raw.len()];
    let mut gather_cursors: Vec<Option<GatherCursor<'_, i64>>> =
        (0..raw.len()).map(|_| None).collect();
    let mut outer_coordinate = vec![0u64; outer_extents.len()];

    for outer_flat in 0..odometer_len(outer_extents) {
        unflatten_into(outer_flat, outer_extents, &mut outer_coordinate);
        fill_running_offsets(resolved, &outer_coordinate, &mut running);
        fill_gather_cursors_typed(
            resolved,
            index_buffers,
            &outer_coordinate,
            Some(innermost_dim),
            &mut gather_cursors,
        )?;
        let mut out_running = out_layout.offset_of(&outer_coordinate);
        let out_stride = out_layout.stride(innermost_dim);
        // each outer line is its own prefix sequence: nothing carries in from the previous one
        let mut accumulator = T::reduce_seed(*init).unwrap_or_default();
        let mut seeded = !matches!(init, ReduceInit::FirstElement);

        for _ in 0..inner_len {
            for (index, data) in raw.iter().enumerate() {
                let mut offset = running[index];
                if let Some(cursor) = gather_cursors[index].as_mut() {
                    offset += cursor.fetch_and_advance(resolved.node)?;
                }
                operand_values[index] = data[offset as usize];
                running[index] += strides[index];
            }
            let value = eval_body_typed(resolved.node, body, &operand_values, &mut step_values)?;
            accumulator = if seeded {
                T::apply(resolved.node, *reduce_op, &[accumulator, value])?
            } else {
                value
            };
            seeded = true;
            output[out_running as usize] = accumulator;
            out_running += out_stride;
        }
    }
    Ok(())
}

#[cfg(test)]
mod constant_value_tests {
    use super::*;
    use crate::op::ConstantLiteral;
    /// Encodes `value` through its own type, decodes it back, and returns
    /// the re-encoded bits: equal to the input's bits when the round trip is
    /// exact.
    fn round_trips<T: Element>(value: T) -> ConstantValue {
        T::from_value(value.to_value()).to_value()
    }

    /// The neighbouring bit pattern, which must not decode to the same value.
    fn next_bits(value: ConstantValue) -> ConstantValue {
        ConstantValue::from_bits(value.bits() + 1)
    }

    #[test]
    fn int64_above_the_word_mantissa_round_trips_exactly() {
        let value = (1_i64 << 40) + 1;
        assert_eq!(round_trips(value), value.to_value());
        assert_eq!(i64::from_value(value.to_value()), value);
        assert_ne!(round_trips(value), ((1_i64 << 40) + 2).to_value());
        assert_ne!(i64::from_value(next_bits(value.to_value())), value);
    }

    #[test]
    fn word_tenth_round_trips_exactly() {
        let word: ConstantLiteral = 0.1;
        assert_eq!(round_trips(word), word.to_value());
        assert_ne!(round_trips(word), next_bits(word.to_value()),);
    }

    #[test]
    fn wide_tenth_round_trips_and_differs_from_the_word_rounded_one() {
        fn check<T: Element>(wide: T) {
            assert_eq!(round_trips(wide), wide.to_value());
            assert_ne!(wide.to_value(), T::from_literal(0.1).to_value());
            assert_ne!(round_trips(wide), next_bits(wide.to_value()));
        }
        check(0.1);
    }

    #[test]
    fn bool_true_round_trips_and_differs_from_false() {
        let value = ConstantValue::from_bool(true);
        assert!(value.as_bool());
        assert_ne!(value, ConstantValue::from_bool(false));
        assert!(!ConstantValue::from_bool(false).as_bool());
    }

    #[test]
    fn negative_int64_sign_extends_into_narrow_and_wide_integers() {
        let value = (-7_i64).to_value();
        assert_eq!(i8::from_value(value), -7);
        assert_eq!(i128::from_value(value), -7);
    }

    #[test]
    fn constant_value_hashes_on_bits_so_signed_zeros_differ() {
        let positive = ConstantValue::from_bits(0);
        let negative = ConstantValue::from_bits(1 << 31);
        assert_ne!(positive, negative);
    }
}

#[cfg(test)]
mod word_view_tests {
    use super::*;

    const WORDS: [ConstantLiteral; 4] = [0.0, 1.0, 1.0, 0.0];

    // the wide row refuses a word store by design, so it yields no buffer here
    fn stored_buffers() -> Vec<(DType, TypedBuffer)> {
        ELEMENT_ROWS
            .iter()
            .filter_map(|row| {
                let mut owned = WORDS.to_vec();
                let mut slot = None;
                (row.store)(NodeId(0), &mut owned, &mut slot).ok()?;
                slot.map(|buffer| (row.dtype, buffer))
            })
            .collect()
    }

    #[test]
    fn every_word_storing_row_reads_back_the_words_it_stored() {
        let buffers = stored_buffers();

        assert_eq!(buffers.len(), ELEMENT_ROWS.len() - 1);
        for (dtype, buffer) in &buffers {
            assert_eq!(buffer.dtype(), *dtype);
            assert_eq!(buffer.to_words().as_deref(), Some(WORDS.as_slice()));
        }
    }

    #[test]
    fn every_word_storing_row_reads_a_different_word_set_differently() {
        let altered = [1.0, 1.0, 1.0, 0.0];

        for (_, buffer) in &stored_buffers() {
            assert_ne!(buffer.to_words().as_deref(), Some(altered.as_slice()));
        }
    }
}
