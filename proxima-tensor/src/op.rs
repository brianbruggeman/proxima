//! A tensor program: a flat, self-contained sequence of expressions.
//!
//! There is no arena, no builder, no interning — a program is a plain
//! `Vec<Op>`, and every `Op` owns its own data. That is deliberate: a
//! partition pass that ships part of a program across a wire is then just a
//! sub-slice plus renumbering, not a walk of a separate side-table. Two rules
//! make a slice safe to consume without a validation pass of its own:
//!
//! - **References point backwards only.** A [`NodeId`] is a position in the
//!   slice; an `Op` may only name positions built before it. That makes
//!   acyclicity an O(1) comparison per reference instead of a traversal.
//! - **The last element is the root**, by the same rule — nothing later can
//!   exist to consume it.
//!
//! Together these mean a linear scan of the slice is always a valid
//! topological order, which is what [`shape::infer`](crate::shape::infer) and
//! [`bind::bind`](crate::bind::bind) both rely on.

use alloc::string::String;
use alloc::vec::Vec;
use core::hash::Hash;

use crate::map::IndexMap;
use proxima_numeric::DType;

/// Index of an [`Op`] in the program slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "config", derive(serde::Serialize, serde::Deserialize))]
pub struct NodeId(pub u32);

impl core::fmt::Display for NodeId {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(formatter, "%{}", self.0)
    }
}

/// One dimension of a leaf's shape.
///
/// Symbolic extents are not an edge case: sequence length is unknown until a
/// request arrives, so a program that cannot express one cannot describe a
/// model that serves traffic. This is why rank and shape are values here and
/// not type parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "config", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "config", serde(rename_all = "snake_case"))]
pub enum Extent {
    Static(u32),
    Symbolic(u16),
}

/// The `Extent::Symbolic` slot a sliding-window layer's `kv_cache.{layer}.*`
/// leaves are bounded by when `spec::scheduled_two_range_cached_forward_program_with_experts`
/// builds the sliding ring layout (its `sliding_kv_ring` argument). Slot 0 is
/// the new-position count and slot 1 the full-attention cache extent, so this
/// is the first slot after them: a caller binds it to the number of rows the
/// ring hands the sliding layers this step (at most the window).
pub const SLIDING_KV_SYMBOL: u16 = 2;

/// The rank-0 `Op::Input` a ring-layout program reads the sliding layers'
/// live cached-row count from, in place of `cached_len`: the ring keeps the
/// most recent `window` rows in chronological order, so a sliding layer's
/// cache holds `min(cached_len, window)` rows and its mask is expressed
/// against that count (the query-to-key distance is unchanged by dropping the
/// evicted prefix).
pub const SLIDING_CACHED_LEN_INPUT: &str = "cached_len_swa";

/// Scalar body of an [`Op::Elementwise`] or a [`Reduce`].
///
/// Closed on purpose: these are scalar machine primitives, not an extension
/// point. Composite activations desugar into several expressions — `gelu` is
/// a handful of elementwise expressions, not a variant here. A body joins only
/// as a native scalar primitive that every dialect spells directly (`Erf`,
/// `Tanh`, the rounding family); composing it instead breaks under fast-math
/// and past the float's integer range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "config", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "config", serde(rename_all = "snake_case"))]
pub enum ScalarOp {
    /// Returns its one operand unchanged: a copy, or a pure re-addressing.
    Identity,
    Add,
    Subtract,
    Multiply,
    Divide,
    Maximum,
    Minimum,
    Negate,
    /// `1 / x`.
    Reciprocal,
    /// `e^x`.
    Exponential,
    /// Natural logarithm.
    Logarithm,
    SquareRoot,
    Tanh,
    /// Gauss error function.
    Erf,
    /// Largest integer not above the operand; a native scalar primitive every dialect spells directly.
    Floor,
    /// Smallest integer not below the operand; a native scalar primitive every dialect spells directly.
    Ceil,
    /// Nearest integer, ties to even; each dialect spells it as `Intrinsic::RoundEven`.
    RoundEven,
    /// Operand rounded toward zero; a native scalar primitive every dialect spells directly.
    Trunc,
    /// Sine of the operand in radians; a native scalar primitive every dialect spells directly.
    Sin,
    /// Cosine of the operand in radians; a native scalar primitive every dialect spells directly.
    Cos,
    /// Tangent of the operand in radians; a native scalar primitive every dialect spells directly.
    Tan,
    /// Arcsine of the operand in radians; a native scalar primitive every dialect spells directly.
    Asin,
    /// Arccosine of the operand in radians; a native scalar primitive every dialect spells directly.
    Acos,
    /// Arctangent of the operand in radians; a native scalar primitive every dialect spells directly.
    Atan,
    /// Hyperbolic sine of the operand; a native scalar primitive every dialect spells directly.
    Sinh,
    /// Hyperbolic cosine of the operand; a native scalar primitive every dialect spells directly.
    Cosh,
    /// Inverse hyperbolic sine of the operand; a native scalar primitive every dialect spells directly.
    Asinh,
    /// Inverse hyperbolic cosine of the operand; a native scalar primitive every dialect spells directly.
    Acosh,
    /// Inverse hyperbolic tangent of the operand; a native scalar primitive every dialect spells directly.
    Atanh,
    /// `lhs > rhs`, encoded as `1` where true and `0` where false in the
    /// output dtype, so a comparison is a number a body can multiply or select on.
    Greater,
    /// `lhs == rhs`, encoded as `1` or `0` like [`ScalarOp::Greater`].
    Equal,
    /// Operands `(condition, if_true, if_false)`: yields `if_true` where
    /// `condition` is nonzero, else `if_false`.
    Select,
    /// Bitwise and of two integer operands; refused on any non-integer format, never emulated.
    And,
    /// Bitwise or of two integer operands; refused on any non-integer format, never emulated.
    Or,
    /// Bitwise exclusive or of two integer operands; refused on any non-integer format, never emulated.
    Xor,
    /// Bitwise complement of an integer operand; refused on any non-integer format, never emulated.
    Not,
    /// `lhs` shifted left by `rhs` bits; a shift of the format's width or more yields zero.
    ShiftLeft,
    /// `lhs` shifted right by `rhs` bits (arithmetic on a signed format, logical on an unsigned one);
    /// a shift of the format's width or more yields the sign fill (zero when unsigned).
    ShiftRight,
    /// The operand's bytes read as the output's format: a reinterpretation, never a conversion.
    /// Bind refuses a pair of formats of unequal width; a dialect spells it natively (`as_type`,
    /// `bitcast`, `__float_as_int`) and no evaluator narrows it through a word.
    BitCast,
}

impl ScalarOp {
    /// Operand count the body consumes. An elementwise expression whose
    /// operand count disagrees with this is malformed, and
    /// [`shape::infer`](crate::shape::infer) says so.
    #[must_use]
    pub const fn arity(self) -> usize {
        match self {
            Self::Identity
            | Self::Negate
            | Self::Reciprocal
            | Self::Exponential
            | Self::Logarithm
            | Self::SquareRoot
            | Self::Tanh
            | Self::Erf
            | Self::Floor
            | Self::Ceil
            | Self::RoundEven
            | Self::Trunc
            | Self::Sin
            | Self::Cos
            | Self::Tan
            | Self::Asin
            | Self::Acos
            | Self::Atan
            | Self::Sinh
            | Self::Cosh
            | Self::Asinh
            | Self::Acosh
            | Self::Atanh
            | Self::Not
            | Self::BitCast => 1,
            Self::Add
            | Self::Subtract
            | Self::Multiply
            | Self::Divide
            | Self::Maximum
            | Self::Minimum
            | Self::Greater
            | Self::Equal
            | Self::And
            | Self::Or
            | Self::Xor
            | Self::ShiftLeft
            | Self::ShiftRight => 2,
            Self::Select => 3,
        }
    }

    /// Whether the body is defined only on integer formats: bind refuses it on any other operand
    /// format and no evaluator emulates it.
    #[must_use]
    pub const fn requires_integer(self) -> bool {
        matches!(
            self,
            Self::And | Self::Or | Self::Xor | Self::Not | Self::ShiftLeft | Self::ShiftRight
        )
    }

    /// Whether the body runs only in an exact element row: an integer-only body, or a
    /// reinterpretation whose bits a word would narrow. A leaf feeding such a body is bound at its
    /// declared element and fed exactly.
    #[must_use]
    pub const fn runs_only_in_exact_row(self) -> bool {
        self.requires_integer() || matches!(self, Self::BitCast)
    }

    /// Whether reducing with this body is order-independent. Only
    /// associative bodies may be reassociated into a tree or a parallel
    /// scan, so a scheduler reads this before choosing a reduction
    /// strategy.
    #[must_use]
    pub const fn is_associative(self) -> bool {
        matches!(
            self,
            Self::Add | Self::Multiply | Self::Maximum | Self::Minimum
        )
    }
}

/// Seed value for a reduce.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "config", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "config", serde(rename_all = "snake_case"))]
pub enum ReduceInit {
    /// The identity of `Add`: a sum starts here.
    Zero,
    /// The identity of `Multiply`: a product starts here.
    One,
    /// The identity of `Maximum`: a max starts here, so any element beats it.
    NegativeInfinity,
    /// The identity of `Minimum`: a min starts here, so any element beats it.
    PositiveInfinity,
    /// Seed from the first element — the form `argmax` needs, since no
    /// synthetic identity exists for a `(value, index)` accumulator.
    FirstElement,
}

/// Which prefixes of a reduce survive.
///
/// The only thing separating a reduction from a scan. Log-depth prefix sum is
/// a *scheduling* decision about a `Keep::Scan` reduce, not a different
/// operation, which is why there is no separate `Scan` expression form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "config", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "config", serde(rename_all = "snake_case"))]
pub enum Keep {
    /// Reduce: only the final accumulator.
    Reduce,
    /// Scan: every prefix, preserving the reduced axis.
    Scan,
}

/// A reduce's parameters, named because eight of them travel together
/// through every pass and every backend.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "config", derive(serde::Serialize, serde::Deserialize))]
pub struct Reduce {
    pub dtype: DType,
    pub body: ScalarOp,
    pub init: ReduceInit,
    pub operand: NodeId,
    /// Addresses the operand from the iteration space.
    pub in_map: IndexMap,
    /// Addresses the result. Data-dependent here is what makes a scatter.
    pub out_map: IndexMap,
    pub keep: Keep,
    pub name: Option<String>,
}

/// The five generators: three leaves ([`Op::Input`], [`Op::Iota`],
/// [`Op::Constant`]) and the two general ops ([`Op::Elementwise`],
/// [`Op::Reduce`]). See `docs/omega/08-the-ir.md`.
///
/// `Eq` is deliberately absent: [`Op::Constant`] carries an `f32`, and the
/// only ways to keep `Eq` were to store the literal as raw bits (unreadable
/// in the TOML face this enum mirrors) or to wrap it in a newtype whose sole
/// purpose is hosting a bitwise `Eq` impl. `PartialEq` is what every caller
/// in this workspace actually uses.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "config", derive(serde::Serialize, serde::Deserialize))]
pub enum Op {
    /// A leaf. Where data enters.
    ///
    /// `name` is identity, not decoration: positional binding does not
    /// survive a partition pass that renumbers the slice, and a cut edge in a
    /// distributed program delivers a tensor to an `Input` over a wire keyed
    /// by name, not by index. It is also how weights load by name. Local,
    /// single-partition evaluation still binds `blocks` positionally in
    /// [`cpu::evaluate_with_binder`](crate::cpu::evaluate_with_binder) — the name is what survives a
    /// partition that positional binding does not.
    Input {
        dtype: DType,
        shape: Vec<Extent>,
        name: Option<String>,
    },

    /// N-ary elementwise. Each operand carries its own index pattern, so
    /// arity 1 with a permuting pattern is a transpose and an operand with a
    /// computed pattern is a gather.
    Elementwise {
        dtype: DType,
        body: ScalarOp,
        operands: Vec<(NodeId, IndexMap)>,
        name: Option<String>,
    },

    /// Reduce, scan, scatter, contraction and argmax, distinguished by
    /// [`Reduce::keep`] and by whether [`Reduce::out_map`] is
    /// data-dependent.
    Reduce(Reduce),

    /// A leaf like [`Op::Input`], but computed instead of externally
    /// supplied: `output[i] = i` for `i` in `0..extent`. Named `Iota` after
    /// XLA HLO's op of the same name and semantics, an established tensor-IR
    /// precedent for exactly this generator.
    ///
    /// This is what lets a caller build a causal mask: `Greater` compares
    /// two broadcast `Iota`s (a query-position one and a key-position one)
    /// into a 0/1 tensor, and `Select` routes that comparison into
    /// [`crate::op::ReduceInit::NegativeInfinity`]'s elementwise counterpart
    /// before a softmax — the composition `specs/causal_attention.toml`
    /// spells and `spec.rs`'s test evaluates. Before this variant, no
    /// composition of `Input`/`Elementwise`/`Reduce` could produce a tensor
    /// whose values are iteration indices rather than either external data
    /// or a fold over one: `Input` is the only leaf (this module's own
    /// enum), and [`crate::map::IndexMap`] only ever *consumes* an index to
    /// address an operand — nothing upstream of that turns an index into a
    /// value a body can compute over.
    ///
    /// `extent` (not `axis`) is this field's name: an axis *position* is
    /// already a `u16` elsewhere in this crate ([`crate::map::AxisTerm::axis`]),
    /// and this field carries the axis's *size*, the same quantity
    /// [`Op::Input`]'s `shape: Vec<Extent>` carries per dimension — collapsed
    /// to one [`Extent`] because an `Iota` is definitionally one axis; a
    /// multi-axis index tensor is two `Iota`s combined through the existing
    /// elementwise algebra, not a second field here.
    Iota { dtype: DType, extent: Extent },

    /// A leaf like [`Op::Iota`] — computed, not externally supplied — whose
    /// every element is the same literal: `output[..] = value`.
    ///
    /// This is the variant that lets the algebra *say a number*. Without it
    /// a literal has only two spellings, and this crate shipped both:
    ///
    /// - a bound [`Op::Input`] holding a repeated scalar, which turns a
    ///   number into a name two files must agree on forever (`inv_dim`,
    ///   `eps`, `ones` and `group_ones` were all this, supplied per call
    ///   from `proxima-model-interop`'s `bind.rs`);
    /// - a derivation off [`Op::Iota`]: `Equal(iota, iota)` is `1.0`, a
    ///   full-reduction `Add` over that is the extent as a scalar, and
    ///   `Reciprocal`/`SquareRoot` reach a few more values from there. That
    ///   is 3–5 nodes and an O(extent) materialized tensor per literal, and
    ///   it only reaches values built from integers by `* / sqrt` — `1e-5`
    ///   costs an `Iota` of 100000 elements, and an arbitrary `f32` is not
    ///   reachable at all.
    ///
    /// `shape` mirrors [`Op::Input`]'s `Vec<Extent>` rather than collapsing
    /// to one [`Extent`] the way `Iota` does: a constant is not definitionally
    /// one axis, and the rank-0 case (`shape: []`) is the common one —
    /// a rank-0 operand broadcasts into any consumer through an empty
    /// operand side (`"->stug"`), so one node serves every consumer rank.
    /// A higher-rank constant is what carries extents a consumer cannot
    /// otherwise infer, which is why `group_ones` is `[kv_heads, group]` and
    /// not rank-0.
    ///
    /// No `name`: like `Iota`, nothing external binds to it.
    Constant {
        dtype: DType,
        shape: Vec<Extent>,
        #[cfg_attr(feature = "config", serde(with = "literal_wire"))]
        value: ConstantLiteral,
    },
}

/// The one type a program constant's value takes, so a config scalar that
/// becomes a constant names it here and nowhere else.
pub type ConstantLiteral = f32;

// JSON has no non-finite numbers. Keep the normal numeric spelling for
// finite literals and preserve the sign and payload of exceptional values.
#[cfg(feature = "config")]
mod literal_wire {
    use super::ConstantLiteral;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    #[serde(untagged)]
    enum Literal {
        Number(ConstantLiteral),
        Exact { bits: u32 },
    }

    pub(super) fn serialize<S: Serializer>(
        value: &ConstantLiteral,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let wire = if value.is_finite() {
            Literal::Number(*value)
        } else {
            Literal::Exact { bits: value.to_bits() }
        };
        wire.serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<ConstantLiteral, D::Error> {
        Ok(match Literal::deserialize(deserializer)? {
            Literal::Number(value) => value,
            Literal::Exact { bits } => ConstantLiteral::from_bits(bits),
        })
    }
}

/// A program constant's exact value: its bits in the dtype its
/// [`Op::Constant`] carries, low bits for a narrower type, so an `int64`
/// above 2^24 or a double-width float survives where the literal alias
/// above rounds through single precision.
///
/// The format belongs to the element type, not to a constructor: each
/// `Element` encodes itself through `Element::to_value` and decodes through
/// `Element::from_value`. [`Hash`] and [`Eq`] are on the `u64`, so a zero and
/// its negative stay distinct like the bit-pattern hash `Op` already uses.
/// Additive: nothing but tests reads it yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConstantValue(u64);

impl ConstantValue {
    /// A constant from its bits in the owning dtype, low bits for a narrower
    /// type; a signed integer is sign-extended so every narrower signed width
    /// reads back from its low bits.
    pub const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    /// A `Bool` constant: one low bit.
    pub const fn from_bool(value: bool) -> Self {
        Self(value as u64)
    }

    /// The raw bits, in the owning constant's dtype.
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// The `Bool` reading: any set bit is `true`.
    pub const fn as_bool(self) -> bool {
        self.0 != 0
    }
}

/// `Constant`'s `f32` is hashed by bit pattern, so `Op` cannot derive `Hash`:
/// an `f32` has no `Hash` impl because `0.0 == -0.0` while their bits differ.
impl core::hash::Hash for Op {
    fn hash<Hasher: core::hash::Hasher>(&self, state: &mut Hasher) {
        core::mem::discriminant(self).hash(state);
        match self {
            Self::Input { dtype, shape, name } => (dtype, shape, name).hash(state),
            Self::Elementwise {
                dtype,
                body,
                operands,
                name,
            } => (dtype, body, operands, name).hash(state),
            Self::Reduce(reduce) => reduce.hash(state),
            Self::Iota { dtype, extent } => (dtype, extent).hash(state),
            Self::Constant {
                dtype,
                shape,
                value,
            } => (dtype, shape, value.to_bits()).hash(state),
        }
    }
}

impl Op {
    #[must_use]
    pub const fn dtype(&self) -> DType {
        match self {
            Self::Input { dtype, .. }
            | Self::Elementwise { dtype, .. }
            | Self::Iota { dtype, .. }
            | Self::Constant { dtype, .. } => *dtype,
            Self::Reduce(reduce) => reduce.dtype,
        }
    }

    #[must_use]
    pub fn name(&self) -> Option<&str> {
        match self {
            Self::Input { name, .. } | Self::Elementwise { name, .. } => name.as_deref(),
            Self::Reduce(reduce) => reduce.name.as_deref(),
            Self::Iota { .. } | Self::Constant { .. } => None,
        }
    }

    /// Discriminant name, for diagnostics that need to print an op's shape
    /// without matching on the whole enum (`examples/compare_local.rs`'s
    /// per-node divergence trace).
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Input { .. } => "input",
            Self::Elementwise { .. } => "elementwise",
            Self::Reduce(_) => "reduce",
            Self::Iota { .. } => "iota",
            Self::Constant { .. } => "constant",
        }
    }

    /// This op's operand [`NodeId`]s, in the order the op itself addresses
    /// them. `Input`/`Iota`/`Constant` are leaves and depend on nothing.
    #[must_use]
    pub fn dependencies(&self) -> Vec<NodeId> {
        self.iter_dependencies().collect()
    }

    /// Stream operand IDs in addressing order, retaining repeated uses.
    pub fn iter_dependencies(&self) -> impl Iterator<Item = NodeId> + '_ {
        let (operands, single) = match self {
            Self::Input { .. } | Self::Iota { .. } | Self::Constant { .. } => (&[][..], None),
            Self::Elementwise { operands, .. } => (operands.as_slice(), None),
            Self::Reduce(reduce) => (&[][..], Some(reduce.operand)),
        };
        operands.iter().map(|(node, _)| *node).chain(single)
    }
}

/// Append an expression, returning the [`NodeId`] it can be referenced by.
/// The id-is-index idiom in one place: every push returns an id greater than
/// any the program already contains, which is what keeps references
/// backwards-only by construction rather than by a check.
pub fn append(program: &mut Vec<Op>, expr: Op) -> NodeId {
    let id = NodeId(program.len() as u32);
    program.push(expr);
    id
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[proxima::test]
    #[case::unary(ScalarOp::Exponential, 1)]
    #[case::negate(ScalarOp::Negate, 1)]
    #[case::binary(ScalarOp::Add, 2)]
    #[case::compare(ScalarOp::Greater, 2)]
    #[case::ternary(ScalarOp::Select, 3)]
    async fn arity_matches_the_body(#[case] body: ScalarOp, #[case] expected: usize) {
        assert_eq!(body.arity(), expected);
    }

    #[proxima::test]
    #[case::add(ScalarOp::Add, true)]
    #[case::multiply(ScalarOp::Multiply, true)]
    #[case::maximum(ScalarOp::Maximum, true)]
    #[case::subtract(ScalarOp::Subtract, false)]
    #[case::divide(ScalarOp::Divide, false)]
    async fn only_associative_bodies_may_be_reassociated(
        #[case] body: ScalarOp,
        #[case] associative: bool,
    ) {
        assert_eq!(body.is_associative(), associative);
    }

    #[test]
    fn node_id_displays_in_ssa_form() {
        extern crate alloc;
        use alloc::string::ToString;
        assert_eq!(NodeId(12).to_string(), "%12");
    }

    #[test]
    fn append_returns_increasing_ids() {
        let mut program = Vec::new();
        let first = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: alloc::vec![Extent::Static(4)],
                name: None,
            },
        );
        let second = append(
            &mut program,
            Op::Input {
                dtype: DType::FLOAT32,
                shape: alloc::vec![Extent::Static(4)],
                name: None,
            },
        );
        assert_eq!(first.0, 0);
        assert_eq!(second.0, 1);
        assert!(
            second.0 > first.0,
            "ids increase, so references point backwards"
        );
    }

    #[test]
    fn dtype_and_name_read_through_every_variant() {
        let leaf = Op::Input {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(4)],
            name: Some("x".into()),
        };
        assert_eq!(leaf.dtype(), DType::FLOAT32);
        assert_eq!(leaf.name(), Some("x"));

        let reduce = Op::Reduce(Reduce {
            dtype: DType::INT32,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand: NodeId(0),
            in_map: IndexMap::Affine(crate::map::projection(1, &[0])),
            out_map: IndexMap::Affine(crate::map::projection(1, &[])),
            keep: Keep::Reduce,
            name: None,
        });
        assert_eq!(reduce.dtype(), DType::INT32);
        assert_eq!(reduce.name(), None);

        let iota = Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(4),
        };
        assert_eq!(iota.dtype(), DType::FLOAT32);
        assert_eq!(
            iota.name(),
            None,
            "Iota carries no name field, unlike Input"
        );
    }
}
