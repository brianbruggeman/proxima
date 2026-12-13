//! The spelling a target language gives the integer steps a layout renders.
//!
//! A dialect only spells tokens: scalar and word types, literals, casts, bit reinterpretation,
//! intrinsics, a function head, a declaration, a select and a branch. Which steps a layout takes is
//! [`crate::render::load`] and friends; they are generic over `D: Dialect`, so a dialect is a type
//! parameter and never a trait object.

use alloc::borrow::Cow;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_numeric::DType;
use proxima_tensor::{BoundOp, BoundOperand, ComposedBody, ReduceInit, ScalarOp};

use super::{fragment::FragmentShape, hardware::HardwareScalar, reduce::identity_init};
use crate::lowering::Codec;

/// An operation every dialect spells with its own intrinsic name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Intrinsic {
    LeadingZeros,
    RoundEven,
    /// round half away from zero, not [`Intrinsic::RoundEven`].
    RoundHalfAway,
    Clamp,
    Min,
    Abs,
    /// the single-precision absolute value ([`Intrinsic::Abs`] is the double spelling).
    FloatAbs,
    /// `a * b + c` with one rounding.
    Fma,
}

/// The target-language spelling of the render steps: the per-machine spelling every backend
/// lowering is meant to be, with machines differing in facts and not in code.
///
/// A [`ScalarOp`] is spelled by [`Dialect::scalar_op`] once a dialect has moved to the shared
/// reduce fold; the paths that have not still call their own table (`docs/omega/08-the-ir.md`,
/// section 6).
pub trait Dialect {
    /// The type name of a hardware scalar, or `None` when the dialect does not spell that row.
    fn scalar(&self, scalar: HardwareScalar) -> Option<Cow<'static, str>>;
    /// The row a layout without a narrower row is computed in: stated once by the dialect, and
    /// always a row [`Dialect::scalar`] spells.
    fn word(&self) -> HardwareScalar;
    /// A literal of `scalar` from its `digits`.
    fn literal(&self, scalar: HardwareScalar, digits: &str) -> String;
    /// The unsigned integer type that is `bytes` wide, or `None` when the dialect has none.
    fn unsigned(&self, bytes: u8) -> Option<Cow<'static, str>>;
    /// The signed integer type that is `bytes` wide, or `None` when the dialect has none.
    fn signed(&self, bytes: u8) -> Option<Cow<'static, str>>;
    /// The suffix of an unsigned integer literal.
    fn unsigned_suffix(&self) -> &'static str;
    /// Convert `value` to `ty`.
    fn cast(&self, ty: &str, value: &str) -> String;
    /// Reinterpret `value` of the hardware row `row` as the unsigned integer of the same width, or
    /// `None` when the dialect has no such integer.
    fn to_bits(&self, row: HardwareScalar, value: &str) -> Option<String>;
    /// Reinterpret `code`, the unsigned integer of `row`'s width, as the hardware row `row`, or
    /// `None` when the dialect does not spell that row.
    fn to_scalar(&self, row: HardwareScalar, code: &str) -> Option<String>;
    /// Call `op` on `args`.
    fn intrinsic(&self, op: Intrinsic, args: &[&str]) -> String;
    /// The dialect's own vector dot of `left.len()` lanes (2..=4) in `row`; `None` when it cannot spell one.
    fn dot(&self, row: HardwareScalar, left: &[&str], right: &[&str]) -> Option<String>;
    /// The head of a device function, without its body.
    fn function(&self, returns: &str, name: &str, parameters: &str) -> String;
    /// One function parameter of type `ty` named `name`.
    fn parameter(&self, ty: &str, name: &str) -> String;
    /// A read-only byte-buffer parameter named `name`, or `None` when the dialect cannot spell one.
    fn byte_buffer(&self, name: &str) -> Option<String>;
    /// The byte at `index` of the byte buffer `buffer`.
    fn byte_at(&self, buffer: &str, index: &str) -> String;
    /// The little-endian unsigned integer of `bytes` bytes at byte `byte_index` of `buffer`, which
    /// the caller guarantees is a multiple of `bytes`; `None` when the dialect cannot spell a load
    /// of that width, and the caller keeps [`Dialect::byte_at`] for those bytes.
    fn load(&self, buffer: &str, byte_index: &str, bytes: u8) -> Option<String>;
    /// A local declaration statement.
    fn declare(&self, ty: &str, name: &str, value: &str) -> String;
    /// A conditional value.
    fn select(&self, condition: &str, then: &str, otherwise: &str) -> String;
    /// The opening of a conditional block.
    fn branch(&self, condition: &str) -> String;
    /// A module-scope constant table named `name` of `element` entries, runtime-indexable from
    /// every function after it; each entry is already a literal of `element`.
    fn table(&self, element: &str, name: &str, entries: &[String]) -> String;

    /// A pointer parameter of type `ty` named `name`, `const` when `constant` holds.
    fn pointer_parameter(&self, _constant: bool, _ty: &str, _name: &str) -> Option<String> {
        None
    }
    /// The value every lane of `width` lanes holds xor-swapped with the lane `offset` away, or
    /// `None` when the dialect spells no lane xor shuffle.
    fn lane_xor(&self, _value: &str, _offset: &str) -> Option<String> {
        None
    }
    /// The loop halving an int counter from `start` down to one, stepping `counter >>= 1`, over
    /// the single statement `body`.
    fn halving_loop(&self, _counter: &str, _start: u32, _body: &str) -> Option<String> {
        None
    }
    /// A constant declaration statement, or `None` when the dialect spells none.
    fn constant(&self, _ty: &str, _name: &str, _value: &str) -> Option<String> {
        None
    }
    /// A byte pointer named `name` at `base` plus `offset`, reinterpreting `base` as a byte
    /// pointer first when `reinterpret` holds.
    fn byte_pointer(
        &self,
        _name: &str,
        _base: &str,
        _offset: &str,
        _reinterpret: bool,
    ) -> Option<String> {
        None
    }
    /// `value` rounded to the hardware row `row`, or `None` when the dialect does not spell that
    /// row's conversion.
    fn round_to(&self, _row: HardwareScalar, _value: &str) -> Option<String> {
        None
    }
    /// The module preamble for kernels computing in `rows`: the width includes it needs and the
    /// lane-mask binding its shuffles read.
    fn preamble(&self, _rows: &[HardwareScalar]) -> Option<String> {
        None
    }
    /// The expression of this lane's flat thread index, or `None` when the dialect spells none.
    fn thread_index(&self) -> Option<String> {
        None
    }

    /// The signed integer type coordinates, offsets and uniform words are held in, or `None` when
    /// the dialect has not moved to the shared elementwise body ([`crate::render::elementwise`]).
    /// The methods below carry the same default: each is `None` until a dialect spells it.
    fn index(&self) -> Option<Cow<'static, str>> {
        None
    }
    /// The kernel parameter that declares `name` of type `ty` as the thread's position in the
    /// grid, or `None` when the dialect derives it in the body.
    fn grid_position(&self, _ty: &str, _name: &str) -> Option<String> {
        None
    }
    /// The kernel parameter that declares `name` of type `ty` as the threadgroup's position in
    /// the grid, or `None` when the dialect derives it in the body.
    fn group_position(&self, _ty: &str, _name: &str) -> Option<String> {
        None
    }
    /// The kernel parameter that declares `name` of type `ty` as the thread's position in its
    /// threadgroup, or `None` when the dialect derives it in the body.
    fn local_position(&self, _ty: &str, _name: &str) -> Option<String> {
        None
    }
    /// A declaration of `name` as an array of `ty` over `dims` (a scalar when `dims` is empty),
    /// with no indent and its terminator.
    fn array(&self, _ty: &str, _name: &str, _dims: &[usize]) -> Option<String> {
        None
    }
    /// The uniforms struct holding `fields`, each already a declaration from [`Dialect::array`].
    fn uniforms(&self, _fields: &[String]) -> Option<String> {
        None
    }
    /// Everything from the kernel's name through the declaration of `gid`, newline terminated:
    /// `inputs[index]` is the element type of the buffer bound at `index`, `gathers` the number of
    /// gather index buffers, `epilogues` the reduce epilogue operand buffers bound after the inputs
    /// (plain `element_type` buffers), `extra_outputs` the output buffers bound after the first (a
    /// twin's). A given `launch_bounds` is spelled before the entry name and the text stops before
    /// the `gid` declaration, which the caller then declares itself.
    #[allow(clippy::too_many_arguments)] // one context per argument; a bundle would be a type that only relocates them
    fn kernel_entry(
        &self,
        _entry: &str,
        _element_type: &str,
        _inputs: &[String],
        _epilogues: usize,
        _gathers: usize,
        _extra_outputs: usize,
        _launch_bounds: Option<u32>,
    ) -> Option<String> {
        None
    }
    /// A statement that returns from the kernel when `condition` holds, with no indent.
    fn guard_return(&self, _condition: &str) -> Option<String> {
        None
    }
    /// The statements that fetch gathered operand `operand` from gather slot `slot` over `rank`
    /// coordinates `coordinates[..]` and add the fetched row to the offset `offset`, each indented
    /// one level and newline terminated.
    fn gather_fetch(
        &self,
        _operand: usize,
        _slot: usize,
        _rank: usize,
        _coordinates: &str,
        _offset: &str,
    ) -> Option<String> {
        None
    }
    /// The expression reading operand `index` of `quantized` at element offset `offset`, for a
    /// kernel computing in `element_type`.
    fn operand_read(
        &self,
        _quantized: &[Option<Codec>],
        _index: usize,
        _offset: &str,
        _element_type: &str,
    ) -> Option<String> {
        None
    }
    /// A mutable local named `name` of type `ty` starting at `value`; a dialect whose
    /// [`Dialect::declare`] is already mutable keeps this default.
    fn variable(&self, ty: &str, name: &str, value: &str) -> String {
        self.declare(ty, name, value)
    }
    /// [`Dialect::array`] for a local rather than a uniform field; a dialect that spells both the
    /// same keeps this default.
    fn local_array(&self, ty: &str, name: &str, dims: &[usize]) -> Option<String> {
        self.array(ty, name, dims)
    }
    /// A finite float literal from its shortest round-trip `digits`.
    fn float_literal(&self, digits: &str) -> String {
        String::from(digits)
    }
    /// The literal of a NaN, or of an infinity of the given sign, which no decimal spells.
    fn non_finite_literal(&self, nan: bool, negative: bool) -> String {
        match (nan, negative) {
            (true, _) => String::from("NAN"),
            (false, true) => String::from("-INFINITY"),
            (false, false) => String::from("INFINITY"),
        }
    }
    /// `literal` as an element of `element_type` for a fill: converted to the type, or left alone
    /// for a dialect whose literal already is the buffer's element.
    fn fill_value(&self, element_type: &str, literal: &str) -> String {
        self.cast(element_type, literal)
    }
    /// The statement dividing the local `target` by `divisor` in place, with no terminator.
    fn divide_assign(&self, target: &str, divisor: &str) -> String {
        format!("{target} /= {divisor}")
    }
    /// The statement adding the once-per-output gather base of operand `index` to `offset`, for a
    /// lane fold whose kernel fetched each gathered row before the loop; `None` when the dialect
    /// fetches inside the loop ([`Dialect::gather_fetch`]).
    fn hoisted_gather_base(&self, _index: usize, _offset: &str, _indent: &str) -> Option<String> {
        None
    }
    /// `op` applied to `args` as one expression, or `None` when the dialect has not moved to the
    /// shared reduce fold ([`crate::render::ordered_fold`]).
    fn scalar_op(&self, _op: ScalarOp, _args: &[&str]) -> Option<String> {
        None
    }
    /// The expression a fold starts its accumulator at, a literal of the row `accumulator` equals
    /// through [`Dialect::literal`]; `None` when the dialect has no row for `accumulator`.
    fn fold_init(&self, _init: ReduceInit, _accumulator: DType) -> Option<String> {
        None
    }
    /// The value a non-leader lane of a cross-lane fold seeds its accumulator with so merging it
    /// into the combine never changes the result; `None` when `op` has no identity or the
    /// dialect spells none. The default maps `op` to its identity through [`identity_init`] and
    /// spells it with [`Dialect::fold_init`], so every dialect that spells a fold start has it.
    fn lane_identity(&self, op: ScalarOp, accumulator: DType) -> Option<String> {
        self.fold_init(identity_init(op)?, accumulator)
    }
    /// The head of a counted loop over `counter` from zero to `bound`, through its opening brace.
    fn counted_loop(&self, _counter: &str, _bound: &str) -> Option<String> {
        None
    }
    /// The head of a loop over `counter` that starts at this lane's id and steps by `width` lanes
    /// up to `bound`, through its opening brace, any line after the first indented by `indent`;
    /// `None` when the dialect spells no lane-strided fold.
    fn strided_loop(
        &self,
        _counter: &str,
        _bound: &str,
        _width: u32,
        _indent: &str,
    ) -> Option<String> {
        None
    }
    /// The statements, indented by `indent` and newline terminated, that prepare operand
    /// `position` for a unit-stride walk ([`crate::render::lane_loop`]) of `resolved` before its
    /// loop: the row base at the output coordinate held in `coordinate`, with the fetch of
    /// `gather` (the operand's gather slot) folded in, so the loop body fetches nothing. `walk` is
    /// the loop's `(start, step)`; `None` is returned when the dialect spells no such walk or none
    /// for a gathered operand.
    fn unit_walk_base(
        &self,
        _resolved: &BoundOp,
        _position: usize,
        _gather: Option<usize>,
        _walk: (&str, &str),
        _coordinate: &str,
        _indent: &str,
    ) -> Option<String> {
        None
    }
    /// The head of a loop over `counter` from `start` by `step` up to `bound`, through its opening
    /// brace, any line after the first indented by `indent`, for a reduction whose flat index is the
    /// element index on its one axis; `None` when the dialect spells no unit-stride walk.
    fn unit_walk_loop(
        &self,
        _counter: &str,
        _bound: &str,
        _start: &str,
        _step: &str,
        _indent: &str,
    ) -> Option<String> {
        None
    }
    /// The statement, indented by `indent` and newline terminated, that sets `offset` of operand
    /// `position` from its row base and `counter` stepped over the reduction axis `reduce_dim`;
    /// `None` when the dialect spells no unit-stride walk.
    fn unit_walk_offset(
        &self,
        _counter: &str,
        _position: usize,
        _reduce_dim: u16,
        _offset: &str,
        _indent: &str,
    ) -> Option<String> {
        None
    }
    /// The variable operand `position` is read through under a unit-stride walk that advances a
    /// cursor each step ([`Dialect::unit_walk_advance`]) instead of setting an offset from the
    /// counter ([`Dialect::unit_walk_offset`]); `None` when the walk keeps no cursor.
    fn unit_walk_cursor(&self, _position: usize) -> Option<String> {
        None
    }
    /// The statement, indented by `indent` and newline terminated, that steps operand
    /// `position`'s [`Dialect::unit_walk_cursor`] to the next iteration, at the tail of the loop
    /// body; `None` when the walk keeps no cursor.
    fn unit_walk_advance(&self, _position: usize, _indent: &str) -> Option<String> {
        None
    }
    /// The statements, indented by `indent` and newline terminated, that merge the `value` of each
    /// of `width` lanes under `op` in `element_type`, leaving the result in `value` (lane 0) or
    /// declared as `reduced`; `None` when the dialect spells no cross-lane fold of `op`
    /// ([`crate::render::lane_fold`]).
    fn lane_combine(
        &self,
        _op: ScalarOp,
        _value: &str,
        _width: u32,
        _element_type: &str,
        _indent: &str,
    ) -> Option<String> {
        None
    }
    /// `value` as a literal of the coordinate type, for an extent a fold bakes in; `None` when the
    /// dialect bakes none.
    fn index_literal(&self, _value: u64) -> Option<String> {
        None
    }
    /// The directive that fully unrolls the loop after it, with no indent; `None` when the dialect
    /// spells none.
    fn unroll_directive(&self) -> Option<&'static str> {
        None
    }
    /// True when the dialect decodes the outermost reduction axis by the same modulo as the rest,
    /// and not by taking what is left of the flat index.
    fn decodes_outermost_axis(&self) -> bool {
        false
    }
    /// The statements that set operand `index`'s offset `off{index}` when a plain stride walk over
    /// `full_coord` is not it, each indented by `indent` and newline terminated.
    fn fold_offset(
        &self,
        _resolved: &BoundOp,
        _quantized: &[Option<Codec>],
        _index: usize,
        _output_axes: &[u16],
        _indent: &str,
    ) -> Option<String> {
        None
    }
    /// The expression a fold reads operand `index` at `offset` with, in `element_type`.
    fn fold_read(
        &self,
        quantized: &[Option<Codec>],
        index: usize,
        offset: &str,
        element_type: &str,
    ) -> Option<String> {
        self.operand_read(quantized, index, offset, element_type)
    }
    /// The element type of the buffer a packed operand binds as.
    fn packed_buffer_element(&self) -> Option<Cow<'static, str>> {
        self.unsigned(1)
    }
    /// The shape of one matrix-unit fragment on the target, or `None` when it has no matrix unit.
    /// The fragment methods below spell nothing when this is `None`; [`crate::render::render_fragments`]
    /// refuses with the op it could not spell.
    fn fragment_shape(&self) -> Option<FragmentShape> {
        None
    }
    /// The type of one fragment whose elements are the hardware row `scalar`.
    fn fragment_type(&self, _scalar: HardwareScalar) -> Option<String> {
        None
    }
    /// A fragment of `scalar` (the dialect's own scalar name) with every element `value`.
    fn fragment_fill(&self, _scalar: &str, _value: &str) -> Option<String> {
        None
    }
    /// The expression loading the fragment `destination` from `source` at row stride `stride`,
    /// element-transposed when `transposed`.
    fn fragment_load(
        &self,
        _destination: &str,
        _source: &str,
        _stride: &str,
        _transposed: bool,
    ) -> Option<String> {
        None
    }
    /// The expression `accumulator += left * right` over fragments.
    fn fragment_mma(&self, _accumulator: &str, _left: &str, _right: &str) -> Option<String> {
        None
    }
    /// The expression storing `fragment` to `destination` at row stride `stride`.
    fn fragment_store(&self, _fragment: &str, _destination: &str, _stride: &str) -> Option<String> {
        None
    }
    /// Append the declarations of `body`'s steps to `source`, each indented by `indent`, and return
    /// the expression holding the body's result. The default is [`super::body_steps`] over
    /// [`Dialect::scalar_op`] and [`Dialect::declare`]; `None` when the dialect spells no step op.
    fn body_steps(
        &self,
        source: &mut String,
        body: &ComposedBody,
        indent: &str,
        element_type: &str,
    ) -> Option<String> {
        super::body_steps(self, source, body, indent, element_type).ok()
    }
    /// Append the declarations of a reduce epilogue's steps to `source`, reading `epi_scratch` and
    /// declaring `epi_step{k}`, and return the expression holding the epilogue's result. The
    /// default is [`super::epilogue_body_steps`].
    fn epilogue_steps(
        &self,
        source: &mut String,
        body: &ComposedBody,
        indent: &str,
        element_type: &str,
    ) -> Option<String> {
        super::epilogue_body_steps(self, source, body, indent, element_type).ok()
    }
    /// For each epilogue operand the slot whose value it repeats, itself when it repeats none; a
    /// dialect that loads a repeated operand once spells the earlier slot, the default loads each.
    fn epilogue_aliases(&self, operands: &[BoundOperand]) -> Vec<usize> {
        (0..operands.len()).collect()
    }
    /// The expression reading epilogue operand `index` at its offset `epi_off{index}`.
    fn epilogue_read(&self, index: usize, _element_type: &str) -> String {
        format!("epi{index}[epi_off{index}]")
    }
    /// The store of `value`, computed in `element_type`, to the reduce output element `offset`,
    /// terminated and with no indent.
    fn reduce_store(&self, offset: &str, value: &str, _element_type: &str) -> String {
        format!("out[{offset}] = {value};")
    }
    /// The store of `value`, computed in `element_type`, to this lane's output element, indented one
    /// level and newline terminated.
    fn store(&self, _value: &str, _element_type: &str) -> Option<String> {
        None
    }
    /// The closing of the kernel, after the last store, newline terminated.
    fn end(&self) -> Option<String> {
        None
    }
    /// The store of `value`, computed in `element_type`, to this lane's element of extra output
    /// `output` (the twin's), indented by `indent` and newline terminated; `None` when the dialect
    /// binds no second output.
    fn store_extra(
        &self,
        _output: usize,
        _value: &str,
        _element_type: &str,
        _indent: &str,
    ) -> Option<String> {
        None
    }
    /// `value`, an unsigned coordinate or the thread id, as the [`Dialect::index`] type; a dialect
    /// whose coordinates are already that type keeps this default.
    fn as_index(&self, value: &str) -> String {
        String::from(value)
    }
    /// The module-scope helper the reciprocal decode calls through [`Dialect::divmod_statement`],
    /// newline terminated, or `None` when the dialect has none.
    fn divmod_helper(&self) -> Option<String> {
        None
    }
    /// The statement dividing `numerator` by `divisor` without an integer divide: the remainder goes
    /// to `remainder`, and the quotient to `quotient` when it is wanted. No indent, no terminator.
    fn divmod_statement(
        &self,
        _quotient: Option<&str>,
        _numerator: &str,
        _divisor: &str,
        _remainder: &str,
    ) -> Option<String> {
        None
    }
    /// Whether the language spells `scalar` under some capability of the device, a superset of
    /// the rows [`Dialect::scalar`] spells now. A layout is classified over these rows
    /// ([`HardwareScalar::of_spellable`]), so a row only a capability adds reads as refused and
    /// never as a layout without a row.
    fn spellable(&self, scalar: HardwareScalar) -> bool {
        self.scalar(scalar).is_some()
    }
    /// The statement synchronizing the execution units of one workgroup, with its terminator.
    fn barrier(&self) -> String;
    /// The keyword or attribute that opens a kernel entry, as the head of its signature.
    fn kernel_keyword(&self) -> &'static str;
    /// The lead every device-function definition starts with, or `None` when the dialect spells none.
    fn function_lead(&self) -> Option<&'static str> {
        None
    }
    /// The complete statement broadcasting `value` from lane `lane` into `dest`, with its
    /// terminator and no indent; `None` when the dialect spells no lane broadcast.
    fn lane_broadcast(&self, _dest: &str, _value: &str, _lane: &str) -> Option<String> {
        None
    }
    /// The encode kernel head for the entry `{name}_kernel`, through its opening brace and the
    /// declaration of `gid`; the input buffer is `input` of `input` elements and the output
    /// `output` of `storage` elements; `None` when the dialect spells no encode kernel head.
    fn encode_entry(&self, _name: &str, _input: &str, _storage: &str) -> Option<String> {
        None
    }
    /// The uniforms struct holding `fields` on one line, each already a declaration from
    /// [`Dialect::array`], newline terminated and followed by a blank line; the single-line twin of
    /// [`Dialect::uniforms`].
    fn uniforms_inline(&self, _fields: &[String]) -> Option<String> {
        None
    }
    /// A device buffer parameter of element type `ty` named `name` at binding `slot`, read-only
    /// when `constant` holds.
    fn buffer_parameter(
        &self,
        _constant: bool,
        _ty: &str,
        _name: &str,
        _slot: usize,
    ) -> Option<String> {
        None
    }
    /// The kernel parameter that binds the uniforms struct as `name` at binding `slot`.
    fn uniforms_parameter(&self, _name: &str, _slot: usize) -> Option<String> {
        None
    }
    /// A declaration of `name` as a workgroup-shared array of `ty` over `dims` (a scalar when
    /// `dims` is empty), with no indent and its terminator.
    fn shared_array(&self, _ty: &str, _name: &str, _dims: &[usize]) -> Option<String> {
        None
    }
    /// The statement ordering device-memory writes across one workgroup, with its terminator.
    fn device_barrier(&self) -> Option<String> {
        None
    }
    /// `value` merged across every lane of the wave under `op`, as one expression every lane
    /// holds, or `None` when the dialect spells no such builtin for `op`.
    fn lane_reduce(&self, _op: ScalarOp, _value: &str) -> Option<String> {
        None
    }
    /// The head of a counted loop declaring `counter` of type `ty` at `start`, running while it is
    /// below `bound` and advancing by the statement `step`, through its opening brace.
    fn for_loop(
        &self,
        _ty: &str,
        _counter: &str,
        _start: &str,
        _bound: &str,
        _step: &str,
    ) -> Option<String> {
        None
    }
    /// The statement marking `name` used, with its terminator.
    fn discard(&self, _name: &str) -> Option<String> {
        None
    }
    /// The kernel parameter that declares `name` of type `ty` as the wave's index in its
    /// workgroup, or `None` when the dialect has no such builtin.
    fn subgroup_position(&self, _ty: &str, _name: &str) -> Option<String> {
        None
    }
    /// The kernel parameter that declares `name` of type `ty` as the thread's lane in its wave,
    /// or `None` when the dialect has no such builtin.
    fn lane_position(&self, _ty: &str, _name: &str) -> Option<String> {
        None
    }
    /// The type of a `bytes`-wide unsigned integer that is updated atomically, or `None` when the
    /// dialect has none.
    fn atomic_type(&self, _bytes: u8) -> Option<String> {
        None
    }
    /// The expression reading the atomic `target` with no ordering beyond the barriers around it.
    fn atomic_load(&self, _target: &str) -> Option<String> {
        None
    }
    /// The statement writing `value` to the atomic `target`, with its terminator.
    fn atomic_store(&self, _target: &str, _value: &str) -> Option<String> {
        None
    }
    /// The statement adding `value` to the atomic `target`, with its terminator.
    fn atomic_add(&self, _target: &str, _value: &str) -> Option<String> {
        None
    }
    /// `value` summed (under `op`) across the lanes of the wave below this one, as one expression
    /// each lane holds, or `None` when the dialect spells no such builtin for `op`.
    fn lane_prefix(&self, _op: ScalarOp, _value: &str) -> Option<String> {
        None
    }
    /// A compile-time constant `name` of type `ty` set to `value`, with its terminator.
    fn constant_expression(&self, _ty: &str, _name: &str, _value: &str) -> Option<String> {
        None
    }
}
