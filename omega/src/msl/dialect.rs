//! Metal Shading Language spelling of the backend-neutral render steps.
//!
//! Teaching pointer: [`crate::render::Dialect`] is the trait; this is its first implementation and
//! spells tokens only. The scalar type names live in `layout_render::SCALAR_SPELLINGS`, beside the
//! hardware types that use them. Which steps a layout takes is `crate::render::{load, store,
//! unpack}`.

use alloc::borrow::Cow;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_numeric::DType;
use proxima_tensor::{BoundOp, BoundOpKind, BoundOperand, ReduceInit, ScalarOp};

use super::FULL_UNROLL;
use super::layout_render::{SCALAR_SPELLINGS, WORD};
use crate::epilogue::operand_aliases;
use crate::lowering::{Codec, reduction_dims};
use crate::render::{self, Dialect, FragmentShape, HardwareScalar, Intrinsic, accumulator_row};

/// The Metal dialect.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Msl;

impl Dialect for Msl {
    fn scalar(&self, scalar: HardwareScalar) -> Option<Cow<'static, str>> {
        SCALAR_SPELLINGS[scalar.index()].map(|(name, _)| Cow::Borrowed(name))
    }

    fn word(&self) -> HardwareScalar {
        WORD
    }

    fn literal(&self, scalar: HardwareScalar, digits: &str) -> String {
        let spelling = SCALAR_SPELLINGS[scalar.index()];
        match spelling {
            Some((_, Some(suffix))) => format!("{digits}{suffix}"),
            Some((name, None)) => format!("({name}){digits}f"),
            None => format!("{digits}f"),
        }
    }

    fn unsigned(&self, bytes: u8) -> Option<Cow<'static, str>> {
        match bytes {
            1 => Some(Cow::Borrowed("uchar")),
            2 => Some(Cow::Borrowed("ushort")),
            4 => Some(Cow::Borrowed("uint")),
            8 => Some(Cow::Borrowed("ulong")),
            _ => None,
        }
    }

    fn signed(&self, bytes: u8) -> Option<Cow<'static, str>> {
        match bytes {
            1 => Some(Cow::Borrowed("char")),
            2 => Some(Cow::Borrowed("short")),
            4 => Some(Cow::Borrowed("int")),
            8 => Some(Cow::Borrowed("long")),
            _ => None,
        }
    }

    fn unsigned_suffix(&self) -> &'static str {
        "u"
    }

    fn cast(&self, ty: &str, value: &str) -> String {
        format!("({ty}){value}")
    }

    fn to_bits(&self, row: HardwareScalar, value: &str) -> Option<String> {
        let word = self.unsigned(row.bytes())?;
        Some(format!("as_type<{word}>({value})"))
    }

    fn to_scalar(&self, row: HardwareScalar, code: &str) -> Option<String> {
        let scalar = self.scalar(row)?;
        Some(format!("as_type<{scalar}>({code})"))
    }

    fn intrinsic(&self, op: Intrinsic, args: &[&str]) -> String {
        let name = match op {
            Intrinsic::LeadingZeros => "clz",
            Intrinsic::RoundEven => "rint",
            Intrinsic::RoundHalfAway => "round",
            Intrinsic::Clamp => "clamp",
            Intrinsic::Min => "min",
            Intrinsic::Abs => "fabs",
            Intrinsic::FloatAbs => "fabs",
            Intrinsic::Fma => "fma",
        };
        format!("{name}({})", args.join(", "))
    }

    fn dot(&self, row: HardwareScalar, left: &[&str], right: &[&str]) -> Option<String> {
        let width = left.len();
        if !(2..=4).contains(&width) || right.len() != width {
            return None;
        }
        let name = self.scalar(row)?;
        Some(format!(
            "dot({name}{width}({}), {name}{width}({}))",
            left.join(", "),
            right.join(", ")
        ))
    }

    fn function(&self, returns: &str, name: &str, parameters: &str) -> String {
        format!("static inline {returns} {name}({parameters})")
    }

    fn parameter(&self, ty: &str, name: &str) -> String {
        format!("{ty} {name}")
    }

    fn byte_buffer(&self, name: &str) -> Option<String> {
        let byte = self.unsigned(1)?;
        Some(format!("device const {byte} *{name}"))
    }

    fn byte_at(&self, buffer: &str, index: &str) -> String {
        format!("{buffer}[{index}]")
    }

    fn load(&self, buffer: &str, byte_index: &str, bytes: u8) -> Option<String> {
        let word = self.unsigned(bytes)?;
        Some(format!(
            "*(device const {word} *)({buffer} + ({byte_index}))"
        ))
    }

    fn declare(&self, ty: &str, name: &str, value: &str) -> String {
        format!("{ty} {name} = {value};")
    }

    fn select(&self, condition: &str, then: &str, otherwise: &str) -> String {
        format!("{condition} ? {then} : {otherwise}")
    }

    fn branch(&self, condition: &str) -> String {
        format!("if ({condition}) {{")
    }

    fn table(&self, element: &str, name: &str, entries: &[String]) -> String {
        format!(
            "constant {element} {name}[{}] = {{ {} }};",
            entries.len(),
            entries.join(", ")
        )
    }

    fn index(&self) -> Option<Cow<'static, str>> {
        self.signed(8)
    }

    fn grid_position(&self, ty: &str, name: &str) -> Option<String> {
        Some(format!("{ty} {name} [[thread_position_in_grid]]"))
    }

    fn group_position(&self, ty: &str, name: &str) -> Option<String> {
        Some(format!("{ty} {name} [[threadgroup_position_in_grid]]"))
    }

    fn local_position(&self, ty: &str, name: &str) -> Option<String> {
        Some(format!("{ty} {name} [[thread_position_in_threadgroup]]"))
    }

    fn array(&self, ty: &str, name: &str, dims: &[usize]) -> Option<String> {
        let extents = dims
            .iter()
            .map(|dim| format!("[{dim}]"))
            .collect::<String>();
        Some(format!("{ty} {name}{extents};"))
    }

    fn uniforms(&self, fields: &[String]) -> Option<String> {
        let body = fields
            .iter()
            .map(|field| format!("    {field}\n"))
            .collect::<String>();
        Some(format!("struct Uniforms {{\n{body}}};\n\n"))
    }

    fn kernel_entry(
        &self,
        entry: &str,
        element_type: &str,
        inputs: &[String],
        epilogues: usize,
        gathers: usize,
        extra_outputs: usize,
        _launch_bounds: Option<u32>,
    ) -> Option<String> {
        Some(kernel_entry_with_bindings(
            inputs,
            epilogues,
            gathers,
            entry,
            element_type,
            extra_outputs,
        ))
    }

    fn guard_return(&self, condition: &str) -> Option<String> {
        Some(format!("if ({condition}) {{ return; }}"))
    }

    fn gather_fetch(
        &self,
        operand: usize,
        slot: usize,
        rank: usize,
        coordinates: &str,
        offset: &str,
    ) -> Option<String> {
        let mut source = String::new();
        push_gather_fetch(&mut source, operand, slot, rank, coordinates, offset);
        Some(source)
    }

    fn operand_read(
        &self,
        quantized: &[Option<Codec>],
        index: usize,
        offset: &str,
        _element_type: &str,
    ) -> Option<String> {
        let codec = quantized.get(index).copied().flatten();
        Some(operand_read(quantized, index, offset, codec))
    }

    fn epilogue_aliases(&self, operands: &[BoundOperand]) -> Vec<usize> {
        operand_aliases(operands)
    }

    fn store(&self, value: &str, _element_type: &str) -> Option<String> {
        Some(format!("    out[gid] = {value};\n"))
    }

    fn end(&self) -> Option<String> {
        Some(String::from("}\n"))
    }

    fn store_extra(
        &self,
        output: usize,
        value: &str,
        _element_type: &str,
        indent: &str,
    ) -> Option<String> {
        Some(format!("{indent}extra_out{output}[gid] = {value};\n"))
    }

    fn as_index(&self, value: &str) -> String {
        format!("(long){value}")
    }

    fn scalar_op(&self, op: ScalarOp, args: &[&str]) -> Option<String> {
        Some(scalar_op_expr(op, args))
    }

    fn lane_combine(
        &self,
        op: ScalarOp,
        value: &str,
        _width: u32,
        element_type: &str,
        indent: &str,
    ) -> Option<String> {
        let combine = simd_combine_fn(op)?;
        Some(format!(
            "{indent}{element_type} reduced = {combine}({value});\n"
        ))
    }

    fn fold_init(&self, init: ReduceInit, accumulator: DType) -> Option<String> {
        let row = accumulator_row(self, accumulator)?;
        let infinity = |sign: &str| {
            let value = format!("{sign}INFINITY");
            match row == self.word() {
                true => Some(value),
                false => Some(self.cast(&self.scalar(row)?, &value)),
            }
        };
        match init {
            ReduceInit::Zero | ReduceInit::FirstElement => Some(self.literal(row, "0.0")),
            ReduceInit::One => Some(self.literal(row, "1.0")),
            ReduceInit::NegativeInfinity => infinity("-"),
            ReduceInit::PositiveInfinity => infinity(""),
        }
    }

    fn counted_loop(&self, counter: &str, bound: &str) -> Option<String> {
        let index = self.index()?;
        Some(format!(
            "for ({index} {counter} = 0; {counter} < {bound}; {counter}++) {{"
        ))
    }

    fn unit_walk_base(
        &self,
        resolved: &BoundOp,
        position: usize,
        gather: Option<usize>,
        (start, step): (&str, &str),
        coordinate: &str,
        indent: &str,
    ) -> Option<String> {
        let BoundOpKind::Reduce { output_axes, .. } = &resolved.kind else {
            return None;
        };
        let reduce_dim = usize::from(*reduction_dims(resolved, output_axes).first()?);
        let rank = resolved.extents.len();
        let mut source = format!(
            "{indent}long stride{position} = u.operand_strides[{position}][{reduce_dim}];\n\
             {indent}long off{position} = u.operand_base[{position}];\n"
        );
        for dim in (0..rank).filter(|dim| *dim != reduce_dim) {
            source.push_str(&format!(
                "{indent}off{position} += {coordinate}[{dim}] * u.operand_strides[{position}][{dim}];\n"
            ));
        }
        if let Some(slot) = gather {
            push_cooperative_gather_fetch(
                &mut source,
                position,
                slot,
                rank,
                coordinate,
                &format!("off{position}"),
            );
        }
        // 32-bit walk is safe: lower proved every operand's reach fits before setting reduce_unit_stride
        source.push_str(&format!(
            "{indent}off{position} += (long){start} * stride{position};\n\
             {indent}int walk{position} = (int)off{position};\n\
             {indent}int advance{position} = (int)(stride{position} * {step});\n"
        ));
        Some(source)
    }

    fn unit_walk_loop(
        &self,
        counter: &str,
        bound: &str,
        start: &str,
        step: &str,
        _indent: &str,
    ) -> Option<String> {
        Some(format!(
            "for (int {counter} = (int){start}; {counter} < (int){bound}; {counter} += {step}) {{"
        ))
    }

    fn unit_walk_cursor(&self, position: usize) -> Option<String> {
        Some(format!("walk{position}"))
    }

    fn unit_walk_advance(&self, position: usize, indent: &str) -> Option<String> {
        Some(format!("{indent}walk{position} += advance{position};\n"))
    }

    fn index_literal(&self, value: u64) -> Option<String> {
        Some(format!("{value}L"))
    }

    fn unroll_directive(&self) -> Option<&'static str> {
        Some(FULL_UNROLL)
    }

    fn divmod_helper(&self) -> Option<String> {
        Some(String::from(RECIPROCAL_DIVMOD_FUNCTION))
    }

    fn fragment_shape(&self) -> Option<FragmentShape> {
        Some(FragmentShape {
            rows: 8,
            columns: 8,
        })
    }

    fn fragment_type(&self, scalar: HardwareScalar) -> Option<String> {
        let shape = self.fragment_shape()?;
        let name = self.scalar(scalar)?;
        Some(format!("simdgroup_{name}{}x{}", shape.rows, shape.columns))
    }

    fn fragment_fill(&self, scalar: &str, value: &str) -> Option<String> {
        let shape = self.fragment_shape()?;
        Some(format!(
            "make_filled_simdgroup_matrix<{scalar}, {}, {}>({value})",
            shape.rows, shape.columns
        ))
    }

    fn fragment_load(
        &self,
        destination: &str,
        source: &str,
        stride: &str,
        transposed: bool,
    ) -> Option<String> {
        self.fragment_shape()?;
        Some(if transposed {
            format!("simdgroup_load({destination}, {source}, {stride}, ulong2(0, 0), true)")
        } else {
            format!("simdgroup_load({destination}, {source}, {stride})")
        })
    }

    fn fragment_mma(&self, accumulator: &str, left: &str, right: &str) -> Option<String> {
        self.fragment_shape()?;
        Some(format!(
            "simdgroup_multiply_accumulate({accumulator}, {left}, {right}, {accumulator})"
        ))
    }

    fn fragment_store(&self, fragment: &str, destination: &str, stride: &str) -> Option<String> {
        self.fragment_shape()?;
        Some(format!(
            "simdgroup_store({fragment}, {destination}, {stride})"
        ))
    }

    fn divmod_statement(
        &self,
        quotient: Option<&str>,
        numerator: &str,
        divisor: &str,
        remainder: &str,
    ) -> Option<String> {
        let call = format!("divmod_reciprocal({numerator}, {divisor}, {remainder})");
        Some(match quotient {
            Some(target) => format!("{target} = {call}"),
            None => format!("(void){call}"),
        })
    }

    fn barrier(&self) -> String {
        String::from("threadgroup_barrier(mem_flags::mem_threadgroup);")
    }

    fn kernel_keyword(&self) -> &'static str {
        "kernel void "
    }

    fn lane_broadcast(&self, dest: &str, value: &str, lane: &str) -> Option<String> {
        Some(format!("{dest} = simd_broadcast({value}, {lane});"))
    }

    fn encode_entry(&self, name: &str, input: &str, storage: &str) -> Option<String> {
        Some(format!("kernel void {name}_kernel(device const {input} *input [[buffer(0)]], device {storage} *output [[buffer(1)]], {}) {{\n", self.grid_position("uint", "gid").unwrap_or_default()))
    }

    fn uniforms_inline(&self, fields: &[String]) -> Option<String> {
        Some(format!("struct Uniforms {{ {} }};\n\n", fields.join(" ")))
    }

    fn buffer_parameter(
        &self,
        constant: bool,
        ty: &str,
        name: &str,
        slot: usize,
    ) -> Option<String> {
        let qualifier = if constant { "device const" } else { "device" };
        Some(format!("{qualifier} {ty}* {name} [[buffer({slot})]]"))
    }

    fn uniforms_parameter(&self, name: &str, slot: usize) -> Option<String> {
        Some(format!("constant Uniforms& {name} [[buffer({slot})]]"))
    }

    fn shared_array(&self, ty: &str, name: &str, dims: &[usize]) -> Option<String> {
        let extents = dims
            .iter()
            .map(|dim| format!("[{dim}]"))
            .collect::<String>();
        Some(format!("threadgroup {ty} {name}{extents};"))
    }

    fn device_barrier(&self) -> Option<String> {
        Some(String::from("threadgroup_barrier(mem_flags::mem_device);"))
    }

    fn lane_reduce(&self, op: ScalarOp, value: &str) -> Option<String> {
        Some(format!("{}({value})", simd_combine_fn(op)?))
    }

    fn for_loop(
        &self,
        ty: &str,
        counter: &str,
        start: &str,
        bound: &str,
        step: &str,
    ) -> Option<String> {
        Some(format!(
            "for ({ty} {counter} = {start}; {counter} < {bound}; {step}) {{"
        ))
    }

    fn discard(&self, name: &str) -> Option<String> {
        Some(format!("(void){name};"))
    }

    fn subgroup_position(&self, ty: &str, name: &str) -> Option<String> {
        Some(format!("{ty} {name} [[simdgroup_index_in_threadgroup]]"))
    }

    fn lane_position(&self, ty: &str, name: &str) -> Option<String> {
        Some(format!("{ty} {name} [[thread_index_in_simdgroup]]"))
    }

    fn atomic_type(&self, bytes: u8) -> Option<String> {
        (bytes == 4).then(|| String::from("atomic_uint"))
    }

    fn atomic_load(&self, target: &str) -> Option<String> {
        Some(format!("atomic_load_explicit(&{target}, memory_order_relaxed)"))
    }

    fn atomic_store(&self, target: &str, value: &str) -> Option<String> {
        Some(format!(
            "atomic_store_explicit(&{target}, {value}, memory_order_relaxed);"
        ))
    }

    fn atomic_add(&self, target: &str, value: &str) -> Option<String> {
        Some(format!(
            "atomic_fetch_add_explicit(&{target}, {value}, memory_order_relaxed);"
        ))
    }

    fn lane_prefix(&self, op: ScalarOp, value: &str) -> Option<String> {
        matches!(op, ScalarOp::Add).then(|| format!("simd_prefix_exclusive_sum({value})"))
    }

    fn constant_expression(&self, ty: &str, name: &str, value: &str) -> Option<String> {
        Some(format!("constexpr {ty} {name} = {value};"))
    }

    fn constant(&self, ty: &str, name: &str, value: &str) -> Option<String> {
        Some(format!("const {ty} {name} = {value};"))
    }
}

/// `n / e` and `n % e` for the grids `lower` plans the reciprocal walk for, without an integer
/// divide: a precise float reciprocal, a truncating multiply, and one signed correction for the
/// estimate landing a unit high or low. Bit-identical to `/` and `%`.
const RECIPROCAL_DIVMOD_FUNCTION: &str =
    "inline uint divmod_reciprocal(uint numerator, uint divisor, thread uint& remainder) {
    float reciprocal = metal::precise::divide(1.0f, (float)divisor);
    int quotient = (int)((float)numerator * reciprocal);
    int residue = (int)numerator - quotient * (int)divisor;
    quotient += int(residue >= (int)divisor) - int(residue < 0);
    remainder = numerator - (uint)quotient * divisor;
    return (uint)quotient;
}

";

/// `op` applied to `args` as one MSL expression; the match is exhaustive over every [`ScalarOp`].
pub(crate) fn scalar_op_expr(op: ScalarOp, args: &[&str]) -> String {
    match op {
        ScalarOp::Identity => (*args.first().unwrap_or(&"0.0f")).into(),
        ScalarOp::Add => format!("({} + {})", args[0], args[1]),
        ScalarOp::Subtract => format!("({} - {})", args[0], args[1]),
        ScalarOp::Multiply => format!("({} * {})", args[0], args[1]),
        ScalarOp::Divide => format!("({} / {})", args[0], args[1]),
        ScalarOp::Maximum => format!("max({}, {})", args[0], args[1]),
        ScalarOp::Minimum => format!("min({}, {})", args[0], args[1]),
        ScalarOp::Negate => format!("(-{})", args[0]),
        ScalarOp::Reciprocal => format!("(1.0f / {})", args[0]),
        ScalarOp::Exponential => format!("exp({})", args[0]),
        ScalarOp::Logarithm => format!("log({})", args[0]),
        ScalarOp::SquareRoot => format!("sqrt({})", args[0]),
        // metal's tanh = (exp(2x)-1)/(exp(2x)+1) overflows to NaN past |x| ~ 45;
        // clamp first since tanh saturates to +-1.0 at f32 precision well inside +-20
        ScalarOp::Tanh => format!("tanh(clamp({}, -20.0f, 20.0f))", args[0]),
        ScalarOp::Erf => format!("proxima_erf({})", args[0]),
        ScalarOp::Floor => format!("floor({})", args[0]),
        ScalarOp::Ceil => format!("ceil({})", args[0]),
        ScalarOp::RoundEven => Msl.intrinsic(Intrinsic::RoundEven, args),
        ScalarOp::Trunc => format!("trunc({})", args[0]),
        ScalarOp::Sin => format!("sin({})", args[0]),
        ScalarOp::Cos => format!("cos({})", args[0]),
        ScalarOp::Tan => format!("tan({})", args[0]),
        ScalarOp::Asin => format!("asin({})", args[0]),
        ScalarOp::Acos => format!("acos({})", args[0]),
        ScalarOp::Atan => format!("atan({})", args[0]),
        ScalarOp::Sinh => format!("sinh({})", args[0]),
        ScalarOp::Cosh => format!("cosh({})", args[0]),
        ScalarOp::Asinh => format!("asinh({})", args[0]),
        ScalarOp::Acosh => format!("acosh({})", args[0]),
        ScalarOp::Atanh => format!("atanh({})", args[0]),
        ScalarOp::Greater => format!("(({} > {}) ? 1.0f : 0.0f)", args[0], args[1]),
        ScalarOp::Equal => format!("(({} == {}) ? 1.0f : 0.0f)", args[0], args[1]),
        ScalarOp::Select => format!("(({} != 0.0f) ? {} : {})", args[0], args[1], args[2]),
        ScalarOp::And => format!("({} & {})", args[0], args[1]),
        ScalarOp::Or => format!("({} | {})", args[0], args[1]),
        ScalarOp::Xor => format!("({} ^ {})", args[0], args[1]),
        ScalarOp::Not => format!("(~{})", args[0]),
        ScalarOp::ShiftLeft => format!(
            "(({1} < sizeof({0}) * 8) ? ({0} << {1}) : 0)",
            args[0], args[1]
        ),
        ScalarOp::ShiftRight => format!(
            "(({1} < sizeof({0}) * 8) ? ({0} >> {1}) : (({0} >> (sizeof({0}) * 8 - 1)) >> 1))",
            args[0], args[1]
        ),
        // the walk appends the destination's spelling as the second argument
        ScalarOp::BitCast => format!("as_type<{}>({})", args[1], args[0]),
    }
}

/// The MSL SIMD-group reduction builtin that combines one lane's private accumulator across the
/// whole group, or `None` for an op that is not [`crate::lowering::is_cooperative_reduce_op`].
/// The non-cooperative arms are enumerated rather than wildcarded, so a new `ScalarOp` variant
/// forces a decision here.
pub(crate) fn simd_combine_fn(op: ScalarOp) -> Option<&'static str> {
    match op {
        ScalarOp::Add => Some("simd_sum"),
        ScalarOp::Multiply => Some("simd_product"),
        ScalarOp::Maximum => Some("simd_max"),
        ScalarOp::Minimum => Some("simd_min"),
        ScalarOp::Identity
        | ScalarOp::Subtract
        | ScalarOp::Divide
        | ScalarOp::Negate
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
        | ScalarOp::Greater
        | ScalarOp::Equal
        | ScalarOp::Select
        | ScalarOp::And
        | ScalarOp::Or
        | ScalarOp::Xor
        | ScalarOp::Not
        | ScalarOp::ShiftLeft
        | ScalarOp::ShiftRight
        | ScalarOp::BitCast => None,
    }
}

/// Emits the out-of-range check for one just-fetched, not-yet-clamped
/// `fetched{operand_index}`: when it falls outside
/// `[0, u.gather_extent[gather_slot])`, records it (plus one, so a slot
/// left at zero unambiguously means "no fault") into that gathered
/// operand's slot of the `fault` buffer via `atomic_fetch_max`. A negative
/// fetched index is reported as `0` (mapped through `max(fetched, 0)`
/// before the `+1`) rather than reinterpreting a negative `long` as a huge
/// `uint` — this crate's sad-path tests only exercise the far-more-common
/// too-large case, so that is the one case whose reported value round-trips
/// exactly. `atomic_fetch_max` (not a plain write) is what makes this safe
/// under concurrent threads without a CAS loop: whichever value "wins" the
/// max is still a genuine fault, and the driver only needs to know that one
/// occurred and at what value to build a `TensorError`.
pub(super) fn push_gather_fault_check(
    source: &mut String,
    operand_index: usize,
    gather_slot: usize,
    indent: &str,
) {
    source.push_str(&format!(
        "{indent}if (fetched{operand_index} < 0 || fetched{operand_index} >= u.gather_extent[{gather_slot}]) {{\n"
    ));
    source.push_str(&format!(
        "{indent}    atomic_fetch_max_explicit(&fault[{gather_slot}], (uint)max(fetched{operand_index}, (long)0) + 1u, memory_order_relaxed);\n"
    ));
    source.push_str(&format!("{indent}}}\n"));
}

/// Emits the fetch for one gathered operand: reads its index from
/// `gather_idx{slot}` at the same coordinate `coord_var` addresses every
/// other buffer with, checks it against `[0, extent)` — recording a fault
/// (see [`push_gather_fault_check`]) since a GPU kernel cannot return a
/// `Result` the way `cpu::evaluate` does — then clamps it into `[0, extent)`
/// regardless, so the read this value drives always lands in bounds even
/// when a fault was just recorded, and adds the resulting offset into
/// `offset_var`.
pub(super) fn push_gather_fetch(
    source: &mut String,
    operand_index: usize,
    gather_slot: usize,
    rank: usize,
    coord_var: &str,
    offset_var: &str,
) {
    source.push_str(&format!(
        "    long gather_off{operand_index} = u.gather_index_base[{gather_slot}];\n"
    ));
    for dim in 0..rank {
        source.push_str(&format!(
            "    gather_off{operand_index} += {coord_var}[{dim}] * u.gather_index_strides[{gather_slot}][{dim}];\n"
        ));
    }
    source.push_str(&format!(
        "    long fetched{operand_index} = (long)gather_idx{gather_slot}[gather_off{operand_index}];\n"
    ));
    push_gather_fault_check(source, operand_index, gather_slot, "    ");
    source.push_str(&format!(
        "    fetched{operand_index} = max((long)0, min(fetched{operand_index}, u.gather_extent[{gather_slot}] - 1));\n"
    ));
    source.push_str(&format!(
        "    {offset_var} += fetched{operand_index} * u.gather_element_stride[{gather_slot}];\n"
    ));
}

pub(super) fn push_cooperative_gather_fetch(
    source: &mut String,
    operand_index: usize,
    gather_slot: usize,
    rank: usize,
    coord_var: &str,
    offset_var: &str,
) {
    source.push_str(&format!(
        "    long gather_off{operand_index} = u.gather_index_base[{gather_slot}];\n"
    ));
    for dim in 0..rank {
        source.push_str(&format!(
            "    gather_off{operand_index} += {coord_var}[{dim}] * u.gather_index_strides[{gather_slot}][{dim}];\n"
        ));
    }
    source.push_str(&format!(
        "    long fetched{operand_index} = (long)gather_idx{gather_slot}[gather_off{operand_index}];\n"
    ));
    source.push_str("    if (lane == 0u) {\n");
    push_gather_fault_check(source, operand_index, gather_slot, "    ");
    source.push_str(&format!(
        "    }}\n    fetched{operand_index} = max((long)0, min(fetched{operand_index}, u.gather_extent[{gather_slot}] - 1));\n"
    ));
    source.push_str(&format!(
        "    fetched{operand_index} = (long)simd_broadcast_first((uint)fetched{operand_index});\n    {offset_var} += fetched{operand_index} * u.gather_element_stride[{gather_slot}];\n"
    ));
}

/// How operand `index` is READ, given the element-offset expression the
/// caller already computed. A float operand is a direct index. A `Q4_K`
/// operand's buffer is PACKED BYTES, so that same element offset splits into
/// a super-block and a position inside it: element `n` lives in super-block
/// `n / 256` at position `n % 256`, and that super-block starts at byte
/// `(n / 256) * 144`. The uniforms stay in elements either way — only the
/// read shape changes, which is the entire point of unpacking at the read
/// instead of materializing a dequantized tensor first.
pub(super) fn operand_read(
    quantized: &[Option<Codec>],
    index: usize,
    offset: &str,
    codec: Option<Codec>,
) -> String {
    match codec {
        None => format!("in{index}[{offset}]"),
        Some(format) => packed_read(quantized, &format, &format!("in{index}"), offset),
    }
}

/// The distinct packed formats of a kernel's operands in first-appearance order: position `k` is
/// the format whose accessor is [`packed_accessor_name`]`(k)`.
pub(super) fn distinct_packed_formats(quantized: &[Option<Codec>]) -> Vec<Codec> {
    let mut distinct: Vec<Codec> = Vec::new();
    for format in quantized.iter().flatten() {
        if !distinct.contains(format) {
            distinct.push(*format);
        }
    }
    distinct
}

pub(super) fn packed_accessor_name(position: usize) -> String {
    format!("packed_element_{position}")
}

/// Reads element `offset` of the packed tensor in `buffer` through the accessor
/// [`super::signature_tokens_prelude::render_packed_accessors`] rendered for `format`, split by
/// [`render::read`] and never by hand.
pub(super) fn packed_read(
    quantized: &[Option<Codec>],
    format: &Codec,
    buffer: &str,
    offset: &str,
) -> String {
    let position = distinct_packed_formats(quantized)
        .iter()
        .position(|candidate| candidate == format)
        .unwrap_or(0);
    render::read(
        &Msl,
        format,
        buffer,
        offset,
        &packed_accessor_name(position),
    )
}

pub(super) const STAGE_SCALAR_PARAMETERS: &str = "    uint stage_tid [[thread_position_in_threadgroup]],\n    uint stage_threads [[threads_per_threadgroup]]";

pub(super) fn push_signature_tail(source: &mut String, threadgroup_threads: bool) {
    source.push_str(&format!("    {}", Msl.grid_position("uint", "gid").unwrap_or_default()));
    if threadgroup_threads {
        source.push_str(",\n");
        source.push_str(STAGE_SCALAR_PARAMETERS);
    }
    source.push_str(")\n{\n");
}

/// The kernel head through the declaration of `gid`, with operand `index` bound as a
/// `device const bindings[index]*` buffer: the entry the shared elementwise body asks the dialect for.
pub(super) fn kernel_entry_with_bindings(
    bindings: &[String],
    epilogue_operand_count: usize,
    gather_count: usize,
    entry: &str,
    element_type: &str,
    extra_outputs: usize,
) -> String {
    let mut source = String::new();
    push_signature_bindings(
        &mut source,
        bindings,
        epilogue_operand_count,
        gather_count,
        entry,
        element_type,
        extra_outputs,
    );
    push_signature_tail(&mut source, false);
    source
}

pub(super) fn push_signature_bindings(
    source: &mut String,
    bindings: &[String],
    epilogue_operand_count: usize,
    gather_count: usize,
    entry: &str,
    element_type: &str,
    extra_outputs: usize,
) {
    let operand_count = bindings.len();
    source.push_str(&format!("kernel void {entry}(\n"));
    for (index, binding_type) in bindings.iter().enumerate() {
        source.push_str(&format!(
            "    device const {binding_type}* in{index} [[buffer({index})]],\n"
        ));
    }
    // A [`BoundOpKind::Reduce::epilogue_operands`] entry is always a plain,
    // un-gathered, un-packed `element_type` buffer -- the same restriction
    // `cpu::apply_reduce_epilogue` already enforces (`operand_read` there has
    // no codec branch) -- so each gets one flat device buffer, positioned
    // right after the fold's own operands and before anything gather adds.
    for index in 0..epilogue_operand_count {
        source.push_str(&format!(
            "    device const {element_type}* epi{index} [[buffer({})]],\n",
            operand_count + index
        ));
    }
    let base = operand_count + epilogue_operand_count;
    // a gather's fetched index is always carried as an exact-integer value of the word row,
    // independent of the op's own element type -- see this crate's doc for `gather_idx` and
    // `cpu::reject_non_float32`'s own note on indices being the one deliberate non-dtype exception.
    let index_element = Msl.scalar(Msl.word()).unwrap_or_default();
    for slot in 0..gather_count {
        source.push_str(&format!(
            "    device const {index_element}* gather_idx{slot} [[buffer({})]],\n",
            base + slot
        ));
    }
    source.push_str(&format!(
        "    device {element_type}* out [[buffer({})]],\n",
        base + gather_count
    ));
    source.push_str(&format!(
        "    constant Uniforms& u [[buffer({})]],\n",
        base + gather_count + 1
    ));
    if gather_count > 0 {
        source.push_str(&format!(
            "    device atomic_uint* fault [[buffer({})]],\n",
            base + gather_count + 2
        ));
    }
    let extra_base = base + gather_count + 2 + usize::from(gather_count > 0);
    for index in 0..extra_outputs {
        source.push_str(&format!(
            "    device {element_type}* extra_out{index} [[buffer({})]],\n",
            extra_base + index
        ));
    }
}

#[cfg(test)]
mod bitwise_tests {
    use super::*;

    #[test]
    fn msl_uniforms_inline_spells_the_one_line_struct() {
        let fields = [
            String::from("long total_elements;"),
            String::from("long cached_key_rows;"),
        ];
        assert_eq!(
            Msl.uniforms_inline(&fields).as_deref(),
            Some("struct Uniforms { long total_elements; long cached_key_rows; };\n\n")
        );
    }

    #[test]
    fn msl_buffer_parameter_spells_a_device_buffer_at_a_slot() {
        let element = Msl.scalar(Msl.word()).expect("msl spells its word row");
        assert_eq!(
            Msl.buffer_parameter(true, &element, "cached_scores", 0)
                .as_deref(),
            Some(format!("device const {element}* cached_scores [[buffer(0)]]").as_str())
        );
        assert_eq!(
            Msl.buffer_parameter(false, &element, "out", 3).as_deref(),
            Some(format!("device {element}* out [[buffer(3)]]").as_str())
        );
    }

    #[test]
    fn msl_uniforms_parameter_spells_the_constant_struct_reference() {
        assert_eq!(
            Msl.uniforms_parameter("u", 4).as_deref(),
            Some("constant Uniforms& u [[buffer(4)]]")
        );
    }

    #[test]
    fn msl_shared_array_spells_a_threadgroup_array_or_scalar() {
        let element = Msl.scalar(Msl.word()).expect("msl spells its word row");
        assert_eq!(
            Msl.shared_array(&element, "partials0", &[4]).as_deref(),
            Some(format!("threadgroup {element} partials0[4];").as_str())
        );
        assert_eq!(
            Msl.shared_array(&element, "reduced0_shared", &[])
                .as_deref(),
            Some(format!("threadgroup {element} reduced0_shared;").as_str())
        );
    }

    #[test]
    fn msl_device_barrier_orders_device_memory() {
        assert_eq!(
            Msl.device_barrier().as_deref(),
            Some("threadgroup_barrier(mem_flags::mem_device);")
        );
    }

    #[test]
    fn msl_lane_reduce_spells_the_simd_builtin_and_declines_a_non_cooperative_op() {
        assert_eq!(
            Msl.lane_reduce(ScalarOp::Maximum, "accumulator0")
                .as_deref(),
            Some("simd_max(accumulator0)")
        );
        assert_eq!(
            Msl.lane_reduce(ScalarOp::Add, "accumulator1").as_deref(),
            Some("simd_sum(accumulator1)")
        );
        assert_eq!(Msl.lane_reduce(ScalarOp::Subtract, "accumulator1"), None);
    }

    #[test]
    fn msl_for_loop_spells_a_counted_loop_head() {
        assert_eq!(
            Msl.for_loop("long", "key", "(long)local", "512", "key += 128")
                .as_deref(),
            Some("for (long key = (long)local; key < 512; key += 128) {")
        );
    }

    #[test]
    fn msl_discard_marks_a_name_used() {
        assert_eq!(Msl.discard("u").as_deref(), Some("(void)u;"));
    }

    #[test]
    fn msl_grid_position_spells_the_thread_position_in_grid_parameter() {
        assert_eq!(
            Msl.grid_position("uint", "gid").as_deref(),
            Some("uint gid [[thread_position_in_grid]]")
        );
    }

    #[test]
    fn a_left_shift_past_the_width_is_clamped_to_zero_in_the_text() {
        let source = scalar_op_expr(ScalarOp::ShiftLeft, &["a", "b"]);

        assert_eq!(source, "((b < sizeof(a) * 8) ? (a << b) : 0)");
    }

    #[test]
    fn a_right_shift_past_the_width_is_clamped_to_the_sign_fill_in_the_text() {
        let source = scalar_op_expr(ScalarOp::ShiftRight, &["a", "b"]);

        assert_eq!(
            source,
            "((b < sizeof(a) * 8) ? (a >> b) : ((a >> (sizeof(a) * 8 - 1)) >> 1))"
        );
    }

    #[test]
    fn the_float_intrinsics_spell_round_and_fabs_on_metal() {
        assert_eq!(
            Msl.intrinsic(Intrinsic::RoundHalfAway, &["x * d_inv"]),
            "round(x * d_inv)"
        );
        assert_eq!(Msl.intrinsic(Intrinsic::FloatAbs, &["x"]), "fabs(x)");
    }

    #[test]
    fn a_bitcast_step_reinterprets_to_the_type_the_walk_declares_it_as() {
        let body = proxima_tensor::ComposedBody::leaf(ScalarOp::BitCast);
        let mut source = String::new();

        crate::render::body_steps(&Msl, &mut source, &body, "", "int")
            .expect("msl spells a bitcast");

        assert_eq!(source, "int step0 = as_type<int>(scratch[0]);\n");
    }
}
