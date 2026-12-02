//! WebGPU Shading Language spelling of the backend-neutral render steps.
//!
//! Teaching pointer: [`crate::render::Dialect`] is the trait; this spells tokens only. Which steps
//! a layout takes is `crate::render::{load, store, unpack}`. WGSL has one 32-bit float and 32-bit
//! integers, so the type names are derived from the word width rather than spelled, and every row
//! of another width has no spelling here.

use alloc::borrow::Cow;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_numeric::DType;
use proxima_tensor::{ComposedBody, ReduceInit, ScalarOp};

use crate::lowering::Codec;
use crate::render::{Dialect, HARDWARE_COUNT, HardwareScalar, Intrinsic, accumulator_row};
use crate::wgsl::{
    kernel_signature, push_bindings, push_body_steps, push_epilogue_body_steps, push_gather_fetch,
    push_packed_physical_offset, read_cast, wgsl_operand_read, write_cast,
};

pub(crate) fn scalar_op_expr(op: ScalarOp, args: &[&str]) -> String {
    match op {
        ScalarOp::Identity => (*args.first().unwrap_or(&"0.0")).into(),
        ScalarOp::Add => format!("({} + {})", args[0], args[1]),
        ScalarOp::Subtract => format!("({} - {})", args[0], args[1]),
        ScalarOp::Multiply => format!("({} * {})", args[0], args[1]),
        ScalarOp::Divide => format!("({} / {})", args[0], args[1]),
        ScalarOp::Maximum => format!("max({}, {})", args[0], args[1]),
        ScalarOp::Minimum => format!("min({}, {})", args[0], args[1]),
        ScalarOp::Negate => format!("(-{})", args[0]),
        ScalarOp::Reciprocal => format!("(1.0 / {})", args[0]),
        ScalarOp::Exponential => format!("exp({})", args[0]),
        ScalarOp::Logarithm => format!("log({})", args[0]),
        ScalarOp::SquareRoot => format!("sqrt({})", args[0]),
        ScalarOp::Tanh => format!("tanh({})", args[0]),
        ScalarOp::Erf => format!("proxima_erf({})", args[0]),
        ScalarOp::Greater => format!("select(0.0, 1.0, {} > {})", args[0], args[1]),
        ScalarOp::Equal => format!("select(0.0, 1.0, abs({} - {}) == 0.0)", args[0], args[1]),
        ScalarOp::Select => format!("select({}, {}, {} != 0.0)", args[2], args[1], args[0]),
    }
}

/// The subgroup builtin that combines one lane's accumulator across the subgroup. Add is a
/// shuffle tree in `lane_combine` so its float order matches the CUDA lowering.
fn subgroup_combine_fn(op: ScalarOp) -> Option<&'static str> {
    match op {
        ScalarOp::Multiply => Some("subgroupMul"),
        ScalarOp::Maximum => Some("subgroupMax"),
        ScalarOp::Minimum => Some("subgroupMin"),
        ScalarOp::Add
        | ScalarOp::Identity
        | ScalarOp::Subtract
        | ScalarOp::Divide
        | ScalarOp::Negate
        | ScalarOp::Reciprocal
        | ScalarOp::Exponential
        | ScalarOp::Logarithm
        | ScalarOp::SquareRoot
        | ScalarOp::Tanh
        | ScalarOp::Erf
        | ScalarOp::Greater
        | ScalarOp::Equal
        | ScalarOp::Select => None,
    }
}

/// The width in bits of the one float and the integers WGSL computes in.
pub(crate) const WORD_BITS: u8 = 32;

/// The row of the hardware table WGSL computes in: the first, the one `WORD_BITS` wide.
const WORD: HardwareScalar = HardwareScalar::row(0);

fn derived(prefix: &str, bits: u32) -> Cow<'static, str> {
    Cow::Owned(format!("{prefix}{bits}"))
}

fn integer(prefix: &str, bytes: u8) -> Option<Cow<'static, str>> {
    let bits = u32::from(bytes) * u8::BITS;
    (bits == u32::from(WORD_BITS)).then(|| derived(prefix, bits))
}

/// The rows WGSL spells, indexed like `HARDWARE`: `None` has no spelling, `Some(false)` is always
/// spelled, `Some(true)` is spelled only when the adapter enables the narrow-float extension.
const SCALAR_SPELLINGS: [Option<bool>; HARDWARE_COUNT] = [Some(false), None, Some(true), None];

/// The WGSL dialect; `narrow_float` is whether the adapter enables the narrow-float extension.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Wgsl {
    narrow_float: bool,
}

impl Wgsl {
    /// The dialect of an adapter that does (`true`) or does not enable the narrow-float extension.
    #[must_use]
    pub const fn with_narrow_float(narrow_float: bool) -> Self {
        Self { narrow_float }
    }
}

impl Dialect for Wgsl {
    fn scalar(&self, scalar: HardwareScalar) -> Option<Cow<'static, str>> {
        let gated = SCALAR_SPELLINGS[scalar.index()]?;
        (self.narrow_float || !gated).then(|| derived("f", u32::from(scalar.layout().width())))
    }

    fn spellable(&self, scalar: HardwareScalar) -> bool {
        SCALAR_SPELLINGS[scalar.index()].is_some()
    }

    fn word(&self) -> HardwareScalar {
        WORD
    }

    fn literal(&self, _scalar: HardwareScalar, digits: &str) -> String {
        String::from(digits)
    }

    fn unsigned(&self, bytes: u8) -> Option<Cow<'static, str>> {
        integer("u", bytes)
    }

    fn signed(&self, bytes: u8) -> Option<Cow<'static, str>> {
        integer("i", bytes)
    }

    fn unsigned_suffix(&self) -> &'static str {
        "u"
    }

    fn cast(&self, ty: &str, value: &str) -> String {
        format!("{ty}({value})")
    }

    fn to_bits(&self, row: HardwareScalar, value: &str) -> Option<String> {
        let word = self.unsigned(row.bytes())?;
        Some(format!("bitcast<{word}>({value})"))
    }

    fn to_scalar(&self, row: HardwareScalar, code: &str) -> Option<String> {
        let scalar = self.scalar(row)?;
        Some(format!("bitcast<{scalar}>({code})"))
    }

    fn intrinsic(&self, op: Intrinsic, args: &[&str]) -> String {
        let name = match op {
            Intrinsic::LeadingZeros => "countLeadingZeros",
            Intrinsic::RoundEven => "round",
            Intrinsic::Clamp => "clamp",
            Intrinsic::Min => "min",
            Intrinsic::Abs => "abs",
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
            "dot(vec{width}<{name}>({}), vec{width}<{name}>({}))",
            left.join(", "),
            right.join(", ")
        ))
    }

    fn function(&self, returns: &str, name: &str, parameters: &str) -> String {
        format!("fn {name}({parameters}) -> {returns}")
    }

    fn parameter(&self, ty: &str, name: &str) -> String {
        format!("{name}: {ty}")
    }

    fn byte_buffer(&self, _name: &str) -> Option<String> {
        None
    }

    fn byte_at(&self, buffer: &str, index: &str) -> String {
        let word_bytes = u32::from(WORD_BITS) / u8::BITS;
        let mask = (1u32 << u8::BITS) - 1;
        let suffix = self.unsigned_suffix();
        format!(
            "(({buffer}[({index}) / {word_bytes}{suffix}] >> ((({index}) % {word_bytes}{suffix}) * {}{suffix})) & {mask:#x}{suffix})",
            u8::BITS
        )
    }

    fn load(&self, buffer: &str, byte_index: &str, bytes: u8) -> Option<String> {
        let word_bytes = u32::from(WORD_BITS) / u8::BITS;
        (u32::from(bytes) == word_bytes).then(|| {
            let suffix = self.unsigned_suffix();
            format!("{buffer}[({byte_index}) / {word_bytes}{suffix}]")
        })
    }

    fn declare(&self, ty: &str, name: &str, value: &str) -> String {
        format!("let {name}: {ty} = {value};")
    }

    fn select(&self, condition: &str, then: &str, otherwise: &str) -> String {
        format!("select({otherwise}, {then}, {condition})")
    }

    fn branch(&self, condition: &str) -> String {
        format!("if ({condition}) {{")
    }

    fn table(&self, element: &str, name: &str, entries: &[String]) -> String {
        let count = entries.len();
        format!(
            "var<private> {name}: array<{element}, {count}> = array<{element}, {count}>({});",
            entries.join(", ")
        )
    }

    fn index(&self) -> Option<Cow<'static, str>> {
        self.signed(WORD_BITS / u8::BITS as u8)
    }

    fn array(&self, ty: &str, name: &str, dims: &[usize]) -> Option<String> {
        Some(format!("{name}: {},", Self::nested(ty, dims)))
    }

    fn local_array(&self, ty: &str, name: &str, dims: &[usize]) -> Option<String> {
        Some(format!("var {name}: {};", Self::nested(ty, dims)))
    }

    fn variable(&self, ty: &str, name: &str, value: &str) -> String {
        format!("var {name}: {ty} = {value};")
    }

    fn divide_assign(&self, target: &str, divisor: &str) -> String {
        format!("{target} = {target} / {divisor}")
    }

    fn non_finite_literal(&self, nan: bool, negative: bool) -> String {
        let bits = match (nan, negative) {
            (true, _) => "0x7fc00000u",
            (false, true) => "0xff800000u",
            (false, false) => "0x7f800000u",
        };
        self.to_scalar(WORD, bits).unwrap_or_default()
    }

    fn fill_value(&self, _element_type: &str, literal: &str) -> String {
        String::from(literal)
    }

    fn uniforms(&self, fields: &[String]) -> Option<String> {
        let body = fields
            .iter()
            .map(|field| format!("    {field}\n"))
            .collect::<String>();
        Some(format!("struct Uniforms {{\n{body}}};\n\n"))
    }

    fn packed_row_fields(&self, quantized: &[Option<Codec>], operand_count: usize) -> Vec<String> {
        let Some(index) = self
            .index()
            .filter(|_| quantized.iter().any(Option::is_some))
        else {
            return Vec::new();
        };
        ["packed_row_count", "packed_contraction_width"]
            .into_iter()
            .filter_map(|name| self.array(&index, name, &[operand_count]))
            .collect()
    }

    fn packed_buffer_element(&self) -> Option<Cow<'static, str>> {
        self.unsigned(self.word().bytes())
    }

    fn kernel_entry(
        &self,
        entry: &str,
        _element_type: &str,
        inputs: &[String],
        epilogues: usize,
        gathers: usize,
        _extra_outputs: usize,
    ) -> Option<String> {
        let mut source = String::new();
        push_bindings(&mut source, inputs, epilogues, gathers);
        kernel_signature(&mut source, entry);
        Some(source)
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

    fn operand_setup(
        &self,
        quantized: &[Option<Codec>],
        index: usize,
        _offset: &str,
        indent: &str,
    ) -> Option<String> {
        quantized.get(index).copied().flatten()?;
        let mut source = String::new();
        let _ = push_packed_physical_offset(&mut source, indent, index);
        Some(source)
    }

    fn operand_read(
        &self,
        quantized: &[Option<Codec>],
        index: usize,
        offset: &str,
        element_type: &str,
    ) -> Option<String> {
        let codec = quantized.get(index).copied().flatten();
        Some(match codec {
            None => wgsl_operand_read(index, offset, None),
            Some(_) => read_cast(
                element_type,
                &wgsl_operand_read(index, &format!("{offset}_physical"), codec),
            ),
        })
    }

    fn body_steps(
        &self,
        source: &mut String,
        body: &ComposedBody,
        indent: &str,
        element_type: &str,
    ) -> Option<String> {
        Some(push_body_steps(source, body, indent, element_type))
    }

    fn epilogue_steps(
        &self,
        source: &mut String,
        body: &ComposedBody,
        indent: &str,
        element_type: &str,
    ) -> Option<String> {
        Some(push_epilogue_body_steps(source, body, indent, element_type))
    }

    fn epilogue_read(&self, index: usize, element_type: &str) -> String {
        read_cast(element_type, &format!("epi{index}[epi_off{index}]"))
    }

    fn reduce_store(&self, offset: &str, value: &str, element_type: &str) -> String {
        format!("out[{offset}] = {};", write_cast(element_type, value))
    }

    fn store(&self, value: &str, element_type: &str) -> Option<String> {
        Some(format!(
            "    out[gid] = {};\n",
            write_cast(element_type, value)
        ))
    }

    fn scalar_op(&self, op: ScalarOp, args: &[&str]) -> Option<String> {
        Some(scalar_op_expr(op, args))
    }

    fn fold_init(&self, init: ReduceInit, accumulator: DType) -> Option<String> {
        let row = accumulator_row(self, accumulator)?;
        let infinity = |bits: u64| self.to_scalar(row, &format!("0x{bits:x}u"));
        match init {
            ReduceInit::Zero | ReduceInit::FirstElement => Some(self.literal(row, "0.0")),
            ReduceInit::One => Some(self.literal(row, "1.0")),
            ReduceInit::NegativeInfinity => infinity(row.negative_infinity_bits()),
            ReduceInit::PositiveInfinity => infinity(row.infinity_bits()),
        }
    }

    fn lane_identity(&self, op: ScalarOp, accumulator: DType) -> Option<String> {
        let row = accumulator_row(self, accumulator)?;
        let infinity = |bits: u64| self.to_scalar(row, &format!("0x{bits:x}u"));
        match op {
            ScalarOp::Add => Some(self.literal(row, "0.0")),
            ScalarOp::Multiply => Some(self.literal(row, "1.0")),
            ScalarOp::Maximum => infinity(row.negative_infinity_bits()),
            ScalarOp::Minimum => infinity(row.infinity_bits()),
            _ => None,
        }
    }

    fn counted_loop(&self, counter: &str, bound: &str) -> Option<String> {
        let index = self.index()?;
        Some(format!(
            "for (var {counter}: {index} = 0; {counter} < {bound}; {counter} = {counter} + 1) {{"
        ))
    }

    fn strided_loop(
        &self,
        counter: &str,
        bound: &str,
        width: u32,
        _indent: &str,
    ) -> Option<String> {
        let index = self.index()?;
        Some(format!(
            "for (var {counter}: {index} = i32(lane); {counter} < {bound}; {counter} = {counter} + {width}) {{"
        ))
    }

    fn lane_combine(
        &self,
        op: ScalarOp,
        value: &str,
        width: u32,
        element_type: &str,
        indent: &str,
    ) -> Option<String> {
        let mut source = String::new();
        if op == ScalarOp::Add {
            let mut shift = width / 2;
            while shift > 0 {
                source.push_str(&format!(
                    "{indent}let shuffled_{shift}: {element_type} = subgroupShuffleDown({value}, {shift}u);\n"
                ));
                source.push_str(&format!("{indent}{value} = {value} + shuffled_{shift};\n"));
                shift /= 2;
            }
            source.push_str(&format!("{indent}let reduced: {element_type} = {value};\n"));
        } else {
            let combine = subgroup_combine_fn(op)?;
            source.push_str(&format!(
                "{indent}let reduced: {element_type} = {combine}({value});\n"
            ));
        }
        Some(source)
    }

    fn decodes_outermost_axis(&self) -> bool {
        true
    }

    fn fold_read(
        &self,
        quantized: &[Option<Codec>],
        index: usize,
        offset: &str,
        element_type: &str,
    ) -> Option<String> {
        match quantized.get(index).copied().flatten() {
            None => Some(read_cast(
                element_type,
                &wgsl_operand_read(index, offset, None),
            )),
            Some(_) => self.operand_read(quantized, index, offset, element_type),
        }
    }

    fn end(&self) -> Option<String> {
        Some(String::from("}\n"))
    }
}

impl Wgsl {
    fn nested(ty: &str, dims: &[usize]) -> String {
        dims.iter().rev().fold(String::from(ty), |inner, dim| {
            format!("array<{inner}, {dim}>")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subgroup_combine_fn_rejects_a_non_cooperative_reduce_op() {
        assert_eq!(subgroup_combine_fn(ScalarOp::Subtract), None);
        assert_eq!(subgroup_combine_fn(ScalarOp::Add), None);
        assert_eq!(subgroup_combine_fn(ScalarOp::Maximum), Some("subgroupMax"));
    }
}
