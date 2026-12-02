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
use proxima_tensor::{ReduceInit, ScalarOp};

use crate::lowering::Codec;
use crate::render::{self, Dialect, HARDWARE_COUNT, HardwareScalar, Intrinsic, accumulator_row};
use crate::wgsl::{kernel_signature, push_bindings};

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

    /// The scalar every operand, epilogue and output buffer is declared in: the word row.
    fn storage(&self) -> Cow<'static, str> {
        self.scalar(self.word()).unwrap_or_default()
    }

    fn word_signed(&self) -> Cow<'static, str> {
        self.signed(self.word().bytes()).unwrap_or_default()
    }

    fn word_unsigned(&self) -> Cow<'static, str> {
        self.unsigned(self.word().bytes()).unwrap_or_default()
    }

    fn convert(&self, to: &str, from: &str, value: &str) -> String {
        if to == from {
            String::from(value)
        } else {
            self.cast(to, value)
        }
    }

    /// `expr`, read from storage, in `element_type`.
    fn read_storage(&self, element_type: &str, expr: &str) -> String {
        self.convert(element_type, &self.storage(), expr)
    }

    /// `expr`, computed in `element_type`, in storage.
    fn write_storage(&self, element_type: &str, expr: &str) -> String {
        self.convert(&self.storage(), element_type, expr)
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
        self.push_gather_fetch(&mut source, operand, slot, rank, coordinates, offset);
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
        self.push_packed_physical_offset(&mut source, indent, index);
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
            None => self.operand_expression(index, offset, None),
            Some(_) => self.read_storage(
                element_type,
                &self.operand_expression(index, &format!("{offset}_physical"), codec),
            ),
        })
    }

    fn epilogue_read(&self, index: usize, element_type: &str) -> String {
        self.read_storage(element_type, &format!("epi{index}[epi_off{index}]"))
    }

    fn reduce_store(&self, offset: &str, value: &str, element_type: &str) -> String {
        format!(
            "out[{offset}] = {};",
            self.write_storage(element_type, value)
        )
    }

    fn store(&self, value: &str, element_type: &str) -> Option<String> {
        Some(format!(
            "    out[gid] = {};\n",
            self.write_storage(element_type, value)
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
            None => {
                Some(self.read_storage(element_type, &self.operand_expression(index, offset, None)))
            }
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

impl Wgsl {
    /// Records an out-of-range fetched index into `fault[gather_slot]` — the
    /// WGSL counterpart of `crate::msl::dialect::push_gather_fault_check`. `atomicMax`
    /// plays the same role `atomic_fetch_max_explicit` does on the Metal side:
    /// whichever value wins under concurrent invocations is still a genuine
    /// fault, and the driver only needs to know one occurred and at what value.
    fn push_gather_fault_check(
        &self,
        source: &mut String,
        operand_index: usize,
        gather_slot: usize,
        indent: &str,
    ) {
        let fetched = format!("fetched{operand_index}");
        let recorded = self.cast(&self.word_unsigned(), &format!("max({fetched}, 0)"));
        let suffix = self.unsigned_suffix();
        source.push_str(&format!(
            "{indent}if ({fetched} < 0 || {fetched} >= u.gather_extent[{gather_slot}]) {{\n"
        ));
        source.push_str(&format!(
            "{indent}    atomicMax(&fault[{gather_slot}], {recorded} + 1{suffix});\n"
        ));
        source.push_str(&format!("{indent}}}\n"));
    }

    /// Emits the fetch for one gathered operand — the WGSL counterpart of
    /// `crate::msl::dialect::push_gather_fetch`: reads the index, checks and records a
    /// fault, clamps into range regardless (so the read this drives always
    /// lands in bounds), and adds the resulting offset into `offset_var`.
    fn push_gather_fetch(
        &self,
        source: &mut String,
        operand_index: usize,
        gather_slot: usize,
        rank: usize,
        coord_var: &str,
        offset_var: &str,
    ) {
        let signed = self.word_signed();
        let fetched = self.cast(
            &signed,
            &format!("gather_idx{gather_slot}[gather_off{operand_index}]"),
        );
        source.push_str(&format!(
            "    var gather_off{operand_index}: {signed} = u.gather_index_base[{gather_slot}];\n"
        ));
        for dim in 0..rank {
            source.push_str(&format!(
                "    gather_off{operand_index} += {coord_var}[{dim}] * u.gather_index_strides[{gather_slot}][{dim}];\n"
            ));
        }
        source.push_str(&format!(
            "    var fetched{operand_index}: {signed} = {fetched};\n"
        ));
        self.push_gather_fault_check(source, operand_index, gather_slot, "    ");
        source.push_str(&format!(
            "    fetched{operand_index} = max(0, min(fetched{operand_index}, u.gather_extent[{gather_slot}] - 1));\n"
        ));
        source.push_str(&format!(
            "    {offset_var} += fetched{operand_index} * u.gather_element_stride[{gather_slot}];\n"
        ));
    }

    /// Emits the runtime physical-offset conversion every packed-operand read
    /// at operand `index` must use instead of the caller's own canonical
    /// `off{index}` — `packed_row_shape`'s own formula, but reading
    /// `u.packed_row_count[index]`/`u.packed_contraction_width[index]` from the
    /// UNIFORM buffer (filled per dispatch by `crate::wgpu_driver::pack_reduce_
    /// uniforms`/`pack_elementwise_uniforms`) rather than baking either value
    /// into the WGSL text — see `packed_row_shape`'s own doc for why: this
    /// keeps the emitted SOURCE identical (and therefore safely shareable
    /// across the pipeline cache) for every node with the same structural
    /// shape, regardless of their differing actual head counts. `(1, 1)` is
    /// the identity pair (`off % 1 == 0`, `off / 1 == off`), so this formula is
    /// unconditionally safe to emit for every packed operand, including one
    /// `packed_row_shape` found nothing to convert for.
    fn push_packed_physical_offset(&self, source: &mut String, indent: &str, index: usize) {
        let signed = self.word_signed();
        source.push_str(&format!(
            "{indent}let off{index}_physical: {signed} = (off{index} % u.packed_row_count[{index}]) * u.packed_contraction_width[{index}] + off{index} / u.packed_row_count[{index}];\n"
        ));
    }

    /// How operand `index` is READ, given the element-offset expression the
    /// caller already computed — the WGSL counterpart of `crate::msl::dialect::operand_read`.
    /// A plain operand is a direct index; a packed operand's element offset
    /// splits into a super-block (`offset / block_elements`, scaled to a byte
    /// offset by `block_bytes`) and a position inside it (`offset % block_elements`);
    /// [`crate::render::read`] writes that split for the accessor
    /// `crate::wgsl::push_packed_accessors` rendered.
    fn operand_expression(&self, index: usize, offset_expr: &str, codec: Option<Codec>) -> String {
        match codec {
            None => format!("in{index}[{offset_expr}]"),
            Some(codec) => render::read(
                &Wgsl::default(),
                &codec,
                &format!("in{index}"),
                &self.cast(&self.word_unsigned(), offset_expr),
                &format!("packed_element_{index}"),
            ),
        }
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

    #[test]
    fn the_widest_row_wgsl_spells_is_its_word_row() {
        let dialect = Wgsl::default();
        assert_eq!(HardwareScalar::widest(&dialect), Some(dialect.word()));
    }
}
