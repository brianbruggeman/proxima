//! CUDA C (and HIP C++) spelling of the backend-neutral render steps.
//!
//! Teaching pointer: [`crate::render::Dialect`] is the trait; this spells tokens only. Which steps
//! a layout takes is `crate::render::{load, store, unpack}`. The widest float's name comes from
//! the one hardware table (`crate::msl::layout_render::SCALAR_SPELLINGS`), the bfloat name from
//! [`Target::bfloat_type`] and the 64-bit integer from `card_c_integer` over [`Target::word`]; one
//! dialect serves CUDA and HIP because only that name differs.

use alloc::borrow::Cow;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_numeric::DType;
use proxima_tensor::{BoundOp, BoundOpKind, Layout, ReduceInit, ScalarOp};

use crate::cuda::card_c_integer;
use crate::cuda::target::Target;
use crate::lowering::{Codec, packed_reduction_in_order};
use crate::msl::dialect::Msl;
use crate::msl::layout_render::SCALAR_SPELLINGS;
use crate::render::{Dialect, HardwareScalar, Intrinsic, accumulator_row, read};

/// The type of CUDA's 16-bit float, which both card-C languages spell the same.
const HALF_TYPE: &str = "__half";

pub(crate) fn scalar_op_expr(op: ScalarOp, args: &[&str]) -> String {
    match op {
        ScalarOp::Identity => (*args.first().unwrap_or(&"0.0f")).into(),
        ScalarOp::Add => format!("({} + {})", args[0], args[1]),
        ScalarOp::Subtract => format!("({} - {})", args[0], args[1]),
        ScalarOp::Multiply => format!("({} * {})", args[0], args[1]),
        ScalarOp::Divide => format!("({} / {})", args[0], args[1]),
        ScalarOp::Maximum => format!("fmaxf({}, {})", args[0], args[1]),
        ScalarOp::Minimum => format!("fminf({}, {})", args[0], args[1]),
        ScalarOp::Negate => format!("(-{})", args[0]),
        ScalarOp::Reciprocal => format!("(1.0f / {})", args[0]),
        ScalarOp::Exponential => format!("expf({})", args[0]),
        ScalarOp::Logarithm => format!("logf({})", args[0]),
        ScalarOp::SquareRoot => format!("sqrtf({})", args[0]),
        ScalarOp::Tanh => format!("tanhf({})", args[0]),
        ScalarOp::Erf => format!("proxima_erf({})", args[0]),
        ScalarOp::Floor => format!("floorf({})", args[0]),
        ScalarOp::Ceil => format!("ceilf({})", args[0]),
        ScalarOp::RoundEven => Cuda {
            target: Target::CUDA,
        }
        .intrinsic(Intrinsic::RoundEven, args),
        ScalarOp::Trunc => format!("truncf({})", args[0]),
        ScalarOp::Sin => format!("sinf({})", args[0]),
        ScalarOp::Cos => format!("cosf({})", args[0]),
        ScalarOp::Tan => format!("tanf({})", args[0]),
        ScalarOp::Asin => format!("asinf({})", args[0]),
        ScalarOp::Acos => format!("acosf({})", args[0]),
        ScalarOp::Atan => format!("atanf({})", args[0]),
        ScalarOp::Sinh => format!("sinhf({})", args[0]),
        ScalarOp::Cosh => format!("coshf({})", args[0]),
        ScalarOp::Asinh => format!("asinhf({})", args[0]),
        ScalarOp::Acosh => format!("acoshf({})", args[0]),
        ScalarOp::Atanh => format!("atanhf({})", args[0]),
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
        ScalarOp::BitCast => format!("__builtin_bit_cast({}, {})", args[1], args[0]),
    }
}

/// `(init expression, seeded-from-the-start)`. The infinity values use CUDA's bit-cast
/// builtin rather than relying on an `INFINITY` macro in NVRTC headers.
pub(crate) fn fold_init_tokens(init: ReduceInit) -> (&'static str, &'static str) {
    match init {
        ReduceInit::Zero => ("0.0f", "true"),
        ReduceInit::One => ("1.0f", "true"),
        ReduceInit::NegativeInfinity => ("-__int_as_float(0x7f800000)", "true"),
        ReduceInit::PositiveInfinity => ("__int_as_float(0x7f800000)", "true"),
        ReduceInit::FirstElement => ("0.0f", "false"),
    }
}

pub(crate) fn shuffle_combine(op: ScalarOp, accumulator: &str, shuffled: &str) -> Option<String> {
    match op {
        ScalarOp::Add => Some(format!("{accumulator} + {shuffled}")),
        ScalarOp::Multiply => Some(format!("{accumulator} * {shuffled}")),
        ScalarOp::Maximum => Some(format!("fmaxf({accumulator}, {shuffled})")),
        ScalarOp::Minimum => Some(format!("fminf({accumulator}, {shuffled})")),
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

/// What a hardware row is to the card: the widest float, the 16-bit float with the widest float's
/// exponent range (bfloat), or the narrower-exponent 16-bit float.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Wide,
    Brain,
    Half,
}

/// The CUDA / HIP dialect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cuda {
    pub target: Target,
}

impl Cuda {
    fn class(row: HardwareScalar) -> Option<Class> {
        SCALAR_SPELLINGS[row.index()]?;
        let wide = Msl.word();
        if row == wide {
            Some(Class::Wide)
        } else if row.layout().exponent_bits == wide.layout().exponent_bits {
            Some(Class::Brain)
        } else {
            Some(Class::Half)
        }
    }

    /// The type name of `row`, borrowed for the life of the program.
    #[must_use]
    pub fn token(&self, row: HardwareScalar) -> Option<&'static str> {
        match Self::class(row)? {
            Class::Wide => SCALAR_SPELLINGS[row.index()].map(|(name, _)| name),
            Class::Brain => Some(self.target.bfloat_type),
            Class::Half => Some(HALF_TYPE),
        }
    }
}

impl Dialect for Cuda {
    fn scalar(&self, scalar: HardwareScalar) -> Option<Cow<'static, str>> {
        self.token(scalar).map(Cow::Borrowed)
    }

    fn word(&self) -> HardwareScalar {
        Msl.word()
    }

    fn literal(&self, scalar: HardwareScalar, digits: &str) -> String {
        match (Self::class(scalar), self.token(scalar)) {
            (Some(Class::Wide), _) => {
                let suffix = SCALAR_SPELLINGS[scalar.index()].and_then(|(_, suffix)| suffix);
                format!("{digits}{}", suffix.unwrap_or("f"))
            }
            (_, Some(name)) => format!("({name}){digits}f"),
            (_, None) => format!("{digits}f"),
        }
    }

    fn unsigned(&self, bytes: u8) -> Option<Cow<'static, str>> {
        match bytes {
            1 => Some(Cow::Borrowed("unsigned char")),
            2 => Some(Cow::Borrowed("unsigned short")),
            4 => Some(Cow::Borrowed("unsigned int")),
            8 => Some(Cow::Borrowed("unsigned long long")),
            _ => None,
        }
    }

    fn signed(&self, bytes: u8) -> Option<Cow<'static, str>> {
        match bytes {
            1 => Some(Cow::Borrowed("signed char")),
            2 => Some(Cow::Borrowed("short")),
            4 => Some(Cow::Borrowed("int")),
            _ => self
                .target
                .word_layout()
                .filter(|layout| u32::from(layout.width()) == u32::from(bytes) * u8::BITS)
                .as_ref()
                .and_then(card_c_integer)
                .map(Cow::Borrowed),
        }
    }

    fn unsigned_suffix(&self) -> &'static str {
        "u"
    }

    fn cast(&self, ty: &str, value: &str) -> String {
        format!("({ty}){value}")
    }

    fn to_bits(&self, row: HardwareScalar, value: &str) -> Option<String> {
        let name = match Self::class(row)? {
            Class::Wide => "__float_as_uint",
            Class::Half => "__half_as_ushort",
            Class::Brain => "__bfloat16_as_ushort",
        };
        Some(format!("{name}({value})"))
    }

    fn to_scalar(&self, row: HardwareScalar, code: &str) -> Option<String> {
        let name = match Self::class(row)? {
            Class::Wide => "__uint_as_float",
            Class::Half => "__ushort_as_half",
            Class::Brain => "__ushort_as_bfloat16",
        };
        Some(format!("{name}({code})"))
    }

    fn intrinsic(&self, op: Intrinsic, args: &[&str]) -> String {
        if let (Intrinsic::Clamp, [value, low, high]) = (op, args) {
            return format!("min(max({value}, {low}), {high})");
        }
        let name = match op {
            Intrinsic::LeadingZeros => "__clz",
            Intrinsic::RoundEven => "rint",
            Intrinsic::RoundHalfAway => "roundf",
            Intrinsic::Clamp => "clamp",
            Intrinsic::Min => "min",
            Intrinsic::Abs => "fabs",
            Intrinsic::FloatAbs => "fabsf",
            Intrinsic::Fma => "fma",
        };
        format!("{name}({})", args.join(", "))
    }

    fn dot(&self, _row: HardwareScalar, _left: &[&str], _right: &[&str]) -> Option<String> {
        None
    }

    fn function(&self, returns: &str, name: &str, parameters: &str) -> String {
        format!("__device__ __forceinline__ {returns} {name}({parameters})")
    }

    fn parameter(&self, ty: &str, name: &str) -> String {
        format!("{ty} {name}")
    }

    fn byte_buffer(&self, name: &str) -> Option<String> {
        let byte = self.unsigned(1)?;
        Some(format!("const {byte} *{name}"))
    }

    fn byte_at(&self, buffer: &str, index: &str) -> String {
        format!("{buffer}[{index}]")
    }

    fn load(&self, buffer: &str, byte_index: &str, bytes: u8) -> Option<String> {
        let word = self.unsigned(bytes)?;
        Some(format!("*(const {word} *)({buffer} + ({byte_index}))"))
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
            "__device__ const {element} {name}[{}] = {{ {} }};",
            entries.len(),
            entries.join(", ")
        )
    }

    fn pointer_parameter(&self, constant: bool, ty: &str, name: &str) -> Option<String> {
        let qualifier = if constant { "const " } else { "" };
        Some(format!("{qualifier}{ty} *{name}"))
    }

    fn lane_xor(&self, value: &str, offset: &str) -> Option<String> {
        Some(format!(
            "__shfl_xor_sync({}, {value}, {offset})",
            self.target.lane_mask()
        ))
    }

    fn halving_loop(&self, counter: &str, start: u32, body: &str) -> Option<String> {
        Some(format!(
            "for (int {counter} = {start}; {counter} > 0; {counter} >>= 1) {{ {body} }}"
        ))
    }

    fn constant(&self, ty: &str, name: &str, value: &str) -> Option<String> {
        Some(format!("const {ty} {name} = {value};"))
    }

    fn byte_pointer(
        &self,
        name: &str,
        base: &str,
        offset: &str,
        reinterpret: bool,
    ) -> Option<String> {
        let cast = if reinterpret { "(unsigned char *)" } else { "" };
        Some(format!("unsigned char *{name} = {cast}{base} + {offset};"))
    }

    fn round_to(&self, row: HardwareScalar, value: &str) -> Option<String> {
        match Self::class(row)? {
            Class::Wide => Some(String::from(value)),
            Class::Brain => Some(format!("__float2bfloat16({value})")),
            Class::Half => Some(format!("__float2half({value})")),
        }
    }

    fn preamble(&self, _rows: &[HardwareScalar]) -> Option<String> {
        Some(format!(
            "#include <{}>\n{}",
            self.target.fp16_header,
            self.target.lane_mask_define()
        ))
    }

    fn thread_index(&self) -> Option<String> {
        Some(String::from(
            "(long long)blockIdx.x * blockDim.x + threadIdx.x",
        ))
    }

    fn index(&self) -> Option<Cow<'static, str>> {
        self.signed(8)
    }

    fn array(&self, ty: &str, name: &str, dims: &[usize]) -> Option<String> {
        let extents = dims
            .iter()
            .map(|dim| format!("[{dim}]"))
            .collect::<String>();
        Some(format!("{ty} {name}{extents};"))
    }

    fn float_literal(&self, digits: &str) -> String {
        format!("{digits}f")
    }

    fn non_finite_literal(&self, nan: bool, negative: bool) -> String {
        match (nan, negative) {
            (true, _) => String::from("NAN"),
            (false, true) => String::from("-__int_as_float(0x7f800000)"),
            (false, false) => String::from("__int_as_float(0x7f800000)"),
        }
    }

    fn uniforms(&self, fields: &[String]) -> Option<String> {
        if let [field] = fields {
            return Some(format!("struct Uniforms {{ {field} }};\n\n"));
        }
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
        _extra_outputs: usize,
        launch_bounds: Option<u32>,
    ) -> Option<String> {
        let mut source = String::new();
        push_kernel_entry(
            self.target,
            &mut source,
            inputs,
            epilogues,
            gathers,
            entry,
            element_type,
            launch_bounds,
        );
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

    fn operand_read(
        &self,
        quantized: &[Option<Codec>],
        index: usize,
        offset: &str,
        _element_type: &str,
    ) -> Option<String> {
        Some(operand_read(self.target, quantized, index, offset))
    }

    fn store(&self, value: &str, _element_type: &str) -> Option<String> {
        Some(format!("    out[gid] = {value};\n"))
    }

    fn scalar_op(&self, op: ScalarOp, args: &[&str]) -> Option<String> {
        Some(scalar_op_expr(op, args))
    }

    fn fold_init(&self, init: ReduceInit, accumulator: DType) -> Option<String> {
        let row = accumulator_row(self, accumulator)?;
        let infinity = |sign: &str, bits: u64| {
            let value = format!("{sign}__int_as_float(0x{bits:x})");
            match row == self.word() {
                true => Some(value),
                false => Some(self.cast(self.token(row)?, &value)),
            }
        };
        match init {
            ReduceInit::Zero | ReduceInit::FirstElement => Some(self.literal(row, "0.0")),
            ReduceInit::One => Some(self.literal(row, "1.0")),
            ReduceInit::NegativeInfinity => infinity("-", row.infinity_bits()),
            ReduceInit::PositiveInfinity => infinity("", row.infinity_bits()),
        }
    }

    fn counted_loop(&self, counter: &str, bound: &str) -> Option<String> {
        let index = self.index()?;
        Some(format!(
            "for ({index} {counter} = 0; {counter} < {bound}; {counter}++) {{"
        ))
    }

    fn strided_loop(&self, counter: &str, bound: &str, width: u32, indent: &str) -> Option<String> {
        let index = self.index()?;
        Some(format!(
            "#pragma unroll 8\n{indent}for ({index} {counter} = ({index})lane; {counter} < {bound}; {counter} += {width}) {{"
        ))
    }

    fn unit_walk_base(
        &self,
        resolved: &BoundOp,
        position: usize,
        gather: Option<usize>,
        _walk: (&str, &str),
        coordinate: &str,
        indent: &str,
    ) -> Option<String> {
        let BoundOpKind::Reduce { output_axes, .. } = &resolved.kind else {
            return None;
        };
        if gather.is_some() {
            return None;
        }
        let mut source =
            format!("{indent}long long off_base{position} = u.operand_base[{position}];\n");
        for dim in output_axes {
            source.push_str(&format!(
                "{indent}off_base{position} += {coordinate}[{dim}] * u.operand_strides[{position}][{dim}];\n"
            ));
        }
        Some(source)
    }

    fn unit_walk_loop(
        &self,
        counter: &str,
        bound: &str,
        start: &str,
        step: &str,
        indent: &str,
    ) -> Option<String> {
        Some(format!(
            "#pragma unroll 8\n{indent}for (unsigned int {counter} = {start}; {counter} < (unsigned int){bound}; {counter} += {step}) {{"
        ))
    }

    fn unit_walk_offset(
        &self,
        counter: &str,
        position: usize,
        reduce_dim: u16,
        offset: &str,
        indent: &str,
    ) -> Option<String> {
        Some(format!(
            "{indent}long long {offset} = off_base{position} + (long long){counter} * u.operand_strides[{position}][{reduce_dim}];\n"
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
        let mask = self.target.lane_mask();
        let combine = shuffle_combine(op, value, "shuffled")?;
        Some(format!(
            "{indent}#pragma unroll\n\
             {indent}for (int shift = {}; shift > 0; shift >>= 1) {{\n\
             {indent}    {element_type} shuffled = __shfl_down_sync({mask}, {value}, shift);\n\
             {indent}    {value} = {combine};\n\
             {indent}}}\n",
            width / 2
        ))
    }

    fn hoisted_gather_base(&self, index: usize, offset: &str, indent: &str) -> Option<String> {
        Some(format!("{indent}{offset} += gather_base{index};\n"))
    }

    fn decodes_outermost_axis(&self) -> bool {
        true
    }

    fn fold_offset(
        &self,
        resolved: &BoundOp,
        quantized: &[Option<Codec>],
        index: usize,
        output_axes: &[u16],
        indent: &str,
    ) -> Option<String> {
        quantized.get(index).copied().flatten()?;
        let (_, layout, _, _) = resolved.operands().get(index)?;
        let mut source = String::new();
        push_packed_matmul_offset(&mut source, index, layout, output_axes, resolved, indent);
        Some(source)
    }

    fn end(&self) -> Option<String> {
        Some(String::from("}\n"))
    }

    fn barrier(&self) -> String {
        String::from("__syncthreads();")
    }

    fn kernel_keyword(&self) -> &'static str {
        "__global__ void "
    }

    fn function_lead(&self) -> Option<&'static str> {
        Some("__device__")
    }

    fn lane_broadcast(&self, dest: &str, value: &str, lane: &str) -> Option<String> {
        Some(format!(
            "{dest} = __shfl_sync({}, {value}, {lane});",
            self.target.lane_mask()
        ))
    }

    fn encode_entry(&self, name: &str, input: &str, storage: &str) -> Option<String> {
        Some(format!(
            "extern \"C\" __global__ void {name}_kernel(const {input} *input, {storage} *output, unsigned int threads) {{\n    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;\n    if (gid >= threads) return;\n"
        ))
    }
}

/// The kernel head from `extern "C"` through `gid`, each input buffer `in{index}` declared in
/// `binding_types[index]`.
#[allow(clippy::too_many_arguments)] // one context per argument; a bundle would be a type that only relocates them
pub(crate) fn push_kernel_entry<Spelled: AsRef<str>>(
    target: Target,
    source: &mut String,
    binding_types: &[Spelled],
    epilogue_operand_count: usize,
    gather_count: usize,
    entry: &str,
    element_type: &str,
    launch_bounds: Option<u32>,
) {
    let bounds = launch_bounds
        .map(|bound| format!("__launch_bounds__({bound}) "))
        .unwrap_or_default();
    source.push_str(&format!("extern \"C\" __global__ void {bounds}{entry}(\n"));
    for (index, binding_type) in binding_types.iter().enumerate() {
        let binding_type = binding_type.as_ref();
        source.push_str(&format!(
            "    const {binding_type}* __restrict__ in{index},\n"
        ));
    }
    // A [`proxima_tensor::BoundOpKind::Reduce::epilogue_operands`] entry is
    // always a plain, un-gathered, un-packed `element_type` buffer -- the
    // same restriction `crate::msl::kernel_signature`'s own `epi{index}`
    // params carry -- so each gets one flat `__restrict__` pointer,
    // positioned right after the fold's own operands and before anything
    // gather adds.
    for index in 0..epilogue_operand_count {
        source.push_str(&format!(
            "    const {element_type}* __restrict__ epi{index},\n"
        ));
    }
    let cuda = Cuda { target };
    let index_element = cuda.scalar(cuda.word()).unwrap_or_default();
    for slot in 0..gather_count {
        source.push_str(&format!(
            "    const {index_element}* __restrict__ gather_idx{slot},\n"
        ));
    }
    source.push_str(&format!("    {element_type}* __restrict__ out,\n"));
    source.push_str("    const Uniforms* __restrict__ u_ptr");
    if gather_count > 0 {
        source.push_str(",\n    unsigned int* __restrict__ fault\n");
    } else {
        source.push('\n');
    }
    source.push_str(") {\n");
    source.push_str("    const Uniforms u = *u_ptr;\n");
    source.push_str(&target.entry_wave_guard());
    if launch_bounds.is_none() {
        source.push_str("    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;\n");
    }
}

/// Emits the out-of-range check for one just-fetched, not-yet-clamped
/// `fetched{operand_index}`: when it falls outside
/// `[0, u.gather_extent[gather_slot])`, sets that gathered operand's `fault`
/// flag via `atomicExch`. The nonzero payload records the offending signed
/// index (the driver decodes the bits after synchronization), which is
/// required to distinguish malformed index data from a uniform-layout bug.
/// Multiple concurrent faults are diagnostic-only: any one recorded index is
/// sufficient to prove the bounds violation, while the zero sentinel means
/// no lane reported a fault.
pub(crate) fn push_gather_fault_check(
    source: &mut String,
    operand_index: usize,
    gather_slot: usize,
    indent: &str,
) {
    source.push_str(&format!(
        "{indent}if (fetched{operand_index} < 0 || fetched{operand_index} >= u.gather_extent[{gather_slot}]) {{\n"
    ));
    source.push_str(&format!(
        "{indent}    atomicExch(&fault[{gather_slot}], (unsigned int)fetched{operand_index});\n"
    ));
    source.push_str(&format!("{indent}}}\n"));
}

fn push_gather_fetch(
    source: &mut String,
    operand_index: usize,
    gather_slot: usize,
    rank: usize,
    coord_var: &str,
    offset_var: &str,
) {
    source.push_str(&format!(
        "    long long gather_off{operand_index} = u.gather_index_base[{gather_slot}];\n"
    ));
    for dim in 0..rank {
        source.push_str(&format!(
            "    gather_off{operand_index} += {coord_var}[{dim}] * u.gather_index_strides[{gather_slot}][{dim}];\n"
        ));
    }
    source.push_str(&format!(
        "    long long fetched{operand_index} = (long long)gather_idx{gather_slot}[gather_off{operand_index}];\n"
    ));
    push_gather_fault_check(source, operand_index, gather_slot, "    ");
    source.push_str(&format!(
        "    fetched{operand_index} = max((long long)0, min(fetched{operand_index}, u.gather_extent[{gather_slot}] - 1));\n"
    ));
    source.push_str(&format!(
        "    {offset_var} += fetched{operand_index} * u.gather_element_stride[{gather_slot}];\n"
    ));
}

/// Emit the packed weight address used by the CPU quantized-matmul lowering.
/// A quantized reduce's weight operand is a contiguous row-major `[rows, k]`
/// slab even when its logical graph layout is a transposed/interleaved view.
/// Using the logical layout offset directly would turn a stride such as
/// `[0, 64, 1, 128]` into a packed address and read only every fourth Q8_0
/// block. The CPU path first flattens the varying output axes into a row;
/// CUDA must use the same physical contract.
pub(crate) fn push_packed_matmul_offset(
    source: &mut String,
    index: usize,
    layout: &Layout,
    output_axes: &[u16],
    resolved: &BoundOp,
    indent: &str,
) {
    source.push_str(&format!("{indent}long long packed_row{index} = 0;\n"));
    for axis in output_axes {
        let axis_usize = *axis as usize;
        if layout.stride(*axis) != 0 {
            source.push_str(&format!(
                "{indent}packed_row{index} = packed_row{index} * {} + full_coord[{axis_usize}];\n",
                resolved.extents[axis_usize]
            ));
        }
    }
    source.push_str(&format!(
        "{indent}long long off{index} = u.operand_base[{index}] + packed_row{index} * u.reduction_total + {};\n",
        packed_reduction_term(index, layout, output_axes, resolved)
    ));
}

/// The packed row's in-row element offset. A weight whose reduction axes nest in the
/// iteration order reads the flat reduction index `r`; one whose checkpoint nests them
/// differently (`ssm_out`'s head axes) reads through its native strides, which
/// `correct_packed_matmul_layouts` derived from the declared layout.
fn packed_reduction_term(
    index: usize,
    layout: &Layout,
    output_axes: &[u16],
    resolved: &BoundOp,
) -> String {
    if packed_reduction_in_order(layout, output_axes, resolved) {
        return String::from("r");
    }
    packed_reduction_axes(layout, output_axes, resolved)
        .iter()
        .map(|axis| format!("full_coord[{axis}] * u.operand_strides[{index}][{axis}]"))
        .collect::<Vec<String>>()
        .join(" + ")
}

fn packed_reduction_axes(layout: &Layout, output_axes: &[u16], resolved: &BoundOp) -> Vec<usize> {
    (0..resolved.extents.len())
        .filter(|axis| !output_axes.contains(&(*axis as u16)) && layout.stride(*axis as u16) != 0)
        .collect()
}

/// The distinct packed formats of one kernel in first-appearance order: the position of a format
/// here is the `k` of its `packed_element_{k}` accessor, so no accessor name carries a format name.
pub(crate) fn distinct_packed_formats(quantized: &[Option<Codec>]) -> Vec<Codec> {
    let mut formats: Vec<Codec> = Vec::new();
    for format in quantized.iter().flatten() {
        if !formats.contains(format) {
            formats.push(*format);
        }
    }
    formats
}

fn packed_position(quantized: &[Option<Codec>], format: &Codec) -> usize {
    distinct_packed_formats(quantized)
        .iter()
        .position(|candidate| candidate == format)
        .unwrap_or_default()
}

pub(crate) fn packed_accessor_name(quantized: &[Option<Codec>], format: &Codec) -> String {
    format!("packed_element_{}", packed_position(quantized, format))
}

pub(crate) fn packed_run_name(quantized: &[Option<Codec>], format: &Codec) -> String {
    format!("packed_run_{}", packed_position(quantized, format))
}

/// How operand `index` is READ, given the element-offset expression the
/// caller already computed — the CUDA counterpart of
/// `crate::msl::operand_read`, same per-element-only scope (no row-blocked
/// header amortization; see the module doc). A packed operand is read through
/// [`crate::render::read`] over the accessor [`crate::render::element`] rendered
/// in [`crate::cuda::preamble`]; no format is named here.
pub(crate) fn operand_read(
    target: Target,
    quantized: &[Option<Codec>],
    index: usize,
    offset: &str,
) -> String {
    match quantized.get(index).copied().flatten() {
        None => format!("in{index}[{offset}]"),
        Some(format) => read(
            &Cuda { target },
            &format,
            &format!("in{index}"),
            offset,
            &packed_accessor_name(quantized, &format),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn a_bitcast_step_reinterprets_to_the_type_the_walk_declares_it_as() {
        let body = proxima_tensor::ComposedBody::leaf(ScalarOp::BitCast);
        let dialect = Cuda {
            target: Target::CUDA,
        };
        let mut source = String::new();

        crate::render::body_steps(&dialect, &mut source, &body, "", "int")
            .expect("cuda spells a bitcast");

        assert_eq!(source, "int step0 = __builtin_bit_cast(int, scratch[0]);\n");
    }

    #[test]
    fn equal_emits_an_ieee_comparison_so_equal_infinities_match() {
        let source = scalar_op_expr(ScalarOp::Equal, &["a", "b"]);

        assert_eq!(source, "((a == b) ? 1.0f : 0.0f)");
    }

    #[test]
    fn the_block_quantize_tokens_spell_the_cuda_text() {
        let dialect = Cuda {
            target: Target::CUDA,
        };
        let word_type = dialect
            .scalar(dialect.word())
            .expect("cuda spells its word row");

        assert_eq!(
            dialect.pointer_parameter(true, &word_type, "in"),
            Some(format!("const {word_type} *in"))
        );
        assert_eq!(
            dialect.pointer_parameter(false, &word_type, "out"),
            Some(format!("{word_type} *out"))
        );
        assert_eq!(
            dialect.lane_xor("amax", "offset"),
            Some(String::from(
                "__shfl_xor_sync(PROXIMA_ALL_LANES, amax, offset)"
            ))
        );
        assert_eq!(
            dialect.halving_loop("offset", 16, "amax = fmaxf(amax, shuffled);"),
            Some(String::from(
                "for (int offset = 16; offset > 0; offset >>= 1) { amax = fmaxf(amax, shuffled); }"
            ))
        );
        assert_eq!(
            dialect.constant("long long", "run", "group % 1"),
            Some(String::from("const long long run = group % 1;"))
        );
        assert_eq!(
            dialect.byte_pointer("bytes", "out", "(group / 1) * 36", true),
            Some(String::from(
                "unsigned char *bytes = (unsigned char *)out + (group / 1) * 36;"
            ))
        );
        assert_eq!(
            dialect.byte_pointer("header", "bytes", "0 + run * 0", false),
            Some(String::from(
                "unsigned char *header = bytes + 0 + run * 0;"
            ))
        );
        assert_eq!(
            dialect.thread_index(),
            Some(String::from(
                "(long long)blockIdx.x * blockDim.x + threadIdx.x"
            ))
        );
        assert_eq!(
            dialect.intrinsic(Intrinsic::RoundHalfAway, &["x * d_inv"]),
            "roundf(x * d_inv)"
        );
        assert_eq!(
            dialect.intrinsic(Intrinsic::FloatAbs, &["x"]),
            "fabsf(x)"
        );
    }

    #[test]
    fn round_to_spells_each_cuda_row_and_refuses_the_rest() {
        let dialect = Cuda {
            target: Target::CUDA,
        };
        let half = HardwareScalar::all(&dialect)
            .find(|row| dialect.token(*row) == Some(HALF_TYPE))
            .expect("cuda spells the narrow-exponent row");
        let brain = HardwareScalar::all(&dialect)
            .find(|row| dialect.token(*row) == Some(dialect.target.bfloat_type))
            .expect("cuda spells the wide-exponent row");

        assert_eq!(
            dialect.round_to(half, "d"),
            Some(String::from("__float2half(d)"))
        );
        assert_eq!(
            dialect.round_to(brain, "d"),
            Some(String::from("__float2bfloat16(d)"))
        );
        assert_eq!(
            dialect.round_to(dialect.word(), "d"),
            Some(String::from("d"))
        );
    }

    #[test]
    fn preamble_spells_the_include_and_lane_mask_define_of_each_target() {
        let cuda = Cuda {
            target: Target::CUDA,
        };
        let hip32 = Cuda {
            target: Target::hip_wave(32),
        };

        assert_eq!(
            cuda.preamble(&[cuda.word()]),
            Some(String::from(
                "#include <cuda_fp16.h>\n#define PROXIMA_ALL_LANES 0xffffffffu\n"
            ))
        );
        assert_eq!(
            hip32.preamble(&[hip32.word()]),
            Some(String::from(
                "#include <hip/hip_fp16.h>\n\
                 #if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32\n\
                 #error \"omega HIP text built for 32-lane waves\"\n\
                 #endif\n\
                 #define PROXIMA_ALL_LANES 0xffffffffull\n"
            ))
        );
    }

    #[test]
    fn kernel_entry_with_launch_bounds_spells_them_and_stops_before_gid() {
        let dialect = Cuda {
            target: Target::CUDA,
        };
        let word_type = dialect
            .scalar(dialect.word())
            .expect("cuda spells its word row");
        let inputs = vec![word_type.clone().into_owned()];

        let plain = dialect
            .kernel_entry("entry", &word_type, &inputs, 0, 0, 0, None)
            .expect("cuda spells a kernel entry");
        assert!(plain.contains("extern \"C\" __global__ void entry(\n"));
        assert!(plain.contains(
            "    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;\n"
        ));
        assert!(!plain.contains("__launch_bounds__"));

        let bounded = dialect
            .kernel_entry("entry", &word_type, &inputs, 0, 0, 0, Some(256))
            .expect("cuda spells a bounded kernel entry");
        assert!(bounded.contains("extern \"C\" __global__ void __launch_bounds__(256) entry(\n"));
        assert!(!bounded.contains("gid"));
        assert!(bounded.ends_with("    const Uniforms u = *u_ptr;\n"));
    }

    #[test]
    fn the_maximum_lane_identity_is_the_negative_infinity_fold_start_in_every_row() {
        let dialect = Cuda {
            target: Target::CUDA,
        };
        let mut checked = 0;
        for row in HardwareScalar::all(&dialect) {
            let accumulator = DType::Layout(row.layout());
            assert_eq!(
                dialect.lane_identity(ScalarOp::Maximum, accumulator),
                dialect.fold_init(ReduceInit::NegativeInfinity, accumulator)
            );
            checked += 1;
        }
        assert!(checked > 0, "the dialect spells at least one row");
    }
}
