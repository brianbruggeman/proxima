//! The one block-quantize kernel every backend spells.
//!
//! Teaching pointer: one warp quantizes each group of the dense source into the layout's run,
//! the scale and codes placed by the layout's run geometry. A [`Dialect`](super::Dialect) only
//! spells the tokens (`docs/omega/08-the-ir.md`, section 6).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use proxima_numeric::ScaleArithmetic;
use proxima_numeric::block_layout::BlockLayout;
use proxima_tensor::{ACTIVATION_GROUP_ELEMENTS, ACTIVATION_REACH, BoundOp, BoundOpKind, ScalarOp};

use super::dialect::{Dialect, Intrinsic};
use super::hardware::HardwareScalar;
use super::refusal::Refusal;

fn rounded_code<D: Dialect>(dialect: &D, code_type: &str, value: &str) -> String {
    dialect.cast(
        code_type,
        &dialect.intrinsic(Intrinsic::RoundHalfAway, &[value]),
    )
}

fn scale_and_code<D: Dialect>(
    dialect: &D,
    arithmetic: ScaleArithmetic,
    reach: i32,
    word_row: HardwareScalar,
    word_type: &str,
    code_type: &str,
) -> String {
    let zero = dialect.literal(word_row, "0.0");
    let one = dialect.literal(word_row, "1.0");
    let reach_literal = dialect.literal(word_row, &format!("{reach}.0"));
    let declare = |name: &str, value: &str| {
        format!("    {}\n", dialect.declare(word_type, name, value))
    };
    let declare_code = |value: &str| format!("    {}\n", dialect.declare(code_type, "q", value));
    match arithmetic {
        ScaleArithmetic::InverseOfScale => {
            let d_inv = dialect.select(
                &format!("d == {zero}"),
                &zero,
                &format!("{one} / d"),
            );
            let code = rounded_code(dialect, code_type, "x * d_inv");
            format!(
                "{}{}{}",
                declare("d", &format!("amax / {reach_literal}")),
                declare("d_inv", &d_inv),
                declare_code(&code),
            )
        }
        ScaleArithmetic::Quotient => {
            let rounded = rounded_code(dialect, code_type, "x / d");
            let code = dialect.select(&format!("amax == {zero}"), "0", &rounded);
            format!(
                "{}{}",
                declare("d", &format!("amax / {reach_literal}")),
                declare_code(&code),
            )
        }
        ScaleArithmetic::ReciprocalMultiply => {
            let code_value = rounded_code(dialect, code_type, "x * d_inv");
            let code = dialect.select(&format!("amax == {zero}"), "0", &code_value);
            format!(
                "{}{}{}",
                declare("d_inv", &format!("{reach_literal} / amax")),
                declare("d", &format!("{one} / d_inv")),
                declare_code(&code),
            )
        }
    }
}

/// The device function one warp runs on one group of `layout`: absmax scale, codes under
/// `arithmetic`, and the scaled code sum beside the scale, at the group's run offsets.
///
/// # Errors
/// [`Refusal::NoSpelling`] naming the first token the dialect does not spell.
pub fn quantize_device<D: Dialect>(
    dialect: &D,
    layout: &BlockLayout,
    arithmetic: ScaleArithmetic,
) -> Result<String, Refusal> {
    let word_row = dialect.word();
    let word_type = dialect.scalar(word_row).ok_or(Refusal::NoWideScalar)?;
    let index_type = dialect
        .index()
        .ok_or(Refusal::NoSpelling("index"))?;
    let code_type = dialect
        .signed(4)
        .ok_or(Refusal::NoIntegerOfWidth { bytes: 4 })?;
    let short_type = dialect
        .unsigned(2)
        .ok_or(Refusal::NoIntegerOfWidth { bytes: 2 })?;
    let byte_type = dialect
        .unsigned(1)
        .ok_or(Refusal::NoIntegerOfWidth { bytes: 1 })?;
    let signed_byte_type = dialect
        .signed(1)
        .ok_or(Refusal::NoIntegerOfWidth { bytes: 1 })?;
    let lane_type = dialect
        .unsigned(4)
        .ok_or(Refusal::NoIntegerOfWidth { bytes: 4 })?;
    let scale_row = HardwareScalar::of(dialect, &layout.scale.layout)
        .ok_or(Refusal::NoSpelling("scalar"))?;
    let reach = layout
        .encode_rule()
        .map_or(ACTIVATION_REACH, |rule| rule.divisor);
    let runs = layout.runs();
    let (scale_base, scale_stride) = (
        layout.run_scale_byte(0),
        layout.run_scale_byte(runs.min(2) - 1) - layout.run_scale_byte(0),
    );
    let (code_base, code_stride) = (
        layout.run_code_byte(0),
        layout.run_code_byte(runs.min(2) - 1) - layout.run_code_byte(0),
    );
    let halving_start = u32::try_from(ACTIVATION_GROUP_ELEMENTS / 2)
        .map_err(|_| Refusal::NoSpelling("halving_loop"))?;
    let parameters = [
        dialect
            .pointer_parameter(true, &word_type, "in")
            .ok_or(Refusal::NoSpelling("pointer_parameter"))?,
        dialect
            .pointer_parameter(false, &word_type, "out")
            .ok_or(Refusal::NoSpelling("pointer_parameter"))?,
        dialect.parameter(&index_type, "group"),
        dialect.parameter(&lane_type, "lane"),
        dialect.parameter("bool", "live"),
    ]
    .join(", ");
    let mut source = format!(
        "{} {{\n",
        dialect.function("void", "omega_q8_1_quantize_block", &parameters)
    );
    let indent = "    ";
    source.push_str(&format!(
        "{indent}{}\n",
        dialect.declare(
            &word_type,
            "x",
            &format!("in[group * {ACTIVATION_GROUP_ELEMENTS} + lane]"),
        )
    ));
    source.push_str(&format!(
        "{indent}{}\n",
        dialect.declare(
            &word_type,
            "amax",
            &dialect.intrinsic(Intrinsic::FloatAbs, &["x"]),
        )
    ));
    let amax_shuffled = dialect
        .lane_xor("amax", "offset")
        .ok_or(Refusal::NoSpelling("lane_xor"))?;
    let amax_combined = dialect
        .scalar_op(ScalarOp::Maximum, &["amax", &amax_shuffled])
        .ok_or(Refusal::NoSpelling("scalar_op"))?;
    let amax_loop = dialect
        .halving_loop("offset", halving_start, &format!("amax = {amax_combined};"))
        .ok_or(Refusal::NoSpelling("halving_loop"))?;
    source.push_str(&format!("{indent}{amax_loop}\n"));
    source.push_str(&scale_and_code(
        dialect,
        arithmetic,
        reach,
        word_row,
        &word_type,
        &code_type,
    ));
    source.push_str(&format!(
        "{indent}{}\n",
        dialect.declare(&code_type, "qsum", "q")
    ));
    let qsum_shuffled = dialect
        .lane_xor("qsum", "offset")
        .ok_or(Refusal::NoSpelling("lane_xor"))?;
    let qsum_loop = dialect
        .halving_loop(
            "offset",
            halving_start,
            &format!("qsum += {qsum_shuffled};"),
        )
        .ok_or(Refusal::NoSpelling("halving_loop"))?;
    source.push_str(&format!("{indent}{qsum_loop}\n"));
    let guard = dialect
        .guard_return("!live")
        .ok_or(Refusal::NoSpelling("guard_return"))?;
    source.push_str(&format!("{indent}{guard}\n"));
    let bytes_pointer = dialect
        .byte_pointer(
            "bytes",
            "out",
            &format!("(group / {runs}) * {}", layout.block_bytes),
            true,
        )
        .ok_or(Refusal::NoSpelling("byte_pointer"))?;
    source.push_str(&format!("{indent}{bytes_pointer}\n"));
    let run_constant = dialect
        .constant(&index_type, "run", &format!("group % {runs}"))
        .ok_or(Refusal::NoSpelling("constant"))?;
    source.push_str(&format!("{indent}{run_constant}\n"));
    let header_pointer = dialect
        .byte_pointer(
            "header",
            "bytes",
            &format!("{scale_base} + run * {scale_stride}"),
            false,
        )
        .ok_or(Refusal::NoSpelling("byte_pointer"))?;
    source.push_str(&format!("{indent}{header_pointer}\n"));
    source.push_str(&format!("{indent}{}\n", dialect.branch("lane == 0")));
    let inner_indent = "        ";
    let d_rounded = dialect
        .round_to(scale_row, "d")
        .ok_or(Refusal::NoSpelling("round_to"))?;
    let d_bits = dialect
        .to_bits(scale_row, &d_rounded)
        .ok_or(Refusal::NoSpelling("to_bits"))?;
    source.push_str(&format!(
        "{inner_indent}{}\n",
        dialect.declare(&short_type, "d_bits", &d_bits)
    ));
    let scaled_sum = format!("d * {}", dialect.cast(&word_type, "qsum"));
    let s_rounded = dialect
        .round_to(scale_row, &scaled_sum)
        .ok_or(Refusal::NoSpelling("round_to"))?;
    let s_bits = dialect
        .to_bits(scale_row, &s_rounded)
        .ok_or(Refusal::NoSpelling("to_bits"))?;
    source.push_str(&format!(
        "{inner_indent}{}\n",
        dialect.declare(&short_type, "s_bits", &s_bits)
    ));
    let byte_mask = format!("0xff{}", dialect.unsigned_suffix());
    let header_stores = [
        format!(
            "header[0] = {};",
            dialect.cast(&byte_type, &format!("(d_bits & {byte_mask})"))
        ),
        format!(
            "header[1] = {};",
            dialect.cast(&byte_type, "(d_bits >> 8)")
        ),
        format!(
            "header[2] = {};",
            dialect.cast(&byte_type, &format!("(s_bits & {byte_mask})"))
        ),
        format!(
            "header[3] = {};",
            dialect.cast(&byte_type, "(s_bits >> 8)")
        ),
    ];
    for header_store in &header_stores {
        source.push_str(&format!("{inner_indent}{header_store}\n"));
    }
    source.push_str(&format!("{indent}}}\n"));
    let code_store = format!(
        "bytes[{code_base} + run * {code_stride} + lane] = {};",
        dialect.cast(&byte_type, &dialect.cast(&signed_byte_type, "q"))
    );
    source.push_str(&format!("{indent}{code_store}\n"));
    source.push_str("}\n");
    Ok(source)
}

/// The block-quantize kernel of `resolved` under the name `entry`, in `dialect`: the preamble,
/// the device function, the uniforms, and the entry launch-bounded at the lowered width.
///
/// # Errors
/// [`Refusal::NotABlockQuantize`] for any other op, [`Refusal::BlockQuantizeRefused`] when
/// `lower` refused the schedule, else [`Refusal::NoSpelling`] naming the first token the
/// dialect does not spell.
pub fn block_quantize<D: Dialect>(
    dialect: &D,
    resolved: &BoundOp,
    entry: &str,
) -> Result<String, Refusal> {
    let BoundOpKind::BlockQuantize {
        layout, arithmetic, ..
    } = &resolved.kind
    else {
        return Err(Refusal::NotABlockQuantize);
    };
    if let Some(kind) = resolved.quantize_refusal {
        return Err(Refusal::BlockQuantizeRefused(kind));
    }
    let width = resolved
        .quantize_block_width
        .ok_or(Refusal::BlockQuantizeRefused("block_quantize_not_lowered"))?;
    let word_row = dialect.word();
    let word_type = dialect.scalar(word_row).ok_or(Refusal::NoWideScalar)?;
    let index_type = dialect
        .index()
        .ok_or(Refusal::NoSpelling("index"))?;
    let lane_type = dialect
        .unsigned(4)
        .ok_or(Refusal::NoIntegerOfWidth { bytes: 4 })?;
    let preamble = dialect
        .preamble(&[word_row])
        .ok_or(Refusal::NoSpelling("preamble"))?;
    let device = quantize_device(dialect, layout, *arithmetic)?;
    let uniforms = dialect
        .uniforms(&[format!("{index_type} groups;")])
        .ok_or(Refusal::NoSpelling("uniforms"))?;
    let inputs: Vec<String> = vec![String::from(word_type.as_ref())];
    let kernel_head = dialect
        .kernel_entry(entry, &word_type, &inputs, 0, 0, 0, Some(width))
        .ok_or(Refusal::NoSpelling("kernel_entry"))?;
    let thread_index = dialect
        .thread_index()
        .ok_or(Refusal::NoSpelling("thread_index"))?;
    let gid_line = dialect.constant(&index_type, "gid", &thread_index);
    let group_line = dialect.constant(
        &index_type,
        "group",
        &format!("gid / {ACTIVATION_GROUP_ELEMENTS}"),
    );
    let lane_mask = ACTIVATION_GROUP_ELEMENTS - 1;
    let lane_value = dialect.cast(&lane_type, &format!("(gid & {lane_mask})"));
    let group_value = dialect.select("live", "group", "u.groups - 1");
    let indent = "    ";
    let mut source = format!("{preamble}{device}\n{uniforms}{kernel_head}");
    for line in [
        gid_line.ok_or(Refusal::NoSpelling("constant"))?,
        group_line.ok_or(Refusal::NoSpelling("constant"))?,
        dialect
            .constant("bool", "live", "group < u.groups")
            .ok_or(Refusal::NoSpelling("constant"))?,
        format!("omega_q8_1_quantize_block(in0, out, {group_value}, {lane_value}, live);"),
    ] {
        source.push_str(&format!("{indent}{line}\n"));
    }
    let end = dialect.end().ok_or(Refusal::NoSpelling("end"))?;
    source.push_str(&end);
    Ok(source)
}
