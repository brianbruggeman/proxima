//! Per-element decode of a packed level format from its numeric layout.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_numeric::block_layout::{Coded, Plane};
use proxima_numeric::{LevelFormat, LevelGeometry, LevelTable};

use super::{Dialect, HardwareScalar, load};

/// Renders the scalar accessor used by a packed operand in an existing contraction.
pub(crate) fn level_element(
    dialect: &impl Dialect,
    format: &LevelFormat,
    name: &str,
) -> Option<String> {
    let LevelGeometry::Packed(layout) = &format.geometry else {
        return None;
    };
    if layout.scale_runs.is_some() || layout.min.is_some() || layout.element.packed_radix > 1 {
        return None;
    }
    let wide = HardwareScalar::widest(dialect)?;
    let scalar = dialect.scalar(wide)?;
    let uint = dialect.unsigned(4)?;
    let binding = if matches!(format.levels, LevelTable::SignedGrid { .. }) {
        "raw_code"
    } else {
        "raw"
    };
    let (mut body, code) = assemble(dialect, &layout.element, "index", binding)?;
    let access = dialect.function(
        &scalar,
        &format!("{name}_code"),
        &dialect.parameter(&uint, "code"),
    );
    let mut helpers = match &format.levels {
        LevelTable::Explicit(values) => {
            let char_type = dialect.signed(1)?;
            let entries = values
                .iter()
                .map(i8::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let storage = dialect.constant_storage()?;
            let count = values.len();
            let value = dialect.cast(&scalar, &format!("{name}_levels[code]"));
            body.push_str(&format!("    {scalar} raw = {name}_code({code});\n"));
            format!(
                "\n{storage} {char_type} {name}_levels[{count}] = {{ {entries} }};\n{access} {{\n    return {value};\n}}\n"
            )
        }
        LevelTable::Linear {
            zero_point, step, ..
        } => {
            let int = dialect.signed(4)?;
            let code_value = dialect.cast(&int, "code");
            let value = dialect.cast(
                &scalar,
                &format!("(({zero_point}) + ({step}) * {code_value})"),
            );
            body.push_str(&format!("    {scalar} raw = {name}_code({code});\n"));
            format!("\n{access} {{\n    return {value};\n}}\n")
        }
        LevelTable::SignedGrid {
            grid,
            lanes,
            sign,
            sign_table: None,
            unit_shift,
        } if *lanes > 0 => {
            let storage = dialect.constant_storage()?;
            let entries = grid
                .chunks(8)
                .map(|row| {
                    row.iter()
                        .map(|value| format!("{value:#010x}u"))
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .collect::<Vec<_>>()
                .join(",\n    ");
            let count = grid.len();
            body.push_str(&format!("    {uint} magnitude = ({name}_grid[{code}] >> (8u * (index % {lanes}u))) & 0xFFu;\n"));
            body.push_str(&plane_read(dialect, sign, "index", "negative")?);
            let magnitude = dialect.cast(&scalar, "magnitude");
            let unit = if *unit_shift == 0 {
                String::new()
            } else {
                let value = (0..*unit_shift).fold(1.0, |value, _| value * 0.5);
                let literal = dialect.literal(wide, &format!("{value:e}"));
                format!(" * {literal}")
            };
            body.push_str(&format!(
                "    {scalar} raw = negative != 0u ? -{magnitude}{unit} : {magnitude}{unit};\n"
            ));
            format!("\n{storage} {uint} {name}_grid[{count}] = {{\n    {entries}\n}};\n")
        }
        _ => return None,
    };
    let scale_name = format!("{name}_scale");
    helpers.push_str(&load(dialect, wide, layout.scale.layout, &scale_name).ok()?);
    let scale_width = usize::from(layout.scale.layout.width()).div_ceil(8);
    let scale = (0..scale_width)
        .map(|byte| {
            let value = dialect.byte_at(
                "block",
                &format!("{}u", usize::from(layout.scale.byte_offset) + byte),
            );
            format!("({} << {}u)", dialect.cast(&uint, &value), byte * 8)
        })
        .collect::<Vec<_>>()
        .join(" | ");
    body.push_str(&format!("    {scalar} scale = {scale_name}({scale});\n"));
    let scale = if let Some(sub) = &layout.sub {
        let decoder = format!("{name}_sub_scale_code");
        helpers.push_str(&load(dialect, wide, sub.scale.code, &decoder).ok()?);
        let span = layout.elements / sub.count;
        body.push_str(&format!("    {uint} sub_block = index / {span}u;\n"));
        let (read, code) = assemble(dialect, &sub.scale, "sub_block", "sub_scale_raw")?;
        body.push_str(&read);
        body.push_str(&format!("    {scalar} sub_scale_raw = {decoder}({code});\n"));
        let multiplier = if sub.scale_multiplier == 1 {
            "sub_scale_raw".to_string()
        } else {
            let factor = dialect.literal(wide, &format!("{}.0", sub.scale_multiplier));
            format!("({factor} * sub_scale_raw)")
        };
        let bias = dialect.literal(wide, &format!("{}.0", sub.scale.bias));
        body.push_str(&format!("    {scalar} sub_scale = {multiplier} - {bias};\n    {scalar} effective_scale = scale * sub_scale;\n"));
        "effective_scale"
    } else {
        "scale"
    };
    let parameters = format!(
        "{}, {}",
        dialect.byte_buffer("block")?,
        dialect.parameter(&uint, "index")
    );
    let head = dialect.function(&scalar, name, &parameters);
    Some(format!(
        "{helpers}\n{head} {{\n{body}    {scalar} value = raw * {scale};\n    return value;\n}}\n"
    ))
}

fn assemble(
    dialect: &impl Dialect,
    coded: &Coded,
    index: &str,
    binding: &str,
) -> Option<(String, String)> {
    if coded.packed_radix > 1 {
        return None;
    }
    let low = format!("{binding}_low");
    let mut body = plane_read(dialect, &coded.low, index, &low)?;
    let code = if let Some(high) = &coded.high {
        let binding = format!("{binding}_high");
        body.push_str(&plane_read(dialect, high, index, &binding)?);
        format!("({low} | ({binding} << {}u))", coded.low.bits)
    } else {
        low
    };
    Some((body, code))
}

fn plane_read(dialect: &impl Dialect, plane: &Plane, index: &str, binding: &str) -> Option<String> {
    let uint = dialect.unsigned(4)?;
    let bits = u32::from(plane.bits);
    let mask = 1u32.checked_shl(bits)?.checked_sub(1)?;
    let mut text = format!(
        "    {uint} {binding}_rest = {index};\n    {uint} {binding}_address = {}u;\n",
        plane.base_bits
    );
    for digit in plane.digits.iter().filter(|digit| digit.radix > 1) {
        text.push_str(&format!(
            "    {binding}_address += ({binding}_rest % {}u) * {}u;\n    {binding}_rest /= {}u;\n",
            digit.radix, digit.stride_bits, digit.radix
        ));
    }
    let elements = plane
        .digits
        .iter()
        .map(|digit| usize::from(digit.radix))
        .product();
    let span = (0..elements)
        .map(|index| (plane.address(index) as u32 % 8 + bits).div_ceil(8))
        .max()
        .unwrap_or(1);
    if span > 4 {
        return None;
    }
    let byte = |offset| {
        dialect.cast(
            &uint,
            &dialect.byte_at("block", &format!("{binding}_address / 8u + {offset}u")),
        )
    };
    let mut word = dialect.cast(
        &uint,
        &dialect.byte_at("block", &format!("{binding}_address / 8u")),
    );
    // Read each trailing byte only when the field reaches it, including at
    // the end of a block where loading one extra byte would be invalid.
    for offset in 1..span {
        let shift = offset * 8;
        word.push_str(&format!(
            " | ({binding}_address % 8u + {bits}u > {shift}u ? {} << {shift}u : 0u)",
            byte(offset)
        ));
    }
    let word = if span > 1 { format!("({word})") } else { word };
    text.push_str(&format!(
        "    {uint} {binding} = ({word} >> ({binding}_address % 8u)) & {mask:#x}u;\n"
    ));
    Some(text)
}
