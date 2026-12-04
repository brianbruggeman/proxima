//! The ONNX float8 "fnuz" layouts and the 4-bit integers, checked against the ONNX spec text in
//! the onnx-v1.23.2 checkout (docs/docsgen/source/technical/float8.md, docs/Operators.md,
//! docs/docsgen/source/technical/int4.md), not against another implementation.

use proxima_numeric::FloatLayout;
use proxima_numeric::float_layout_codec::{decode, encode};

const NEGATIVE_ZERO_CODE: u32 = 0x80;

fn layout(name: &str) -> Result<FloatLayout, String> {
    FloatLayout::from_name(name).ok_or_else(|| format!("no layout named {name}"))
}

fn expect(label: &str, found: u32, wanted: u32) -> Result<(), String> {
    (found == wanted)
        .then_some(())
        .ok_or_else(|| format!("{label}: found {found:#x}, wanted {wanted:#x}"))
}

fn expect_value<T: PartialEq + std::fmt::Display>(
    label: &str,
    found: T,
    wanted: T,
) -> Result<(), String> {
    (found == wanted)
        .then_some(())
        .ok_or_else(|| format!("{label}: found {found}, wanted {wanted}"))
}

fn round_trips(layout: FloatLayout, codes: u32) -> Result<u32, String> {
    let mut checked = 0;
    for code in 0..codes {
        let value = decode(code, layout);
        if value.is_nan() {
            expect(
                "a NaN code encodes back to itself",
                encode(value, layout),
                code,
            )?;
        } else if value.is_infinite() {
            return Err(format!("code {code:#x} decoded to an infinity"));
        } else {
            expect(
                "a finite code encodes back to itself",
                encode(value, layout),
                code,
            )?;
        }
        checked += 1;
    }
    Ok(checked)
}

fn nan_codes(layout: FloatLayout) -> Vec<u32> {
    (0..256)
        .filter(|code| decode(*code, layout).is_nan())
        .collect()
}

/// float8.md, "E4M3FNUZ and E5M2FNUZ" table (lines 112-138): the only NaN is `1.0000.000`, the only
/// zero is `0.0000.000`, and there is no infinity.
#[test]
fn every_fnuz_code_round_trips() -> Result<(), String> {
    let mut checked = 0;
    for name in ["float8_e4m3fnuz", "float8_e5m2fnuz"] {
        checked += round_trips(layout(name)?, 256)?;
    }
    expect("codes checked", checked, 512)
}

#[test]
fn the_negative_zero_code_is_the_only_nan() -> Result<(), String> {
    for name in ["float8_e4m3fnuz", "float8_e5m2fnuz"] {
        let found = nan_codes(layout(name)?);
        (found == [NEGATIVE_ZERO_CODE])
            .then_some(())
            .ok_or_else(|| format!("{name}: NaN codes {found:?}"))?;
    }
    Ok(())
}

/// float8.md lines 120-135: E4M3FNUZ has bias 8, max `S.1111.111`, min `S.0000.001 = 2^-10`; the
/// value rule at lines 150-153 gives `1.875 * 2^(15 - 8) = 240` for the max.
#[test]
fn e4m3_fnuz_hand_checks() -> Result<(), String> {
    let format = layout("float8_e4m3fnuz")?;
    expect_value("0x00 is +0", decode(0x00, format), 0.0)?;
    expect_value("0x7f is the max finite", decode(0x7f, format), 240.0)?;
    expect_value("0xff is minus the max finite", decode(0xff, format), -240.0)?;
    expect_value(
        "0x01 is the min subnormal",
        decode(0x01, format),
        1.0 / 1024.0,
    )?;
    expect_value("0x08 is 2^-7", decode(0x08, format), 1.0 / 128.0)
}

/// float8.md lines 120-135: E5M2FNUZ has bias 16, max `S.11111.11`, min `S.00000.01 = 2^-17`; the
/// value rule gives `1.75 * 2^(31 - 16) = 57344` for the max.
#[test]
fn e5m2_fnuz_hand_checks() -> Result<(), String> {
    let format = layout("float8_e5m2fnuz")?;
    expect_value("0x00 is +0", decode(0x00, format), 0.0)?;
    expect_value("0x7f is the max finite", decode(0x7f, format), 57344.0)?;
    expect_value(
        "0xff is minus the max finite",
        decode(0xff, format),
        -57344.0,
    )?;
    expect_value(
        "0x01 is the min subnormal",
        decode(0x01, format),
        1.0 / 131072.0,
    )
}

/// Operators.md Cast, default `saturate` = 1 (lines 8147-8156): `0` and `-0` both give `0`, NaN gives
/// NaN, `Inf` and an out-of-range value give the largest finite value, `-Inf` its negation.
#[test]
fn encode_follows_the_cast_table_with_saturation() -> Result<(), String> {
    let wide = layout("float8_e5m2")?;
    let nan = decode(0x7e, wide);
    let infinity = decode(0x7c, wide);
    let negative_infinity = decode(0xfc, wide);
    for (name, max_code) in [("float8_e4m3fnuz", 0x7f), ("float8_e5m2fnuz", 0x7f)] {
        let format = layout(name)?;
        expect("0 gives 0", encode(0.0, format), 0x00)?;
        expect("-0 gives 0", encode(-0.0, format), 0x00)?;
        expect("NaN gives NaN", encode(nan, format), NEGATIVE_ZERO_CODE)?;
        expect("Inf gives the max", encode(infinity, format), max_code)?;
        expect(
            "-Inf gives minus the max",
            encode(negative_infinity, format),
            max_code | 0x80,
        )?;
        expect(
            "a value past the max saturates",
            encode(1.0e30, format),
            max_code,
        )?;
        expect(
            "a negative past the max saturates",
            encode(-1.0e30, format),
            max_code | 0x80,
        )?;
    }
    Ok(())
}

#[test]
fn a_negative_value_that_rounds_to_zero_is_positive_zero() -> Result<(), String> {
    for name in ["float8_e4m3fnuz", "float8_e5m2fnuz"] {
        expect(
            "a tiny negative gives 0",
            encode(-1.0e-30, layout(name)?),
            0x00,
        )?;
    }
    Ok(())
}

/// int4.md lines 37-38: `INT4` is two's complement over [-8, 7], `UINT4` is [0, 15].
#[test]
fn int4_decodes_to_minus_eight_through_seven() -> Result<(), String> {
    let format = layout("int4")?;
    for wanted in -8..8_i16 {
        let code = u32::from(wanted.rem_euclid(16).unsigned_abs());
        expect_value("int4 value", decode(code, format), wanted.into())?;
        expect(
            "int4 round trip",
            encode(decode(code, format), format),
            code,
        )?;
    }
    Ok(())
}

#[test]
fn uint4_decodes_to_zero_through_fifteen() -> Result<(), String> {
    let format = layout("uint4")?;
    for wanted in 0..16_i16 {
        let code = u32::from(wanted.unsigned_abs());
        expect_value("uint4 value", decode(code, format), wanted.into())?;
        expect(
            "uint4 round trip",
            encode(decode(code, format), format),
            code,
        )?;
    }
    Ok(())
}

#[test]
fn the_new_rows_have_the_widths_the_spec_states() -> Result<(), String> {
    for (name, width) in [("float8_e4m3fnuz", 8), ("float8_e5m2fnuz", 8), ("int4", 4)] {
        expect(name, u32::from(layout(name)?.width()), width)?;
    }
    Ok(())
}
