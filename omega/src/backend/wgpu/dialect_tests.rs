use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_numeric::float_layout::{NAMED_LAYOUTS, SignEncoding};

use proxima_tensor::ScalarOp;

use super::dialect::{WORD_BITS, Wgsl, scalar_op_expr};
use crate::render::{self, Dialect, HardwareScalar, Refusal};
fn wide_row() -> HardwareScalar {
    HardwareScalar::widest(&Wgsl::default()).expect("the wgsl dialect spells one row")
}

fn module_around(functions: &str) -> String {
    format!(
        "@group(0) @binding(0) var<storage, read_write> payload: array<u32>;\n{functions}\n@compute @workgroup_size(1)\nfn main() {{}}\n"
    )
}

fn naga_verdict(source: &str) -> Result<(), String> {
    let module =
        naga::front::wgsl::parse_str(source).map_err(|error| error.emit_to_string(source))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map(|_| ())
    .map_err(|error| format!("{error:?}"))
}

#[test]
fn a_left_shift_past_the_word_is_clamped_to_zero_in_the_text() {
    let source = scalar_op_expr(ScalarOp::ShiftLeft, &["a", "b"]);

    assert_eq!(source, "select(0, (a << u32(b)), u32(b) < 32u)");
}

#[test]
fn a_right_shift_past_the_word_is_clamped_to_the_sign_fill_in_the_text() {
    let source = scalar_op_expr(ScalarOp::ShiftRight, &["a", "b"]);

    assert_eq!(
        source,
        "select((a >> 31u) >> 1u, (a >> u32(b)), u32(b) < 32u)"
    );
}

#[test]
fn a_bitcast_step_reinterprets_to_the_type_the_walk_declares_it_as() {
    let body = proxima_tensor::ComposedBody::leaf(ScalarOp::BitCast);
    let mut source = String::new();

    render::body_steps(&Wgsl::default(), &mut source, &body, "", "u32")
        .expect("wgsl spells a bitcast");

    assert_eq!(source, "let step0: u32 = bitcast<u32>(scratch[0]);\n");
}

#[test]
fn exactly_one_hardware_row_has_the_wgsl_word_width() {
    let rows: Vec<HardwareScalar> = HardwareScalar::all(&Wgsl::default()).collect();

    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0].layout().width(), WORD_BITS);
}

#[test]
fn a_layout_wider_than_the_wgsl_word_is_refused_with_its_width() {
    let wide: Vec<_> = NAMED_LAYOUTS
        .iter()
        .filter(|(layout, _)| layout.width() > WORD_BITS)
        .collect();

    assert!(!wide.is_empty(), "no named layout is wider than the word");
    for (layout, name) in wide {
        let refused = render::load(&Wgsl::default(), wide_row(), *layout, "probe");
        assert_eq!(
            refused,
            Err(Refusal::CodeWiderThanWord {
                width: layout.width()
            }),
            "{name}"
        );
    }
}

#[test]
fn int32_load_is_refused_for_want_of_a_64_bit_integer() {
    let int32: Vec<_> = NAMED_LAYOUTS
        .iter()
        .filter(|(layout, _)| {
            layout.is_integer()
                && layout.sign == SignEncoding::TwosComplement
                && layout.width() == WORD_BITS
        })
        .collect();

    assert_eq!(int32.len(), 1, "the 32-bit two's-complement layout");
    let refused = render::load(&Wgsl::default(), wide_row(), int32[0].0, "probe");
    assert!(
        matches!(refused, Err(Refusal::NoIntegerOfWidth { .. })),
        "{refused:?}"
    );
}

#[test]
fn every_wgsl_load_store_and_unpack_validates_in_naga() {
    let mut validated = 0usize;
    let mut failures: Vec<String> = Vec::new();
    for (layout, name) in NAMED_LAYOUTS.iter() {
        let renders = [
            (
                "load",
                render::load(&Wgsl::default(), wide_row(), *layout, "probe"),
            ),
            (
                "store",
                render::store(&Wgsl::default(), wide_row(), *layout, "probe"),
            ),
            (
                "unpack",
                render::unpack(&Wgsl::default(), wide_row(), *layout, "probe"),
            ),
        ];
        for (step, rendered) in renders {
            let Ok(text) = rendered else { continue };
            match naga_verdict(&module_around(&text)) {
                Ok(()) => validated += 1,
                Err(reason) => failures.push(format!("{name} {step}: {reason}\n{text}")),
            }
        }
    }

    assert!(validated > 0, "no render was validated");
    assert!(failures.is_empty(), "{}", failures.join("\n---\n"));
}

#[test]
fn no_two_hardware_rows_are_field_equal() {
    let rows = HardwareScalar::rows().collect::<Vec<_>>();
    let mut compared = 0;

    for (index, first) in rows.iter().enumerate() {
        for second in &rows[index + 1..] {
            let (left, right) = (first.layout(), second.layout());
            let equal = left.exponent_bits == right.exponent_bits
                && left.mantissa_bits == right.mantissa_bits
                && left.specials == right.specials
                && left.bias() == right.bias()
                && left.sign == right.sign;
            assert!(
                !equal,
                "rows {} and {} are field-equal",
                first.index(),
                second.index()
            );
            compared += 1;
        }
    }

    assert!(compared > 0, "no pair of rows was compared");
}

#[test]
fn spellable_is_a_superset_of_scalar_and_differs_by_exactly_the_gated_row() {
    let without = Wgsl::with_narrow_float(false);
    let with = Wgsl::with_narrow_float(true);
    let spellable = |dialect: &Wgsl| {
        HardwareScalar::rows()
            .filter(|row| dialect.spellable(*row))
            .collect::<Vec<_>>()
    };

    let gap = spellable(&without)
        .into_iter()
        .filter(|row| without.scalar(*row).is_none())
        .collect::<Vec<_>>();

    assert_eq!(
        spellable(&without),
        spellable(&with),
        "the capability does not move spellable"
    );
    assert_eq!(gap.len(), 1, "one spellable row is gated on the extension");
    assert!(
        with.scalar(gap[0]).is_some(),
        "the extension spells the gated row"
    );
    assert!(
        HardwareScalar::rows().all(|row| without.scalar(row).is_none() || without.spellable(row))
    );
    assert!(HardwareScalar::rows().all(|row| with.scalar(row).is_some() == with.spellable(row)));
}

#[test]
fn the_narrow_float_extension_adds_exactly_one_row_to_the_dialect_facts() {
    let without = render::hardware_facts(&Wgsl::with_narrow_float(false));
    let with = render::hardware_facts(&Wgsl::with_narrow_float(true));

    let added = with.0 & !without.0;

    assert_eq!(added.count_ones(), 1, "one row is gated on the extension");
    assert_eq!(with.0 & without.0, without.0, "the extension only adds");
    assert_eq!(with.1, without.1, "the word does not move");
}
