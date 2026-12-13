use super::typed_eval::Element;
use super::*;
use crate::op::{ConstantLiteral, ConstantValue};
use crate::spec::{elementwise, input_leaf};
use crate::{Extent, Op, ScalarOp};
use proxima_numeric::DType;
use proxima_numeric::float_layout::{FloatLayout, NAMED_LAYOUTS};

const WORD: DType = <ConstantLiteral as Element>::DTYPE;
const SAME_WIDTH: DType = <u32 as Element>::DTYPE;
const WIDE: DType = <u64 as Element>::DTYPE;

fn bitcast_program(from: DType, target: DType) -> Result<(Vec<Op>, NodeId), TensorError> {
    let mut program = Vec::new();
    let source = input_leaf(&mut program, from, vec![Extent::Static(2)], "x");
    let node = elementwise(&mut program, target, ScalarOp::BitCast, &[(source, "s->s")])?;
    Ok((program, node))
}

fn bits(buffer: &TypedBuffer) -> Vec<u64> {
    buffer
        .bit_values()
        .expect("the buffer has an element row")
        .iter()
        .map(|value| value.bits())
        .collect()
}

fn from_bits(dtype: DType, values: &[u64]) -> TypedBuffer {
    let values: Vec<_> = values
        .iter()
        .map(|&value| ConstantValue::from_bits(value))
        .collect();
    TypedBuffer::from_bit_values(dtype, &values).expect("the dtype has an element row")
}

fn exact_run(program: &[Op], node: NodeId, fed: &TypedBuffer) -> TypedBuffer {
    let evaluated = evaluate_named_exact(program, &[], &[], (&[("x", fed)], &[node]))
        .expect("an exact feed runs");
    evaluated
        .get_typed(node)
        .expect("the node is held in its own row")
        .0
        .clone()
}

#[test]
fn a_bitcast_between_unequal_widths_is_refused_at_bind_naming_both_formats() {
    let (program, node) = bitcast_program(WORD, WIDE).expect("the spec builds the node");
    let named: [(&str, &[ConstantLiteral]); 1] = [("x", &[1.0, 2.0])];

    let refused = evaluate_named(&program, &[], &named, &[node]);

    assert!(
        matches!(refused, Err(TensorError::BitCastWidth { from, target, from_bytes: 4, target_bytes: 8, .. }) if from == WORD && target == WIDE),
        "{refused:?}"
    );
}

#[test]
fn a_bitcast_between_equal_widths_binds() {
    let (program, node) = bitcast_program(WORD, SAME_WIDTH).expect("the spec builds the node");
    let named: [(&str, &[ConstantLiteral]); 1] = [("x", &[1.0, 2.0])];

    let bound = evaluate_named(&program, &[], &named, &[node]);

    assert!(bound.is_ok(), "{bound:?}");
}

#[test]
fn a_word_reads_as_the_integer_holding_its_bits() {
    let (program, node) = bitcast_program(WORD, SAME_WIDTH).expect("equal widths bind");
    let named: [(&str, &[ConstantLiteral]); 1] = [("x", &[1.0, -0.0])];

    let evaluated = evaluate_named(&program, &[], &named, &[node]).expect("the word feed runs");

    let (held, _) = evaluated.get_typed(node).expect("the node is held");
    assert_eq!(bits(held), [0x3F80_0000, 0x8000_0000]);
    assert_ne!(bits(held), [0x3F80_0000, 0]);
}

#[test]
fn an_integer_reads_as_the_word_with_its_nan_payload_and_negative_zero_kept() {
    let (program, node) = bitcast_program(SAME_WIDTH, WORD).expect("equal widths bind");
    let fed = from_bits(SAME_WIDTH, &[0x7FC0_0001, 0x8000_0000]);

    let held = exact_run(&program, node, &fed);

    assert_eq!(bits(&held), [0x7FC0_0001, 0x8000_0000]);
    assert_ne!(bits(&held), [0x7FC0_0000, 0x8000_0000]);
}

// a bitcast reads one element's bits as a `u64` at most
const BITS_HELD: u8 = u64::BITS as u8;

fn row_holds(dtype: DType) -> bool {
    TypedBuffer::from_bit_values(dtype, &[]).is_some()
}

fn masked(values: Vec<u64>, layout: &FloatLayout) -> Vec<u64> {
    let keep = u64::MAX >> (u32::from(BITS_HELD) - u32::from(layout.width()));
    values.into_iter().map(|value| value & keep).collect()
}

// a bitcast of `pattern` from `from` to `to`, fed as the word when the source is the word and at
// its own width otherwise, read back as the bits the target's row holds
fn crossed(from: DType, target: DType, pattern: &[u64]) -> Vec<u64> {
    let (program, node) = bitcast_program(from, target).expect("equal widths bind");
    let fed = from_bits(from, pattern);
    if from != WORD {
        return bits(&exact_run(&program, node, &fed));
    }
    let words = fed.to_words().expect("the word has a word view");
    let named: [(&str, &[ConstantLiteral]); 1] = [("x", words.as_slice())];
    let evaluated = evaluate_named(&program, &[], &named, &[node]).expect("the word feed runs");
    bits(evaluated.get_typed(node).expect("the node is held").0)
}

// every pair of a layout `fractional` selects and a whole-number layout of the same width, both
// held by an element row, with the pattern `pattern_of` names for the fractional layout
fn assert_pairs_cross(
    fractional: impl Fn(&FloatLayout) -> bool,
    pattern_of: impl Fn(&FloatLayout) -> [u64; 2],
    rounded_of: impl Fn([u64; 2]) -> [u64; 2],
) -> usize {
    let mut checked = 0;
    for (real, _) in NAMED_LAYOUTS.iter().filter(|(layout, _)| {
        layout.is_float() && layout.width() <= BITS_HELD && fractional(layout)
    }) {
        let pattern = pattern_of(real);
        let altered = rounded_of(pattern);
        for (whole, _) in NAMED_LAYOUTS
            .iter()
            .filter(|(layout, _)| layout.is_integer() && layout.width() == real.width())
        {
            let (real_row, whole_row) = (DType::Layout(*real), DType::Layout(*whole));
            if !(row_holds(real_row) && row_holds(whole_row)) {
                continue;
            }
            let forward = masked(crossed(real_row, whole_row, &pattern), whole);
            let backward = masked(crossed(whole_row, real_row, &pattern), real);
            assert_eq!(forward, pattern, "{real:?} to {whole:?}");
            assert_eq!(backward, pattern, "{whole:?} to {real:?}");
            assert_ne!(forward, altered, "an altered bit must not match");
            assert_ne!(backward, altered, "an altered bit must not match");
            checked += 1;
        }
    }
    checked
}

#[test]
fn every_same_width_float_integer_pair_keeps_nan_payload_and_negative_zero() {
    let pattern_of = |layout: &FloatLayout| {
        let exponent_ones = ((1_u64 << layout.exponent_bits) - 1) << layout.mantissa_bits;
        [exponent_ones | 1, 1_u64 << (layout.width() - 1)]
    };

    let checked = assert_pairs_cross(|_| true, pattern_of, |pattern| [pattern[0] ^ 1, pattern[1]]);

    assert!(checked > 0, "no same-width pair was checked: N={checked}");
}

#[test]
fn a_float_wider_than_the_word_crosses_exactly() {
    let wider = |layout: &FloatLayout| usize::from(layout.width()) > WORD.bits();
    let pattern_of = |layout: &FloatLayout| [(1_u64 << (layout.width() - 2)) | 1, 1];

    let checked = assert_pairs_cross(wider, pattern_of, |pattern| [pattern[0] & !1, 1]);

    assert!(
        checked > 0,
        "no layout wider than the word was checked: N={checked}"
    );
}

// the interpreter is handed bound ops and a buffer table, never the program, so the source's
// row is known only when the program's node plan is given
fn through_interpreter(
    planned: bool,
    words: &[ConstantLiteral],
) -> Result<Option<Vec<ConstantLiteral>>, String> {
    use crate::bind::BoundOpBuilder;
    use crate::{live, shape};
    use proxima_numeric::NumericPolicy;
    use proxima_primitives::block_on;
    use proxima_primitives::pipe::Pipe;

    let (program, node) = bitcast_program(WORD, SAME_WIDTH).expect("equal widths bind");
    let shapes = shape::infer(&program, &[]).expect("the program infers");
    let builder = BoundOpBuilder::new(
        live::annotate(&program, &[node]),
        NumericPolicy::bit_exact(),
    );
    let mut buffers: Vec<Option<Vec<ConstantLiteral>>> = vec![None; program.len()];
    buffers[0] = Some(words.to_vec());
    let interpreter = Interpreter::new(&mut buffers);
    let interpreter = if planned {
        interpreter.with_program(&program)
    } else {
        interpreter
    };
    let mut ready = ReadyBatch::new();
    for expr in &program {
        builder
            .push_into(expr, &shapes, &mut ready)
            .map_err(|error| format!("{error:?}"))?;
    }
    for held in builder
        .finish(&shapes)
        .map_err(|error| format!("{error:?}"))?
    {
        ready.push(held);
    }
    block_on(Pipe::call(&interpreter, ready)).map_err(|error| format!("{error:?}"))?;
    Ok(interpreter.get(node))
}

#[test]
fn an_interpreter_given_the_program_runs_a_bitcast_from_an_input_leaf() {
    let words = [ConstantLiteral::from_bits(1), ConstantLiteral::from_bits(2)];

    let held = through_interpreter(true, &words).expect("the planned interpreter runs the bitcast");

    assert_eq!(held, Some(vec![1.0, 2.0]));
    assert_ne!(held, Some(vec![1.0, 3.0]));
}

#[test]
fn an_interpreter_given_no_program_refuses_a_bitcast_by_name() {
    let words = [ConstantLiteral::from_bits(1), ConstantLiteral::from_bits(2)];

    let refused = through_interpreter(false, &words);

    assert!(
        matches!(&refused, Err(message) if message.contains("no planned element row")),
        "{refused:?}"
    );
}

// the bits a layout holds for 1.0 and for -2.5 (or 2.5 when `negative` is false)
fn one_and_two_and_a_half(layout: &FloatLayout, negative: bool) -> [u64; 2] {
    let bias = (1_u64 << (layout.exponent_bits - 1)) - 1;
    let sign = u64::from(negative) << (layout.width() - 1);
    let one = bias << layout.mantissa_bits;
    let two_and_a_half =
        sign | ((bias + 1) << layout.mantissa_bits) | (1 << (layout.mantissa_bits - 2));
    [one, two_and_a_half]
}

#[test]
fn a_wide_float_input_fed_as_words_is_bitcast_exactly_to_its_integer_bits() {
    let mut checked = 0;
    for (real, _) in NAMED_LAYOUTS.iter().filter(|(layout, _)| {
        layout.is_float()
            && layout.width() <= BITS_HELD
            && usize::from(layout.width()) > WORD.bits()
    }) {
        for (whole, _) in NAMED_LAYOUTS
            .iter()
            .filter(|(layout, _)| layout.is_integer() && layout.width() == real.width())
        {
            let (real_row, whole_row) = (DType::Layout(*real), DType::Layout(*whole));
            if !(row_holds(real_row) && row_holds(whole_row)) {
                continue;
            }
            let (program, node) = bitcast_program(real_row, whole_row).expect("equal widths bind");
            let named = [("x", QuantizedBlock::from(&[1.0, -2.5][..]))];
            let mut pools: BufferPools = (Vec::new(), Vec::new());

            let evaluated = evaluate_quantized_named_with_scratch(
                &program,
                &[],
                &named,
                &[node],
                &mut pools,
                &mut None,
            )
            .expect("a word feed of a wide leaf reaches the bitcast");

            let held = bits(evaluated.get_typed(node).expect("the node is held").0);
            assert_eq!(held, one_and_two_and_a_half(real, true), "{real:?}");
            assert_ne!(held, one_and_two_and_a_half(real, false), "{real:?}");
            checked += 1;
        }
    }
    assert!(checked > 0, "no wide layout was checked: N={checked}");
}
