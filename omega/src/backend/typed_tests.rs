use super::*;
use proxima_numeric::DType;
use proxima_numeric::float_layout::{FloatLayout, NAMED_LAYOUTS};
use proxima_tensor::cpu::evaluate_named_exact;
use proxima_tensor::spec::{elementwise, input_leaf};
use proxima_tensor::{ConstantValue, Extent, ScalarOp, TypedBuffer};

// two to the 60 plus one: a u64 no word holds, so a word feed of it would round to two to the 60
const PAST_WORD: u64 = (1 << 60) + 1;

// a buffer's own dtype is the leaf's, so no case names a format
fn program_of(fed: &TypedBuffer, target: DType, body: ScalarOp) -> (Vec<Op>, NodeId) {
    let mut program = Vec::new();
    let leaf = input_leaf(&mut program, fed.dtype(), vec![Extent::Static(2)], "input");
    let node = elementwise(&mut program, target, body, &[(leaf, "s->s")]).expect("node builds");
    (program, node)
}

fn same_dtype_program(fed: &TypedBuffer, body: ScalarOp) -> (Vec<Op>, NodeId) {
    program_of(fed, fed.dtype(), body)
}

fn exact_plan(program: &[Op], output: NodeId, fed: &TypedBuffer) -> Plan {
    let words = fed.to_words().expect("the dtype has a word view");
    let named = [("input", QuantizedBlock::from(words.as_slice()))];
    plan_named_exact(
        Engine::Cpu,
        None,
        program,
        &[],
        &named,
        &[output],
        NumericPolicy::default(),
    )
    .expect("the cpu plan builds with a block for the typed input")
}

fn bits(evaluated: &Evaluated, node: NodeId) -> Vec<u64> {
    evaluated
        .get_typed(node)
        .expect("the node is held in its own row")
        .0
        .bit_values()
        .expect("the buffer has an element row")
        .iter()
        .map(|value| value.bits())
        .collect()
}

fn through_plan(program: &[Op], output: NodeId, fed: &TypedBuffer) -> Evaluated {
    let mut plan = exact_plan(program, output, fed);
    execute_plan_named_typed(&mut plan, &[], &[("input", fed)]).expect("the typed feed runs")
}

fn through_evaluator(program: &[Op], output: NodeId, fed: &TypedBuffer) -> Evaluated {
    evaluate_named_exact(program, &[], &[], (&[("input", fed)], &[output]))
        .expect("the evaluator runs the typed feed")
}

#[test]
fn a_cpu_plan_runs_an_integer_past_the_word_as_the_evaluator_does() {
    let fed = TypedBuffer::UInt64(vec![PAST_WORD, 1]);
    let (program, node) = same_dtype_program(&fed, ScalarOp::Not);

    let planned = through_plan(&program, node, &fed);

    assert_eq!(bits(&planned, node), [!PAST_WORD, !1]);
    assert_ne!(bits(&planned, node), [!(PAST_WORD - 1), !1]);
    assert_eq!(
        bits(&planned, node),
        bits(&through_evaluator(&program, node, &fed), node)
    );
}

fn bits_of_one(layout: &FloatLayout) -> u64 {
    ((1_u64 << (layout.exponent_bits - 1)) - 1) << layout.mantissa_bits
}

#[test]
fn a_cpu_plan_bitcasts_a_wide_float_to_its_integer_bits_as_the_evaluator_does() {
    let mut checked = 0;
    let wide_floats = NAMED_LAYOUTS.iter().filter(|(layout, _)| {
        layout.is_float()
            && u32::from(layout.width()) > u32::BITS
            && u32::from(layout.width()) <= u64::BITS
    });
    for (layout, _) in wide_floats {
        let one = [ConstantValue::from_bits(bits_of_one(layout)); 2];
        let Some(fed) = TypedBuffer::from_bit_values(DType::Layout(*layout), &one) else {
            continue;
        };
        let wholes = NAMED_LAYOUTS
            .iter()
            .filter(|(whole, _)| whole.is_integer() && whole.width() == layout.width());
        for (whole, _) in wholes {
            let target = DType::Layout(*whole);
            if TypedBuffer::from_bit_values(target, &[]).is_none() {
                continue;
            }
            let (program, node) = program_of(&fed, target, ScalarOp::BitCast);

            let planned = through_plan(&program, node, &fed);

            assert_eq!(bits(&planned, node), [bits_of_one(layout); 2]);
            assert_ne!(bits(&planned, node), [bits_of_one(layout) ^ 1; 2]);
            assert_eq!(
                bits(&planned, node),
                bits(&through_evaluator(&program, node, &fed), node)
            );
            checked += 1;
        }
    }
    assert!(checked > 0, "no wide layout was checked: N={checked}");
}

#[test]
fn a_configured_cpu_plan_refuses_a_typed_feed_naming_the_input_route() {
    let fed = TypedBuffer::UInt64(vec![PAST_WORD, 1]);
    let (program, node) = same_dtype_program(&fed, ScalarOp::Not);
    let words = fed.to_words().expect("the dtype has a word view");
    let named = [("input", QuantizedBlock::from(words.as_slice()))];
    let config = RuntimeConfig {
        engine: "cpu".into(),
        ..RuntimeConfig::default()
    };
    let (mut plan, _) = plan_named_with_config(&config, &program, &[], &named, &[node])
        .expect("the configured plan builds");

    let refused = execute_plan_named_typed(&mut plan, &[], &[("input", &fed)]);

    assert!(
        matches!(
            &refused,
            Err(BackendError::UnsupportedConstraint {
                backend: "cpu",
                field: "typed inputs",
                ..
            })
        ),
        "{refused:?}"
    );
    assert!(
        !matches!(
            &refused,
            Err(BackendError::UnsupportedConstraint {
                backend: "metal",
                ..
            })
        ),
        "{refused:?}"
    );
}

#[test]
fn a_typed_feed_leaves_the_next_word_feed_of_the_same_plan_unchanged() {
    let fed = TypedBuffer::UInt64(vec![PAST_WORD, 1]);
    let (program, node) = same_dtype_program(&fed, ScalarOp::Not);
    let mut plan = exact_plan(&program, node, &fed);
    execute_plan_named_typed(&mut plan, &[], &[("input", &fed)]).expect("the typed feed runs");
    let small = TypedBuffer::UInt64(vec![5, 6]);
    let words = small.to_words().expect("the dtype has a word view");
    let named = [("input", QuantizedBlock::from(words.as_slice()))];

    let evaluated = execute_plan_named(&mut plan, &named).expect("the word feed runs");

    assert_eq!(bits(&evaluated, node), [!5, !6]);
    assert_ne!(bits(&evaluated, node), [!5, !7]);
}
