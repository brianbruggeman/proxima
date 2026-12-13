//! `Attention` lowered through [`proxima_onnx::lower::lower_graph`] and
//! evaluated on the CPU backend: plain 4-D, causal, an additive mask, GQA and
//! the 3-D head reshape. Each case compares against an independent scalar
//! reference through the shared `assert_close!`, whose control alters the
//! expectation and must fail.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]
// the reference walks row-major indices explicitly to mirror the ONNX math it must reproduce
#![allow(clippy::needless_range_loop)]

use proxima_onnx::lower::lower_graph;
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_onnx::{decode_numeric_tensor, decode_tensor};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

fn float_tensor<'a>(name: &'a str, dims: &[i64], data: &[ConstantLiteral]) -> TensorProto<'a> {
    TensorProto {
        dims: dims.to_vec(),
        data_type: 1,
        float_data: data.to_vec(),
        name,
        ..TensorProto::default()
    }
}

fn int_attribute(name: &str, value: i64) -> AttributeProto<'_> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn run(
    q: TensorProto<'_>,
    k: TensorProto<'_>,
    v: TensorProto<'_>,
    mask: Option<TensorProto<'_>>,
    attribute: Vec<AttributeProto<'_>>,
) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let mut initializer = vec![q, k, v];
    let mut inputs = vec!["Q", "K", "V"];
    if let Some(mask) = mask {
        initializer.push(mask);
        inputs.push("attn_mask");
    }
    let node = NodeProto {
        input: inputs,
        output: vec!["Y"],
        op_type: "Attention",
        name: "attention",
        attribute,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "attention_graph",
        initializer,
        output: vec![ValueInfoProto {
            name: "Y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("the node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let id = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[id])
        .expect("the lowered program evaluates on the cpu backend");
    let data = evaluated
        .get(id)
        .expect("the attention output is present")
        .0
        .to_vec();
    (data, lowered.graph_output_shapes[0].1.clone())
}

// the naive scalar attention the lowering must reproduce, over 4-D operands
#[allow(clippy::too_many_arguments)]
fn reference(
    q: &[ConstantLiteral],
    k: &[ConstantLiteral],
    v: &[ConstantLiteral],
    batch: usize,
    q_heads: usize,
    kv_heads: usize,
    q_seq: usize,
    kv_seq: usize,
    head_size: usize,
    v_head_size: usize,
    is_causal: bool,
    mask: Option<&[ConstantLiteral]>,
    scale: ConstantLiteral,
) -> Vec<ConstantLiteral> {
    let group = q_heads / kv_heads;
    let mut out = vec![0.0; batch * q_heads * q_seq * v_head_size];
    for batch_index in 0..batch {
        for head in 0..q_heads {
            let kv_head = head / group;
            for query in 0..q_seq {
                let mut scores = vec![0.0; kv_seq];
                for key in 0..kv_seq {
                    let mut dot = 0.0;
                    for dim in 0..head_size {
                        let qi = ((batch_index * q_heads + head) * q_seq + query) * head_size + dim;
                        let ki =
                            ((batch_index * kv_heads + kv_head) * kv_seq + key) * head_size + dim;
                        dot += q[qi] * k[ki];
                    }
                    scores[key] = dot * scale;
                    if is_causal && key > query {
                        scores[key] = ConstantLiteral::NEG_INFINITY;
                    }
                }
                if let Some(mask) = mask {
                    for key in 0..kv_seq {
                        scores[key] += mask[query * kv_seq + key];
                    }
                }
                let maximum = scores
                    .iter()
                    .copied()
                    .fold(ConstantLiteral::NEG_INFINITY, ConstantLiteral::max);
                let mut weights = vec![0.0; kv_seq];
                let mut total = 0.0;
                for key in 0..kv_seq {
                    weights[key] = (scores[key] - maximum).exp();
                    total += weights[key];
                }
                for dim in 0..v_head_size {
                    let mut mixed = 0.0;
                    for key in 0..kv_seq {
                        let vi =
                            ((batch_index * kv_heads + kv_head) * kv_seq + key) * v_head_size + dim;
                        mixed += (weights[key] / total) * v[vi];
                    }
                    out[((batch_index * q_heads + head) * q_seq + query) * v_head_size + dim] =
                        mixed;
                }
            }
        }
    }
    out
}

fn default_scale(head_size: usize) -> ConstantLiteral {
    1.0 / (head_size as ConstantLiteral).sqrt()
}

const Q_IDENTITY: [ConstantLiteral; 4] = [1.0, 0.0, 0.0, 1.0];
const V_RAMP: [ConstantLiteral; 4] = [1.0, 2.0, 3.0, 4.0];

#[test]
fn plain_4d_matches_the_scalar_reference() {
    let out = run(
        float_tensor("Q", &[1, 1, 2, 2], &Q_IDENTITY),
        float_tensor("K", &[1, 1, 2, 2], &Q_IDENTITY),
        float_tensor("V", &[1, 1, 2, 2], &V_RAMP),
        None,
        Vec::new(),
    );
    let expected = reference(
        &Q_IDENTITY,
        &Q_IDENTITY,
        &V_RAMP,
        1,
        1,
        1,
        2,
        2,
        2,
        2,
        false,
        None,
        default_scale(2),
    );
    assert_close!("attention 4d plain", out, expected, vec![1, 1, 2, 2]);
}

#[test]
fn causal_masks_the_upper_triangle() {
    let q = [0.5, -0.25, 1.5, 0.75, -1.0, 0.25];
    let k = [1.0, -0.5, 0.25, 2.0, -1.5, 0.5];
    let v = [2.0, 1.0, -1.0, 0.5, 3.0, -2.0];
    let attribute = vec![int_attribute("is_causal", 1)];
    let out = run(
        float_tensor("Q", &[1, 1, 3, 2], &q),
        float_tensor("K", &[1, 1, 3, 2], &k),
        float_tensor("V", &[1, 1, 3, 2], &v),
        None,
        attribute,
    );
    let expected = reference(
        &q,
        &k,
        &v,
        1,
        1,
        1,
        3,
        3,
        2,
        2,
        true,
        None,
        default_scale(2),
    );
    assert_close!("attention 4d causal", out, expected, vec![1, 1, 3, 2]);
}

#[test]
fn an_additive_mask_is_added_to_the_scores() {
    let mask = [0.0, -1.0, -1.0, 0.0];
    let out = run(
        float_tensor("Q", &[1, 1, 2, 2], &Q_IDENTITY),
        float_tensor("K", &[1, 1, 2, 2], &Q_IDENTITY),
        float_tensor("V", &[1, 1, 2, 2], &V_RAMP),
        Some(float_tensor("attn_mask", &[2, 2], &mask)),
        Vec::new(),
    );
    let expected = reference(
        &Q_IDENTITY,
        &Q_IDENTITY,
        &V_RAMP,
        1,
        1,
        1,
        2,
        2,
        2,
        2,
        false,
        Some(&mask),
        default_scale(2),
    );
    assert_close!("attention 4d mask", out, expected, vec![1, 1, 2, 2]);
}

#[test]
fn gqa_repeats_each_key_head_across_its_query_group() {
    let q = [
        1.0, 0.0, 0.0, 1.0, 0.5, -0.5, -1.0, 0.25, 0.75, 0.5, -0.25, 1.0,
    ];
    let k = [1.0, 0.0, 0.0, 1.0];
    let v = [2.0, 1.0, -1.0, 0.5];
    let out = run(
        float_tensor("Q", &[1, 3, 2, 2], &q),
        float_tensor("K", &[1, 1, 2, 2], &k),
        float_tensor("V", &[1, 1, 2, 2], &v),
        None,
        Vec::new(),
    );
    let expected = reference(
        &q,
        &k,
        &v,
        1,
        3,
        1,
        2,
        2,
        2,
        2,
        false,
        None,
        default_scale(2),
    );
    assert_close!("attention 4d gqa", out, expected, vec![1, 3, 2, 2]);
}

fn precision_message(precision: i64) -> Option<String> {
    let node = NodeProto {
        input: vec!["Q", "K", "V"],
        output: vec!["Y"],
        op_type: "Attention",
        name: "attention",
        attribute: vec![int_attribute("softmax_precision", precision)],
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "attention_graph",
        initializer: vec![
            float_tensor("Q", &[1, 1, 2, 2], &Q_IDENTITY),
            float_tensor("K", &[1, 1, 2, 2], &Q_IDENTITY),
            float_tensor("V", &[1, 1, 2, 2], &V_RAMP),
        ],
        output: vec![ValueInfoProto {
            name: "Y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    lower_graph(&graph).err().map(|error| error.to_string())
}

#[test]
fn softmax_precision_matching_a_float_q_lowers() {
    let out = run(
        float_tensor("Q", &[1, 1, 2, 2], &Q_IDENTITY),
        float_tensor("K", &[1, 1, 2, 2], &Q_IDENTITY),
        float_tensor("V", &[1, 1, 2, 2], &V_RAMP),
        None,
        vec![int_attribute("softmax_precision", 1)],
    );
    let expected = reference(
        &Q_IDENTITY,
        &Q_IDENTITY,
        &V_RAMP,
        1,
        1,
        1,
        2,
        2,
        2,
        2,
        false,
        None,
        default_scale(2),
    );
    assert_close!(
        "attention softmax_precision 1",
        out,
        expected,
        vec![1, 1, 2, 2]
    );
    assert!(precision_message(1).is_none());
    assert!(precision_message(11).is_some());
}

#[test]
fn softmax_precision_differing_from_float_q_refuses_naming_the_ticket() {
    let message = precision_message(11).expect("a precision differing from Q refuses");
    assert!(message.contains("PROXIMAONNX-98"), "{message}");
    assert!(!message.contains("PROXIMAONNX-97"), "{message}");
}

#[test]
fn softmax_precision_with_an_unmapped_id_refuses_naming_the_id() {
    let message = precision_message(999).expect("an unmapped precision id refuses");
    assert!(message.contains("999"), "{message}");
    assert!(!message.contains("PROXIMAONNX-98"), "{message}");
    assert!(!message.contains("998"), "{message}");
}

macro_rules! node_values {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        let tensor = decode_tensor(bytes).expect("fixture is a TensorProto");
        let values = decode_numeric_tensor(&tensor).expect("fixture decodes");
        (tensor.dims.clone(), values)
    }};
}

macro_rules! node_case {
    ($name:literal) => {{
        (
            node_values!($name, "input_0"),
            node_values!($name, "input_1"),
            node_values!($name, "input_2"),
            node_values!($name, "output_0"),
        )
    }};
}

type Fixture = (Vec<i64>, Vec<ConstantLiteral>);

fn run_rank3(
    (q, k, v): (&Fixture, &Fixture, &Fixture),
    heads: (i64, i64),
) -> (Vec<ConstantLiteral>, Vec<u64>) {
    run(
        float_tensor("Q", &q.0, &q.1),
        float_tensor("K", &k.0, &k.1),
        float_tensor("V", &v.0, &v.1),
        None,
        vec![
            int_attribute("q_num_heads", heads.0),
            int_attribute("kv_num_heads", heads.1),
        ],
    )
}

fn node_dims(fixture: &Fixture) -> Vec<u64> {
    fixture.0.iter().map(|&dim| dim as u64).collect()
}

#[test]
fn rank3_self_attention_matches_the_node_suite_output() {
    let (q, k, v, expected) = node_case!("test_attention_3d");
    let out = run_rank3((&q, &k, &v), (3, 3));
    assert_close!("attention 3d", out, expected.1, node_dims(&expected));
}

#[test]
fn rank3_grouped_query_attention_matches_the_node_suite_output() {
    let (q, k, v, expected) = node_case!("test_attention_3d_gqa");
    let out = run_rank3((&q, &k, &v), (9, 3));
    assert_close!("attention 3d gqa", out, expected.1, node_dims(&expected));
}

#[test]
fn rank3_value_head_size_may_differ_from_the_query_head_size() {
    let (q, k, v, expected) = node_case!("test_attention_3d_diff_heads_sizes");
    let out = run_rank3((&q, &k, &v), (3, 3));
    assert_close!(
        "attention 3d diff heads",
        out,
        expected.1,
        node_dims(&expected)
    );
}

fn refusal_with(attribute: Vec<AttributeProto<'static>>) -> String {
    let node = NodeProto {
        input: vec!["Q", "K", "V"],
        output: vec!["Y"],
        op_type: "Attention",
        name: "attention",
        attribute,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "attention_graph",
        initializer: vec![
            float_tensor("Q", &[1, 2, 4], &[0.5; 8]),
            float_tensor("K", &[1, 2, 4], &[0.25; 8]),
            float_tensor("V", &[1, 2, 4], &[1.0; 8]),
        ],
        output: vec![ValueInfoProto {
            name: "Y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    lower_graph(&graph)
        .expect_err("the node refuses")
        .to_string()
}

#[test]
fn rank3_without_q_num_heads_refuses_naming_the_attribute() {
    let message = refusal_with(vec![int_attribute("kv_num_heads", 2)]);
    assert!(message.contains("q_num_heads"), "{message}");
    assert!(!message.contains("kv_num_heads"), "{message}");
}

#[test]
fn rank3_without_kv_num_heads_refuses_naming_the_attribute() {
    let message = refusal_with(vec![int_attribute("q_num_heads", 2)]);
    assert!(message.contains("kv_num_heads"), "{message}");
}

#[test]
fn rank3_hidden_size_not_divisible_by_the_head_count_refuses_naming_the_operand() {
    let message = refusal_with(vec![
        int_attribute("q_num_heads", 3),
        int_attribute("kv_num_heads", 2),
    ]);
    assert!(message.contains("Q hidden size 4"), "{message}");
    assert!(message.contains("head count 3"), "{message}");
}

#[test]
fn mixed_rank_inputs_refuse_naming_each_rank() {
    let node = NodeProto {
        input: vec!["Q", "K", "V"],
        output: vec!["Y"],
        op_type: "Attention",
        name: "attention",
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "attention_graph",
        initializer: vec![
            float_tensor("Q", &[1, 2, 4], &[0.5; 8]),
            float_tensor("K", &[1, 1, 2, 4], &[0.25; 8]),
            float_tensor("V", &[1, 1, 2, 4], &[1.0; 8]),
        ],
        output: vec![ValueInfoProto {
            name: "Y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let message = lower_graph(&graph)
        .expect_err("mixed ranks refuse")
        .to_string();
    assert!(message.contains("3,4,4"), "{message}");
}

fn run_node(
    inputs: &[(&str, &Fixture)],
    outputs: &[&str],
    attribute: Vec<AttributeProto<'static>>,
) -> Vec<(Vec<ConstantLiteral>, Vec<u64>)> {
    let node = NodeProto {
        input: inputs.iter().map(|(name, _)| *name).collect(),
        output: outputs.to_vec(),
        op_type: "Attention",
        name: "attention",
        attribute,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "attention_graph",
        initializer: inputs
            .iter()
            .map(|(name, fixture)| float_tensor(name, &fixture.0, &fixture.1))
            .collect(),
        output: outputs
            .iter()
            .filter(|name| !name.is_empty())
            .map(|name| ValueInfoProto {
                name,
                ..ValueInfoProto::default()
            })
            .collect(),
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).expect("the node lowers");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let ids: Vec<_> = lowered
        .graph_outputs
        .iter()
        .map(|(_, output_id)| *output_id)
        .collect();
    let evaluated = evaluate_named(&lowered.program, &[], &named, &ids)
        .expect("the lowered program evaluates on the cpu backend");
    ids.iter()
        .zip(&lowered.graph_output_shapes)
        .map(|(id, (_, shape))| {
            let data = evaluated
                .get(*id)
                .expect("the output is present")
                .0
                .to_vec();
            (data, shape.clone())
        })
        .collect()
}

#[test]
fn past_and_present_key_value_join_the_cache_and_attend_over_it() {
    let (q, k, v, mask) = (
        node_values!("test_attention_4d_with_past_and_present", "input_0"),
        node_values!("test_attention_4d_with_past_and_present", "input_1"),
        node_values!("test_attention_4d_with_past_and_present", "input_2"),
        node_values!("test_attention_4d_with_past_and_present", "input_3"),
    );
    let past_key = node_values!("test_attention_4d_with_past_and_present", "input_4");
    let past_value = node_values!("test_attention_4d_with_past_and_present", "input_5");
    let expected = [0, 1, 2].map(|index| match index {
        0 => node_values!("test_attention_4d_with_past_and_present", "output_0"),
        1 => node_values!("test_attention_4d_with_past_and_present", "output_1"),
        _ => node_values!("test_attention_4d_with_past_and_present", "output_2"),
    });
    let inputs = [
        ("Q", &q),
        ("K", &k),
        ("V", &v),
        ("attn_mask", &mask),
        ("past_key", &past_key),
        ("past_value", &past_value),
    ];
    let out = run_node(&inputs, &["Y", "present_key", "present_value"], Vec::new());
    for (label, (got, want)) in ["Y", "present_key", "present_value"]
        .iter()
        .zip(out.into_iter().zip(expected))
    {
        assert_close!(*label, (got.0, got.1), want.1, node_dims(&want));
    }
}

#[test]
fn qk_output_mode_three_is_the_softmax_probabilities() {
    let name = "test_attention_4d_with_qk_matmul_softmax";
    let (q, k, v, mask) = (
        node_values!("test_attention_4d_with_qk_matmul_softmax", "input_0"),
        node_values!("test_attention_4d_with_qk_matmul_softmax", "input_1"),
        node_values!("test_attention_4d_with_qk_matmul_softmax", "input_2"),
        node_values!("test_attention_4d_with_qk_matmul_softmax", "input_3"),
    );
    let (y, qk) = (
        node_values!("test_attention_4d_with_qk_matmul_softmax", "output_0"),
        node_values!("test_attention_4d_with_qk_matmul_softmax", "output_1"),
    );
    let inputs = [("Q", &q), ("K", &k), ("V", &v), ("attn_mask", &mask)];
    let attribute = vec![int_attribute("qk_matmul_output_mode", 3)];
    let out = run_node(&inputs, &["Y", "", "", "qk_matmul_output"], attribute);
    assert_eq!(out.len(), 2, "{name}: only the named outputs bind");
    let mut out = out.into_iter();
    assert_close!("Y", out.next().expect("Y"), y.1, node_dims(&y));
    assert_close!("qk", out.next().expect("qk"), qk.1, node_dims(&qk));
}

#[test]
fn causal_mask_with_a_past_offsets_by_the_past_length_and_qk_follows_the_bias() {
    let case = "test_attention_4d_with_past_and_present_qk_matmul_bias_3d_mask_causal";
    let (q, k, v, mask, past_key, past_value) = (
        node_values!(
            "test_attention_4d_with_past_and_present_qk_matmul_bias_3d_mask_causal",
            "input_0"
        ),
        node_values!(
            "test_attention_4d_with_past_and_present_qk_matmul_bias_3d_mask_causal",
            "input_1"
        ),
        node_values!(
            "test_attention_4d_with_past_and_present_qk_matmul_bias_3d_mask_causal",
            "input_2"
        ),
        node_values!(
            "test_attention_4d_with_past_and_present_qk_matmul_bias_3d_mask_causal",
            "input_3"
        ),
        node_values!(
            "test_attention_4d_with_past_and_present_qk_matmul_bias_3d_mask_causal",
            "input_4"
        ),
        node_values!(
            "test_attention_4d_with_past_and_present_qk_matmul_bias_3d_mask_causal",
            "input_5"
        ),
    );
    let (y, qk) = (
        node_values!(
            "test_attention_4d_with_past_and_present_qk_matmul_bias_3d_mask_causal",
            "output_0"
        ),
        node_values!(
            "test_attention_4d_with_past_and_present_qk_matmul_bias_3d_mask_causal",
            "output_3"
        ),
    );
    let inputs = [
        ("Q", &q),
        ("K", &k),
        ("V", &v),
        ("attn_mask", &mask),
        ("past_key", &past_key),
        ("past_value", &past_value),
    ];
    let attribute = vec![
        int_attribute("is_causal", 1),
        int_attribute("qk_matmul_output_mode", 2),
    ];
    let outputs = ["Y", "present_key", "present_value", "qk_matmul_output"];
    let mut out = run_node(&inputs, &outputs, attribute).into_iter();
    assert_close!(case, out.next().expect("Y"), y.1, node_dims(&y));
    let qk_out = out.nth(2).expect("qk_matmul_output");
    assert_close!("qk after bias", qk_out, qk.1, node_dims(&qk));
}

#[test]
fn past_key_without_past_value_refuses_naming_the_missing_input() {
    let node = NodeProto {
        input: vec!["Q", "K", "V", "", "past_key"],
        output: vec!["Y"],
        op_type: "Attention",
        name: "attention",
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "attention_graph",
        initializer: vec![
            float_tensor("Q", &[1, 1, 2, 2], &Q_IDENTITY),
            float_tensor("K", &[1, 1, 2, 2], &Q_IDENTITY),
            float_tensor("V", &[1, 1, 2, 2], &V_RAMP),
            float_tensor("past_key", &[1, 1, 1, 2], &[1.0, 0.0]),
        ],
        output: vec![ValueInfoProto {
            name: "Y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let message = lower_graph(&graph)
        .expect_err("a lone past_key refuses")
        .to_string();
    assert!(
        message.contains("past_key requires past_value"),
        "{message}"
    );
}

#[test]
fn past_key_head_size_differing_from_key_refuses_naming_the_operand() {
    let node = NodeProto {
        input: vec!["Q", "K", "V", "", "past_key", "past_value"],
        output: vec!["Y"],
        op_type: "Attention",
        name: "attention",
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "attention_graph",
        initializer: vec![
            float_tensor("Q", &[1, 1, 2, 2], &Q_IDENTITY),
            float_tensor("K", &[1, 1, 2, 2], &Q_IDENTITY),
            float_tensor("V", &[1, 1, 2, 2], &V_RAMP),
            float_tensor("past_key", &[1, 1, 1, 3], &[1.0, 0.0, 0.5]),
            float_tensor("past_value", &[1, 1, 1, 2], &[1.0, 0.0]),
        ],
        output: vec![ValueInfoProto {
            name: "Y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let message = lower_graph(&graph)
        .expect_err("a past_key head size that differs from K refuses")
        .to_string();
    assert!(message.contains("past_key shape [1, 1, 1, 3]"), "{message}");
    assert!(!message.contains("past_value shape"), "{message}");
}

// hand-derived: Q = [1, 1], K = [0, 1, 2], V = [10, 20, 30], head size 1 so scale 1.
// the mask [[0, 0], [-inf, -inf]] pads to [[0, 0, -inf], [-inf, -inf, -inf]].
// row 0 scores [0, 1, -inf] softmax to [1/(1+e), e/(1+e), 0] = [0.268941, 0.731059, 0]
// and mix to 10 + 10 * 0.731059 = 17.310586; row 1 has no attendable key, so it is zero.
fn padded_mask_inputs() -> [Fixture; 4] {
    [
        (vec![1, 1, 2, 1], vec![1.0, 1.0]),
        (vec![1, 1, 3, 1], vec![0.0, 1.0, 2.0]),
        (vec![1, 1, 3, 1], vec![10.0, 20.0, 30.0]),
        (
            vec![2, 2],
            vec![
                0.0,
                0.0,
                ConstantLiteral::NEG_INFINITY,
                ConstantLiteral::NEG_INFINITY,
            ],
        ),
    ]
}

#[test]
fn a_short_mask_pads_with_negative_infinity_and_a_fully_masked_row_is_zero() {
    let [q, k, v, mask] = padded_mask_inputs();
    let inputs = [("Q", &q), ("K", &k), ("V", &v), ("attn_mask", &mask)];
    let out = run_node(
        &inputs,
        &["Y", "", "", "qk_matmul_output"],
        vec![int_attribute("qk_matmul_output_mode", 3)],
    );
    let mut out = out.into_iter();
    let expected_y = [17.310_586, 0.0];
    assert_close!(
        "padded mask Y",
        out.next().expect("Y"),
        expected_y,
        vec![1, 1, 2, 1]
    );
    let expected_qk = [0.268_941_42, 0.731_058_6, 0.0, 0.0, 0.0, 0.0];
    assert_close!(
        "padded mask qk",
        out.next().expect("qk"),
        expected_qk,
        vec![1, 1, 2, 3]
    );
}

#[test]
fn a_mask_that_does_not_broadcast_refuses_naming_both_shapes() {
    let [q, k, v, _] = padded_mask_inputs();
    let mask: Fixture = (vec![3, 3], vec![0.0; 9]);
    let node = NodeProto {
        input: vec!["Q", "K", "V", "attn_mask"],
        output: vec!["Y"],
        op_type: "Attention",
        name: "attention",
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "attention_graph",
        initializer: [("Q", &q), ("K", &k), ("V", &v), ("attn_mask", &mask)]
            .iter()
            .map(|(name, fixture)| float_tensor(name, &fixture.0, &fixture.1))
            .collect(),
        output: vec![ValueInfoProto {
            name: "Y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let message = lower_graph(&graph)
        .expect_err("a mask with a q_seq of 3 against 2 queries refuses")
        .to_string();
    assert!(message.contains("[3, 3]"), "{message}");
    assert!(message.contains("[1, 1, 2, 3]"), "{message}");
}

fn run_padded_kv(
    lengths: TensorProto<'static>,
) -> Result<(Vec<ConstantLiteral>, Vec<u64>), String> {
    let name = "test_attention_4d_diff_heads_mask4d_padded_kv";
    let q = node_values!("test_attention_4d_diff_heads_mask4d_padded_kv", "input_0");
    let k = node_values!("test_attention_4d_diff_heads_mask4d_padded_kv", "input_1");
    let v = node_values!("test_attention_4d_diff_heads_mask4d_padded_kv", "input_2");
    let mask = node_values!("test_attention_4d_diff_heads_mask4d_padded_kv", "input_3");
    let node = NodeProto {
        input: vec!["Q", "K", "V", "attn_mask", "", "", "nonpad_kv_seqlen"],
        output: vec!["Y"],
        op_type: "Attention",
        name,
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "attention_graph",
        initializer: vec![
            float_tensor("Q", &q.0, &q.1),
            float_tensor("K", &k.0, &k.1),
            float_tensor("V", &v.0, &v.1),
            float_tensor("attn_mask", &mask.0, &mask.1),
            lengths,
        ],
        output: vec![ValueInfoProto {
            name: "Y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph).map_err(|error| error.to_string())?;
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let id = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[id])
        .map_err(|error| format!("{error:?}"))?;
    let data = evaluated.get(id).expect("Y is present").0.to_vec();
    Ok((data, lowered.graph_output_shapes[0].1.clone()))
}

// the node suite feeds the int64 lengths as a graph input the lowering reads at the scores' dtype
fn padded_kv_lengths() -> TensorProto<'static> {
    let lengths = node_values!("test_attention_4d_diff_heads_mask4d_padded_kv", "input_4");
    float_tensor("nonpad_kv_seqlen", &lengths.0, &lengths.1)
}

#[test]
fn nonpad_kv_seqlen_masks_the_padded_keys_per_batch() {
    let y = node_values!("test_attention_4d_diff_heads_mask4d_padded_kv", "output_0");
    let out = run_padded_kv(padded_kv_lengths()).expect("the node lowers and evaluates");
    assert_close!("padded kv Y", out, y.1, node_dims(&y));
}

#[test]
fn nonpad_kv_seqlen_with_the_wrong_length_count_refuses_naming_both_shapes() {
    let lengths = TensorProto {
        dims: vec![3],
        data_type: 1,
        float_data: vec![3.0, 4.0, 5.0],
        name: "nonpad_kv_seqlen",
        ..TensorProto::default()
    };
    let message = run_padded_kv(lengths).expect_err("three lengths for two batches refuse");
    assert!(
        message.contains("[3]") && message.contains("[batch] = [2]"),
        "{message}"
    );
}

// hand-derived: Q = [1, 1, 1], K = [0, 1, 2], V = [10, 20, 30], head size 1 so scale 1, so every
// query's scores are the key values. causal with left_window_size 1 leaves keys {0}, {0, 1}, {1, 2}:
// row 0 mixes to 10, row 1 to 10 + 10 * e / (1 + e) = 17.310586, row 2 to 20 + 10 * e / (1 + e) = 27.310586.
#[test]
fn causal_with_a_left_window_attends_only_the_window_behind_each_query() {
    let q: Fixture = (vec![1, 1, 3, 1], vec![1.0, 1.0, 1.0]);
    let k: Fixture = (vec![1, 1, 3, 1], vec![0.0, 1.0, 2.0]);
    let v: Fixture = (vec![1, 1, 3, 1], vec![10.0, 20.0, 30.0]);
    let attribute = vec![
        int_attribute("is_causal", 1),
        int_attribute("left_window_size", 1),
    ];
    let out = run_node(&[("Q", &q), ("K", &k), ("V", &v)], &["Y"], attribute);
    let expected = [10.0, 17.310_586, 27.310_586];
    assert_close!(
        "left window Y",
        out.into_iter().next().expect("Y"),
        expected,
        vec![1, 1, 3, 1]
    );
}

#[test]
fn a_window_size_below_negative_one_refuses_naming_the_value() {
    let message = refusal_with(vec![
        int_attribute("q_num_heads", 1),
        int_attribute("kv_num_heads", 1),
        int_attribute("right_window_size", -2),
    ]);
    assert!(message.contains("right_window_size -2"), "{message}");
}

fn grouped_mask_run(
    q_heads: i64,
    kv_heads: i64,
    mask: Fixture,
    values: Vec<ConstantLiteral>,
) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let q: Fixture = (vec![1, q_heads, 1, 1], vec![1.0; q_heads as usize]);
    let keys = [0.0, 1.0].repeat(kv_heads as usize);
    let k: Fixture = (vec![1, kv_heads, 2, 1], keys);
    let v: Fixture = (vec![1, kv_heads, 2, 1], values);
    let inputs = [("Q", &q), ("K", &k), ("V", &v), ("attn_mask", &mask)];
    run_node(&inputs, &["Y"], Vec::new())
        .into_iter()
        .next()
        .expect("Y")
}

const MASKED: ConstantLiteral = ConstantLiteral::NEG_INFINITY;

// hand-derived: q_heads 2, kv_heads 1, one query, two keys, head size 1. head 0's mask row
// [0, -inf] leaves key 0 (V = 10); head 1's row [-inf, 0] leaves key 1 (V = 20).
#[test]
fn a_per_head_mask_steers_each_query_head_of_a_single_key_head() {
    let mask: Fixture = (vec![1, 2, 1, 2], vec![0.0, MASKED, MASKED, 0.0]);
    let out = grouped_mask_run(2, 1, mask, vec![10.0, 20.0]);
    assert_close!(
        "per-head mask, one key head",
        out,
        [10.0, 20.0],
        vec![1, 2, 1, 1]
    );
}

// hand-derived: q_heads 4, kv_heads 2 (group 2), V rows [10, 20] and [30, 40]. mask rows by q head:
// [0, -inf], [-inf, 0], [-inf, 0], [0, -inf] pick key 0, 1, 1, 0 of key heads 0, 0, 1, 1: 10, 20, 40, 30.
#[test]
fn a_per_head_mask_reads_q_heads_as_key_head_then_group() {
    let rows = [0.0, MASKED, MASKED, 0.0, MASKED, 0.0, 0.0, MASKED];
    let mask: Fixture = (vec![1, 4, 1, 2], rows.to_vec());
    let out = grouped_mask_run(4, 2, mask, vec![10.0, 20.0, 30.0, 40.0]);
    assert_close!(
        "per-head mask, grouped",
        out,
        [10.0, 20.0, 40.0, 30.0],
        vec![1, 4, 1, 1]
    );
}

#[test]
fn a_mask_head_extent_that_is_not_q_heads_or_one_refuses_naming_both_shapes() {
    let q: Fixture = (vec![1, 4, 1, 1], vec![1.0; 4]);
    let k: Fixture = (vec![1, 2, 2, 1], vec![0.0, 1.0, 0.0, 1.0]);
    let mask: Fixture = (vec![1, 3, 1, 2], vec![0.0; 6]);
    let node = NodeProto {
        input: vec!["Q", "K", "V", "attn_mask"],
        output: vec!["Y"],
        op_type: "Attention",
        name: "attention",
        ..NodeProto::default()
    };
    let graph = GraphProto {
        node: vec![node],
        name: "attention_graph",
        initializer: [("Q", &q), ("K", &k), ("V", &k), ("attn_mask", &mask)]
            .iter()
            .map(|(name, fixture)| float_tensor(name, &fixture.0, &fixture.1))
            .collect(),
        output: vec![ValueInfoProto {
            name: "Y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    };
    let message = lower_graph(&graph)
        .expect_err("3 mask heads for 4 refuse")
        .to_string();
    assert!(
        message.contains("[1, 3, 1, 2]") && message.contains("[1, 4, 1, 2]"),
        "{message}"
    );
}
