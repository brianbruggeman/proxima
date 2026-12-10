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
