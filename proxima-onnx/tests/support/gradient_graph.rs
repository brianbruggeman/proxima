//! Graph building and evaluation shared by the `Gradient` lowering tests:
//! live float inputs, a `Gradient` node built from its attributes, and the
//! output words of every graph output after the CPU backend ran the lowering.

// each gradient test binary uses a different part of this module
#![allow(dead_code)]
// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{LowerError, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, Dimension, DimensionValue, GraphProto, NodeProto, TensorProto,
    TensorShapeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
};
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

pub const FLOAT_ELEMENT: i32 = 1;
pub const INT32_ELEMENT: i32 = 6;
pub const INT64_ELEMENT: i32 = 7;

pub const ZERO: u32 = 0x0000_0000;
pub const QUARTER: u32 = 0x3E80_0000;
pub const HALF: u32 = 0x3F00_0000;
pub const ONE: u32 = 0x3F80_0000;
pub const MINUS_ONE: u32 = 0xBF80_0000;
pub const TWO: u32 = 0x4000_0000;
pub const TWO_AND_HALF: u32 = 0x4020_0000;
pub const THREE: u32 = 0x4040_0000;
pub const FOUR: u32 = 0x4080_0000;
pub const FOUR_AND_HALF: u32 = 0x4090_0000;
pub const FIVE: u32 = 0x40A0_0000;
pub const SIX: u32 = 0x40C0_0000;
pub const EIGHT: u32 = 0x4100_0000;
pub const TEN: u32 = 0x4120_0000;
pub const MINUS_TEN: u32 = 0xC120_0000;
pub const TWELVE: u32 = 0x4140_0000;
pub const EIGHTEEN: u32 = 0x4190_0000;

pub struct Feed {
    pub name: &'static str,
    pub element: i32,
    pub dims: Vec<i64>,
    pub words: Vec<u32>,
}

pub type Output = (Vec<u32>, Vec<u64>);

pub fn feed(name: &'static str, dims: &[i64], words: &[u32]) -> Feed {
    Feed {
        name,
        element: FLOAT_ELEMENT,
        dims: dims.to_vec(),
        words: words.to_vec(),
    }
}

fn live_input(feed: &Feed) -> ValueInfoProto<'static> {
    let dim = feed
        .dims
        .iter()
        .map(|&extent| Dimension {
            value: Some(DimensionValue::Value(extent)),
            denotation: "",
        })
        .collect();
    ValueInfoProto {
        name: feed.name,
        r#type: Some(TypeProto {
            value: Some(TypeValue::Tensor(TypeProtoTensor {
                elem_type: feed.element,
                shape: Some(TensorShapeProto { dim }),
            })),
            denotation: "",
        }),
        doc_string: "",
    }
}

fn names_attribute<'a>(name: &'a str, names: &[&'a str]) -> AttributeProto<'a> {
    AttributeProto {
        name,
        strings: names.iter().map(|entry| entry.as_bytes()).collect(),
        ..AttributeProto::default()
    }
}

pub fn node<'a>(op_type: &'a str, inputs: &[&'a str], output: &'a str) -> NodeProto<'a> {
    NodeProto {
        input: inputs.to_vec(),
        output: vec![output],
        op_type,
        name: output,
        ..NodeProto::default()
    }
}

pub fn total<'a>(input: &'a str, output: &'a str) -> NodeProto<'a> {
    let mut reduce = node("ReduceSum", &[input], output);
    reduce.attribute.push(AttributeProto {
        name: "keepdims",
        ..AttributeProto::default()
    });
    reduce
}

pub struct Request<'a> {
    pub wanted_names: &'a [&'a str],
    pub extra_input_names: &'a [&'a str],
    pub target: &'a str,
    pub inputs: &'a [&'a str],
    pub outputs: &'a [&'a str],
}

pub fn gradient<'a>(request: &Request<'a>) -> NodeProto<'a> {
    let mut attribute = vec![names_attribute("xs", request.wanted_names)];
    if !request.extra_input_names.is_empty() {
        attribute.push(names_attribute("zs", request.extra_input_names));
    }
    attribute.push(AttributeProto {
        name: "y",
        s: request.target.as_bytes(),
        ..AttributeProto::default()
    });
    NodeProto {
        input: request.inputs.to_vec(),
        output: request.outputs.to_vec(),
        op_type: "Gradient",
        domain: "ai.onnx.preview.training",
        name: "gradient",
        attribute,
        ..NodeProto::default()
    }
}

pub fn plain_request<'a>(
    wanted_names: &'a [&'a str],
    target: &'a str,
    outputs: &'a [&'a str],
) -> Request<'a> {
    Request {
        wanted_names,
        extra_input_names: &[],
        target,
        inputs: wanted_names,
        outputs,
    }
}

fn input_values(feeds: &[Feed]) -> Vec<Vec<ConstantLiteral>> {
    let literal = |word: &u32| ConstantLiteral::from_bits(*word);
    feeds
        .iter()
        .map(|each| each.words.iter().map(literal).collect())
        .collect()
}

pub fn run(
    feeds: &[Feed],
    nodes: Vec<NodeProto<'_>>,
    initializer: Vec<TensorProto<'_>>,
    outputs: &[&str],
) -> Result<Vec<Output>, LowerError> {
    let graph = GraphProto {
        node: nodes,
        name: "gradient_graph",
        initializer,
        input: feeds.iter().map(live_input).collect(),
        output: outputs
            .iter()
            .map(|name| ValueInfoProto {
                name,
                ..ValueInfoProto::default()
            })
            .collect(),
        ..GraphProto::default()
    };
    let lowered = lower_graph(&graph)?;
    let values = input_values(feeds);
    let named: Vec<(&str, &[ConstantLiteral])> = feeds
        .iter()
        .zip(&values)
        .map(|(each, data)| (each.name, data.as_slice()))
        .collect();
    let output_nodes: Vec<_> = lowered
        .graph_outputs
        .iter()
        .map(|(_, node)| *node)
        .collect();
    let evaluated = evaluate_named(&lowered.program, &[], &named, &output_nodes)
        .expect("the lowered program evaluates on the cpu backend");
    Ok(lowered
        .graph_outputs
        .iter()
        .zip(&lowered.graph_output_shapes)
        .map(|((_, node), (_, shape))| {
            let data = evaluated.get(*node).expect("the output is present").0;
            (
                data.iter().map(|word| word.to_bits()).collect(),
                shape.clone(),
            )
        })
        .collect())
}

pub fn run_ok(feeds: &[Feed], nodes: Vec<NodeProto<'_>>, outputs: &[&str]) -> Vec<Output> {
    run(feeds, nodes, Vec::new(), outputs).expect("the gradient lowers and evaluates")
}

pub fn assert_words(label: &str, got: &Output, (shape, words): (&[u64], &[u32]), altered: &[u32]) {
    assert_eq!(got.1, shape, "{label}: shape");
    assert_eq!(got.0, words, "{label}: words");
    assert_ne!(
        got.0, altered,
        "{label}: the altered expectation must not match"
    );
}

pub fn refusal_words(result: Result<Vec<Output>, LowerError>) -> String {
    let error = result.expect_err("the lowering refuses this gradient");
    error.to_string().to_lowercase()
}

pub fn add_graph<'a>() -> Vec<NodeProto<'a>> {
    vec![node("Add", &["a", "b"], "c")]
}

pub fn scalar_feeds(first: u32, second: u32) -> Vec<Feed> {
    vec![feed("a", &[], &[first]), feed("b", &[], &[second])]
}
