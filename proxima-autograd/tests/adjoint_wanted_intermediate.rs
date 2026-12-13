//! `Differentiated` also answers for wanted nodes that are not `Op::Input`
//! (an intermediate `h` the caller asks about), the shape the ONNX
//! `ai.onnx.preview.training.Gradient` spec allows for its `xs`
//! (onnx-v1.23.2 Operators.md, the "H" example).
//!
//! Worked by hand: `h = x * w`, `loss = sum(h * c)`, so `d loss / d h = c`
//! and `d loss / d x = w * c` (product rule, each factor's partner).
//! With x = [3, 4], w = [0.5, -2], c = [2, 0.25]: h = [1.5, -8],
//! `d loss / d h` = [2, 0.25], `d loss / d x` = [1, -0.5]; all exact.
#![allow(clippy::unwrap_used, clippy::expect_used)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

use proxima_autograd::adjoint::{differentiate, differentiate_wanted};
use proxima_numeric::{DType, NumericFormat};
use proxima_tensor::Evaluated;
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::map::{self, IndexMap};
use proxima_tensor::op::{self, Extent, Keep, NodeId, Op, Reduce, ReduceInit, ScalarOp};

macro_rules! read {
    ($evaluated:expr, $node:expr) => {
        $evaluated.get($node).expect("node evaluated").0.to_vec()
    };
}

struct Graph {
    program: Vec<Op>,
    dtype: DType,
}

impl Graph {
    fn new(format: NumericFormat) -> Self {
        let dtype = format.to_dtype().expect("the element format is a scalar");
        Self {
            program: Vec::new(),
            dtype,
        }
    }

    fn input(&mut self, name: &str) -> NodeId {
        let op = Op::Input {
            dtype: self.dtype,
            shape: vec![Extent::Static(2)],
            name: Some(name.into()),
        };
        op::append(&mut self.program, op)
    }

    fn multiply(&mut self, left: NodeId, right: NodeId) -> NodeId {
        let identity = IndexMap::Affine(map::projection(1, &[0]));
        let op = Op::Elementwise {
            dtype: self.dtype,
            body: ScalarOp::Multiply,
            operands: vec![(left, identity.clone()), (right, identity)],
            name: None,
        };
        op::append(&mut self.program, op)
    }

    fn sum(&mut self, operand: NodeId) -> NodeId {
        let op = Op::Reduce(Reduce {
            dtype: self.dtype,
            body: ScalarOp::Add,
            init: ReduceInit::Zero,
            operand,
            in_map: IndexMap::Affine(map::projection(1, &[0])),
            out_map: IndexMap::Affine(map::projection(1, &[])),
            keep: Keep::Reduce,
            name: None,
        });
        op::append(&mut self.program, op)
    }
}

struct Chain {
    graph: Graph,
    hidden: NodeId,
    input: NodeId,
    loss: NodeId,
}

fn table_row(position: usize) -> NumericFormat {
    NumericFormat::every()
        .nth(position)
        .expect("the format table has this row")
}

fn chain() -> Chain {
    // the first row past the wire-tagged table is the untagged element row
    let mut graph = Graph::new(table_row(NumericFormat::ALL.len()));
    let input = graph.input("x");
    let weight = graph.input("w");
    let scale = graph.input("c");
    let hidden = graph.multiply(input, weight);
    let product = graph.multiply(hidden, scale);
    let loss = graph.sum(product);
    Chain {
        graph,
        hidden,
        input,
        loss,
    }
}

fn evaluate(program: &[Op], nodes: &[NodeId]) -> Evaluated {
    evaluate_named(
        program,
        &[],
        &[
            ("x", &[3.0, 4.0][..]),
            ("w", &[0.5, -2.0][..]),
            ("c", &[2.0, 0.25][..]),
        ],
        nodes,
    )
    .expect("adjoint program evaluates")
}

#[test]
fn wanted_intermediate_gradient_equals_its_downstream_factor() {
    let Chain {
        graph,
        hidden,
        input,
        loss,
    } = chain();

    let differentiated =
        differentiate_wanted(&graph.program, loss, &[hidden, input]).expect("differentiates");
    let hidden_gradient = differentiated
        .gradient_of(hidden)
        .expect("hidden is wanted and reached");
    let input_gradient = differentiated
        .gradient_of(input)
        .expect("input is wanted and reached");

    let evaluated = evaluate(&differentiated.program, &[hidden_gradient, input_gradient]);
    assert_eq!(read!(evaluated, hidden_gradient), vec![2.0, 0.25]);
    assert_eq!(read!(evaluated, input_gradient), vec![1.0, -0.5]);
}

#[test]
fn altered_expected_gradient_of_the_intermediate_does_not_match() {
    let Chain {
        graph,
        hidden,
        loss,
        ..
    } = chain();

    let differentiated =
        differentiate_wanted(&graph.program, loss, &[hidden]).expect("differentiates");
    let hidden_gradient = differentiated
        .gradient_of(hidden)
        .expect("hidden is wanted and reached");

    let evaluated = evaluate(&differentiated.program, &[hidden_gradient]);
    assert_ne!(read!(evaluated, hidden_gradient), vec![0.5, -2.0]);
    assert_ne!(read!(evaluated, hidden_gradient), vec![1.0, -0.5]);
}

#[test]
fn unwanted_intermediate_and_plain_differentiate_keep_returning_none() {
    let Chain {
        graph,
        hidden,
        input,
        loss,
    } = chain();

    let scoped = differentiate_wanted(&graph.program, loss, &[input]).expect("differentiates");
    let plain = differentiate(&graph.program, loss).expect("differentiates");

    assert!(
        scoped.gradient_of(hidden).is_none(),
        "hidden was not asked for"
    );
    assert!(
        plain.gradient_of(hidden).is_none(),
        "plain covers inputs only"
    );
    assert!(plain.gradient_of(input).is_some());
}

#[test]
fn wanted_node_the_loss_does_not_reach_returns_none() {
    let mut graph = Graph::new(table_row(NumericFormat::ALL.len()));
    let input = graph.input("x");
    let weight = graph.input("w");
    let unreached = graph.multiply(weight, weight);
    let product = graph.multiply(input, weight);
    let loss = graph.sum(product);

    let differentiated =
        differentiate_wanted(&graph.program, loss, &[unreached, product]).expect("differentiates");

    assert!(differentiated.gradient_of(unreached).is_none());
    assert!(
        differentiated.gradient_of(product).is_some(),
        "control: a reached wanted node is present"
    );
}
