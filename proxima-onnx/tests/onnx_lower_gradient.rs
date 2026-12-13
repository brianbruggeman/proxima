//! `Gradient` (`ai.onnx.preview.training`) lowered through
//! [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU backend. The
//! first two cases are the examples in the spec (`Operators.md`,
//! `gradient_scalar_add` and `gradient_scalar_add_and_mul`); the rest are
//! worked by hand in `PROXIMAONNX-201-203.worked.md` (G1 to G7). Each value
//! case compares output words and carries an altered-expected control that
//! must not match. The refusals are in `onnx_lower_gradient_refusals.rs`.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::messages::NodeProto;
use proxima_tensor::op::ConstantLiteral;

#[path = "support/gradient_graph.rs"]
mod gradient_graph;

use gradient_graph::{
    EIGHT, EIGHTEEN, FIVE, FOUR, FOUR_AND_HALF, Feed, HALF, MINUS_ONE, MINUS_TEN, ONE, QUARTER,
    Request, SIX, TEN, THREE, TWELVE, TWO, TWO_AND_HALF, ZERO, add_graph, assert_words, feed,
    gradient, node, plain_request, run_ok, scalar_feeds, total,
};

// spec example gradient_scalar_add (Operators.md:45896-45913): a=1, b=2, dc/da = dc/db = 1
#[test]
fn gradient_scalar_add_is_one_for_both_operands() {
    let mut nodes = add_graph();
    nodes.push(gradient(&plain_request(
        &["a", "b"],
        "c",
        &["dc_da", "dc_db"],
    )));

    let out = run_ok(&scalar_feeds(ONE, TWO), nodes, &["dc_da", "dc_db"]);

    assert_words("dc_da", &out[0], (&[], &[ONE]), &[TWO]);
    assert_words("dc_db", &out[1], (&[], &[ONE]), &[TWO]);
}

fn add_and_mul_nodes<'a>() -> Vec<NodeProto<'a>> {
    let mut nodes = add_graph();
    nodes.push(node("Mul", &["c", "a"], "d"));
    nodes.push(gradient(&plain_request(
        &["a", "b"],
        "d",
        &["dd_da", "dd_db"],
    )));
    nodes
}

// spec example gradient_scalar_add_and_mul (Operators.md:45947-45967): d = (a+b)*a, dd/da = 2a+b, dd/db = a
#[test]
fn gradient_scalar_add_and_mul_at_the_spec_point() {
    let feeds = scalar_feeds(ONE, TWO);

    let out = run_ok(&feeds, add_and_mul_nodes(), &["dd_da", "dd_db"]);

    assert_words("dd_da", &out[0], (&[], &[FOUR]), &[THREE]);
    assert_words("dd_db", &out[1], (&[], &[ONE]), &[TWO]);
}

// a=2, b=0.5 tells dd/db = a (2.0) from an unscaled dc/db (1.0), which the spec point cannot
#[test]
fn gradient_scalar_add_and_mul_at_a_second_point_scales_by_a() {
    let feeds = scalar_feeds(TWO, HALF);

    let out = run_ok(&feeds, add_and_mul_nodes(), &["dd_da", "dd_db"]);

    assert_words("dd_da", &out[0], (&[], &[FOUR_AND_HALF]), &[FOUR]);
    assert_words("dd_db", &out[1], (&[], &[TWO]), &[ONE]);
}

// the forward values 2.5 and 2.5 * 2 = 5 at the second point, to show the gradient graph shares the forward lowering
#[test]
fn gradient_graph_still_computes_the_forward_values() {
    let mut nodes = add_and_mul_nodes();
    nodes.pop();

    let out = run_ok(&scalar_feeds(TWO, HALF), nodes, &["c", "d"]);

    assert_words("c", &out[0], (&[], &[TWO_AND_HALF]), &[TWO]);
    assert_words("d", &out[1], (&[], &[FIVE]), &[FOUR]);
}

fn affine_nodes<'a>() -> Vec<NodeProto<'a>> {
    vec![
        node("Mul", &["x", "w"], "m"),
        node("Add", &["m", "b"], "s"),
        total("s", "y"),
        gradient(&plain_request(
            &["x", "w", "b"],
            "y",
            &["dy_dx", "dy_dw", "dy_db"],
        )),
    ]
}

// worked G3: dy/dx = w, dy/dw = x, dy/db sums the broadcast axis
#[test]
fn gradient_of_summed_affine_layer_matches_the_hand_derivative() {
    let feeds = [
        feed("x", &[2, 2], &[ONE, TWO, THREE, FOUR]),
        feed("w", &[2, 2], &[HALF, MINUS_ONE, TWO, QUARTER]),
        feed("b", &[2], &[ONE, MINUS_ONE]),
    ];

    let out = run_ok(&feeds, affine_nodes(), &["dy_dx", "dy_dw", "dy_db"]);

    let weights = [HALF, MINUS_ONE, TWO, QUARTER];
    assert_words(
        "dy_dx",
        &out[0],
        (&[2, 2], &weights),
        &[ONE, MINUS_ONE, TWO, QUARTER],
    );
    assert_words(
        "dy_dw",
        &out[1],
        (&[2, 2], &[ONE, TWO, THREE, FOUR]),
        &[ONE, TWO, FOUR, THREE],
    );
    assert_words("dy_db", &out[2], (&[2], &[TWO, TWO]), &[ONE, ONE]);
}

// worked G4: tanh(0) = 0 and tanh(+-10) rounds to +-1, so t * (1 - t * t) is zero; compared with ==, the sign of zero follows op order
#[test]
fn gradient_of_tanh_squared_is_zero_where_tanh_is_exact_or_saturated() {
    let nodes = vec![
        node("Tanh", &["x"], "t"),
        node("Mul", &["t", "t"], "q"),
        total("q", "y"),
        gradient(&plain_request(&["x"], "y", &["dy_dx"])),
    ];

    let out = run_ok(
        &[feed("x", &[3], &[ZERO, TEN, MINUS_TEN])],
        nodes,
        &["dy_dx"],
    );

    let values: Vec<ConstantLiteral> = out[0]
        .0
        .iter()
        .map(|word| ConstantLiteral::from_bits(*word))
        .collect();
    assert_eq!(out[0].1, [3]);
    assert!(values.iter().all(|value| *value == 0.0), "{values:?}");
    assert!(
        values.iter().all(|value| *value != 1.0),
        "control: the derivative of t alone is not the answer"
    );
}

fn chain_feeds() -> Vec<Feed> {
    vec![
        feed("A", &[2, 2], &[ONE, TWO, THREE, FOUR]),
        feed("B", &[2, 2], &[ONE, ZERO, ONE, ONE]),
        feed("C", &[2, 2], &[TWO, ONE, ZERO, ONE]),
    ]
}

fn chain_nodes<'a>(request: &Request<'a>) -> Vec<NodeProto<'a>> {
    vec![
        node("MatMul", &["A", "B"], "P"),
        node("MatMul", &["P", "C"], "Q"),
        total("Q", "y"),
        gradient(request),
    ]
}

// worked G5: y = sum(A @ B @ C) with A=[[1,2],[3,4]], B=[[1,0],[1,1]], C=[[2,1],[0,1]]
#[test]
fn gradient_of_a_matmul_chain_matches_the_hand_derivative() {
    let request = plain_request(&["A", "B", "C"], "y", &["dy_dA", "dy_dB", "dy_dC"]);

    let out = run_ok(&chain_feeds(), chain_nodes(&request), request.outputs);

    assert_words(
        "dy_dA",
        &out[0],
        (&[2, 2], &[THREE, FOUR, THREE, FOUR]),
        &[THREE, FOUR, FOUR, THREE],
    );
    assert_words(
        "dy_dB",
        &out[1],
        (&[2, 2], &[TWELVE, FOUR, EIGHTEEN, SIX]),
        &[TWELVE, FOUR, SIX, EIGHTEEN],
    );
    assert_words(
        "dy_dC",
        &out[2],
        (&[2, 2], &[TEN, TEN, SIX, SIX]),
        &[TEN, TEN, SIX, TEN],
    );
}

// worked G5b: C is a zs name, so the node has three inputs and two outputs
#[test]
fn gradient_with_zs_outputs_one_gradient_per_xs_name() {
    let request = Request {
        wanted_names: &["A", "B"],
        extra_input_names: &["C"],
        target: "y",
        inputs: &["A", "B", "C"],
        outputs: &["dy_dA", "dy_dB"],
    };

    let out = run_ok(&chain_feeds(), chain_nodes(&request), request.outputs);

    assert_eq!(out.len(), 2);
    assert_words(
        "dy_dA",
        &out[0],
        (&[2, 2], &[THREE, FOUR, THREE, FOUR]),
        &[FOUR, FOUR, THREE, FOUR],
    );
    assert_words(
        "dy_dB",
        &out[1],
        (&[2, 2], &[TWELVE, FOUR, EIGHTEEN, SIX]),
        &[TWELVE, FOUR, SIX, SIX],
    );
}

// worked G6: u feeds nothing, so its gradient is zero shaped like u, present and not absent
#[test]
fn gradient_of_an_unreached_x_is_zeros_shaped_like_x() {
    let nodes = vec![
        node("Mul", &["a", "a"], "q"),
        total("q", "y"),
        gradient(&plain_request(&["a", "u"], "y", &["dy_da", "dy_du"])),
    ];
    let feeds = [
        feed("a", &[2], &[ONE, TWO]),
        feed("u", &[2, 3], &[ONE, TWO, THREE, FOUR, FIVE, SIX]),
    ];

    let out = run_ok(&feeds, nodes, &["dy_da", "dy_du"]);

    assert_words("dy_da", &out[0], (&[2], &[TWO, FOUR]), &[TWO, TWO]);
    assert_words(
        "dy_du",
        &out[1],
        (&[2, 3], &[ZERO; 6]),
        &[ONE, ZERO, ZERO, ZERO, ZERO, ZERO],
    );
}

// worked G7, the spec's H case (Operators.md:45774-45791, value-at rule :45824-45843). the spec contradicts itself: :45765-45767 says H cannot be in xs, :45774-45791 puts it there; this follows the second
#[test]
fn gradient_with_an_intermediate_x_is_taken_at_the_node_input_values() {
    let request = Request {
        wanted_names: &["H", "Z"],
        extra_input_names: &[],
        target: "Y",
        inputs: &["H_1", "Z_1"],
        outputs: &["dY_dH", "dY_dZ"],
    };
    let nodes = vec![
        node("Mul", &["W", "X"], "H"),
        node("Mul", &["H", "Z"], "p"),
        total("p", "Y"),
        gradient(&request),
    ];
    let feeds = [
        feed("W", &[2], &[ONE, TWO]),
        feed("X", &[2], &[THREE, FOUR]),
        feed("Z", &[2], &[ONE, ONE]),
        feed("H_1", &[2], &[HALF, MINUS_ONE]),
        feed("Z_1", &[2], &[TWO, QUARTER]),
    ];

    let out = run_ok(&feeds, nodes, request.outputs);

    assert_words("dY_dH", &out[0], (&[2], &[TWO, QUARTER]), &[THREE, EIGHT]);
    assert_words(
        "dY_dZ",
        &out[1],
        (&[2], &[HALF, MINUS_ONE]),
        &[THREE, EIGHT],
    );
}

// a non-scalar y is summed first (a ones seed): the lowering's convention, the spec states no seed
#[test]
fn gradient_of_a_vector_y_sums_it_by_convention() {
    let nodes = vec![
        node("Mul", &["x", "x"], "q"),
        gradient(&plain_request(&["x"], "q", &["dq_dx"])),
    ];

    let out = run_ok(&[feed("x", &[2], &[ONE, TWO])], nodes, &["dq_dx"]);

    assert_words("dq_dx", &out[0], (&[2], &[TWO, FOUR]), &[ONE, TWO]);
}
