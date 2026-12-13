//! `Gradient` cases the lowering refuses by name: an x read only through
//! `Gather`, a bitwise body, and a node whose counts do not fit its
//! attributes. Each refusal is checked by the words it must carry
//! (worked G8a and G8b), and a word it never says is the control.

#[path = "support/gradient_graph.rs"]
mod gradient_graph;

use gradient_graph::{
    FLOAT_ELEMENT, Feed, INT32_ELEMENT, INT64_ELEMENT, ONE, THREE, TWO, add_graph, feed, gradient,
    node, plain_request, refusal_words, run, scalar_feeds, total,
};
use proxima_onnx::messages::{AttributeProto, TensorProto};

fn assert_names(message: &str, words: &[&str]) {
    for word in words {
        assert!(message.contains(word), "{word:?} missing from {message}");
    }
    assert!(
        !message.contains("wrongword"),
        "control: a word the refusal never says"
    );
}

fn index_tensor() -> TensorProto<'static> {
    TensorProto {
        dims: vec![3],
        data_type: INT64_ELEMENT,
        int64_data: vec![1, 0, 1],
        name: "indices",
        ..TensorProto::default()
    }
}

// worked G8a: y = x1 + x0 + x1 has dense gradient [1, 2, 0], which autograd returns only as gathered rows, so it is refused
#[test]
fn gradient_of_an_x_read_only_through_gather_is_refused_by_name() {
    let mut gather = node("Gather", &["x", "indices"], "g");
    gather.attribute.push(AttributeProto {
        name: "axis",
        ..AttributeProto::default()
    });
    let nodes = vec![
        gather,
        total("g", "y"),
        gradient(&plain_request(&["x"], "y", &["dy_dx"])),
    ];
    let feeds = [feed("x", &[3], &[ONE, TWO, THREE])];

    let message = refusal_words(run(&feeds, nodes, vec![index_tensor()], &["dy_dx"]));

    assert_names(&message, &["gradient", "gather", "[3]"]);
}

// worked G8b: a bitwise body has no adjoint rule, and the refusal names the op it crossed
#[test]
fn gradient_through_a_bitwise_body_is_refused_by_name() {
    let mut cast = node("Cast", &["m"], "f");
    cast.attribute.push(AttributeProto {
        name: "to",
        i: i64::from(FLOAT_ELEMENT),
        ..AttributeProto::default()
    });
    let nodes = vec![
        node("BitwiseAnd", &["x", "x"], "m"),
        cast,
        total("f", "y"),
        gradient(&plain_request(&["x"], "y", &["dy_dx"])),
    ];
    let integers = Feed {
        element: INT32_ELEMENT,
        ..feed("x", &[2], &[ONE, TWO])
    };

    let message = refusal_words(run(&[integers], nodes, Vec::new(), &["dy_dx"]));

    assert_names(&message, &["gradient", "bitwiseand", "[2]"]);
}

#[test]
fn gradient_with_more_outputs_than_xs_names_is_refused() {
    let mut nodes = add_graph();
    nodes.push(gradient(&plain_request(
        &["a", "b"],
        "c",
        &["dc_da", "dc_db", "extra"],
    )));

    let message = refusal_words(run(&scalar_feeds(ONE, TWO), nodes, Vec::new(), &["dc_da"]));

    assert_names(&message, &["gradient", "3 outputs", "2 xs"]);
}
