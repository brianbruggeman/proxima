//! `FlexAttention` (preview opset 1): the schema's own function body, built
//! from the node's inputs and attributes the way its context-dependent
//! builder does (onnx `defs/preview/defs.cc`), and lowered through
//! [`super::function::lower_body`]. The optional `score_mod` and `prob_mod`
//! subgraphs are lowered in place between the body's stages, so every op they
//! name reuses its own lowering. A modifier the builder would not inline (an
//! absent attribute or a pass-through graph) becomes an `Identity`, and a
//! modifier whose names clash with the enclosing graph is refused by name.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::extra::reject;
use super::function::{BodyStep, lower_body};
use super::{
    FoldState, LowerError, Value, attr_int, attribute_dtype, branch_value, declared_dtype,
    find_attr, lookup, lookup_by_name, lower_node, lower_subgraph_nodes, onnx_dtype_to_op_dtype,
};
use crate::messages::{AttributeProto, GraphProto, NodeProto};

const PRECISION_IDS: [i64; 4] = [1, 10, 11, 16];

/// `FlexAttention(Q, K, V)` into `Y`.
pub(super) fn lower_flex_attention(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    check_inputs(values, node)?;
    let (precision, widened) = softmax_precision(program, values, fold, node)?;
    let scope = node.output.first().copied().unwrap_or(node.name);
    let name = |local: &str| format!("{scope}/{local}");
    lower_body(program, values, fold, &head_steps(node, &name, precision))?;
    let score = (name("SoftmaxCast"), name("ScoreAfterScoreMod"));
    inline_modifier(
        program,
        values,
        fold,
        (node, "score_mod"),
        (&score.0, &score.1),
    )?;
    let softmax = BodyStep::new("Softmax", &[&score.1], &[&name("Prob")]).int("axis", 3);
    lower_body(program, values, fold, &[softmax])?;
    let prob = (name("Prob"), name("ProbAfterProbMod"));
    inline_modifier(
        program,
        values,
        fold,
        (node, "prob_mod"),
        (&prob.0, &prob.1),
    )?;
    let tail = output_steps(node, &name, (precision, widened));
    lower_body(program, values, fold, &tail)
}

fn check_inputs(values: &BTreeMap<String, Value>, node: &NodeProto<'_>) -> Result<(), LowerError> {
    for (index, label) in ["Q", "K", "V"].into_iter().enumerate() {
        let rank = lookup(values, node, index)?.shape.len();
        if rank != 4 {
            let reason = format!("FlexAttention {label} must be rank 4, found rank {rank}");
            return Err(reject(node, reason));
        }
    }
    Ok(())
}

// the schema defaults softmax to the wide type unless the inputs already are the widest
fn softmax_precision(
    program: &[Op],
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(i64, bool), LowerError> {
    let dtype_of = |index: usize| {
        let input = node.input.get(index).copied().unwrap_or("");
        declared_dtype(program, values, fold, (node, input))
    };
    let query = dtype_of(0)?;
    if dtype_of(1)? != query || dtype_of(2)? != query {
        let reason = "FlexAttention Q, K and V must share one element type".to_string();
        return Err(reject(node, reason));
    }
    let fallback = if query == onnx_dtype_to_op_dtype(11) {
        11
    } else {
        1
    };
    let id = attr_int(node, "softmax_precision").unwrap_or(fallback);
    if !PRECISION_IDS.contains(&id) {
        let reason = format!("FlexAttention softmax_precision {id} names no softmax element type");
        return Err(reject(node, reason));
    }
    Ok((id, attribute_dtype(node, "softmax_precision", id)? != query))
}

fn head_steps(
    node: &NodeProto<'_>,
    name: &dyn Fn(&str) -> String,
    precision: i64,
) -> Vec<BodyStep> {
    let input = |index: usize| node.input.get(index).copied().unwrap_or("");
    let mut steps = shape_steps(input(0), input(1), name);
    steps.extend(align_steps(input(1), "K", name));
    steps.extend(align_steps(input(2), "V", name));
    steps.extend(scale_steps(node, name));
    steps.extend(score_steps(input(0), name, precision));
    steps
}

fn shape_steps(query: &str, key: &str, name: &dyn Fn(&str) -> String) -> Vec<BodyStep> {
    let (batch, kv_len) = (name("BatchSize"), name("KVSeqLen"));
    let (q_heads, kv_heads) = (name("QNumHeads"), name("KVNumHeads"));
    alloc::vec![
        BodyStep::new("Shape", &[query], &[&batch])
            .int("start", 0)
            .int("end", 1),
        BodyStep::new("Shape", &[key], &[&kv_len])
            .int("start", -2)
            .int("end", -1),
        BodyStep::new("Shape", &[query], &[&q_heads])
            .int("start", 1)
            .int("end", 2),
        BodyStep::new("Shape", &[key], &[&kv_heads])
            .int("start", 1)
            .int("end", 2),
        BodyStep::new("Div", &[&q_heads, &kv_heads], &[&name("KVRepeat")]),
        BodyStep::ints_constant(&name("Axis2"), &[2]),
    ]
}

// [B, Hkv, S, E] -> [B, Hq, S, E]: each K/V head is shared by a contiguous group of query heads
fn align_steps(source: &str, tag: &str, name: &dyn Fn(&str) -> String) -> Vec<BodyStep> {
    let local = |part: &str| name(&format!("{tag}{part}"));
    let (unsqueezed, head, expand_shape) = (
        local("Unsqueezed"),
        local("HeadSize1D"),
        local("ExpandShape"),
    );
    let (expanded, aligned_shape) = (local("Expanded"), local("AlignedShape"));
    let (batch, kv_len) = (name("BatchSize"), name("KVSeqLen"));
    let (q_heads, kv_heads, repeat) = (name("QNumHeads"), name("KVNumHeads"), name("KVRepeat"));
    alloc::vec![
        BodyStep::new("Unsqueeze", &[source, &name("Axis2")], &[&unsqueezed]),
        BodyStep::new("Shape", &[source], &[&head])
            .int("start", 3)
            .int("end", 4),
        BodyStep::new(
            "Concat",
            &[&batch, &kv_heads, &repeat, &kv_len, &head],
            &[&expand_shape]
        )
        .int("axis", 0),
        BodyStep::new("Expand", &[&unsqueezed, &expand_shape], &[&expanded]),
        BodyStep::new(
            "Concat",
            &[&batch, &q_heads, &kv_len, &head],
            &[&aligned_shape]
        )
        .int("axis", 0),
        BodyStep::new(
            "Reshape",
            &[&expanded, &aligned_shape],
            &[&local("Aligned")]
        ),
    ]
}

// scale defaults to 1 / sqrt(head_size), kept in the wide type and applied as sqrt(scale) to Q and K
fn scale_steps(node: &NodeProto<'_>, name: &dyn Fn(&str) -> String) -> Vec<BodyStep> {
    let query = node.input.first().copied().unwrap_or("");
    let (scale, root, narrow) = (
        name("ScaleFactorF32"),
        name("ScaleFactorSqrtF32"),
        name("ScaleFactorSqrt"),
    );
    let mut steps = match find_attr(node, "scale") {
        Some(attribute) => alloc::vec![BodyStep::float_constant_from(&scale, attribute)],
        None => default_scale_steps(query, &scale, name),
    };
    steps.push(BodyStep::new("Sqrt", &[&scale], &[&root]));
    steps.push(BodyStep::new("CastLike", &[&root, query], &[&narrow]));
    steps
}

fn default_scale_steps(query: &str, scale: &str, name: &dyn Fn(&str) -> String) -> Vec<BodyStep> {
    let (size, wide, root) = (
        name("QKHeadSize"),
        name("QKHeadSizeF"),
        name("SqrtHeadSize"),
    );
    alloc::vec![
        BodyStep::new("Shape", &[query], &[&size])
            .int("start", 3)
            .int("end", 4),
        BodyStep::new("Cast", &[&size], &[&wide]).int("to", 1),
        BodyStep::new("Sqrt", &[&wide], &[&root]),
        BodyStep::new("Reciprocal", &[&root], &[scale]),
    ]
}

fn score_steps(query: &str, name: &dyn Fn(&str) -> String, precision: i64) -> Vec<BodyStep> {
    let narrow = name("ScaleFactorSqrt");
    let (scaled_q, scaled_k, transposed) = (name("QScaled"), name("KScaled"), name("KTranspose"));
    let score = name("Score");
    alloc::vec![
        BodyStep::new("Mul", &[query, &narrow], &[&scaled_q]),
        BodyStep::new("Mul", &[&name("KAligned"), &narrow], &[&scaled_k]),
        BodyStep::new("Transpose", &[&scaled_k], &[&transposed]).ints("perm", &[0, 1, 3, 2]),
        BodyStep::new("MatMul", &[&scaled_q, &transposed], &[&score]),
        BodyStep::new("Cast", &[&score], &[&name("SoftmaxCast")]).int("to", precision),
    ]
}

fn output_steps(
    node: &NodeProto<'_>,
    name: &dyn Fn(&str) -> String,
    (precision, widened): (i64, bool),
) -> Vec<BodyStep> {
    let output = node.output.first().copied().unwrap_or("");
    let prob = name("ProbAfterProbMod");
    let aligned = name("VAligned");
    if !widened {
        return alloc::vec![BodyStep::new("MatMul", &[&prob, &aligned], &[output])];
    }
    let query = node.input.first().copied().unwrap_or("");
    let (wide_v, wide_y) = (name("VSp"), name("YSp"));
    alloc::vec![
        BodyStep::new("Cast", &[&aligned], &[&wide_v]).int("to", precision),
        BodyStep::new("MatMul", &[&prob, &wide_v], &[&wide_y]),
        BodyStep::new("CastLike", &[&wide_y, query], &[output]),
    ]
}

fn inline_modifier(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    (node, attribute): (&NodeProto<'_>, &str),
    (from, to): (&str, &str),
) -> Result<(), LowerError> {
    let graph = find_attr(node, attribute).and_then(|found| found.g.as_ref());
    let Some(graph) = graph.filter(|graph| !is_pass_through(graph)) else {
        let alias = [BodyStep::new("Identity", &[from], &[to])];
        return lower_body(program, values, fold, &alias);
    };
    if graph.input.len() != 1 || graph.output.len() != 1 {
        let reason = format!("FlexAttention {attribute} needs exactly one input and one output");
        return Err(reject(node, reason));
    }
    refuse_clashes(values, node, attribute, graph)?;
    let bound = lookup_by_name(values, from, node.op_type, node.name)?.clone();
    values.insert(graph.input[0].name.to_string(), bound);
    lower_initializers(program, values, fold, graph)?;
    lower_subgraph_nodes(program, values, fold, graph)?;
    let result = branch_value(program, values, fold, node, graph.output[0].name)?;
    values.insert(to.to_string(), result);
    Ok(())
}

fn is_pass_through(graph: &GraphProto<'_>) -> bool {
    graph.node.is_empty()
        && graph.initializer.is_empty()
        && graph.input.len() == 1
        && graph.output.len() == 1
        && graph.input[0].name == graph.output[0].name
}

fn refuse_clashes(
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    attribute: &str,
    graph: &GraphProto<'_>,
) -> Result<(), LowerError> {
    let declared = graph
        .input
        .iter()
        .map(|info| info.name)
        .chain(graph.initializer.iter().map(|tensor| tensor.name))
        .chain(
            graph
                .node
                .iter()
                .flat_map(|inner| inner.output.iter().copied()),
        );
    for local in declared {
        if values.contains_key(local) {
            let reason = format!(
                "FlexAttention {attribute} declares {local:?}, already bound in the enclosing graph"
            );
            return Err(reject(node, reason));
        }
    }
    Ok(())
}

// a subgraph initializer is a constant the body reads by name
fn lower_initializers(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    graph: &GraphProto<'_>,
) -> Result<(), LowerError> {
    for tensor in &graph.initializer {
        let constant = NodeProto {
            output: alloc::vec![tensor.name],
            op_type: "Constant",
            attribute: alloc::vec![AttributeProto {
                name: "value",
                t: Some(tensor.clone()),
                ..AttributeProto::default()
            }],
            ..NodeProto::default()
        };
        lower_node(program, values, fold, &constant)?;
    }
    Ok(())
}
