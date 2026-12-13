//! `Gradient` (`ai.onnx.preview.training`): the partial derivatives of `y`
//! with respect to the tensors named in `xs`, taken at the values the node's
//! inputs carry. It adds no autodiff of its own: the subgraph from `xs`/`zs`
//! to `y` is lowered inline through [`super::lower_subgraph_nodes`] with the
//! names rebound to the node's inputs, `y` is closed into a rank-0 loss by
//! [`super::extra::lower_reduce_sum`], and
//! [`proxima_autograd::adjoint::differentiate_wanted`] returns the
//! backward program, which replaces the lowered one. The shapes it reads come from the fold's
//! incremental [`proxima_tensor::ShapeTable`], fed only the ops appended since the last gradient.
//!
//! The spec states no seed for a non-scalar `y`; summing `y` first (a ones
//! seed) is this lowering's convention, not spec text.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_autograd::adjoint::{Differentiated, differentiate_wanted};
use proxima_tensor::{NodeId, Op, Shapes, TensorError};

use super::extra::{lower_reduce_sum, reject};
use super::generate::constant_of;
use super::{
    FoldState, LowerError, Value, bind_output, dtype_or_error, find_attr, lookup_by_name,
    lookup_materialized, lower_subgraph_nodes,
};
use crate::messages::{AttributeProto, GraphProto, NodeProto};

type Operands = Vec<(String, Value)>;
type Saved = Vec<(String, Option<Value>)>;

struct Plan {
    names: Vec<String>,
    differentiated: usize,
    target: String,
}

fn utf8_name(node: &NodeProto<'_>, attribute: &str, bytes: &[u8]) -> Result<String, LowerError> {
    core::str::from_utf8(bytes)
        .map(ToString::to_string)
        .map_err(|_| {
            reject(
                node,
                format!("Gradient attribute {attribute:?} holds a name that is not utf-8"),
            )
        })
}

fn name_list(node: &NodeProto<'_>, attribute: &str) -> Result<Vec<String>, LowerError> {
    let Some(found) = find_attr(node, attribute) else {
        return Ok(Vec::new());
    };
    found
        .strings
        .iter()
        .map(|bytes| utf8_name(node, attribute, bytes))
        .collect()
}

fn target_name(node: &NodeProto<'_>) -> Result<String, LowerError> {
    let found = find_attr(node, "y").map(|attribute| attribute.s);
    match found {
        Some(bytes) if !bytes.is_empty() => utf8_name(node, "y", bytes),
        _ => Err(reject(
            node,
            "Gradient needs a non-empty y attribute".to_string(),
        )),
    }
}

impl Plan {
    fn read(node: &NodeProto<'_>) -> Result<Self, LowerError> {
        let mut names = name_list(node, "xs")?;
        let differentiated = names.len();
        names.extend(name_list(node, "zs")?);
        let target = target_name(node)?;
        let fits = differentiated > 0
            && node.input.len() == names.len()
            && node.output.len() <= differentiated;
        if !fits {
            return Err(reject(
                node,
                shape_of_counts(node, differentiated, names.len()),
            ));
        }
        Ok(Self {
            names,
            differentiated,
            target,
        })
    }

    fn operands(
        &self,
        program: &mut Vec<Op>,
        values: &BTreeMap<String, Value>,
        node: &NodeProto<'_>,
    ) -> Result<Operands, LowerError> {
        let mut operands = Vec::new();
        for (index, name) in self.names.iter().enumerate() {
            let value = lookup_materialized(program, values, node, index)?;
            operands.push((name.clone(), value));
        }
        Ok(operands)
    }
}

fn shape_of_counts(node: &NodeProto<'_>, differentiated: usize, named: usize) -> String {
    format!(
        "Gradient has {} inputs and {} outputs for {differentiated} xs and {} zs names: it needs one input per xs and zs name, one output at most per xs name, and a non-empty xs",
        node.input.len(),
        node.output.len(),
        named - differentiated
    )
}

/// The nodes of `scope` that `target` depends on, cut at `stops` (the xs and
/// zs names, which the node's inputs supply), in their original order.
fn subgraph<'scope>(
    scope: &[NodeProto<'scope>],
    stops: &BTreeSet<&str>,
    target: &str,
) -> GraphProto<'scope> {
    let mut needed: BTreeSet<&str> = BTreeSet::from([target]);
    let mut kept = Vec::new();
    for candidate in scope.iter().rev() {
        let wanted = candidate.output.iter().any(|name| needed.contains(name));
        let cut = candidate.output.iter().any(|name| stops.contains(name));
        if wanted && !cut {
            needed.extend(candidate.input.iter().copied());
            kept.push(candidate.clone());
        }
    }
    kept.reverse();
    GraphProto {
        node: kept,
        ..GraphProto::default()
    }
}

fn rebind(
    values: &mut BTreeMap<String, Value>,
    operands: &Operands,
    body: &GraphProto<'_>,
) -> Saved {
    let produced = body
        .node
        .iter()
        .flat_map(|inner| inner.output.iter().map(|name| (*name).to_string()));
    let names: BTreeSet<String> = operands
        .iter()
        .map(|(name, _)| name.clone())
        .chain(produced)
        .collect();
    let saved = names
        .into_iter()
        .map(|name| {
            let outer = values.get(&name).cloned();
            (name, outer)
        })
        .collect();
    for (name, value) in operands {
        values.insert(name.clone(), value.clone());
    }
    saved
}

fn restore(values: &mut BTreeMap<String, Value>, saved: Saved) {
    for (name, outer) in saved {
        match outer {
            Some(value) => values.insert(name, value),
            None => values.remove(&name),
        };
    }
}

/// The subgraph lowered inline, then `target` summed to a rank-0 loss that
/// is the program's last op (the adjoint keeps `program[..=loss]`).
fn lower_loss(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    (target, body): (&str, &GraphProto<'_>),
) -> Result<NodeId, LowerError> {
    lower_subgraph_nodes(program, values, fold, body)?;
    let loss_name = format!("{target}:gradient_loss");
    let reduce = NodeProto {
        input: alloc::vec![target],
        output: alloc::vec![loss_name.as_str()],
        op_type: "ReduceSum",
        name: node.name,
        attribute: alloc::vec![AttributeProto {
            name: "keepdims",
            ..AttributeProto::default()
        }],
        ..NodeProto::default()
    };
    lower_reduce_sum(program, values, fold, &reduce)?;
    let loss = lookup_by_name(values, &loss_name, node.op_type, node.name)?.node;
    if loss.0 as usize + 1 != program.len() {
        return Err(reject(
            node,
            format!("the loss over {target:?} is not the last op"),
        ));
    }
    Ok(loss)
}

fn refusal(
    node: &NodeProto<'_>,
    (wanted, body): (&Operands, &GraphProto<'_>),
    error: &impl core::fmt::Display,
) -> LowerError {
    let shapes: Vec<String> = wanted
        .iter()
        .map(|(name, value)| format!("{name} {:?}", value.shape))
        .collect();
    let ops: Vec<&str> = body.node.iter().map(|inner| inner.op_type).collect();
    reject(
        node,
        format!(
            "Gradient with respect to {} through ops [{}] cannot be differentiated: {error}",
            shapes.join(", "),
            ops.join(", ")
        ),
    )
}

/// The shapes of every op lowered so far, feeding the fold's table only the ops appended since
/// its last read.
fn shapes_so_far(program: &[Op], fold: &mut FoldState) -> Result<Shapes, TensorError> {
    for op in program.iter().skip(fold.shaped) {
        fold.shape_table.push(op)?;
        fold.shaped += 1;
    }
    Ok(fold.shape_table.shapes())
}

fn differentiate(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    loss: NodeId,
    (wanted, body): (&Operands, &GraphProto<'_>),
    shapes: &Shapes,
) -> Result<Differentiated, LowerError> {
    let ids: Vec<NodeId> = wanted.iter().map(|(_, value)| value.node).collect();
    let mut result = differentiate_wanted(program, loss, &ids, shapes)
        .map_err(|error| refusal(node, (wanted, body), &error))?;
    *program = core::mem::take(&mut result.program);
    Ok(result)
}

/// An x the loss does not reach has no entry: its gradient is zero, shaped
/// like x. An x read only through a gather has only gathered rows, which no
/// public call densifies, so it is refused by name.
fn gradient_node(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    result: &Differentiated,
    (name, operand): &(String, Value),
) -> Result<NodeId, LowerError> {
    if let Some(found) = result.gradient_of(operand.node) {
        return Ok(found);
    }
    if result.gathered_gradients_of(operand.node).next().is_some() {
        let reason = format!(
            "Gradient of {name:?} with shape {:?} is read only through Gather, which has no dense gradient here",
            operand.shape
        );
        return Err(reject(node, reason));
    }
    let dtype = dtype_or_error(program, operand.node, node)?;
    Ok(constant_of(program, dtype, &operand.shape, 0.0))
}

fn bind_gradients(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    result: &Differentiated,
    wanted: &Operands,
) -> Result<(), LowerError> {
    for (index, operand) in wanted.iter().enumerate() {
        if node.output.get(index).is_none_or(|name| name.is_empty()) {
            continue;
        }
        let gradient = gradient_node(program, node, result, operand)?;
        bind_output(values, node, index, gradient, operand.1.shape.clone());
    }
    Ok(())
}

/// `Gradient(inputs...; xs, zs, y)` over `scope`, the nodes of the enclosing
/// graph that come before it.
pub(super) fn lower_gradient(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    scope: &[NodeProto<'_>],
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let plan = Plan::read(node)?;
    let operands = plan.operands(program, values, node)?;
    let stops: BTreeSet<&str> = plan.names.iter().map(String::as_str).collect();
    let body = subgraph(scope, &stops, &plan.target);
    let saved = rebind(values, &operands, &body);
    let loss = lower_loss(program, values, fold, node, (&plan.target, &body));
    restore(values, saved);
    let wanted: Operands = operands[..plan.differentiated].to_vec();
    let loss = loss?;
    if fold.shaped > program.len() {
        return Err(reject(
            node,
            "the program shrank under the shape table".to_string(),
        ));
    }
    let shapes =
        shapes_so_far(program, fold).map_err(|error| refusal(node, (&wanted, &body), &error))?;
    let result = differentiate(program, node, loss, (&wanted, &body), &shapes)?;
    bind_gradients(program, values, node, &result, &wanted)
}

/// A `Gradient` reached without its enclosing graph (a function-body step).
pub(super) fn refuse_unscoped(node: &NodeProto<'_>) -> Result<(), LowerError> {
    Err(reject(
        node,
        "Gradient names tensors of its enclosing graph, so it lowers only where that graph's node list is in hand".to_string(),
    ))
}
