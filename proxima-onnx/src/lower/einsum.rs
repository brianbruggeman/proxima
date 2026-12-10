//! `Einsum`: the equation parsed into one label per operand axis, then built
//! as a chain of [`ScalarOp::Multiply`] reads over the label union followed by
//! one [`ScalarOp::Add`] [`Op::Reduce`] over the summed labels. A repeated
//! label inside one operand is one iteration axis read through two operand
//! axes (a diagonal); `...` expands to right-aligned broadcast labels. A
//! label a final transpose still has to reorder is read back through one
//! identity [`Op::Elementwise`]. No new `Op` and no new [`ScalarOp`]; the
//! contraction builder is the one `MatMul` uses (see `lower_matmul`).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_numeric::DType;
use proxima_tensor::{
    IndexMap, IndexPattern, Keep, NodeId, Op, Reduce, ReduceInit, ScalarOp, append, projection,
};

use super::extra::{bind_value, reject};
use super::{
    LowerError, Value, build_elementwise_dtype, dtype_or_error, find_attr, identity_pattern,
    lookup_materialized, plain_value,
};
use crate::messages::NodeProto;

const ELLIPSIS_BASE: u32 = 256;

enum Piece {
    Letter(u32),
    Ellipsis,
}

struct Equation {
    inputs: Vec<Vec<u32>>,
    output: Vec<u32>,
}

struct Tensor {
    node: NodeId,
    labels: Vec<u32>,
}

fn pieces(text: &str) -> Result<Vec<Piece>, String> {
    let mut found = Vec::new();
    let mut dots = 0;
    for symbol in text.chars().filter(|symbol| !symbol.is_whitespace()) {
        match symbol {
            '.' => {
                dots += 1;
                if dots == 3 {
                    found.push(Piece::Ellipsis);
                    dots = 0;
                }
            }
            letter if letter.is_ascii_alphabetic() && dots == 0 => {
                found.push(Piece::Letter(u32::from(letter)));
            }
            other => return Err(format!("unexpected {other:?}")),
        }
    }
    if dots != 0 {
        return Err("a '.' that is not part of '...'".to_string());
    }
    Ok(found)
}

fn ellipsis_width(terms: &[Piece], rank: usize) -> Result<usize, String> {
    let letters = terms
        .iter()
        .filter(|piece| matches!(piece, Piece::Letter(_)))
        .count();
    let ellipses = terms.len() - letters;
    match (ellipses, rank.checked_sub(letters)) {
        (0, Some(0)) => Ok(0),
        (1, Some(width)) => Ok(width),
        _ => Err(format!(
            "{letters} letters and {ellipses} ellipses do not describe a rank {rank} operand"
        )),
    }
}

fn expand(terms: &[Piece], width: usize, wide: usize) -> Vec<u32> {
    let mut labels = Vec::new();
    for piece in terms {
        match piece {
            Piece::Letter(letter) => labels.push(*letter),
            Piece::Ellipsis => labels.extend((wide - width..wide).map(ellipsis_label)),
        }
    }
    labels
}

fn ellipsis_label(index: usize) -> u32 {
    ELLIPSIS_BASE + index as u32
}

fn label_name(label: u32) -> String {
    match char::from_u32(label).filter(|_| label < ELLIPSIS_BASE) {
        Some(letter) => letter.to_string(),
        None => "...".to_string(),
    }
}

fn explicit_output(text: &str, wide: usize, inputs: &[Vec<u32>]) -> Result<Vec<u32>, String> {
    let labels = expand(&pieces(text)?, wide, wide);
    for (position, label) in labels.iter().enumerate() {
        if !inputs.iter().any(|term| term.contains(label)) {
            return Err(format!(
                "output label {} is in no input",
                label_name(*label)
            ));
        }
        if labels[..position].contains(label) {
            return Err(format!("output label {} repeats", label_name(*label)));
        }
    }
    Ok(labels)
}

// numpy's implicit form: the broadcast axes, then every letter seen exactly once, sorted
fn implicit_output(wide: usize, inputs: &[Vec<u32>]) -> Vec<u32> {
    let mut seen: BTreeMap<u32, usize> = BTreeMap::new();
    for label in inputs.iter().flatten() {
        *seen.entry(*label).or_default() += 1;
    }
    let letters = seen
        .iter()
        .filter(|&(label, &count)| count == 1 && *label < ELLIPSIS_BASE)
        .map(|(label, _)| *label);
    (0..wide).map(ellipsis_label).chain(letters).collect()
}

fn parse(text: &str, ranks: &[usize]) -> Result<Equation, String> {
    let (left, right) = match text.split_once("->") {
        Some((left, right)) => (left, Some(right)),
        None => (text, None),
    };
    let terms: Vec<&str> = left.split(',').collect();
    if terms.len() != ranks.len() {
        return Err(format!(
            "{} terms for {} operands",
            terms.len(),
            ranks.len()
        ));
    }
    let parsed = terms
        .iter()
        .map(|term| pieces(term))
        .collect::<Result<Vec<_>, _>>()?;
    let widths = parsed
        .iter()
        .zip(ranks)
        .map(|(term, &rank)| ellipsis_width(term, rank))
        .collect::<Result<Vec<_>, _>>()?;
    let wide = widths.iter().copied().max().unwrap_or(0);
    let inputs: Vec<Vec<u32>> = parsed
        .iter()
        .zip(&widths)
        .map(|(term, &width)| expand(term, width, wide))
        .collect();
    let output = match right {
        Some(text) => explicit_output(text, wide, &inputs)?,
        None => implicit_output(wide, &inputs),
    };
    Ok(Equation { inputs, output })
}

fn label_extents(
    node: &NodeProto<'_>,
    text: &str,
    equation: &Equation,
    operands: &[Value],
) -> Result<BTreeMap<u32, u64>, LowerError> {
    let mut extents = BTreeMap::new();
    let axes = equation.inputs.iter().zip(operands);
    for (labels, value) in axes {
        for (&label, &extent) in labels.iter().zip(&value.shape) {
            let known = *extents.entry(label).or_insert(extent);
            if known != extent {
                let name = label_name(label);
                let reason =
                    format!("Einsum equation {text:?}: label {name} spans {known} and {extent}");
                return Err(reject(node, reason));
            }
        }
    }
    Ok(extents)
}

fn position(labels: &[u32], label: u32) -> u16 {
    labels
        .iter()
        .position(|&candidate| candidate == label)
        .map_or(0, |found| found as u16)
}

fn pattern_of(space: &[u32], labels: &[u32]) -> IndexPattern {
    let axes: Vec<u16> = labels.iter().map(|&label| position(space, label)).collect();
    projection(space.len() as u16, &axes)
}

fn distinct(labels: &[u32]) -> Vec<u32> {
    let mut space: Vec<u32> = Vec::new();
    for &label in labels {
        if !space.contains(&label) {
            space.push(label);
        }
    }
    space
}

fn identity_read(
    program: &mut Vec<Op>,
    dtype: DType,
    source: NodeId,
    pattern: IndexPattern,
) -> NodeId {
    let operands = alloc::vec![(source, IndexMap::Affine(pattern))];
    build_elementwise_dtype(program, dtype, ScalarOp::Identity, operands)
}

fn read_first(program: &mut Vec<Op>, dtype: DType, value: &Value, labels: &[u32]) -> Tensor {
    let space = distinct(labels);
    if space.len() == labels.len() {
        return Tensor {
            node: value.node,
            labels: space,
        };
    }
    let node = identity_read(program, dtype, value.node, pattern_of(&space, labels));
    Tensor {
        node,
        labels: space,
    }
}

fn multiply_next(
    program: &mut Vec<Op>,
    dtype: DType,
    accumulated: &Tensor,
    next: (NodeId, &[u32]),
) -> Tensor {
    let mut space = accumulated.labels.clone();
    for &label in next.1 {
        if !space.contains(&label) {
            space.push(label);
        }
    }
    let lhs = pattern_of(&space, &accumulated.labels);
    let rhs = pattern_of(&space, next.1);
    let operands = alloc::vec![
        (accumulated.node, IndexMap::Affine(lhs)),
        (next.0, IndexMap::Affine(rhs)),
    ];
    let node = build_elementwise_dtype(program, dtype, ScalarOp::Multiply, operands);
    Tensor {
        node,
        labels: space,
    }
}

fn sum_to(program: &mut Vec<Op>, dtype: DType, source: &Tensor, kept: Vec<u32>) -> Tensor {
    let reduce = Reduce {
        dtype,
        body: ScalarOp::Add,
        init: ReduceInit::Zero,
        operand: source.node,
        in_map: IndexMap::Affine(identity_pattern(source.labels.len())),
        out_map: IndexMap::Affine(pattern_of(&source.labels, &kept)),
        keep: Keep::Reduce,
        name: Some("einsum".to_string()),
    };
    Tensor {
        node: append(program, Op::Reduce(reduce)),
        labels: kept,
    }
}

fn finish(program: &mut Vec<Op>, dtype: DType, product: Tensor, output: &[u32]) -> NodeId {
    let kept: Vec<u32> = product
        .labels
        .iter()
        .copied()
        .filter(|label| output.contains(label))
        .collect();
    let summed = if kept.len() < product.labels.len() {
        sum_to(program, dtype, &product, kept)
    } else {
        product
    };
    if summed.labels == output {
        return summed.node;
    }
    identity_read(
        program,
        dtype,
        summed.node,
        pattern_of(output, &summed.labels),
    )
}

fn equation_text(node: &NodeProto<'_>) -> Result<String, LowerError> {
    let attribute = find_attr(node, "equation")
        .ok_or_else(|| reject(node, "Einsum has no equation attribute".to_string()))?;
    let text = core::str::from_utf8(attribute.s)
        .map_err(|_| reject(node, "Einsum equation is not valid text".to_string()))?;
    Ok(text.trim().to_string())
}

pub(super) fn lower_einsum(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let operands = (0..node.input.len())
        .map(|index| lookup_materialized(program, values, node, index))
        .collect::<Result<Vec<_>, _>>()?;
    let first = operands
        .first()
        .ok_or_else(|| reject(node, "Einsum needs at least one operand".to_string()))?;
    let dtype = dtype_or_error(program, first.node, node)?;
    let text = equation_text(node)?;
    let ranks: Vec<usize> = operands.iter().map(|value| value.shape.len()).collect();
    let equation = parse(&text, &ranks)
        .map_err(|why| reject(node, format!("Einsum equation {text:?}: {why}")))?;
    let extents = label_extents(node, &text, &equation, &operands)?;
    let mut product = read_first(program, dtype, first, &equation.inputs[0]);
    for (value, labels) in operands.iter().zip(&equation.inputs).skip(1) {
        product = multiply_next(program, dtype, &product, (value.node, labels));
    }
    let id = finish(program, dtype, product, &equation.output);
    let shape = equation.output.iter().map(|label| extents[label]).collect();
    bind_value(values, node, plain_value(id, shape));
    Ok(())
}
