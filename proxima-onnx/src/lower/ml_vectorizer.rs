//! `FeatureVectorizer` lowered through [`super::function::lower_body`] over ops
//! that already lower. The reference (`op_feature_vectorizer.py:12-31`) reshapes
//! a rank 1 input to a column, cuts each input to its `inputdimensions` entry
//! (`a[:, :cut]`, a `Slice` on axis 1) or zero-pads it up to that entry (a `Pad`
//! of the tail of axis 1), then concatenates on axis 1. Inputs and dimensions
//! pair up as `zip(strict=False)` does: the shorter list decides.
//!
//! A rank above 2, a scalar, a dimension below 1 and inputs of different element
//! types are refused by name: `Concat` does not promote as `np.concatenate` does.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::function::{BodyStep, lower_body};
use super::ml::scope_name;
use super::string_tensor::refuse;
use super::{FoldState, LowerError, Value, attr_ints, declared_dtype, lookup};
use crate::messages::NodeProto;

/// One input's rank and the extent of its last axis, and the cut it is fitted to.
struct Branch {
    rank: usize,
    width: u64,
    cut: i64,
}

fn read_branch(
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    (index, cut): (usize, i64),
) -> Result<Branch, LowerError> {
    let shape = &lookup(values, node, index)?.shape;
    if shape.is_empty() || shape.len() > 2 {
        let rank = shape.len();
        let reason = format!("input {index} has shape {shape:?} of rank {rank}, not 1 or 2");
        return Err(refuse(node, reason));
    }
    if cut < 1 {
        let reason = format!("inputdimensions entry {index} is {cut}, below 1");
        return Err(refuse(node, reason));
    }
    let width = match shape.as_slice() {
        [_, columns] => *columns,
        _ => 1,
    };
    Ok(Branch {
        rank: shape.len(),
        width,
        cut,
    })
}

fn refuse_mixed(
    program: &[Op],
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
    count: usize,
) -> Result<(), LowerError> {
    let first = node.input.first().copied().unwrap_or("");
    let lead = declared_dtype(program, values, fold, (node, first))?;
    for name in node.input.iter().take(count) {
        let dtype = declared_dtype(program, values, fold, (node, name))?;
        if dtype != lead {
            let reason =
                format!("inputs mix element {lead:?} and {dtype:?}, which Concat does not promote");
            return Err(refuse(node, reason));
        }
    }
    Ok(())
}

pub(super) fn lower_feature_vectorizer(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let dimensions = attr_ints(node, "inputdimensions").unwrap_or_default();
    let count = dimensions.len().min(node.input.len());
    if count == 0 {
        let reason = String::from("no input pairs with an inputdimensions entry");
        return Err(refuse(node, reason));
    }
    let branches = dimensions
        .iter()
        .copied()
        .enumerate()
        .take(count)
        .map(|pair| read_branch(values, node, pair))
        .collect::<Result<Vec<_>, _>>()?;
    refuse_mixed(program, values, fold, node, count)?;
    let body = vectorizer_steps(node, &branches);
    lower_body(program, values, fold, &body)
}

fn vectorizer_steps(node: &NodeProto<'_>, branches: &[Branch]) -> Vec<BodyStep> {
    let output = node.output.first().copied().unwrap_or("");
    let mut steps = Vec::new();
    let mut fitted = Vec::new();
    for (index, branch) in branches.iter().enumerate() {
        steps.extend(branch_steps(node, index, branch));
        fitted.push(scope_name(
            node,
            "feature_vectorizer",
            &format!("Fit{index}"),
        ));
    }
    let refs: Vec<&str> = fitted.iter().map(String::as_str).collect();
    steps.push(BodyStep::new("Concat", &refs, &[output]).int("axis", 1));
    steps
}

fn branch_steps(node: &NodeProto<'_>, index: usize, branch: &Branch) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, "feature_vectorizer", &format!("{local}{index}"));
    let input = node.input.get(index).copied().unwrap_or("");
    let mut steps = Vec::new();
    let mut source = input.to_string();
    if branch.rank == 1 {
        source = name("Rows");
        steps.push(BodyStep::ints_constant(&name("Column"), &[-1, 1]));
        steps.push(BodyStep::new(
            "Reshape",
            &[input, &name("Column")],
            &[&source],
        ));
    }
    steps.extend(fit_steps(&name, &source, branch));
    steps
}

fn fit_steps(name: &dyn Fn(&str) -> String, source: &str, branch: &Branch) -> Vec<BodyStep> {
    let fit = name("Fit");
    let grow = branch.cut - branch.width as i64;
    if grow > 0 {
        return alloc::vec![
            BodyStep::ints_constant(&name("Pads"), &[0, 0, 0, grow]),
            BodyStep::new("Pad", &[source, &name("Pads")], &[&fit]),
        ];
    }
    alloc::vec![
        BodyStep::ints_constant(&name("Starts"), &[0]),
        BodyStep::ints_constant(&name("Ends"), &[branch.cut]),
        BodyStep::ints_constant(&name("Axes"), &[1]),
        BodyStep::new(
            "Slice",
            &[source, &name("Starts"), &name("Ends"), &name("Axes")],
            &[&fit]
        ),
    ]
}
