//! `TreeEnsembleRegressor` (`ai.onnx.ml`, opset 3) lowered through the chain
//! builder [`super::tree_ensemble_unroll`], following
//! `op_tree_ensemble_regressor.py`:
//!
//! - the trees come from [`super::tree_ensemble_legacy`];
//! - `SUM` and `AVERAGE` add the reached leaf weights per target, `MIN` and
//!   `MAX` fold them from the largest or smallest finite value (`:76-95`);
//! - `AVERAGE` divides after the sum by the tree count (`:100-101`), and
//!   `base_values` are added last, undivided (`:103-105`);
//! - `post_transform` other than `NONE` is refused (`:107-109`), and so is an
//!   input whose element type is not fractional, since the reference truncates
//!   its result to the type of `X` (`:61`).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::extra::reject;
use super::function::lower_body;
use super::tree_ensemble::Aggregate;
use super::tree_ensemble_legacy::{Entry, bases_named, entries_named, legacy_forest};
use super::tree_ensemble_unroll::Unroll;
use super::{FoldState, LowerError, Value, attr_int, attr_str, declared_dtype};
use crate::messages::NodeProto;
use proxima_tensor::Op;

fn refuse_post_transform(node: &NodeProto<'_>) -> Result<(), LowerError> {
    let named = attr_str(node, "post_transform").unwrap_or(b"NONE");
    if named.is_empty() || named == b"NONE" {
        return Ok(());
    }
    let shown = String::from_utf8_lossy(named);
    let reason =
        format!("post_transform {shown:?} is not defined by the reference; only \"NONE\" lowers");
    Err(reject(node, reason))
}

fn refuse_integer_input(
    program: &[Op],
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = node.input.first().copied().unwrap_or("");
    let dtype = declared_dtype(program, values, fold, (node, input))?;
    if dtype.is_float() {
        return Ok(());
    }
    let name = dtype.numeric_format().name().unwrap_or("an unnamed format");
    let reason = format!(
        "TreeEnsembleRegressor input X is {name}; the reference truncates its result to the element type of X, so only fractional inputs lower"
    );
    Err(reject(node, reason))
}

fn aggregate_of(node: &NodeProto<'_>) -> Result<Aggregate, LowerError> {
    let named = attr_str(node, "aggregate_function").unwrap_or(b"SUM");
    let code = match named {
        b"" | b"SUM" => 1,
        b"AVERAGE" => 0,
        b"MIN" => 2,
        b"MAX" => 3,
        other => {
            let shown = String::from_utf8_lossy(other);
            let reason = format!("aggregate_function {shown:?} is not AVERAGE, SUM, MIN or MAX");
            return Err(reject(node, reason));
        }
    };
    Aggregate::from_code(code)
        .ok_or_else(|| reject(node, String::from("aggregate_function has no code")))
}

fn target_count(node: &NodeProto<'_>) -> Result<usize, LowerError> {
    let declared = attr_int(node, "n_targets").unwrap_or(0);
    usize::try_from(declared)
        .ok()
        .filter(|count| *count > 0)
        .ok_or_else(|| {
            reject(
                node,
                format!("n_targets {declared} is not a positive count"),
            )
        })
}

fn entries_of(node: &NodeProto<'_>, targets: usize) -> Result<Vec<Entry>, LowerError> {
    let names = [
        "target_treeids",
        "target_nodeids",
        "target_ids",
        "target_weights",
    ];
    entries_named(node, names, ("n_targets", targets))
}

pub(super) fn lower_tree_ensemble_regressor(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    refuse_post_transform(node)?;
    refuse_integer_input(program, values, fold, node)?;
    let targets = target_count(node)?;
    let entries = entries_of(node, targets)?;
    let mut forest = legacy_forest(node, &entries, targets, aggregate_of(node)?)?;
    forest.bases = bases_named(node, ("n_targets", targets))?;
    let output = node.output.first().copied().unwrap_or("");
    let body = Unroll::new(&forest, node)
        .finish(output)
        .map_err(|reason| reject(node, reason))?;
    lower_body(program, values, fold, &body)
}
