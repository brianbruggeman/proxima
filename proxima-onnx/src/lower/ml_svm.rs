//! `SVMRegressor` lowered through [`super::function::lower_body`] over ops that already lower,
//! following `op_svm_helper.py:70-97` and `op_svm_regressor.py`:
//!
//! - `n_supports > 0` is `SVM_SVC`: `s = 0.0`, then `s += coefficients[j] * K(x, sv[j])` in `j`
//!   order, then `s += rho[0]`. The sum is an explicit left-to-right `Add` chain seeded with
//!   `+0.0`, so the order is the reference's and a `-0.0` first term reads `+0.0`;
//! - otherwise `SVM_LINEAR`: `s = <x, coefficients> + rho[0]`, whatever `kernel_type` says;
//! - `one_class` maps the score to `1` for `s > 0` and `-1` otherwise (`:93-94`);
//! - only `post_transform` `NONE` is defined (`op_svm_regressor.py:41-43`), and an input that is
//!   not fractional is refused because the reference truncates its result to the type of `X`
//!   (`:80`).
//!
//! The kernels are in [`super::ml_svm_kernel`]. Test data stays exact: the order of the dot
//! products inside one kernel is the matmul's, not numpy's.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::mem::size_of;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::extra::reject;
use super::function::{BodyStep, lower_body};
use super::ml::scope_name;
use super::ml_linear::{floats_of, refuse_post_transform};
use super::ml_svm_kernel::{Kernel, like_steps, shared_steps, support_steps};
use super::{FoldState, LowerError, Value, attr_int, attr_str, declared_dtype, lookup};
use crate::messages::NodeProto;

const FAMILY: &str = "svm";

/// Refuses an input that is not fractional; answers whether X is wider than the constants.
pub(super) fn refuse_non_fractional(
    program: &[Op],
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<bool, LowerError> {
    let input = node.input.first().copied().unwrap_or("");
    let dtype = declared_dtype(program, values, fold, (node, input))?;
    if dtype.is_float() {
        return Ok(dtype.size_bytes() > size_of::<ConstantLiteral>());
    }
    let name = dtype.numeric_format().name().unwrap_or("an unnamed format");
    let reason = format!(
        "{} input X is {name}; the reference truncates its result to the element type of X, so only floating-point inputs lower",
        node.op_type
    );
    Err(reject(node, reason))
}

pub(super) fn feature_count(node: &NodeProto<'_>, shape: &[u64]) -> Result<usize, LowerError> {
    match shape {
        [_, columns] if *columns > 0 => Ok(*columns as usize),
        _ => Err(reject(
            node,
            format!("input shape {shape:?} is not [N, features]"),
        )),
    }
}

pub(super) fn expect_length(
    node: &NodeProto<'_>,
    (name, found): (&str, usize),
    wanted: usize,
) -> Result<(), LowerError> {
    if found == wanted {
        return Ok(());
    }
    Err(reject(
        node,
        format!("{name} has {found} entries, not the {wanted} the other attributes imply"),
    ))
}

pub(super) fn lower_svm_regressor(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    refuse_post_transform(node)?;
    refuse_non_fractional(program, values, fold, node)?;
    let features = feature_count(node, &lookup(values, node, 0)?.shape)?;
    let supports = usize::try_from(attr_int(node, "n_supports").unwrap_or(0)).unwrap_or(0);
    let body = body_steps(node, (supports, features))?;
    lower_body(program, values, fold, &body)
}

fn body_steps(
    node: &NodeProto<'_>,
    (supports, features): (usize, usize),
) -> Result<Vec<BodyStep>, LowerError> {
    let input = node.input.first().copied().unwrap_or("");
    let kernel = read_kernel(node, supports)?;
    let rho = first_rho(node)?;
    let mut steps = shared_steps(&kernel, node, input);
    steps.extend(like_steps(node, ("Zero", 0.0), input));
    steps.extend(like_steps(node, ("Rho", rho), input));
    steps.extend(match supports {
        0 => linear_steps(node, features)?,
        _ => chain_steps(&kernel, node, (supports, features))?,
    });
    steps.extend(output_steps(node));
    Ok(steps)
}

pub(super) fn first_rho(node: &NodeProto<'_>) -> Result<ConstantLiteral, LowerError> {
    let empty = || {
        reject(
            node,
            String::from("rho is empty, the reference reads rho[0]"),
        )
    };
    floats_of(node, "rho").first().copied().ok_or_else(empty)
}

pub(super) fn read_kernel(node: &NodeProto<'_>, supports: usize) -> Result<Kernel, LowerError> {
    if supports == 0 {
        return Kernel::read(node, (b"LINEAR", &[]));
    }
    let named = attr_str(node, "kernel_type").unwrap_or(b"");
    Kernel::read(node, (named, floats_of(node, "kernel_params")))
}

fn linear_steps(node: &NodeProto<'_>, features: usize) -> Result<Vec<BodyStep>, LowerError> {
    let name = |local: &str| scope_name(node, FAMILY, local);
    let input = node.input.first().copied().unwrap_or("");
    let coefficients = floats_of(node, "coefficients");
    expect_length(node, ("coefficients", coefficients.len()), features)?;
    let mut steps = column_steps(node, coefficients);
    steps.push(BodyStep::new(
        "MatMul",
        &[input, &name("Column")],
        &[&name("Dot")],
    ));
    steps.push(BodyStep::new(
        "Add",
        &[&name("Dot"), &name("Rho")],
        &[&name("Score")],
    ));
    Ok(steps)
}

fn column_steps(node: &NodeProto<'_>, coefficients: &[ConstantLiteral]) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, FAMILY, local);
    let input = node.input.first().copied().unwrap_or("");
    alloc::vec![
        BodyStep::floats_constant(&name("CoefficientsRaw"), coefficients),
        BodyStep::new(
            "CastLike",
            &[&name("CoefficientsRaw"), input],
            &[&name("Coefficients")]
        ),
        BodyStep::ints_constant(&name("CoefficientDims"), &[coefficients.len() as i64, 1]),
        BodyStep::new(
            "Reshape",
            &[&name("Coefficients"), &name("CoefficientDims")],
            &[&name("Column")]
        ),
    ]
}

fn support_data<'node>(
    node: &'node NodeProto<'_>,
    (supports, features): (usize, usize),
) -> Result<(&'node [ConstantLiteral], &'node [ConstantLiteral]), LowerError> {
    let vectors = floats_of(node, "support_vectors");
    let coefficients = floats_of(node, "coefficients");
    let wanted = supports * features;
    expect_length(node, ("support_vectors", vectors.len()), wanted)?;
    expect_length(node, ("coefficients", coefficients.len()), supports)?;
    Ok((vectors, coefficients))
}

fn chain_steps(
    kernel: &Kernel,
    node: &NodeProto<'_>,
    (supports, features): (usize, usize),
) -> Result<Vec<BodyStep>, LowerError> {
    let input = node.input.first().copied().unwrap_or("");
    let (vectors, coefficients) = support_data(node, (supports, features))?;
    let mut steps = Vec::new();
    let mut running = scope_name(node, FAMILY, "Zero");
    for (index, vector) in vectors.chunks(features).enumerate() {
        let term = term_steps(kernel, node, (input, index), (vector, coefficients[index]));
        steps.extend(term.0);
        running = add_step(node, &mut steps, &running, (index, &term.1));
    }
    let name = |local: &str| scope_name(node, FAMILY, local);
    steps.push(BodyStep::new(
        "Add",
        &[&running, &name("Rho")],
        &[&name("Score")],
    ));
    Ok(steps)
}

fn term_steps(
    kernel: &Kernel,
    node: &NodeProto<'_>,
    (input, index): (&str, usize),
    (vector, coefficient): (&[ConstantLiteral], ConstantLiteral),
) -> (Vec<BodyStep>, String) {
    let name = |local: &str| scope_name(node, FAMILY, &format!("{local}{index}"));
    let mut steps = support_steps(kernel, node, (input, index), (vector, &name("Kernel")));
    steps.extend(like_steps(
        node,
        (&format!("Coefficient{index}"), coefficient),
        input,
    ));
    steps.push(BodyStep::new(
        "Mul",
        &[&name("Coefficient"), &name("Kernel")],
        &[&name("Term")],
    ));
    (steps, name("Term"))
}

fn add_step(
    node: &NodeProto<'_>,
    steps: &mut Vec<BodyStep>,
    running: &str,
    (index, term): (usize, &str),
) -> String {
    let next = scope_name(node, FAMILY, &format!("Acc{index}"));
    steps.push(BodyStep::new("Add", &[running, term], &[&next]));
    next
}

fn output_steps(node: &NodeProto<'_>) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, FAMILY, local);
    let input = node.input.first().copied().unwrap_or("");
    let output = node.output.first().copied().unwrap_or("");
    if attr_int(node, "one_class").unwrap_or(0) == 0 {
        return alloc::vec![BodyStep::new("Identity", &[&name("Score")], &[output])];
    }
    let mut steps = alloc::vec![BodyStep::new(
        "Greater",
        &[&name("Score"), &name("Zero")],
        &[&name("Positive")]
    )];
    steps.extend(like_steps(node, ("MinusOne", -1.0), input));
    steps.push(BodyStep::new(
        "Where",
        &[&name("Positive"), &name("One"), &name("MinusOne")],
        &[output],
    ));
    steps
}
