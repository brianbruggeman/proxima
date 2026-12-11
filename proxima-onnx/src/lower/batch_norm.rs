//! `BatchNormalization` with `training_mode=1`: the batch moments are
//! reductions over every axis but the channel axis, and the body is the
//! reference's `_batchnorm_training_mode` spelled as ops that already lower
//! (`ReduceMean`, `Sub`, `Mul`, `Add`, `Sqrt`, `Div`, `Reshape`), run through
//! [`super::function::lower_body`]. The variance is the population variance
//! (divided by the count), and the running statistics blend as
//! `running * momentum + batch * (1 - momentum)`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::extra::reject;
use super::function::{BodyStep, lower_body};
use super::{FoldState, LowerError, Value, attr_float, lookup};
use crate::messages::NodeProto;

/// `BatchNormalization(X, scale, B, input_mean, input_var; training_mode = 1)`
/// into `Y` or `(Y, running_mean, running_var)`.
pub(super) fn lower_batch_norm_training(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let shape = lookup(values, node, 0)?.shape.clone();
    if shape.len() < 2 {
        let reason = "BatchNormalization lowering requires a rank >= 2 input (channel axis 1)";
        return Err(reject(node, reason.into()));
    }
    let outputs: Vec<&str> = node.output.to_vec();
    if outputs.len() != 1 && outputs.len() != 3 {
        let reason = format!(
            "BatchNormalization training mode binds 1 or 3 outputs, found {}",
            outputs.len()
        );
        return Err(reject(node, reason));
    }
    let scope = outputs[0];
    let name = |local: &str| format!("{scope}/{local}");
    let mut steps = batch_moments(node, &name, &shape);
    steps.extend(normalize_steps(node, &name, &shape, outputs[0]));
    if outputs.len() == 3 {
        steps.extend(running_steps(
            node,
            &name,
            shape[1],
            (outputs[1], outputs[2]),
        ));
    }
    lower_body(program, values, fold, &steps)
}

fn input_name<'node>(node: &NodeProto<'node>, index: usize) -> &'node str {
    node.input.get(index).copied().unwrap_or("")
}

fn channel_shape(rank: usize, channels: u64) -> Vec<i64> {
    (0..rank)
        .map(|axis| if axis == 1 { channels as i64 } else { 1 })
        .collect()
}

fn batch_moments(
    node: &NodeProto<'_>,
    name: &dyn Fn(&str) -> String,
    shape: &[u64],
) -> Vec<BodyStep> {
    let reduced: Vec<i64> = (0..shape.len() as i64).filter(|&axis| axis != 1).collect();
    let input = input_name(node, 0);
    let (mean, centered, squares, variance) = (
        name("BatchMean"),
        name("Centered"),
        name("Squares"),
        name("BatchVariance"),
    );
    alloc::vec![
        BodyStep::ints_constant(&name("ReducedAxes"), &reduced),
        BodyStep::new("ReduceMean", &[input, &name("ReducedAxes")], &[&mean]).int("keepdims", 1),
        BodyStep::new("Sub", &[input, &mean], &[&centered]),
        BodyStep::new("Mul", &[&centered, &centered], &[&squares]),
        BodyStep::new(
            "ReduceMean",
            &[&squares, &name("ReducedAxes")],
            &[&variance]
        )
        .int("keepdims", 1),
    ]
}

fn normalize_steps(
    node: &NodeProto<'_>,
    name: &dyn Fn(&str) -> String,
    shape: &[u64],
    output: &str,
) -> Vec<BodyStep> {
    let epsilon: ConstantLiteral = attr_float(node, "epsilon").unwrap_or(1e-5);
    let broadcast = name("ChannelShape");
    let (scale, bias) = (name("ScaleChannels"), name("BiasChannels"));
    let (spread, deviation, normalized, scaled) = (
        name("VarianceEpsilon"),
        name("StdDev"),
        name("Normalized"),
        name("Scaled"),
    );
    alloc::vec![
        BodyStep::ints_constant(&broadcast, &channel_shape(shape.len(), shape[1])),
        BodyStep::float_constant(&name("Epsilon"), epsilon),
        BodyStep::new("Reshape", &[input_name(node, 1), &broadcast], &[&scale]),
        BodyStep::new("Reshape", &[input_name(node, 2), &broadcast], &[&bias]),
        BodyStep::new(
            "Add",
            &[&name("BatchVariance"), &name("Epsilon")],
            &[&spread]
        ),
        BodyStep::new("Sqrt", &[&spread], &[&deviation]),
        BodyStep::new("Div", &[&name("Centered"), &deviation], &[&normalized]),
        BodyStep::new("Mul", &[&normalized, &scale], &[&scaled]),
        BodyStep::new("Add", &[&scaled, &bias], &[output]),
    ]
}

fn running_steps(
    node: &NodeProto<'_>,
    name: &dyn Fn(&str) -> String,
    channels: u64,
    outputs: (&str, &str),
) -> Vec<BodyStep> {
    let momentum: ConstantLiteral = attr_float(node, "momentum").unwrap_or(0.9);
    let complement: ConstantLiteral = 1.0 - momentum;
    let flat = name("ChannelsOnly");
    let mut steps = alloc::vec![
        BodyStep::ints_constant(&flat, &[channels as i64]),
        BodyStep::float_constant(&name("Momentum"), momentum),
        BodyStep::float_constant(&name("Complement"), complement),
    ];
    steps.extend(blend_steps(
        name,
        (&name("BatchMean"), input_name(node, 3), outputs.0),
        "Mean",
    ));
    steps.extend(blend_steps(
        name,
        (&name("BatchVariance"), input_name(node, 4), outputs.1),
        "Variance",
    ));
    steps
}

// running * momentum + batch * (1 - momentum), the batch statistic flattened to [C]
fn blend_steps(
    name: &dyn Fn(&str) -> String,
    (batch, running, output): (&str, &str, &str),
    tag: &str,
) -> Vec<BodyStep> {
    let local = |part: &str| name(&format!("{tag}{part}"));
    let (flat, kept, fresh) = (local("Flat"), local("Kept"), local("Fresh"));
    alloc::vec![
        BodyStep::new("Reshape", &[batch, &name("ChannelsOnly")], &[&flat]),
        BodyStep::new("Mul", &[running, &name("Momentum")], &[&kept]),
        BodyStep::new("Mul", &[&flat, &name("Complement")], &[&fresh]),
        BodyStep::new("Add", &[&kept, &fresh], &[output]),
    ]
}
