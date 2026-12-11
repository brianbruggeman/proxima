//! `RoiAlign` (opset 16) as a function body over ops that already lower: per axis the sample
//! positions, the clamped corner indices and the corner weights come from `Floor`, `Where` and
//! the elementwise ops, each corner is one `Gather` of the flattened `X` at
//! `((batch * C + c) * H + y) * W + x`, and the bins reduce with `ReduceMean` (avg) or
//! `ReduceMax` over the individually weighted corner terms (max), as
//! `onnx/reference/ops/op_roi_align.py` does.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::extra::reject;
use super::function::{BodyStep, lower_body};
use super::{FoldState, LowerError, Value, attr_float, attr_int, attr_str, lookup};
use crate::messages::NodeProto;

const INT64_CODE: i64 = 7;
const FLOAT_CODE: i64 = 1;

#[derive(Clone, Copy)]
enum Pooling {
    Avg,
    Max,
}

struct Geometry {
    rois: usize,
    channels: usize,
    height: usize,
    width: usize,
    pooled_height: usize,
    pooled_width: usize,
    ratio: usize,
    half_pixel: bool,
    pooling: Pooling,
}

struct AxisSpec<'spec> {
    tag: &'spec str,
    columns: (i64, i64),
    pooled: usize,
    extent: usize,
    shape: [i64; 4],
}

/// `RoiAlign(X, rois, batch_indices)` into `Y [num_rois, C, output_height, output_width]`.
pub(super) fn lower_roi_align(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let geometry = read_geometry(values, node)?;
    let body = body_steps(node, &geometry);
    lower_body(program, values, fold, &body)
}

fn text_or<'node>(node: &'node NodeProto<'_>, name: &str, default: &'node str) -> &'node str {
    attr_str(node, name)
        .and_then(|raw| core::str::from_utf8(raw).ok())
        .unwrap_or(default)
}

fn read_geometry(
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<Geometry, LowerError> {
    let data = lookup(values, node, 0)?.shape.clone();
    let rois = lookup(values, node, 1)?.shape.clone();
    if data.len() != 4 || rois.len() != 2 || rois[1] != 4 {
        let reason = format!("RoiAlign X {data:?} must be rank 4 and rois {rois:?} must be [R, 4]");
        return Err(reject(node, reason));
    }
    let ratio = attr_int(node, "sampling_ratio").unwrap_or(1);
    if ratio <= 0 {
        let reason = format!(
            "RoiAlign sampling_ratio {ratio} is adaptive on roi data; only a positive ratio is lowered"
        );
        return Err(reject(node, reason));
    }
    let pooling = match text_or(node, "mode", "avg") {
        "avg" => Pooling::Avg,
        "max" => Pooling::Max,
        other => {
            return Err(reject(
                node,
                format!("RoiAlign mode {other:?} is not avg or max"),
            ));
        }
    };
    let half_pixel = match text_or(node, "coordinate_transformation_mode", "half_pixel") {
        "half_pixel" => true,
        "output_half_pixel" => false,
        other => {
            let reason = format!("RoiAlign coordinate_transformation_mode {other:?} is not known");
            return Err(reject(node, reason));
        }
    };
    Ok(Geometry {
        rois: rois[0] as usize,
        channels: data[1] as usize,
        height: data[2] as usize,
        width: data[3] as usize,
        pooled_height: attr_int(node, "output_height").unwrap_or(1) as usize,
        pooled_width: attr_int(node, "output_width").unwrap_or(1) as usize,
        ratio: ratio as usize,
        half_pixel,
        pooling,
    })
}

fn body_steps(node: &NodeProto<'_>, geometry: &Geometry) -> Vec<BodyStep> {
    let scope = node.output.first().copied().unwrap_or(node.name);
    let rois = geometry.rois as i64;
    let samples_h = (geometry.pooled_height * geometry.ratio) as i64;
    let samples_w = (geometry.pooled_width * geometry.ratio) as i64;
    let vertical = AxisSpec {
        tag: "y",
        columns: (1, 3),
        pooled: geometry.pooled_height,
        extent: geometry.height,
        shape: [rois, 1, samples_h, 1],
    };
    let horizontal = AxisSpec {
        tag: "x",
        columns: (0, 2),
        pooled: geometry.pooled_width,
        extent: geometry.width,
        shape: [rois, 1, 1, samples_w],
    };
    let mut steps = shared_steps(node, scope, geometry);
    steps.extend(axis_steps(node, scope, geometry, &vertical));
    steps.extend(axis_steps(node, scope, geometry, &horizontal));
    steps.extend(base_steps(node, scope, geometry));
    steps.extend(corner_steps(scope));
    steps.extend(pool_steps(node, scope, geometry));
    steps
}

fn shared_steps(node: &NodeProto<'_>, scope: &str, geometry: &Geometry) -> Vec<BodyStep> {
    let name = |local: &str| format!("{scope}/{local}");
    let offset = if geometry.half_pixel { 0.5 } else { 0.0 };
    let scale = attr_float(node, "spatial_scale").unwrap_or(1.0);
    alloc::vec![
        BodyStep::float_constant(&name("scale"), scale),
        BodyStep::float_constant(&name("offset"), offset),
        BodyStep::float_constant(&name("one"), 1.0),
        BodyStep::float_constant(&name("zero"), 0.0),
        BodyStep::float_constant(&name("neg1"), -1.0),
    ]
}

fn sample_offsets(pooled: usize, ratio: usize) -> Vec<ConstantLiteral> {
    (0..pooled)
        .flat_map(|bin| {
            (0..ratio).map(move |at| {
                bin as ConstantLiteral + (at as ConstantLiteral + 0.5) / ratio as ConstantLiteral
            })
        })
        .collect()
}

fn axis_steps(
    node: &NodeProto<'_>,
    scope: &str,
    geometry: &Geometry,
    axis: &AxisSpec<'_>,
) -> Vec<BodyStep> {
    let mut steps = position_steps(node, scope, geometry, axis);
    steps.extend(corner_weight_steps(scope, axis));
    steps
}

fn position_steps(
    node: &NodeProto<'_>,
    scope: &str,
    geometry: &Geometry,
    axis: &AxisSpec<'_>,
) -> Vec<BodyStep> {
    let tag = axis.tag;
    let shared = |local: &str| format!("{scope}/{local}");
    let own = |local: &str| format!("{scope}/{tag}/{local}");
    let rois = node.input.get(1).copied().unwrap_or("");
    let size = if geometry.half_pixel {
        own("size0")
    } else {
        own("size")
    };
    let mut steps = alloc::vec![
        BodyStep::ints_constant(&own("lo_col"), &[axis.columns.0]),
        BodyStep::ints_constant(&own("hi_col"), &[axis.columns.1]),
        BodyStep::new("Gather", &[rois, &own("lo_col")], &[&own("s0")]).int("axis", 1),
        BodyStep::new("Gather", &[rois, &own("hi_col")], &[&own("e0")]).int("axis", 1),
        BodyStep::new("Mul", &[&own("s0"), &shared("scale")], &[&own("s1")]),
        BodyStep::new("Mul", &[&own("e0"), &shared("scale")], &[&own("e1")]),
        BodyStep::new("Sub", &[&own("s1"), &shared("offset")], &[&own("start")]),
        BodyStep::new("Sub", &[&own("e1"), &shared("offset")], &[&own("end")]),
        BodyStep::new("Sub", &[&own("end"), &own("start")], &[&own("size0")]),
    ];
    if !geometry.half_pixel {
        steps.push(BodyStep::new(
            "Max",
            &[&own("size0"), &shared("one")],
            &[&own("size")],
        ));
    }
    steps.extend([
        BodyStep::float_constant(&own("pooled"), axis.pooled as ConstantLiteral),
        BodyStep::new("Div", &[&size, &own("pooled")], &[&own("bin")]),
        BodyStep::floats_constant(
            &own("offsets"),
            &sample_offsets(axis.pooled, geometry.ratio),
        ),
        BodyStep::new("Mul", &[&own("bin"), &own("offsets")], &[&own("span")]),
        BodyStep::new("Add", &[&own("start"), &own("span")], &[&own("pos")]),
    ]);
    steps
}

fn corner_weight_steps(scope: &str, axis: &AxisSpec<'_>) -> Vec<BodyStep> {
    let tag = axis.tag;
    let shared = |local: &str| format!("{scope}/{local}");
    let own = |local: &str| format!("{scope}/{tag}/{local}");
    let mut steps = alloc::vec![
        BodyStep::float_constant(&own("extent"), axis.extent as ConstantLiteral),
        BodyStep::float_constant(&own("last"), (axis.extent - 1) as ConstantLiteral),
        BodyStep::new("Less", &[&own("pos"), &shared("neg1")], &[&own("under")]),
        BodyStep::new("Greater", &[&own("pos"), &own("extent")], &[&own("over")]),
        BodyStep::new("Or", &[&own("under"), &own("over")], &[&own("bad")]),
        BodyStep::new("Cast", &[&own("bad")], &[&own("badf")]).int("to", FLOAT_CODE),
        BodyStep::new("Sub", &[&shared("one"), &own("badf")], &[&own("valid")]),
        BodyStep::new("Max", &[&own("pos"), &shared("zero")], &[&own("p")]),
        BodyStep::new("Floor", &[&own("p")], &[&own("low")]),
        BodyStep::new("Less", &[&own("low"), &own("last")], &[&own("inside")]),
        BodyStep::new(
            "Where",
            &[&own("inside"), &own("low"), &own("last")],
            &[&own("lowc")]
        ),
        BodyStep::new("Add", &[&own("low"), &shared("one")], &[&own("low1")]),
        BodyStep::new(
            "Where",
            &[&own("inside"), &own("low1"), &own("last")],
            &[&own("highc")]
        ),
        BodyStep::new(
            "Where",
            &[&own("inside"), &own("p"), &own("last")],
            &[&own("pc")]
        ),
        BodyStep::new("Sub", &[&own("pc"), &own("lowc")], &[&own("frac")]),
        BodyStep::new("Sub", &[&shared("one"), &own("frac")], &[&own("rest")]),
        BodyStep::new("Mul", &[&own("rest"), &own("valid")], &[&own("w_lo")]),
        BodyStep::new("Mul", &[&own("frac"), &own("valid")], &[&own("w_hi")]),
        BodyStep::new("Cast", &[&own("lowc")], &[&own("i_lo")]).int("to", INT64_CODE),
        BodyStep::new("Cast", &[&own("highc")], &[&own("i_hi")]).int("to", INT64_CODE),
        BodyStep::ints_constant(&own("shape"), &axis.shape),
    ];
    for local in ["w_lo", "w_hi", "i_lo", "i_hi"] {
        steps.push(BodyStep::new(
            "Reshape",
            &[&own(local), &own("shape")],
            &[&own(&format!("{local}4"))],
        ));
    }
    steps
}

fn base_steps(node: &NodeProto<'_>, scope: &str, geometry: &Geometry) -> Vec<BodyStep> {
    let name = |local: &str| format!("{scope}/{local}");
    let data = node.input.first().copied().unwrap_or("");
    let batch = node.input.get(2).copied().unwrap_or("");
    let plane = (geometry.height * geometry.width) as i64;
    let channels = geometry.channels as i64;
    let channel_ids: Vec<i64> = (0..channels).collect();
    alloc::vec![
        BodyStep::ints_constant(&name("batch_shape"), &[geometry.rois as i64, 1]),
        BodyStep::ints_constant(&name("channels"), &[channels]),
        BodyStep::ints_constant(&name("channel_ids"), &channel_ids),
        BodyStep::ints_constant(&name("plane"), &[plane]),
        BodyStep::ints_constant(&name("width"), &[geometry.width as i64]),
        BodyStep::ints_constant(&name("base_shape"), &[geometry.rois as i64, channels, 1, 1]),
        BodyStep::ints_constant(&name("flat_shape"), &[-1]),
        BodyStep::new(
            "Reshape",
            &[batch, &name("batch_shape")],
            &[&name("batch2")]
        ),
        BodyStep::new(
            "Mul",
            &[&name("batch2"), &name("channels")],
            &[&name("batch_c")]
        ),
        BodyStep::new(
            "Add",
            &[&name("batch_c"), &name("channel_ids")],
            &[&name("plane_id")]
        ),
        BodyStep::new(
            "Mul",
            &[&name("plane_id"), &name("plane")],
            &[&name("plane_off")]
        ),
        BodyStep::new(
            "Reshape",
            &[&name("plane_off"), &name("base_shape")],
            &[&name("base")]
        ),
        BodyStep::new("Reshape", &[data, &name("flat_shape")], &[&name("flat")]),
    ]
}

fn corner_steps(scope: &str) -> Vec<BodyStep> {
    let name = |local: &str| format!("{scope}/{local}");
    let mut steps = Vec::new();
    for (row, vertical) in ["i_lo4", "i_hi4"].into_iter().enumerate() {
        for (column, horizontal) in ["i_lo4", "i_hi4"].into_iter().enumerate() {
            let corner = format!("c{row}{column}");
            let (wy, wx) = (["w_lo4", "w_hi4"][row], ["w_lo4", "w_hi4"][column]);
            let at = |local: &str| name(&format!("{corner}/{local}"));
            steps.extend([
                BodyStep::new(
                    "Mul",
                    &[&name(&format!("y/{vertical}")), &name("width")],
                    &[&at("row")],
                ),
                BodyStep::new(
                    "Add",
                    &[&at("row"), &name(&format!("x/{horizontal}"))],
                    &[&at("pos")],
                ),
                BodyStep::new("Add", &[&name("base"), &at("pos")], &[&at("idx")]),
                BodyStep::new("Gather", &[&name("flat"), &at("idx")], &[&at("value")])
                    .int("axis", 0),
                BodyStep::new(
                    "Mul",
                    &[&name(&format!("y/{wy}")), &name(&format!("x/{wx}"))],
                    &[&at("weight")],
                ),
                BodyStep::new("Mul", &[&at("weight"), &at("value")], &[&at("term")]),
            ]);
        }
    }
    steps
}

fn pool_steps(node: &NodeProto<'_>, scope: &str, geometry: &Geometry) -> Vec<BodyStep> {
    let name = |local: &str| format!("{scope}/{local}");
    let output = node.output.first().copied().unwrap_or("").to_string();
    let terms: Vec<String> = ["c00", "c01", "c10", "c11"]
        .iter()
        .map(|corner| name(&format!("{corner}/term")))
        .collect();
    let refs: Vec<&str> = terms.iter().map(String::as_str).collect();
    let ratio = geometry.ratio as i64;
    let split = [
        geometry.rois as i64,
        geometry.channels as i64,
        geometry.pooled_height as i64,
        ratio,
        geometry.pooled_width as i64,
        ratio,
    ];
    let (combine, reduce) = match geometry.pooling {
        Pooling::Avg => ("Sum", "ReduceMean"),
        Pooling::Max => ("Max", "ReduceMax"),
    };
    alloc::vec![
        BodyStep::new(combine, &refs, &[&name("combined")]),
        BodyStep::ints_constant(&name("split_shape"), &split),
        BodyStep::ints_constant(&name("bin_axes"), &[3, 5]),
        BodyStep::new(
            "Reshape",
            &[&name("combined"), &name("split_shape")],
            &[&name("split")]
        ),
        BodyStep::new(reduce, &[&name("split"), &name("bin_axes")], &[&output]).int("keepdims", 0),
    ]
}
