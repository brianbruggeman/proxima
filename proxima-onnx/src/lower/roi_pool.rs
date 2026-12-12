//! `MaxRoiPool` as a function body over ops that already lower, following
//! onnxruntime's `roi_pool.cc`: the batch plane of each ROI is one `Gather`, the ROI corners
//! round half away from zero (composed from `Abs`, `Floor`, `GreaterOrEqual` and `Sign`, because
//! `RoundEven` ties to even), the bin bounds are products floored or ceiled then clipped, and the
//! max is separable, so a masked `Where` and a `ReduceMax` run over W and then over H. An empty
//! bin gives 0. The batch index truncates and an out-of-range one cannot be checked at lower
//! time. A NaN in `X` depends on the reference's scan order, so only finite data is pinned.
//! Composes the pieces [`super::roi_align`] uses: runtime roi columns through `Gather`,
//! arithmetic through `Mul`/`Div`, bins through `ReduceMax`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::extra::reject;
use super::function::{BodyStep, lower_body};
use super::{
    FoldState, LowerError, Value, attr_float, attr_ints, dtype_of, is_index_tagged, lookup,
};
use crate::messages::NodeProto;

const INT64_CODE: i64 = 7;
const ROI_COLUMNS: u64 = 5;

struct Geometry {
    rois: i64,
    channels: i64,
    height: usize,
    width: usize,
    pooled_height: usize,
    pooled_width: usize,
}

struct Axis<'tag> {
    tag: &'tag str,
    columns: (i64, i64),
    pooled: usize,
    extent: usize,
    rois: i64,
    void_shape: [i64; 4],
}

/// `MaxRoiPool(X, rois)` into `Y [num_rois, C, pooled_height, pooled_width]`.
pub(super) fn lower_max_roi_pool(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let geometry = read_geometry(program, values, node)?;
    let body = body_steps(node, &geometry);
    lower_body(program, values, fold, &body)
}

fn read_geometry(
    program: &[Op],
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<Geometry, LowerError> {
    let data = lookup(values, node, 0)?;
    let rois = lookup(values, node, 1)?;
    if data.shape.len() != 4 || rois.shape.len() != 2 || rois.shape[1] != ROI_COLUMNS {
        let reason = format!(
            "MaxRoiPool X {:?} must be rank 4 and rois {:?} must be [R, 5]",
            data.shape, rois.shape
        );
        return Err(reject(node, reason));
    }
    refuse_integer(program, node, data)?;
    let (pooled_height, pooled_width) = pooled_shape(node)?;
    check_scale(node)?;
    Ok(Geometry {
        rois: rois.shape[0] as i64,
        channels: data.shape[1] as i64,
        height: data.shape[2] as usize,
        width: data.shape[3] as usize,
        pooled_height,
        pooled_width,
    })
}

fn refuse_integer(program: &[Op], node: &NodeProto<'_>, data: &Value) -> Result<(), LowerError> {
    if !is_index_tagged(program, data.node) {
        return Ok(());
    }
    let dtype = dtype_of(program, data.node);
    let reason = format!("MaxRoiPool X has element type {dtype:?}; only a floating-point X lowers");
    Err(reject(node, reason))
}

fn pooled_shape(node: &NodeProto<'_>) -> Result<(usize, usize), LowerError> {
    match attr_ints(node, "pooled_shape") {
        Some(&[height, width]) if height > 0 && width > 0 => Ok((height as usize, width as usize)),
        other => {
            let reason = format!("MaxRoiPool pooled_shape {other:?} must be two positive extents");
            Err(reject(node, reason))
        }
    }
}

fn check_scale(node: &NodeProto<'_>) -> Result<(), LowerError> {
    let scale = attr_float(node, "spatial_scale").unwrap_or(1.0);
    if scale > 0.0 {
        return Ok(());
    }
    Err(reject(
        node,
        format!("MaxRoiPool spatial_scale {scale} must be positive"),
    ))
}

fn body_steps(node: &NodeProto<'_>, geometry: &Geometry) -> Vec<BodyStep> {
    let scope = node.output.first().copied().unwrap_or(node.name);
    let vertical = Axis {
        tag: "h",
        columns: (2, 4),
        pooled: geometry.pooled_height,
        extent: geometry.height,
        rois: geometry.rois,
        void_shape: [geometry.rois, 1, geometry.pooled_height as i64, 1],
    };
    let horizontal = Axis {
        tag: "w",
        columns: (1, 3),
        pooled: geometry.pooled_width,
        extent: geometry.width,
        rois: geometry.rois,
        void_shape: [geometry.rois, 1, 1, geometry.pooled_width as i64],
    };
    let mut steps = shared_steps(node, scope);
    steps.extend(axis_steps(node, scope, &vertical));
    steps.extend(axis_steps(node, scope, &horizontal));
    steps.extend(batch_steps(node, scope));
    steps.extend(pool_steps(scope, geometry));
    steps.extend(finish_steps(node, scope));
    steps
}

fn shared_steps(node: &NodeProto<'_>, scope: &str) -> Vec<BodyStep> {
    let name = |local: &str| format!("{scope}/{local}");
    let scale = attr_float(node, "spatial_scale").unwrap_or(1.0);
    alloc::vec![
        BodyStep::float_constant(&name("scale"), scale),
        BodyStep::float_constant(&name("tie"), 0.5),
        BodyStep::float_constant(&name("one"), 1.0),
        BodyStep::float_constant(&name("zero"), 0.0),
        BodyStep::float_constant(&name("lowest"), ConstantLiteral::MIN),
    ]
}

fn aranges(count: usize, first: usize) -> Vec<ConstantLiteral> {
    (first..first + count)
        .map(|index| index as ConstantLiteral)
        .collect()
}

fn round_steps(scope: &str, tag: &str, source: &str, target: &str) -> Vec<BodyStep> {
    let shared = |local: &str| format!("{scope}/{local}");
    let own = |local: &str| format!("{scope}/{tag}/round/{local}");
    alloc::vec![
        BodyStep::new("Abs", &[source], &[&own("abs")]),
        BodyStep::new("Floor", &[&own("abs")], &[&own("floor")]),
        BodyStep::new("Sub", &[&own("abs"), &own("floor")], &[&own("rest")]),
        BodyStep::new(
            "GreaterOrEqual",
            &[&own("rest"), &shared("tie")],
            &[&own("at_tie")]
        ),
        BodyStep::new(
            "Where",
            &[&own("at_tie"), &shared("one"), &shared("zero")],
            &[&own("up")]
        ),
        BodyStep::new("Add", &[&own("floor"), &own("up")], &[&own("magnitude")]),
        BodyStep::new("Sign", &[source], &[&own("sign")]),
        BodyStep::new("Mul", &[&own("sign"), &own("magnitude")], &[target]),
    ]
}

fn corner_steps(node: &NodeProto<'_>, scope: &str, axis: &Axis<'_>) -> Vec<BodyStep> {
    let tag = axis.tag;
    let rois = node.input.get(1).copied().unwrap_or("");
    let shared = |local: &str| format!("{scope}/{local}");
    let own = |local: &str| format!("{scope}/{tag}/{local}");
    let mut steps = alloc::vec![
        BodyStep::ints_constant(&own("lo_col"), &[axis.columns.0]),
        BodyStep::ints_constant(&own("hi_col"), &[axis.columns.1]),
        BodyStep::new("Gather", &[rois, &own("lo_col")], &[&own("s0")]).int("axis", 1),
        BodyStep::new("Gather", &[rois, &own("hi_col")], &[&own("e0")]).int("axis", 1),
        BodyStep::new("Mul", &[&own("s0"), &shared("scale")], &[&own("s1")]),
        BodyStep::new("Mul", &[&own("e0"), &shared("scale")], &[&own("e1")]),
    ];
    steps.extend(round_steps(scope, tag, &own("s1"), &own("start")));
    let end_tag = format!("{tag}_end");
    steps.extend(round_steps(scope, &end_tag, &own("e1"), &own("end")));
    steps
}

fn axis_steps(node: &NodeProto<'_>, scope: &str, axis: &Axis<'_>) -> Vec<BodyStep> {
    let mut steps = corner_steps(node, scope, axis);
    steps.extend(size_steps(scope, axis));
    steps.extend(clip_steps(scope, axis));
    steps.extend(mask_steps(scope, axis));
    steps
}

fn size_steps(scope: &str, axis: &Axis<'_>) -> Vec<BodyStep> {
    let tag = axis.tag;
    let shared = |local: &str| format!("{scope}/{local}");
    let own = |local: &str| format!("{scope}/{tag}/{local}");
    alloc::vec![
        BodyStep::new("Sub", &[&own("end"), &own("start")], &[&own("span")]),
        BodyStep::new("Add", &[&own("span"), &shared("one")], &[&own("size0")]),
        BodyStep::new("Max", &[&own("size0"), &shared("one")], &[&own("size")]),
        BodyStep::float_constant(&own("pooled"), axis.pooled as ConstantLiteral),
        BodyStep::float_constant(&own("extent"), axis.extent as ConstantLiteral),
        BodyStep::new("Div", &[&own("size"), &own("pooled")], &[&own("bin")]),
        BodyStep::floats_constant(&own("rows"), &aranges(axis.pooled, 0)),
        BodyStep::floats_constant(&own("rows_next"), &aranges(axis.pooled, 1)),
    ]
}

fn clip_steps(scope: &str, axis: &Axis<'_>) -> Vec<BodyStep> {
    let tag = axis.tag;
    let shared = |local: &str| format!("{scope}/{local}");
    let own = |local: &str| format!("{scope}/{tag}/{local}");
    let mut steps = alloc::vec![
        BodyStep::new("Mul", &[&own("bin"), &own("rows")], &[&own("from_raw")]),
        BodyStep::new("Mul", &[&own("bin"), &own("rows_next")], &[&own("to_raw")]),
        BodyStep::new("Floor", &[&own("from_raw")], &[&own("from_floor")]),
        BodyStep::new("Ceil", &[&own("to_raw")], &[&own("to_ceil")]),
        BodyStep::new(
            "Add",
            &[&own("from_floor"), &own("start")],
            &[&own("from_off")]
        ),
        BodyStep::new("Add", &[&own("to_ceil"), &own("start")], &[&own("to_off")]),
    ];
    for (side, source) in [("lo", "from_off"), ("hi", "to_off")] {
        let low = own(&format!("{side}_low"));
        steps.push(BodyStep::new(
            "Max",
            &[&own(source), &shared("zero")],
            &[&low],
        ));
        steps.push(BodyStep::new("Min", &[&low, &own("extent")], &[&own(side)]));
    }
    steps
}

fn mask_steps(scope: &str, axis: &Axis<'_>) -> Vec<BodyStep> {
    let tag = axis.tag;
    let own = |local: &str| format!("{scope}/{tag}/{local}");
    let pooled = axis.pooled as i64;
    alloc::vec![
        BodyStep::ints_constant(&own("column_shape"), &[axis.rois, 1, pooled, 1, 1]),
        BodyStep::ints_constant(&own("row_shape"), &axis.void_shape),
        BodyStep::floats_constant(&own("positions"), &aranges(axis.extent, 0)),
        BodyStep::new(
            "Reshape",
            &[&own("lo"), &own("column_shape")],
            &[&own("lo5")]
        ),
        BodyStep::new(
            "Reshape",
            &[&own("hi"), &own("column_shape")],
            &[&own("hi5")]
        ),
        BodyStep::new(
            "GreaterOrEqual",
            &[&own("positions"), &own("lo5")],
            &[&own("after")]
        ),
        BodyStep::new("Less", &[&own("positions"), &own("hi5")], &[&own("before")]),
        BodyStep::new("And", &[&own("after"), &own("before")], &[&own("mask")]),
        BodyStep::new("LessOrEqual", &[&own("hi"), &own("lo")], &[&own("void")]),
        BodyStep::new(
            "Reshape",
            &[&own("void"), &own("row_shape")],
            &[&own("void4")]
        ),
    ]
}

fn batch_steps(node: &NodeProto<'_>, scope: &str) -> Vec<BodyStep> {
    let name = |local: &str| format!("{scope}/{local}");
    let data = node.input.first().copied().unwrap_or("");
    let rois = node.input.get(1).copied().unwrap_or("");
    alloc::vec![
        BodyStep::ints_constant(&name("batch_col"), &[0]),
        BodyStep::new("Gather", &[rois, &name("batch_col")], &[&name("raw")]).int("axis", 1),
        BodyStep::new(
            "GreaterOrEqual",
            &[&name("raw"), &name("zero")],
            &[&name("positive")]
        ),
        BodyStep::new("Floor", &[&name("raw")], &[&name("down")]),
        BodyStep::new("Ceil", &[&name("raw")], &[&name("up")]),
        BodyStep::new(
            "Where",
            &[&name("positive"), &name("down"), &name("up")],
            &[&name("trunc")]
        ),
        BodyStep::new("Cast", &[&name("trunc")], &[&name("ids")]).int("to", INT64_CODE),
        BodyStep::new("Gather", &[data, &name("ids")], &[&name("planes")]).int("axis", 0),
    ]
}

fn pool_steps(scope: &str, geometry: &Geometry) -> Vec<BodyStep> {
    let name = |local: &str| format!("{scope}/{local}");
    let (rois, channels) = (geometry.rois, geometry.channels);
    let (height, width) = (geometry.height as i64, geometry.width as i64);
    let wide = [rois, channels, 1, height, width];
    let tall = [rois, channels, 1, geometry.pooled_width as i64, height];
    alloc::vec![
        BodyStep::ints_constant(&name("wide_shape"), &wide),
        BodyStep::ints_constant(&name("tall_shape"), &tall),
        BodyStep::ints_constant(&name("last_axis"), &[4]),
        BodyStep::new(
            "Reshape",
            &[&name("planes"), &name("wide_shape")],
            &[&name("wide")]
        ),
        BodyStep::new(
            "Where",
            &[&name("w/mask"), &name("wide"), &name("lowest")],
            &[&name("w_masked")]
        ),
        BodyStep::new(
            "ReduceMax",
            &[&name("w_masked"), &name("last_axis")],
            &[&name("w_max")]
        )
        .int("keepdims", 0),
        BodyStep::new(
            "Reshape",
            &[&name("w_max"), &name("tall_shape")],
            &[&name("tall")]
        ),
        BodyStep::new(
            "Where",
            &[&name("h/mask"), &name("tall"), &name("lowest")],
            &[&name("h_masked")]
        ),
        BodyStep::new(
            "ReduceMax",
            &[&name("h_masked"), &name("last_axis")],
            &[&name("h_max")]
        )
        .int("keepdims", 0),
    ]
}

fn finish_steps(node: &NodeProto<'_>, scope: &str) -> Vec<BodyStep> {
    let name = |local: &str| format!("{scope}/{local}");
    let output = node.output.first().copied().unwrap_or("");
    alloc::vec![
        BodyStep::new(
            "Max",
            &[&name("h_max"), &name("lowest")],
            &[&name("floored")]
        ),
        BodyStep::new(
            "Or",
            &[&name("h/void4"), &name("w/void4")],
            &[&name("void")]
        ),
        BodyStep::new(
            "Where",
            &[&name("void"), &name("zero"), &name("floored")],
            &[output]
        ),
    ]
}
