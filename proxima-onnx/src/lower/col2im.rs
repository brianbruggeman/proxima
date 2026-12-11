//! `Col2Im(input, image_shape, block_shape; dilations, pads, strides)` lowered
//! through [`super::function::lower_body`] as a constant scatter, with both
//! shape inputs lower-time constants ([`super::CONSTANT_SLOTS`]). Every
//! `(kernel position, block)` column entry has a target pixel known at lower
//! time, or none when it lands in padding. The entries become an index table;
//! `Equal` against a `Range` of pixels and a cast give a 0/1 scatter matrix,
//! and one `MatMul` sums each pixel's entries, the adjoint of `Im2Col`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::extra::{constant_operand, reject};
use super::function::{BodyStep, lower_body};
use super::{FoldState, LowerError, Value, attr_ints, lookup};
use crate::messages::NodeProto;

struct Geometry {
    image: Vec<i64>,
    block: Vec<i64>,
    grid: Vec<i64>,
    strides: Vec<i64>,
    dilations: Vec<i64>,
    pads_begin: Vec<i64>,
}

struct Plan {
    batch: i64,
    channels: i64,
    entries: i64,
    pixels: i64,
    image: Vec<i64>,
    table: Vec<i64>,
}

/// `Col2Im(input, image_shape, block_shape)` into `[N, C, *image_shape]`.
pub(super) fn lower_col2im(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let plan = plan_of(node, fold, &input.shape)?;
    let body = body_steps(node, &plan);
    lower_body(program, values, fold, &body)
}

fn attribute_or(
    node: &NodeProto<'_>,
    name: &str,
    rank: usize,
    fill: i64,
) -> Result<Vec<i64>, LowerError> {
    match attr_ints(node, name) {
        None => Ok(alloc::vec![fill; rank]),
        Some(given) if given.len() == rank => Ok(given.to_vec()),
        Some(given) => {
            let reason = format!(
                "Col2Im {name} has {} entries for {rank} spatial axes",
                given.len()
            );
            Err(reject(node, reason))
        }
    }
}

fn geometry_of(node: &NodeProto<'_>, fold: &FoldState) -> Result<Geometry, LowerError> {
    let image = constant_operand(node, fold, 1)?;
    let block = constant_operand(node, fold, 2)?;
    let rank = image.len();
    if block.len() != rank || rank == 0 {
        let reason = format!(
            "Col2Im image_shape has {rank} axes but block_shape has {}",
            block.len()
        );
        return Err(reject(node, reason));
    }
    let strides = attribute_or(node, "strides", rank, 1)?;
    let dilations = attribute_or(node, "dilations", rank, 1)?;
    let pads = match attr_ints(node, "pads") {
        None => alloc::vec![0; 2 * rank],
        Some(given) if given.len() == 2 * rank => given.to_vec(),
        Some(given) => {
            let reason = format!(
                "Col2Im pads has {} entries for {rank} spatial axes",
                given.len()
            );
            return Err(reject(node, reason));
        }
    };
    let grid = (0..rank)
        .map(|axis| {
            let padded = image[axis] + pads[axis] + pads[rank + axis];
            let reach = dilations[axis] * (block[axis] - 1) + 1;
            (padded - reach).div_euclid(strides[axis].max(1)) + 1
        })
        .collect();
    let pads_begin = pads[..rank].to_vec();
    Ok(Geometry {
        image,
        block,
        grid,
        strides,
        dilations,
        pads_begin,
    })
}

fn unravel(mut index: i64, extents: &[i64]) -> Vec<i64> {
    let mut coordinates = alloc::vec![0; extents.len()];
    for (slot, &extent) in coordinates.iter_mut().zip(extents).rev() {
        *slot = index % extent;
        index /= extent;
    }
    coordinates
}

fn target_pixel(geometry: &Geometry, kernel: &[i64], block: &[i64]) -> i64 {
    let mut pixel = 0;
    for axis in 0..geometry.image.len() {
        let position = block[axis] * geometry.strides[axis] - geometry.pads_begin[axis]
            + kernel[axis] * geometry.dilations[axis];
        if position < 0 || position >= geometry.image[axis] {
            return -1;
        }
        pixel = pixel * geometry.image[axis] + position;
    }
    pixel
}

fn scatter_table(geometry: &Geometry, kernels: i64, blocks: i64) -> Vec<i64> {
    (0..kernels)
        .flat_map(|kernel| {
            let kernel = unravel(kernel, &geometry.block);
            (0..blocks).map(move |block| (kernel.clone(), block))
        })
        .map(|(kernel, block)| target_pixel(geometry, &kernel, &unravel(block, &geometry.grid)))
        .collect()
}

fn plan_of(node: &NodeProto<'_>, fold: &FoldState, shape: &[u64]) -> Result<Plan, LowerError> {
    let geometry = geometry_of(node, fold)?;
    let kernels: i64 = geometry.block.iter().product();
    let blocks: i64 = geometry.grid.iter().product();
    let dims: Vec<i64> = shape.iter().map(|&extent| extent as i64).collect();
    let fits =
        dims.len() == 3 && kernels > 0 && blocks > 0 && dims[1] % kernels == 0 && dims[2] == blocks;
    if !fits {
        let reason = format!("Col2Im input {dims:?} is not [N, C * {kernels}, {blocks}]");
        return Err(reject(node, reason));
    }
    Ok(Plan {
        batch: dims[0],
        channels: dims[1] / kernels,
        entries: kernels * blocks,
        pixels: geometry.image.iter().product(),
        table: scatter_table(&geometry, kernels, blocks),
        image: geometry.image,
    })
}

fn body_steps(node: &NodeProto<'_>, plan: &Plan) -> Vec<BodyStep> {
    let input = node.input.first().copied().unwrap_or("");
    let output = node.output.first().copied().unwrap_or("");
    let scope = if output.is_empty() { node.name } else { output };
    let name = |local: &str| format!("{scope}/col2im/{local}");
    let mut out_shape = alloc::vec![plan.batch, plan.channels];
    out_shape.extend_from_slice(&plan.image);
    alloc::vec![
        BodyStep::ints_constant(
            &name("ColumnShape"),
            &[plan.batch, plan.channels, plan.entries]
        ),
        BodyStep::new(
            "Reshape",
            &[input, &name("ColumnShape")],
            &[&name("Columns")]
        ),
        BodyStep::ints_constant(&name("Table"), &plan.table),
        BodyStep::ints_constant(&name("PixelAxes"), &[1]),
        BodyStep::ints_constant(&name("Zero"), &[0]),
        BodyStep::ints_constant(&name("One"), &[1]),
        BodyStep::ints_constant(&name("Limit"), &[plan.pixels]),
        BodyStep::new(
            "Range",
            &[&name("Zero"), &name("Limit"), &name("One")],
            &[&name("Pixels")]
        ),
        BodyStep::new(
            "Unsqueeze",
            &[&name("Pixels"), &name("PixelAxes")],
            &[&name("PixelColumn")]
        ),
        BodyStep::new(
            "Equal",
            &[&name("PixelColumn"), &name("Table")],
            &[&name("Hit")]
        ),
        BodyStep::new("CastLike", &[&name("Hit"), input], &[&name("PixelRows")]),
        BodyStep::new("Transpose", &[&name("PixelRows")], &[&name("Scatter")])
            .ints("perm", &[1, 0]),
        BodyStep::new(
            "MatMul",
            &[&name("Columns"), &name("Scatter")],
            &[&name("Summed")]
        ),
        BodyStep::ints_constant(&name("ImageShape"), &out_shape),
        BodyStep::new(
            "Reshape",
            &[&name("Summed"), &name("ImageShape")],
            &[output]
        ),
    ]
}
