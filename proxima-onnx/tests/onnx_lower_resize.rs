//! `Resize` and `Upsample` in modes nearest and linear lowered through
//! [`proxima_onnx::lower::lower_graph`] and evaluated on the CPU backend, on the
//! ONNX node-test values decoded from their `.pb` files. Each value case goes
//! through the shared `assert_close!`, whose control alters the expectation and
//! must fail; each refusal names the offending value.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{Lowered, lower_graph};
use proxima_onnx::messages::{AttributeProto, GraphProto, NodeProto, TensorProto, ValueInfoProto};
use proxima_tensor::Op;
use proxima_tensor::cpu::evaluate_named;
use proxima_tensor::op::ConstantLiteral;

#[macro_use]
#[path = "support/compare.rs"]
mod compare;

fn float_tensor<'a>(name: &'a str, dims: &[i64], data: &[ConstantLiteral]) -> TensorProto<'a> {
    TensorProto {
        dims: dims.to_vec(),
        data_type: 1,
        float_data: data.to_vec(),
        name,
        ..TensorProto::default()
    }
}

fn int_tensor<'a>(name: &'a str, data: &[i64]) -> TensorProto<'a> {
    TensorProto {
        dims: vec![data.len() as i64],
        data_type: 7,
        int64_data: data.to_vec(),
        name,
        ..TensorProto::default()
    }
}

fn text<'a>(name: &'a str, value: &'a str) -> AttributeProto<'a> {
    AttributeProto {
        name,
        s: value.as_bytes(),
        ..AttributeProto::default()
    }
}

fn number(name: &str, value: i64) -> AttributeProto<'_> {
    AttributeProto {
        name,
        i: value,
        ..AttributeProto::default()
    }
}

fn real(name: &str, value: ConstantLiteral) -> AttributeProto<'_> {
    AttributeProto {
        name,
        f: value,
        ..AttributeProto::default()
    }
}

fn numbers<'a>(name: &'a str, values: &[i64]) -> AttributeProto<'a> {
    AttributeProto {
        name,
        ints: values.to_vec(),
        ..AttributeProto::default()
    }
}

fn op<'a>(
    op_type: &'a str,
    inputs: &[&'a str],
    attribute: Vec<AttributeProto<'a>>,
) -> NodeProto<'a> {
    NodeProto {
        input: inputs.to_vec(),
        output: vec!["y"],
        op_type,
        name: op_type,
        attribute,
        ..NodeProto::default()
    }
}

fn graph_of<'a>(node: NodeProto<'a>, initializer: Vec<TensorProto<'a>>) -> GraphProto<'a> {
    GraphProto {
        node: vec![node],
        name: "resize_graph",
        initializer,
        output: vec![ValueInfoProto {
            name: "y",
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn evaluate(lowered: &Lowered) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let id = lowered.graph_outputs[0].1;
    let evaluated = evaluate_named(&lowered.program, &[], &named, &[id])
        .expect("the lowered program evaluates on the cpu backend");
    let data = evaluated.get(id).expect("the output is present").0.to_vec();
    (data, lowered.graph_output_shapes[0].1.clone())
}

fn lowered_of(node: NodeProto<'_>, initializer: Vec<TensorProto<'_>>) -> Lowered {
    lower_graph(&graph_of(node, initializer)).expect("the node lowers")
}

fn run(node: NodeProto<'_>, initializer: Vec<TensorProto<'_>>) -> (Vec<ConstantLiteral>, Vec<u64>) {
    evaluate(&lowered_of(node, initializer))
}

fn refusal(node: NodeProto<'_>, initializer: Vec<TensorProto<'_>>) -> String {
    let error = lower_graph(&graph_of(node, initializer)).expect_err("the node is refused");
    error.to_string()
}

fn ramp(count: usize) -> Vec<ConstantLiteral> {
    (1..=count).map(|value| value as ConstantLiteral).collect()
}

fn rows_by_columns(
    source: &[ConstantLiteral],
    width: usize,
    (rows, columns): (&[usize], &[usize]),
) -> Vec<ConstantLiteral> {
    let pick = |&row: &usize| {
        columns
            .iter()
            .map(move |&column| source[row * width + column])
    };
    rows.iter().flat_map(pick).collect()
}

fn sized(extents: &[i64]) -> Vec<TensorProto<'static>> {
    vec![
        float_tensor("x", &[1, 1, 2, 4], &ramp(8)),
        int_tensor("sizes", extents),
    ]
}

#[test]
fn nearest_downsample_by_scales_reads_floored_half_pixel_sources() {
    let node = op(
        "Resize",
        &["x", "", "scales"],
        vec![text("mode", "nearest")],
    );
    let scales = float_tensor("scales", &[4], &[1.0, 1.0, 0.6, 0.6]);
    let x = float_tensor("x", &[1, 1, 2, 4], &ramp(8));
    let out = run(node, vec![x, scales]);
    assert_close!("downsample scales", out, [1.0, 3.0], vec![1, 1, 1, 2]);
}

#[test]
fn nearest_downsample_by_sizes_reads_prefer_floor_sources() {
    let node = op(
        "Resize",
        &["x", "", "", "sizes"],
        vec![text("mode", "nearest")],
    );
    let out = run(node, sized(&[1, 1, 1, 3]));
    assert_close!("downsample sizes", out, [1.0, 2.0, 4.0], vec![1, 1, 1, 3]);
}

#[test]
fn nearest_sizes_not_larger_keeps_the_aspect_ratio_on_the_smaller_scale() {
    let attributes = vec![
        numbers("axes", &[2, 3]),
        text("keep_aspect_ratio_policy", "not_larger"),
        text("mode", "nearest"),
    ];
    let node = op("Resize", &["x", "", "", "sizes"], attributes);
    let out = run(node, sized(&[1, 3]));
    assert_close!("not_larger", out, [1.0, 3.0], vec![1, 1, 1, 2]);
}

#[test]
fn nearest_sizes_not_smaller_keeps_the_aspect_ratio_on_the_larger_scale() {
    let attributes = vec![
        numbers("axes", &[2, 3]),
        text("keep_aspect_ratio_policy", "not_smaller"),
        text("mode", "nearest"),
    ];
    let node = op("Resize", &["x", "", "", "sizes"], attributes);
    let out = run(node, sized(&[1, 3]));
    let want = [1.0, 2.0, 4.0, 5.0, 6.0, 8.0];
    assert_close!("not_smaller", out, want, vec![1, 1, 2, 3]);
}

fn upsample_four_by_four(
    attributes: Vec<AttributeProto<'static>>,
) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let x = float_tensor("x", &[1, 1, 4, 4], &ramp(16));
    let sizes = int_tensor("sizes", &[1, 1, 8, 8]);
    let node = op("Resize", &["x", "", "", "sizes"], attributes);
    run(node, vec![x, sizes])
}

#[test]
fn nearest_ceil_half_pixel_upsample_rounds_every_tie_up() {
    let attributes = vec![
        text("coordinate_transformation_mode", "half_pixel"),
        text("mode", "nearest"),
        text("nearest_mode", "ceil"),
    ];
    let axis = [0, 1, 1, 2, 2, 3, 3, 3];
    let want = rows_by_columns(&ramp(16), 4, (&axis, &axis));
    let out = upsample_four_by_four(attributes);
    assert_close!("ceil half_pixel", out, want, vec![1, 1, 8, 8]);
}

#[test]
fn nearest_floor_align_corners_upsample_maps_ends_to_ends() {
    let attributes = vec![
        text("coordinate_transformation_mode", "align_corners"),
        text("mode", "nearest"),
        text("nearest_mode", "floor"),
    ];
    let axis = [0, 0, 0, 1, 1, 2, 2, 3];
    let want = rows_by_columns(&ramp(16), 4, (&axis, &axis));
    let out = upsample_four_by_four(attributes);
    assert_close!("floor align_corners", out, want, vec![1, 1, 8, 8]);
}

#[test]
fn nearest_prefer_ceil_asymmetric_upsample_clamps_the_last_tie() {
    let attributes = vec![
        text("coordinate_transformation_mode", "asymmetric"),
        text("mode", "nearest"),
        text("nearest_mode", "round_prefer_ceil"),
    ];
    let axis = [0, 1, 1, 2, 2, 3, 3, 3];
    let want = rows_by_columns(&ramp(16), 4, (&axis, &axis));
    let out = upsample_four_by_four(attributes);
    assert_close!("prefer_ceil asymmetric", out, want, vec![1, 1, 8, 8]);
}

#[test]
fn nearest_upsample_by_scales_on_axes_3_2_pairs_scales_with_axes_in_order() {
    let attributes = vec![numbers("axes", &[3, 2]), text("mode", "nearest")];
    let x = float_tensor("x", &[1, 1, 2, 2], &ramp(4));
    let scales = float_tensor("scales", &[2], &[3.0, 2.0]);
    let node = op("Resize", &["x", "", "scales"], attributes);
    let out = run(node, vec![x, scales]);
    let want = rows_by_columns(&ramp(4), 2, (&[0, 0, 1, 1], &[0, 0, 0, 1, 1, 1]));
    assert_close!("axes_3_2", out, want, vec![1, 1, 4, 6]);
}

#[test]
fn upsample_nearest_repeats_each_cell_by_its_scale() {
    let x = float_tensor("x", &[1, 1, 2, 2], &ramp(4));
    let scales = float_tensor("scales", &[4], &[1.0, 1.0, 2.0, 3.0]);
    let node = op("Upsample", &["x", "scales"], vec![text("mode", "nearest")]);
    let want = rows_by_columns(&ramp(4), 2, (&[0, 0, 1, 1], &[0, 0, 0, 1, 1, 1]));
    let out = run(node, vec![x, scales]);
    assert_close!("upsample", out, want, vec![1, 1, 4, 6]);
}

#[test]
fn nearest_resize_of_two_axes_binds_two_gathers_and_no_taps() {
    let x = float_tensor("x", &[1, 1, 2, 2], &ramp(4));
    let scales = float_tensor("scales", &[4], &[1.0, 1.0, 2.0, 3.0]);
    let node = op(
        "Resize",
        &["x", "", "scales"],
        vec![text("mode", "nearest")],
    );
    let lowered = lowered_of(node, vec![x, scales]);
    let gathers = lowered
        .program
        .iter()
        .filter(|node| matches!(node, Op::Elementwise { .. }))
        .count();
    assert_eq!(gathers, 4, "two gathers and their two index retags");
}

fn two_tap_resize(
    attributes: Vec<AttributeProto<'static>>,
    (dims, data): (&[i64], Vec<ConstantLiteral>),
    scales: &[ConstantLiteral],
) -> Lowered {
    let x = float_tensor("x", dims, &data);
    let tensor = float_tensor("scales", &[4], scales);
    let node = op("Resize", &["x", "", "scales"], attributes);
    lowered_of(node, vec![x, tensor])
}

fn two_by_two_doubled(mode: Vec<AttributeProto<'static>>) -> (Vec<ConstantLiteral>, Vec<u64>) {
    let scales = [1.0, 1.0, 2.0, 2.0];
    evaluate(&two_tap_resize(mode, (&[1, 1, 2, 2], ramp(4)), &scales))
}

#[test]
fn two_tap_half_pixel_upsample_blends_neighbours_by_distance() {
    let out = two_by_two_doubled(vec![text("mode", "linear")]);
    let want = [
        1.0, 1.25, 1.75, 2.0, 1.5, 1.75, 2.25, 2.5, 2.5, 2.75, 3.25, 3.5, 3.0, 3.25, 3.75, 4.0,
    ];
    assert_close!("upsample_scales_linear", out, want, vec![1, 1, 4, 4]);
}

#[test]
fn two_tap_align_corners_upsample_maps_ends_to_ends_in_thirds() {
    let attributes = vec![
        text("coordinate_transformation_mode", "align_corners"),
        text("mode", "linear"),
    ];
    let out = two_by_two_doubled(attributes);
    let (third, two_thirds) = (1.0 / 3.0, 2.0 / 3.0);
    let want = [
        1.0,
        1.0 + third,
        1.0 + two_thirds,
        2.0,
        1.0 + two_thirds,
        2.0,
        2.0 + third,
        2.0 + two_thirds,
        2.0 + third,
        2.0 + two_thirds,
        3.0,
        3.0 + third,
        3.0,
        3.0 + third,
        3.0 + two_thirds,
        4.0,
    ];
    assert_close!("upsample_align_corners", out, want, vec![1, 1, 4, 4]);
}

#[test]
fn antialiased_downsample_widens_the_filter_and_normalises_the_weights() {
    let attributes = vec![number("antialias", 1), text("mode", "linear")];
    let lowered = two_tap_resize(attributes, (&[1, 1, 4, 4], ramp(16)), &[1.0, 1.0, 0.6, 0.6]);
    let out = evaluate(&lowered);
    let want = [2.875, 4.5, 9.375, 11.0];
    assert_close!("downsample_antialias", out, want, vec![1, 1, 2, 2]);
}

#[test]
fn two_tap_resize_of_two_axes_binds_one_gather_product_and_fold_per_axis() {
    let lowered = two_tap_resize(
        vec![text("mode", "linear")],
        (&[1, 1, 2, 2], ramp(4)),
        &[1.0, 1.0, 2.0, 2.0],
    );
    let count = |keep: fn(&Op) -> bool| lowered.program.iter().filter(|op| keep(op)).count();
    let elementwise = count(|op| matches!(op, Op::Elementwise { .. }));
    let folds = count(|op| matches!(op, Op::Reduce(_)));
    assert_eq!(elementwise, 6, "index retag, gather and product per axis");
    assert_eq!(folds, 2, "one tap-axis fold per axis");
}

fn scaled(attributes: Vec<AttributeProto<'static>>, scales: &[ConstantLiteral]) -> String {
    let x = float_tensor("x", &[1, 1, 2, 2], &ramp(4));
    let tensor = float_tensor("scales", &[scales.len() as i64], scales);
    let node = op("Resize", &["x", "", "scales"], attributes);
    refusal(node, vec![x, tensor])
}

fn nearest() -> Vec<AttributeProto<'static>> {
    vec![text("mode", "nearest")]
}

const UNIT: [ConstantLiteral; 4] = [1.0, 1.0, 2.0, 2.0];

#[test]
fn refuses_scales_and_sizes_together() {
    let node = op("Resize", &["x", "", "scales", "sizes"], nearest());
    let tensors = vec![
        float_tensor("x", &[1, 1, 2, 2], &ramp(4)),
        float_tensor("scales", &[4], &UNIT),
        int_tensor("sizes", &[1, 1, 4, 4]),
    ];
    assert!(refusal(node, tensors).contains("both scales and sizes"));
}

#[test]
fn refuses_neither_scales_nor_sizes() {
    let node = op("Resize", &["x", "", "", ""], nearest());
    let x = float_tensor("x", &[1, 1, 2, 2], &ramp(4));
    assert!(refusal(node, vec![x]).contains("neither scales nor sizes"));
}

#[test]
fn refuses_a_non_positive_scale_naming_it() {
    let message = scaled(nearest(), &[1.0, 1.0, -2.0, 2.0]);
    assert!(message.contains("scale -2 is not positive"), "{message}");
}

#[test]
fn refuses_an_unknown_mode_naming_it() {
    let message = scaled(vec![text("mode", "bicubic")], &UNIT);
    assert!(message.contains("\"bicubic\""), "{message}");
}

#[test]
fn refuses_an_unknown_coordinate_mode_naming_it() {
    let attributes = vec![
        text("coordinate_transformation_mode", "corner_ish"),
        text("mode", "nearest"),
    ];
    assert!(scaled(attributes, &UNIT).contains("\"corner_ish\""));
}

#[test]
fn refuses_an_unknown_nearest_mode_naming_it() {
    let attributes = vec![
        text("nearest_mode", "round_to_even"),
        text("mode", "nearest"),
    ];
    assert!(scaled(attributes, &UNIT).contains("\"round_to_even\""));
}

#[test]
fn refuses_an_unknown_aspect_ratio_policy_naming_it() {
    let attributes = vec![
        text("keep_aspect_ratio_policy", "crop"),
        text("mode", "nearest"),
    ];
    assert!(scaled(attributes, &UNIT).contains("\"crop\""));
}

#[test]
fn refuses_antialias_with_nearest() {
    let attributes = vec![number("antialias", 1), text("mode", "nearest")];
    assert!(scaled(attributes, &UNIT).contains("antialias"));
}

#[test]
fn refuses_an_axis_out_of_range_naming_it() {
    let attributes = vec![numbers("axes", &[2, 7]), text("mode", "nearest")];
    assert!(scaled(attributes, &[2.0, 2.0]).contains("axis 7"));
}

#[test]
fn refuses_a_repeated_axis_naming_it() {
    let attributes = vec![numbers("axes", &[2, 2]), text("mode", "nearest")];
    assert!(scaled(attributes, &[2.0, 2.0]).contains("repeat axis 2"));
}

#[test]
fn refuses_an_output_extent_past_the_index_range_naming_it() {
    let message = scaled(nearest(), &[1.0, 1.0, 1.0e10, 2.0]);
    assert!(message.contains("output extent"), "{message}");
}

#[test]
fn refuses_scales_that_are_not_lower_time_constants() {
    let node = op("Resize", &["x", "", "unpinned"], nearest());
    let x = float_tensor("x", &[1, 1, 2, 2], &ramp(4));
    let error = lower_graph(&graph_of(node, vec![x])).expect_err("an unknown scales is refused");
    assert!(error.to_string().contains("lower-time constant"), "{error}");
}

fn four_tap_by_scales(
    attributes: Vec<AttributeProto<'static>>,
    scales: &[ConstantLiteral],
) -> (Vec<ConstantLiteral>, Vec<u64>) {
    evaluate(&two_tap_resize(
        attributes,
        (&[1, 1, 4, 4], ramp(16)),
        scales,
    ))
}

#[test]
fn four_tap_half_pixel_upsample_reproduces_the_reference_weights() {
    let numerators: [ConstantLiteral; 64] = [
        242., 394., 638., 960., 1168., 1490., 1734., 1886., 850., 1002., 1246., 1568., 1776.,
        2098., 2342., 2494., 1826., 1978., 2222., 2544., 2752., 3074., 3318., 3470., 3114., 3266.,
        3510., 3832., 4040., 4362., 4606., 4758., 3946., 4098., 4342., 4664., 4872., 5194., 5438.,
        5590., 5234., 5386., 5630., 5952., 6160., 6482., 6726., 6878., 6210., 6362., 6606., 6928.,
        7136., 7458., 7702., 7854., 6818., 6970., 7214., 7536., 7744., 8066., 8310., 8462.,
    ];
    let want = numerators.map(|numerator| numerator / 512.0);
    let out = four_tap_by_scales(vec![text("mode", "cubic")], &[1.0, 1.0, 2.0, 2.0]);
    assert_close!("upsample_scales_cubic", out, want, vec![1, 1, 8, 8]);
}

#[test]
fn four_tap_exclude_outside_renormalises_the_taps_inside_the_input() {
    let attributes = vec![
        real("cubic_coeff_a", -0.5),
        number("exclude_outside", 1),
        text("mode", "cubic"),
    ];
    let out = four_tap_by_scales(attributes, &[1.0, 1.0, 0.8, 0.8]);
    let bits = [
        0x3faf_1ec7_u32,
        0x402a_d91c,
        0x4080_6d41,
        0x40d2_5b23,
        0x40fc_0000,
        0x4113_8059,
        0x413f_2ef7,
        0x4154_0166,
        0x4169_81bf,
    ];
    let want = bits.map(ConstantLiteral::from_bits);
    assert_close!(
        "downsample_cubic_exclude_outside",
        out,
        want,
        vec![1, 1, 3, 3]
    );
}

#[test]
fn upsample_two_tap_blends_neighbours_with_asymmetric_coordinates() {
    let x = float_tensor("x", &[1, 1, 2, 2], &ramp(4));
    let scales = float_tensor("scales", &[4], &UNIT);
    let node = op("Upsample", &["x", "scales"], vec![text("mode", "linear")]);
    let out = run(node, vec![x, scales]);
    let want = [
        1.0, 1.5, 2.0, 2.0, 2.0, 2.5, 3.0, 3.0, 3.0, 3.5, 4.0, 4.0, 3.0, 3.5, 4.0, 4.0,
    ];
    assert_close!("upsample_two_tap", out, want, vec![1, 1, 4, 4]);
}

#[test]
fn refuses_a_non_finite_cubic_coefficient_naming_it() {
    let attributes = vec![
        real("cubic_coeff_a", ConstantLiteral::NAN),
        text("mode", "cubic"),
    ];
    let message = scaled(attributes, &UNIT);
    assert!(message.contains("cubic_coeff_a NaN"), "{message}");
}

#[test]
fn refuses_exclude_outside_with_nearest() {
    let attributes = vec![number("exclude_outside", 1), text("mode", "nearest")];
    assert!(scaled(attributes, &UNIT).contains("exclude_outside"));
}

#[test]
fn refuses_upsample_in_the_four_tap_mode_naming_it() {
    let x = float_tensor("x", &[1, 1, 2, 2], &ramp(4));
    let scales = float_tensor("scales", &[4], &UNIT);
    let node = op("Upsample", &["x", "scales"], vec![text("mode", "cubic")]);
    let message = refusal(node, vec![x, scales]);
    assert!(message.contains("Upsample mode cubic"), "{message}");
}

fn cropped(roi: &[ConstantLiteral]) -> Vec<TensorProto<'static>> {
    vec![
        float_tensor("x", &[1, 1, 4, 4], &ramp(16)),
        float_tensor("roi", &[roi.len() as i64], roi),
        int_tensor("sizes", &[1, 1, 3, 3]),
    ]
}

fn crop_node(extra: Vec<AttributeProto<'static>>) -> NodeProto<'static> {
    let mut attributes = vec![
        text("coordinate_transformation_mode", "tf_crop_and_resize"),
        text("mode", "linear"),
    ];
    attributes.extend(extra);
    op("Resize", &["x", "roi", "", "sizes"], attributes)
}

#[test]
fn crop_outside_the_input_takes_the_extrapolation_value() {
    let roi = [0.0, 0.0, 0.4, 0.6, 1.0, 1.0, 1.2, 1.7];
    let node = crop_node(vec![real("extrapolation_value", 10.0)]);
    let out = run(node, cropped(&roi));
    let want = [7.6, 10.0, 10.0, 12.4, 10.0, 10.0, 10.0, 10.0, 10.0];
    assert_close!("crop_extrapolation_value", out, want, vec![1, 1, 3, 3]);
}

#[test]
fn refuses_a_roi_of_the_wrong_length_naming_it() {
    let message = refusal(crop_node(Vec::new()), cropped(&[0.0, 1.0]));
    assert!(message.contains("roi [0.0, 1.0]"), "{message}");
}
