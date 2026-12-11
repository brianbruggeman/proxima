//! `ImageDecoder` folds at lower time when the encoded bytes are constant: the decoded
//! `[height, width, channels]` image is checked against the ONNX node-test tensor for element type
//! and values, with an altered expectation that must not match. A container, field or pixel format
//! the decoder does not implement is refused by name.

// the harness asserts on a successful lowering and evaluation, so a failure there is the test failure
#![allow(clippy::expect_used)]

use proxima_onnx::lower::{element_format, lower_graph};
use proxima_onnx::messages::{
    AttributeProto, GraphProto, NodeProto, TensorProto, TypeProto, TypeProtoTensor, TypeValue,
    ValueInfoProto,
};
use proxima_onnx::{LowerError, decode_numeric_tensor, decode_tensor};
use proxima_tensor::cpu::{TypedBuffer, evaluate_named};
use proxima_tensor::op::ConstantLiteral;

macro_rules! node_tensor {
    ($name:literal, $file:literal) => {{
        let bytes: &[u8] =
            include_bytes!(concat!("fixtures/node_tensors/", $name, ".", $file, ".pb"));
        decode_tensor(bytes).expect("fixture is a TensorProto")
    }};
}

fn image_decoder_graph<'a>(
    encoded: &TensorProto<'a>,
    pixel_format: Option<&'a [u8]>,
    declared: i32,
) -> GraphProto<'a> {
    let attribute = pixel_format.map(|format| AttributeProto {
        name: "pixel_format",
        s: format,
        ..AttributeProto::default()
    });
    GraphProto {
        node: vec![NodeProto {
            input: vec!["data"],
            output: vec!["output"],
            op_type: "ImageDecoder",
            name: "image_decoder",
            attribute: attribute.into_iter().collect(),
            ..NodeProto::default()
        }],
        name: "image_decoder_graph",
        initializer: vec![TensorProto {
            name: "data",
            ..encoded.clone()
        }],
        output: vec![ValueInfoProto {
            name: "output",
            r#type: Some(TypeProto {
                value: Some(TypeValue::Tensor(TypeProtoTensor {
                    elem_type: declared,
                    shape: None,
                })),
                ..TypeProto::default()
            }),
            ..ValueInfoProto::default()
        }],
        ..GraphProto::default()
    }
}

fn run_image_decoder(
    encoded: &TensorProto<'_>,
    pixel_format: Option<&[u8]>,
    declared: i32,
) -> (TypedBuffer, Vec<ConstantLiteral>) {
    let graph = image_decoder_graph(encoded, pixel_format, declared);
    let lowered = lower_graph(&graph).expect("ImageDecoder lowers over constant bytes");
    let named: Vec<(&str, &[ConstantLiteral])> = lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), data.as_slice()))
        .collect();
    let ids: Vec<_> = lowered.graph_outputs.iter().map(|(_, id)| *id).collect();
    let evaluated =
        evaluate_named(&lowered.program, &[], &named, &ids).expect("the program evaluates");
    let (typed, _) = evaluated.get_typed(ids[0]).expect("the output is present");
    let words = typed.to_words().expect("the output has a word view");
    (typed.clone(), words)
}

fn assert_decodes_to_node_test_output(encoded: &TensorProto<'_>, want: &TensorProto<'_>) {
    let (typed, words) = run_image_decoder(encoded, None, want.data_type);
    let declared = element_format(want.data_type)
        .expect("the fixture's element type is known")
        .to_dtype()
        .expect("the fixture's element type has a dtype");
    assert_eq!(typed.dtype(), declared, "element type");
    let expected = decode_numeric_tensor(want).expect("fixture decodes");
    assert_eq!(words, expected, "values");
    let mut altered = expected;
    altered[0] += 1.0;
    assert_ne!(words, altered, "an altered expectation must not match");
}

fn with_bytes<'a>(template: &TensorProto<'a>, bytes: &'a [u8]) -> TensorProto<'a> {
    TensorProto {
        dims: vec![bytes.len() as i64],
        raw_data: Some(bytes),
        ..template.clone()
    }
}

fn refusal_reason(graph: &GraphProto<'_>) -> String {
    let error = lower_graph(graph).expect_err("the decoder refuses this input");
    let LowerError::UnsupportedShape {
        op_type, reason, ..
    } = error
    else {
        panic!("expected a named refusal, got {error:?}");
    };
    assert_eq!(op_type, "ImageDecoder");
    reason
}

#[test]
fn pnm_p6_rgb_decodes_to_the_node_test_image() {
    let encoded = node_tensor!("test_image_decoder_decode_pnm_rgb", "input_0");
    let want = node_tensor!("test_image_decoder_decode_pnm_rgb", "output_0");
    assert_decodes_to_node_test_output(&encoded, &want);
}

#[test]
fn bmp_24_bit_uncompressed_decodes_to_the_node_test_image() {
    let encoded = node_tensor!("test_image_decoder_decode_bmp_rgb", "input_0");
    let want = node_tensor!("test_image_decoder_decode_bmp_rgb", "output_0");
    assert_decodes_to_node_test_output(&encoded, &want);
}

#[test]
fn a_bmp_with_a_compressed_pixel_array_is_refused_by_name() {
    let template = node_tensor!("test_image_decoder_decode_bmp_rgb", "input_0");
    let mut bytes = template.raw_data.expect("fixture holds raw bytes").to_vec();
    bytes[30] = 1;
    let encoded = with_bytes(&template, &bytes);
    let reason = refusal_reason(&image_decoder_graph(&encoded, None, template.data_type));
    assert!(
        reason.contains("compression 1"),
        "refusal names the field and value: {reason}"
    );
}

#[test]
fn a_bmp_with_a_palette_is_refused_by_name() {
    let template = node_tensor!("test_image_decoder_decode_bmp_rgb", "input_0");
    let mut bytes = template.raw_data.expect("fixture holds raw bytes").to_vec();
    bytes[28] = 8;
    let encoded = with_bytes(&template, &bytes);
    let reason = refusal_reason(&image_decoder_graph(&encoded, None, template.data_type));
    assert!(
        reason.contains("bit count 8"),
        "refusal names the field and value: {reason}"
    );
}

#[test]
fn png_8_bit_truecolour_decodes_to_the_node_test_image() {
    let encoded = node_tensor!("test_image_decoder_decode_png_rgb", "input_0");
    let want = node_tensor!("test_image_decoder_decode_png_rgb", "output_0");
    assert_decodes_to_node_test_output(&encoded, &want);
}

#[test]
fn a_png_whose_header_chunk_fails_its_checksum_is_refused_by_name() {
    let template = node_tensor!("test_image_decoder_decode_png_rgb", "input_0");
    let mut bytes = template.raw_data.expect("fixture holds raw bytes").to_vec();
    bytes[24] = 16;
    let encoded = with_bytes(&template, &bytes);
    let reason = refusal_reason(&image_decoder_graph(&encoded, None, template.data_type));
    assert!(
        reason.contains("chunk checksum"),
        "refusal names the chunk checksum: {reason}"
    );
}

#[test]
fn tiff_8_bit_rgb_uncompressed_decodes_to_the_node_test_image() {
    let encoded = node_tensor!("test_image_decoder_decode_tiff_rgb", "input_0");
    let want = node_tensor!("test_image_decoder_decode_tiff_rgb", "output_0");
    assert_decodes_to_node_test_output(&encoded, &want);
}

fn tiff_refusal_with_entry_value(entry_value_at: usize, value: u8) -> String {
    let template = node_tensor!("test_image_decoder_decode_tiff_rgb", "input_0");
    let mut bytes = template.raw_data.expect("fixture holds raw bytes").to_vec();
    bytes[entry_value_at] = value;
    let encoded = with_bytes(&template, &bytes);
    refusal_reason(&image_decoder_graph(&encoded, None, template.data_type))
}

#[test]
fn a_tiff_with_lzw_compression_is_refused_by_name() {
    // directory entry 3 (Compression) value field: 8 + 2 + 3 * 12 + 8
    let reason = tiff_refusal_with_entry_value(54, 5);
    assert!(
        reason.contains("compression 5"),
        "refusal names the field and value: {reason}"
    );
}

#[test]
fn a_tiff_with_planar_samples_is_refused_by_name() {
    // directory entry 10 (PlanarConfiguration) value field: 8 + 2 + 9 * 12 + 8
    let reason = tiff_refusal_with_entry_value(126, 2);
    assert!(
        reason.contains("planar configuration 2"),
        "refusal names the field and value: {reason}"
    );
}

#[test]
fn a_tiff_with_sixteen_bit_samples_is_refused_by_name() {
    // BitsPerSample's out-of-line array sits at offset 0x86
    let reason = tiff_refusal_with_entry_value(0x86, 16);
    assert!(
        reason.contains("bits per sample 16"),
        "refusal names the field and value: {reason}"
    );
}

fn assert_decodes_as(encoded: &TensorProto<'_>, want: &TensorProto<'_>, pixel_format: &[u8]) {
    let (typed, words) = run_image_decoder(encoded, Some(pixel_format), want.data_type);
    let declared = element_format(want.data_type)
        .expect("the fixture's element type is known")
        .to_dtype()
        .expect("the fixture's element type has a dtype");
    assert_eq!(typed.dtype(), declared, "element type");
    let expected = decode_numeric_tensor(want).expect("fixture decodes");
    assert_eq!(words, expected, "values");
    let mut altered = expected;
    altered[0] += 1.0;
    assert_ne!(words, altered, "an altered expectation must not match");
}

#[test]
fn jpeg_baseline_decodes_to_the_node_test_rgb_image() {
    let encoded = node_tensor!("test_image_decoder_decode_jpeg_rgb", "input_0");
    let want = node_tensor!("test_image_decoder_decode_jpeg_rgb", "output_0");
    assert_decodes_to_node_test_output(&encoded, &want);
}

#[test]
fn jpeg_baseline_decodes_to_the_node_test_bgr_image() {
    let encoded = node_tensor!("test_image_decoder_decode_jpeg_bgr", "input_0");
    let want = node_tensor!("test_image_decoder_decode_jpeg_bgr", "output_0");
    assert_decodes_as(&encoded, &want, b"BGR");
}

#[test]
fn jpeg_baseline_decodes_to_the_node_test_grayscale_image() {
    let encoded = node_tensor!("test_image_decoder_decode_jpeg_grayscale", "input_0");
    let want = node_tensor!("test_image_decoder_decode_jpeg_grayscale", "output_0");
    assert_decodes_as(&encoded, &want, b"Grayscale");
}

fn jpeg_refusal_with_frame_byte(offset: usize, value: u8) -> String {
    let template = node_tensor!("test_image_decoder_decode_jpeg_rgb", "input_0");
    let mut bytes = template.raw_data.expect("fixture holds raw bytes").to_vec();
    let frame = bytes
        .windows(2)
        .position(|marker| marker == [0xff, 0xc0])
        .expect("the fixture has a baseline frame header");
    bytes[frame + offset] = value;
    let encoded = with_bytes(&template, &bytes);
    refusal_reason(&image_decoder_graph(&encoded, None, template.data_type))
}

#[test]
fn a_progressive_jpeg_is_refused_by_marker() {
    let reason = jpeg_refusal_with_frame_byte(1, 0xc2);
    assert!(
        reason.contains("frame marker 194"),
        "refusal names the marker: {reason}"
    );
}

#[test]
fn a_twelve_bit_jpeg_is_refused_by_precision() {
    let reason = jpeg_refusal_with_frame_byte(4, 12);
    assert!(
        reason.contains("sample precision 12"),
        "refusal names the field and value: {reason}"
    );
}

#[test]
fn a_jpeg_with_one_component_is_refused_by_count() {
    let reason = jpeg_refusal_with_frame_byte(9, 1);
    assert!(
        reason.contains("component count 1"),
        "refusal names the field and value: {reason}"
    );
}

#[test]
fn a_jpeg_with_horizontal_only_chroma_subsampling_is_refused_by_factors() {
    let reason = jpeg_refusal_with_frame_byte(11, 0x21);
    assert!(
        reason.contains("sampling factors 2167057"),
        "refusal names the field and value: {reason}"
    );
}

#[test]
fn a_jpeg_with_four_four_four_sampling_is_refused_for_want_of_a_fixture() {
    let reason = jpeg_refusal_with_frame_byte(11, 0x11);
    assert!(
        reason.contains("sampling factors 1118481"),
        "refusal names the field and value: {reason}"
    );
}

#[test]
fn bgr_is_the_rgb_image_with_its_channel_axis_reversed() {
    let encoded = node_tensor!("test_image_decoder_decode_pnm_rgb", "input_0");
    let want = node_tensor!("test_image_decoder_decode_pnm_rgb", "output_0");
    let (_, bgr) = run_image_decoder(&encoded, Some(b"BGR"), want.data_type);
    let rgb = decode_numeric_tensor(&want).expect("fixture decodes");
    let reversed: Vec<ConstantLiteral> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|pixel| pixel.iter().rev().copied())
        .collect();
    assert_eq!(bgr, reversed, "BGR values");
}

#[test]
fn grayscale_has_one_channel_per_pixel() {
    let encoded = node_tensor!("test_image_decoder_decode_pnm_rgb", "input_0");
    let want = node_tensor!("test_image_decoder_decode_pnm_rgb", "output_0");
    let (_, gray) = run_image_decoder(&encoded, Some(b"Grayscale"), want.data_type);
    let rgb = decode_numeric_tensor(&want).expect("fixture decodes");
    assert_eq!(gray.len() * 3, rgb.len(), "one luma sample per pixel");
}

#[test]
fn an_unknown_pixel_format_is_refused_by_name() {
    let encoded = node_tensor!("test_image_decoder_decode_pnm_rgb", "input_0");
    let graph = image_decoder_graph(&encoded, Some(b"YUV"), encoded.data_type);
    let reason = refusal_reason(&graph);
    assert!(
        reason.contains("\"YUV\""),
        "refusal names the format: {reason}"
    );
}

#[test]
fn a_pnm_with_a_sixteen_bit_maxval_is_refused_by_name() {
    let template = node_tensor!("test_image_decoder_decode_pnm_rgb", "input_0");
    let mut header = b"P6\n1 1\n65535\n".to_vec();
    header.extend_from_slice(&[0; 6]);
    let encoded = with_bytes(&template, &header);
    let reason = refusal_reason(&image_decoder_graph(&encoded, None, template.data_type));
    assert!(
        reason.contains("maxval 65535"),
        "refusal names the field and value: {reason}"
    );
}

#[test]
fn bytes_that_are_no_known_container_are_refused() {
    let template = node_tensor!("test_image_decoder_decode_pnm_rgb", "input_0");
    let encoded = with_bytes(&template, b"GIF89a");
    let reason = refusal_reason(&image_decoder_graph(&encoded, None, template.data_type));
    assert!(
        reason.contains("no container"),
        "refusal says why: {reason}"
    );
}

#[test]
fn jpeg2000_reversible_codestream_decodes_to_the_node_test_image() {
    let encoded = node_tensor!("test_image_decoder_decode_jpeg2k_rgb", "input_0");
    let want = node_tensor!("test_image_decoder_decode_jpeg2k_rgb", "output_0");
    assert_decodes_to_node_test_output(&encoded, &want);
}

fn jpeg2000_refusal(marker: &[u8], offset: usize, value: u8) -> String {
    let template = node_tensor!("test_image_decoder_decode_jpeg2k_rgb", "input_0");
    let mut bytes = template.raw_data.expect("fixture holds raw bytes").to_vec();
    let marker_start = bytes
        .windows(marker.len())
        .position(|window| window == marker)
        .expect("the marker is in the fixture");
    bytes[marker_start + offset] = value;
    let encoded = with_bytes(&template, &bytes);
    refusal_reason(&image_decoder_graph(&encoded, None, template.data_type))
}

#[test]
fn jpeg2000_refusals_name_the_marker_field_and_value() {
    let cases: [([u8; 2], usize, u8, &str); 8] = [
        ([0xff, 0x52], 13, 0, "COD wavelet transform 0"),
        ([0xff, 0x52], 8, 1, "COD multiple component transform 1"),
        ([0xff, 0x52], 7, 2, "COD layer count 2"),
        ([0xff, 0x52], 12, 1, "COD code-block style 1"),
        ([0xff, 0x52], 4, 1, "COD precinct sizes 1"),
        ([0xff, 0x52], 5, 1, "COD progression order 1"),
        ([0xff, 0x5c], 4, 0x41, "QCD quantization style 1"),
        ([0xff, 0x90], 11, 2, "SOT tile-part count 2"),
    ];
    for (marker, offset, value, expected) in cases {
        let reason = jpeg2000_refusal(&marker, offset, value);
        assert!(reason.contains(expected), "{expected}: {reason}");
    }
}

#[test]
fn webp_lossy_key_frame_decodes_to_the_node_test_image() {
    let encoded = node_tensor!("test_image_decoder_decode_webp_rgb", "input_0");
    let want = node_tensor!("test_image_decoder_decode_webp_rgb", "output_0");
    assert_decodes_to_node_test_output(&encoded, &want);
}

fn webp_refusal_with_byte(offset: usize, value: u8) -> String {
    let template = node_tensor!("test_image_decoder_decode_webp_rgb", "input_0");
    let mut bytes = template.raw_data.expect("fixture holds raw bytes").to_vec();
    bytes[offset] = value;
    let encoded = with_bytes(&template, &bytes);
    refusal_reason(&image_decoder_graph(&encoded, None, template.data_type))
}

#[test]
fn webp_refusals_name_the_field_and_value() {
    // the frame tag is the first byte of the VP8 payload, at 12 + 8
    let cases: [(usize, u8, &str); 4] = [
        (15, b'L', "chunk type"),
        (20, 0x51, "key frame 1"),
        (20, 0x52, "version 1"),
        (20, 0x40, "show frame 0"),
    ];
    for (offset, value, expected) in cases {
        let reason = webp_refusal_with_byte(offset, value);
        assert!(reason.contains(expected), "{expected}: {reason}");
    }
}

#[test]
fn a_jpeg2000_colourspace_other_than_srgb_is_refused_by_name() {
    let reason = jpeg2000_refusal(b"colr", 10, 18);
    assert!(
        reason.contains("colr enumerated colourspace 18"),
        "refusal names the field and value: {reason}"
    );
}
