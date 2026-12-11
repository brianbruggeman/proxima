use proxima_onnx::decode_numeric_tensor;
use proxima_onnx::lower::element_format;
use proxima_onnx::messages::TensorProto;

use super::{
    assert_decodes_to_node_test_output, image_decoder_graph, refusal_reason, run_image_decoder,
    with_bytes,
};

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
