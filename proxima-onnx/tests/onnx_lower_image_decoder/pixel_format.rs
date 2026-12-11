use proxima_onnx::decode_numeric_tensor;
use proxima_tensor::op::ConstantLiteral;

use super::{image_decoder_graph, refusal_reason, run_image_decoder, with_bytes};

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
fn bytes_that_are_no_known_container_are_refused() {
    let template = node_tensor!("test_image_decoder_decode_pnm_rgb", "input_0");
    let encoded = with_bytes(&template, b"GIF89a");
    let reason = refusal_reason(&image_decoder_graph(&encoded, None, template.data_type));
    assert!(
        reason.contains("no container"),
        "refusal says why: {reason}"
    );
}
