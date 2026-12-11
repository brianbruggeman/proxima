use super::{assert_decodes_to_node_test_output, image_decoder_graph, refusal_reason, with_bytes};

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
