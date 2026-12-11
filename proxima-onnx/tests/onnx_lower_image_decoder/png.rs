use super::{assert_decodes_to_node_test_output, image_decoder_graph, refusal_reason, with_bytes};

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
