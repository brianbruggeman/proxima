use super::{assert_decodes_to_node_test_output, image_decoder_graph, refusal_reason, with_bytes};

#[test]
fn pnm_p6_rgb_decodes_to_the_node_test_image() {
    let encoded = node_tensor!("test_image_decoder_decode_pnm_rgb", "input_0");
    let want = node_tensor!("test_image_decoder_decode_pnm_rgb", "output_0");
    assert_decodes_to_node_test_output(&encoded, &want);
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
