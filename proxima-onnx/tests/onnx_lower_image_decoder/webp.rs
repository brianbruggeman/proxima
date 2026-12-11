use super::{assert_decodes_to_node_test_output, image_decoder_graph, refusal_reason, with_bytes};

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
