use super::{assert_decodes_to_node_test_output, image_decoder_graph, refusal_reason, with_bytes};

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
fn a_jpeg2000_colourspace_other_than_srgb_is_refused_by_name() {
    let reason = jpeg2000_refusal(b"colr", 10, 18);
    assert!(
        reason.contains("colr enumerated colourspace 18"),
        "refusal names the field and value: {reason}"
    );
}
