use super::{assert_decodes_to_node_test_output, image_decoder_graph, refusal_reason, with_bytes};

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
