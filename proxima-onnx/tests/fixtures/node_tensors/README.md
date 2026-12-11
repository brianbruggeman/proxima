# node-test tensors

Bare `TensorProto` files copied unchanged from the ONNX v1.22.0 backend node
tests (`onnx/backend/test/data/node/<test>/test_data_set_0/<input_0|output_0>.pb`),
named `<test>.<file>.pb`. ONNX is Apache-2.0, copyright the ONNX project
contributors. They exercise `decode_numeric_tensor` in
`../../onnx_decode_elements.rs`, one per `TensorProto.DataType` the suite carries.

The `test_attention_3d`, `test_attention_3d_gqa` and
`test_attention_3d_diff_heads_sizes` files (`input_0`, `input_1`, `input_2`,
`output_0`) feed `../../onnx_lower_attention.rs`, which lowers rank-3 Q, K and V
Attention and compares against `output_0`.

The `test_attention_4d_with_past_and_present`, `test_attention_4d_with_qk_matmul_softmax`
and `test_attention_4d_with_past_and_present_qk_matmul_bias_3d_mask_causal` files
(every `input_N` and `output_N`) feed the same test, which checks `Y`,
`present_key`, `present_value` and `qk_matmul_output` against them.

The `test_attention_4d_diff_heads_mask4d_padded_kv` files (`input_0` to `input_4`, with
`input_4` the int64 `nonpad_kv_seqlen`, and `output_0`) feed the same test, which checks `Y`.

The `test_slice_neg_steps` files (`input_0` data, `input_1` to `input_4` starts, ends,
axes and steps, `output_0`) feed `../../onnx_lower_movement.rs`, which lowers the
negative-step Slice and compares against `output_0`.

The `test_rotary_embedding`, `test_rotary_embedding_interleaved` and
`test_rotary_embedding_with_rotary_dim` files (`input_0` to `input_3` and `output_0`)
feed `../../onnx_lower_rotary.rs`, which lowers RotaryEmbedding and compares against
`output_0`.

The `test_gridsample`, `test_gridsample_reflection_padding`,
`test_gridsample_nearest_align_corners_1_additional_1`, `test_gridsample_bicubic` and
`test_gridsample_volumetric_bilinear_align_corners_0` files (`input_0`, `input_1`,
`output_0`) feed `../../onnx_lower_grid_sample.rs`, which lowers GridSample and compares
against `output_0`.

The `test_roialign_aligned_false` and `test_roialign_mode_max` files (`input_0` X, `input_1`
rois, `input_2` batch_indices, `output_0`) feed `../../onnx_lower_roi_align.rs`, which lowers
RoiAlign and compares against `output_0`.

The `test_scatter_elements_with_duplicate_indices` files (`input_0` data, `input_1` indices,
`input_2` updates, `output_0`) feed `../../onnx_lower_scatter.rs`, which lowers the
add-reduction ScatterElements and compares against `output_0`.

The `test_scatternd_multiply` files (`input_0` data, `input_1` indices, `input_2` updates,
`output_0`) feed the same test, which lowers the mul-reduction ScatterND and compares
against `output_0`.

The `test_maxpool_1d_default` and `test_averagepool_1d_default` files (`input_0`,
`output_0`) feed `../../onnx_lower_extra.rs`, which lowers the rank-3 MaxPool and
AveragePool over one spatial axis and compares against `output_0`.

The `test_lppool_1d_default` and `test_lppool_3d_default` files (`input_0`, `output_0`) feed
`../../onnx_lower_extra.rs`, which lowers LpPool with p = 3 over one and three spatial axes
and compares against `output_0`.

The `test_causal_conv_with_state_basic`, `test_causal_conv_with_state_silu` and
`test_causal_conv_with_state_with_bias_and_past_state` files (every `input_N` and
`output_N`) feed `../../onnx_lower_causal_conv.rs`, which lowers CausalConvWithState
through its function body and compares `output` and `present_state` against them.

The `test_linear_attention_gated_delta` and `test_linear_attention_gated_delta_gqa` files
(`input_0` query, `input_1` key, `input_2` value, `input_3` decay, `input_4` beta, `output_0`,
`output_1`) feed `../../onnx_lower_linear_attention.rs`, which lowers LinearAttention through its
function body (a Scan per update rule, with and without grouped query heads) and compares
`output` and `present_state` against them.

The `test_flexattention` and `test_flexattention_score_mod` files (every `input_N` and
`output_0`) feed `../../onnx_lower_flex_attention.rs`, which lowers FlexAttention through
its function body, with the score_mod subgraph rebuilt by hand, and compares `Y` against them.

The `test_maxunpool_export_without_output_shape` files (`input_0` values, `input_1` indices,
`output_0`) and the `test_maxunpool_export_with_output_shape` files (the same, plus `input_2`
the int64 `output_shape`) feed `../../onnx_lower_unpool.rs`, which lowers MaxUnpool through its
flatten-scatter-reshape body and compares against `output_0`.

The `test_tensorscatter`, `test_tensorscatter_3d` and `test_tensorscatter_circular` files
(`input_0` past_cache, `input_1` update, `input_2` int64 write_indices, `output_0`) feed
`../../onnx_lower_tensor_scatter.rs`, which lowers TensorScatter as a ScatterElements over
computed indices and compares against `output_0`.

The `test_bitshift_left_uint16` and `test_bitshift_right_uint8` files (`input_0` value,
`input_1` shift amount, `output_0`) and the `test_bitwise_not_3d` and `test_bitwise_not_4d`
files (`input_0`, `output_0`) feed `../../onnx_lower_bitwise.rs`, which lowers BitShift and
BitwiseNot and compares against `output_0`.

The `test_bitwise_and_ui8_bcast_4v3d`, `test_bitwise_or_i16_4d` and `test_bitwise_xor_i16_3d`
files (`input_0`, `input_1`, `output_0`) feed the same test, which lowers BitwiseAnd, BitwiseOr
and BitwiseXor and compares against `output_0`.

The `test_bitwise_and_i32_2d` files (`input_0`, `input_1`, `output_0`) feed the same test, which evaluates
BitwiseAnd on their full-range int32 values and asserts the refusal names the exact-integer limit.

The `test_dft_opset19`, `test_dft_axis_opset19`, `test_dft_rfft_opset19`, `test_dft_inverse_opset19` and
`test_dft_irfft_opset19` files (`input_0`, `output_0`) feed `../../onnx_lower_dft.rs`, which lowers DFT
through its twiddle-table body and compares against `output_0`.

The `test_stft` files (`input_0` signal, `input_1` frame_step, `input_2` frame_length, `output_0`) and the
`test_stft_with_window` files (`input_0` signal, `input_1` frame_step, `input_2` window, `output_0`) feed
`../../onnx_lower_stft.rs`, which lowers STFT through its framing and DFT body and compares against `output_0`.

The `flex_attention_wide_scale` files (`input_0` to `input_2` and `output_0`) are the node
suite's `test_flexattention_double` data set 0, copied byte for byte. They feed the same
test file, which binds each input with the element type its own tensor carries and checks
that the default-scale chain over those inputs yields the stored `Y`.

The `test_top_k` (float, largest) and `test_top_k_same_values_2d` (int64, every row tied)
files (`input_0` data, `input_1` k, `output_0` values, `output_1` indices) feed
`../../onnx_lower_topk.rs`, which lowers TopK through its pairwise-rank body and compares
`values` and `indices` against them.

The `test_tfidfvectorizer_tf_batch_onlybigrams_skip5` (a `[2, 6]` batch, bigrams only) and
`test_tfidfvectorizer_tf_uniandbigrams_skip5` (a rank-1 row, unigrams and bigrams) files
(`input_0` X, `output_0` Y) feed `../../onnx_lower_tfidf.rs`, which lowers TfIdfVectorizer
through its shifted-equality body and compares `Y` against `output_0`.

The `test_simple_rnn_defaults` files (`input_0` X, `input_1` W, `input_2` R and `output_0` Y_h)
feed `../../onnx_lower_rnn.rs`, which lowers RNN by unrolling its steps and compares `Y_h`
against `output_0`.

The `test_gru_defaults` files (`input_0` X, `input_1` W, `input_2` R and `output_0` Y_h)
feed `../../onnx_lower_gru.rs`, which lowers GRU as a recurrence cell and compares `Y_h`
against `output_0`.

The `test_lstm_with_peepholes` files (`input_0` X, `input_1` W, `input_2` R, `input_3` B,
`input_4` sequence_lens, `input_5` initial_h, `input_6` initial_c, `input_7` P and `output_0` Y_h)
feed `../../onnx_lower_lstm.rs`, which lowers LSTM as a recurrence cell and compares `Y_h`
against `output_0`.

The `test_dropout_default_mask` (`input_0` data, `output_1` the bool mask) and
`test_range_int32_type_negative_delta` (`input_0` to `input_2` start, limit, delta, and
`output_0`) files feed `../../onnx_lower_static_dtype.rs`, which lowers the node, evaluates it
and checks the output's element type and values against them. So do the
`test_eyelike_without_dtype` files (`input_0` and `output_0`) and the `test_eyelike_with_dtype`
files (`input_0` and the wide-float `output_0`, with the `dtype` attribute set to its type).

The `test_affine_grid_2d_expanded` file (`input_1`, the int64 `size`) feeds
`../../onnx_folded_branches.rs`, which takes it through a folded `If` whose `Split` outputs reach
a negative-axis `Concat`.

The `test_compress_0`, `test_compress_1`, `test_compress_default_axis` and `test_compress_negative_axis` files
(`input_0` data, `input_1` the bool condition, `output_0`) feed `../../onnx_lower_compress.rs`, which lowers
Compress to a Gather of the condition's true positions and compares against `output_0`.

The `test_col2im`, `test_col2im_5d`, `test_col2im_dilations`, `test_col2im_pads` and `test_col2im_strides` files
(`input_0` columns, `input_1` image_shape, `input_2` block_shape, `output_0`) feed `../../onnx_lower_col2im.rs`,
which lowers Col2Im as a constant scatter and compares against `output_0`.

The `test_batchnorm_example_training_mode` files (`input_0` x, `input_1` scale, `input_2` bias,
`input_3` input_mean, `input_4` input_var, and `output_0` y, `output_1` output_mean, `output_2`
output_var) feed `../../onnx_lower_batch_norm.rs`, which lowers `BatchNormalization` with
`training_mode=1` from batch reductions and compares all three outputs.

`../../onnx_loop_trip_count.rs` carries `test_loop11`'s values by hand (trip count 5 from
`input_0`, the state -2 from `input_2`, the scan `output_1` of -1, 1, 4, 8, 13 and the state
`output_0` of 13); no tensor file is copied for it.

The `test_unique_sorted_with_axis_3d` and `test_unique_not_sorted_without_axis` files (`input_0`
is `X`; `output_0` to `output_3` are `Y`, `indices`, `inverse_indices` and `counts`) feed
`../../onnx_lower_unique.rs`, which folds `Unique` over the constant `X` and checks all four
outputs' element types and values against them.

The `test_convinteger_with_padding` files (`input_0` x, `input_1` w, `input_2` x_zero_point,
`input_3` w_zero_points and `output_0` y) and the `test_convinteger_without_padding` files
(`input_0` x, `input_1` w, `input_2` x_zero_point and `output_0` y) feed
`../../onnx_lower_conv_integer.rs`, which lowers ConvInteger as a zero-point-shifted `Conv` and
compares the int32 `y` against `output_0`.

The `test_basic_deform_conv_with_padding`, `test_deform_conv_with_multiple_offset_groups` and
`test_deform_conv_with_mask_bias` files (`input_0` X, `input_1` W, `input_2` offset, with
`input_3` B and `input_4` mask for the last, and `output_0`) feed `../../onnx_lower_deform_conv.rs`,
which lowers DeformConv through GridSample and compares against `output_0`.

The `test_nonmaxsuppression_two_classes` and `test_nonmaxsuppression_iou_threshold_boundary`
files (`input_0` to `input_4` are `boxes`, `scores`, `max_output_boxes_per_class`,
`iou_threshold` and `score_threshold`; `output_0` is `selected_indices`) feed
`../../onnx_lower_non_max_suppression.rs`, which folds `NonMaxSuppression` over the constant
inputs and checks the int64 output's element type and values against them.

The `test_ai_onnx_ml_binarizer` files (`input_0` is `X`, a 3x4x5 float tensor; `output_0` is `Y`)
feed `../../onnx_lower_ml.rs`, which lowers `Binarizer` with `threshold = 1.0` and checks the
output's element type and values against them.

The `test_ai_onnx_ml_array_feature_extractor` files (`input_0` is the 3x4 float `x`, `input_1` the
int64 `y` holding columns 0 and 1; `output_0` is the 3x2 `z`) feed the same test file, which
lowers `ArrayFeatureExtractor` as a last-axis gather and checks the output against them.

The `test_ai_onnx_ml_tree_ensemble_single_tree` (3x2 double `X`) and
`test_ai_onnx_ml_tree_ensemble_set_membership` (6x1 float `X`) files each hold the node test's
`model.onnx` (renamed `.model.onnx`; a `.pb` here must be a TensorProto, and the tree attributes are tensors), `input_0` and `output_0`; the same
test file lowers the model's `TreeEnsemble` node and checks the output against `output_0`.

The `test_nonzero_example` files (`input_0` is the bool `condition`, `output_0` the int64
`[rank, count]` coordinates) feed `../../onnx_lower_non_zero.rs`, which folds `NonZero` over the
constant input and checks the output's element type and values against them.

The `test_melweightmatrix` files (`input_0` to `input_4` are `num_mel_bins`, `dft_length`,
`sample_rate`, `lower_edge_hertz` and `upper_edge_hertz`; `output_0` is the `[9, 8]` filter bank)
feed `../../onnx_lower_mel_weight_matrix.rs`, which folds `MelWeightMatrix` over the constant
scalars and checks the output's element type and values against them.

The `test_image_decoder_decode_png_rgb` files (`input_0` is the uint8 encoded image, a 32x32 PNG
with bit depth 8, colour type 2 and no interlacing; `output_0` the uint8 `[32, 32, 3]` RGB image)
feed the same test file, which folds `ImageDecoder` over the constant bytes.

The `test_image_decoder_decode_jpeg_rgb`, `test_image_decoder_decode_jpeg_bgr` and
`test_image_decoder_decode_jpeg_grayscale` files (the three `input_0` are the same 1072-byte
uint8 baseline JPEG, 32x32, three components with 4:2:0 chroma; `output_0` is the uint8 `[32, 32, 3]`
RGB image, the same image with the channel axis reversed for BGR, and the `[32, 32, 1]` luma image for
Grayscale) feed `../../onnx_lower_image_decoder/jpeg.rs`, which folds `ImageDecoder` over the constant
bytes with each `pixel_format`.

The `test_image_decoder_decode_tiff_rgb` files (`input_0` is the uint8 encoded image, a 32x32
little-endian TIFF with one uncompressed strip, 8-bit RGB samples and chunky planar configuration;
`output_0` the uint8 `[32, 32, 3]` RGB image) feed `../../onnx_lower_image_decoder/tiff.rs`, which folds
`ImageDecoder` over the constant bytes.

The `test_image_decoder_decode_webp_rgb` files (`input_0` is the uint8 encoded image, a 552-byte 32x32
lossy WebP: a simple RIFF container holding one `VP8 ` key frame; `output_0` the uint8 `[32, 32, 3]` RGB image Pillow reports for it) feed
`../../onnx_lower_image_decoder/webp.rs`, which folds `ImageDecoder` over the constant bytes.

The `test_image_decoder_decode_bmp_rgb` files (`input_0` is the uint8 encoded image, a 32x32
24-bit uncompressed bottom-up BMP with a 40-byte info header; `output_0` the uint8 `[32, 32, 3]`
RGB image) feed the same test file, which folds `ImageDecoder` over the constant bytes.

The `test_image_decoder_decode_pnm_rgb` files (`input_0` is the uint8 encoded P6 image, a 32x32
`maxval` 255 PNM; `output_0` the uint8 `[32, 32, 3]` RGB image) feed `../../onnx_lower_image_decoder/pnm.rs`,
which folds `ImageDecoder` over the constant bytes and checks the output's element type and values
against them.

The `test_image_decoder_decode_jpeg2k_rgb` files (`input_0` is the uint8 encoded image, a 1901-byte
JP2 file holding a 32x32 Pillow-saved checkerboard: one tile, one layer, LRCP, 5 decomposition
levels, reversible 5/3, no quantization, no component transform, 64x64 code-blocks; `output_0` the
uint8 `[32, 32, 3]` RGB image, which that lossless stream reproduces exactly) feed the same test
file, which folds `ImageDecoder` over the constant bytes.

The ten `test_bitcast_*` files (`input_0` and `output_0` each) feed `../../onnx_lower_bitcast.rs`,
which lowers `BitCast` and compares the output's bits, never its words.
