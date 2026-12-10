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
