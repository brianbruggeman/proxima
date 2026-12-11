# proxima-onnx

Sans-IO ONNX model parser and op lowering. Hand-rolled protobuf message decode over `proxima-protocols`' schema-agnostic wire walker, faithful to `onnx.proto`, plus a `NodeProto` to `proxima_tensor::Op` lowering that composes the existing closed op algebra.

The parser core operates on `&[u8]` and never performs IO. Field numbers and enum discriminants for the nine covered messages are sourced from `onnx.proto3` in the upstream ONNX repository.

## What it composes

- `proxima-protocols` (protobuf wire walker)
- `proxima-tensor` (the `Op` algebra the lowering targets)
- `proxima-primitives` (`Pipe`)

## Lower-time folds

Elementwise ops whose operands are all lower-time constants (`Add`, `Sub`, `Div`, `Max`, `Ceil`, `Relu`, `Cast`, `CastLike`, ...) fold in the lowering and never become a live `Op`, so a `Pad` fill or a `Loop` trip count computed by an ONNX function body stays readable as a constant. Every lower-time scalar read goes through the fold state's arrays, so a folded result is read the same way an initializer is. `tests/onnx_folded_scalar.rs` reads a `Pad` fill computed by `Sub`. A float result rounds to its declared element through `proxima-numeric`'s codec; `tests/onnx_float_fold.rs` runs the `test_range_*_expanded` node-test models (copied under `tests/fixtures/node_tensors`) through the trip-count fold, and the attention mask's `-inf` `Pad` fill cast like the mask. A `Loop` state input pinned by value binds as a tensor read; `tests/onnx_loop_pinned_state.rs` unrolls one.

`QuantizeLinear` to a float layout (float8, float4) is `x / scale + zero_point` followed by the same `saturate` steps and retag `Cast` runs (`narrowed_for_cast` in `src/lower.rs`); an integer target rounds to even and clamps to the layout's range.

`MatMulInteger` lowers as its function body (`src/lower/matmul_integer.rs`): each operand cast to int32 and less its zero point (the left operand's vector zero point is one per row), then `MatMul`, as `op_matmul_integer.py` computes `A32 @ B32`. The product is evaluated in int32 words, so a sum past 2^24 stays exact (`tests/onnx_lower_matmul_integer.rs`); an operand that is not an 8-bit integer is refused by name.

`QLinearMatMul` lowers as its function body (`src/lower/qlinear_matmul.rs`) in the order of `op_qlinear_matmul.py`: the operands shifted by their zero points and contracted as `MatMulInteger` does (the same exact-sum bound refuses a longer contraction), then `C * (a_scale * b_scale / y_scale) + y_zero_point`, `Round` (half to even), `Clip` to `y_zero_point`'s range and a `Cast` to its declared element type. `QuantizeLinear` rounds before it adds the zero point, so the tail is its own body (`src/lower/requantize.rs`), built from `Mul`, `Div`, `Add`, `Round` (`extra::lower_round`), `Clip` (`extra::lower_clip`) and the layout range of `quantize::integer_range`. Without `y_zero_point` there is no add and the output takes the first operand's declared element type, as the reference reads it; the scale product is rounded to the scales' declared type after each step, as numpy computes it, and the accumulator's rescale stays in the compute float. A scale input that is not one element is refused by name; `tests/onnx_lower_qlinear_matmul.rs` runs the 8 node tests, a tie (0.5 + 1 rounds to 2, where round-then-add gives 1) and the no-zero-point case.

`QLinearConv` lowers as its function body (`src/lower/qlinear_conv.rs`) in the order of `op_qlinear_conv.py`: the operands shifted by their zero points and convolved as `ConvInteger` does, the optional int32 bias added to that integer sum, then `res * (x_scale * w_scale / y_scale) + y_zero_point` clipped to the output type's range and then rounded half to even, the shared tail of `src/lower/requantize.rs`. A per-output-channel `w_scale` is read as `[1, M, 1, 1]`. The exact-sum bound of `ConvInteger` widens by the largest magnitude of a lower-time-constant bias and refuses past it; a bias that is not a lower-time constant is refused because its range is unknown at lower time. `tests/onnx_lower_qlinear_conv.rs` runs the node test, a tie, the no-`y_zero_point` case, a per-channel scale and both bias cases.

## String tensors

A string tensor never enters the `Op` algebra. It is lower-time structure beside sequences: `decode_string_tensor` reads a `TensorProto`'s `string_data`, `InputStructure::Strings` pins it per data set, and `lower_graph_with_strings` returns the strings the graph computes. `StringConcat` folds over two lower-time string tensors with numpy broadcasting, and `Equal` over two of them folds to a `bool` leaf. `StringSplit` folds with Python's `str.split` semantics (an explicit delimiter splits exactly, none or `""` splits on `str.isspace` runs, `maxsplit` leaves the remainder whole), `Y` padded with `""` in the fold state and the counts `Z` an `int64` leaf (`src/lower/string_split.rs`). `StringNormalizer` folds in the reference's order (NFKD accent strip, raw stopwords when case sensitive, case change, case-changed stopwords otherwise); the `locale` attribute is accepted and ignored because Python's `lower` and `upper` are the Unicode default mappings `setlocale` does not change, and an unknown `case_change_action` or a rank other than 1 or 2 is refused with the reference's text (`src/lower/string_normalizer.rs`). `RegexFullMatch` folds a string tensor to a `bool` leaf through `regex-automata`'s `meta::Regex` (alloc tier, `\A(?:pattern)\z`); a pattern the crate rejects is refused with its error text, and a `$` pattern over an element ending in a newline is refused because Python's `$` matches before it. `LabelEncoder` (`ai.onnx.ml`; `lower_node` matches the op name and never reads a node's domain) folds string keys over a lower-time string tensor: a numeric `values_*` gives a leaf with its declared type, string values stay in the fold state, an absent default is the schema's (`_Unused`, -1, -0.0), and float or int64 keys, a missing `default_tensor` and an integer beyond 2^24 are refused by name. Covered by `tests/onnx_string_tensors.rs`, `tests/onnx_string_regex.rs` and `tests/onnx_string_label_encoder.rs` on the node tests' real input and output files.

## Tiers and features

`alloc` is the floor (`no_std` + alloc); `std` (default) adds `std::error::Error`, forwards `proxima-protocols/std` and enables the conflaguration-backed `config` module. Diagnostic and bench features are listed under `[features]` in `Cargo.toml`.

## License

Licensed under MIT OR Apache-2.0, at your option.

Repository: <https://github.com/brianbruggeman/proxima>
