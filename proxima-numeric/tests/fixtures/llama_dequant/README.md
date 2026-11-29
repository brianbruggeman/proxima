# llama.cpp dequantization fixtures

Each `<type>.bin` holds blocks that llama.cpp itself quantized from the first 1024 values of a real model weight.
Each `<type>.expected.txt` holds llama.cpp's own `to_float` (dequantize_row_*) output for those blocks, one f32 bit pattern (`%08x`) per line.
The expected values are llama.cpp's `to_float` output, not a proxima computation.

- llama.cpp SHA: f1ea206218210afb913ae2f5d2c51faed35915da
- model: /Users/brianbruggeman/models/granite-4.0-350m/granite-4.0-350m-bf16.gguf
- tensor: token_embd.weight (bf16)
- quantizer: `ggml_quantize_chunk` (all-ones imatrix for types that require one), `from_float_ref` otherwise
- `manifest.tsv`: type name, ggml type id, elements, bytes, blocks, block size, imatrix, quantizer
- skipped: f32, f64, i8..i64 (not block types), q8_1 and q8_K (no `to_float` in llama.cpp), removed and deprecated ids

## Reference build

Every fixture here, and the encode oracle built from them, comes from one build: llama.cpp f1ea2062, clang -O3 on aarch64, linked against the out-of-tree ggml-base build (`~/.cache/proxima/llama-ggml-build`).
That build contracts a multiply and an add into one `fmadd` where the C writes them as one expression, and it vectorizes the sums `make_qkx2_quants` accumulates (`fused::accumulate`).

llama.cpp's own x86 build does not write the same bytes. The same SHA built on an x86 host (i7-9700K, gcc) differs from the aarch64 build on 5 of 26 interop rows (q2_k x2, q4_k gaussian, q5_k x2) and on the granite q4_K fixture.
So there is no single "local incumbent" to mirror, and our encoder pins this one build: `fused::fma` is a correctly rounded fused multiply-add on every host and in every feature tier, so the bytes `encode_blocks` writes, and the fixture tests that compare them, mean the same thing on every host.
The decode keeps the target rule (`fused::mul_add`): its products are exact, so the rule changes only NaN payloads.

Regenerate:

    scripts/llama_reference/dequant_fixtures.sh
