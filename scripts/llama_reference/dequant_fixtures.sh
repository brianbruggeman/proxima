#!/bin/sh
# regenerates proxima-numeric/tests/fixtures/llama_dequant from llama.cpp's own quantize + to_float
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
llama=${LLAMA_CPP:-/Users/brianbruggeman/repos/others/llama.cpp}
model=${MODEL:-/Users/brianbruggeman/models/granite-4.0-350m/granite-4.0-350m-bf16.gguf}
build=${BUILD_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/proxima/llama-ggml-build}
out=$repo/proxima-numeric/tests/fixtures/llama_dequant
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$out"
rm -f "$out"/*.bin "$out"/*.expected.txt "$out"/manifest.tsv

# the prebuilt llama.cpp/build can be stale (it lacked q1_0/q2_0); build ggml-base out of tree from the exact source
if [ ! -e "$build/bin/libggml-base.dylib" ] && [ ! -e "$build/bin/libggml-base.so" ]; then
    cmake -S "$llama" -B "$build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_BLAS=OFF \
        -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF
    cmake --build "$build" --target ggml-base -j 3
fi

clang -O2 -I"$llama/ggml/include" "$repo/scripts/llama_reference/dequant_fixtures.c" \
    -L"$build/bin" -lggml-base -Wl,-rpath,"$build/bin" -o "$tmp/dequant_fixtures"
"$tmp/dequant_fixtures" "$model" "$out" > "$tmp/run.log"
cat "$tmp/run.log"
tensor=$(sed -n 's/^tensor: //p' "$tmp/run.log")
sha=$(git -C "$llama" rev-parse HEAD)

cat > "$out/README.md" <<README
# llama.cpp dequantization fixtures

Each \`<type>.bin\` holds blocks that llama.cpp itself quantized from the first 1024 values of a real model weight.
Each \`<type>.expected.txt\` holds llama.cpp's own \`to_float\` (dequantize_row_*) output for those blocks, one f32 bit pattern (\`%08x\`) per line.
The expected values are llama.cpp's \`to_float\` output, not a proxima computation.

- llama.cpp SHA: $sha
- model: $model
- tensor: $tensor
- quantizer: \`ggml_quantize_chunk\` (all-ones imatrix for types that require one), \`from_float_ref\` otherwise
- \`manifest.tsv\`: type name, ggml type id, elements, bytes, blocks, block size, imatrix, quantizer
- skipped: f32, f64, i8..i64 (not block types), q8_1 and q8_K (no \`to_float\` in llama.cpp), removed and deprecated ids

Regenerate:

    scripts/llama_reference/dequant_fixtures.sh
README
