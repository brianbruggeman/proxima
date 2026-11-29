#!/bin/sh
# regenerates proxima-model-interop/tests/fixtures/llama_quantize: the parity test's input rows (.f32) and
# llama.cpp's own ggml_quantize_chunk output for each (type, row) (.bin), plus manifest.tsv with sha256.
# harness is built with -ffp-contract=on (clang's default, as the existing fixtures); the quantizer is the prebuilt libggml-base.
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
llama=${LLAMA_CPP:-/Users/brianbruggeman/repos/others/llama.cpp}
build=${GGML_BUILD:-${XDG_CACHE_HOME:-$HOME/.cache}/proxima/llama-ggml-build/bin}
out=$repo/proxima-model-interop/tests/fixtures/llama_quantize
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$out"
rm -f "$out"/*.f32 "$out"/*.bin "$out"/manifest.tsv

clang -O2 -ffp-contract=on -I"$llama/ggml/include" "$repo/scripts/llama_reference/quantize_rows.c" \
    -L"$build" -lggml-base -Wl,-rpath,"$build" -o "$tmp/quantize_rows"
"$tmp/quantize_rows" "$out" > "$tmp/files.tsv"

printf 'file\ttype\trow\telements\tbytes\tsha256\n' > "$out/manifest.tsv"
while IFS="$(printf '\t')" read -r file type row elements bytes; do
    sum=$(shasum -a 256 "$out/$file" | cut -d' ' -f1)
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$file" "$type" "$row" "$elements" "$bytes" "$sum" >> "$out/manifest.tsv"
done < "$tmp/files.tsv"
echo "llama.cpp SHA: $(git -C "$llama" rev-parse HEAD)"
wc -l "$out/manifest.tsv"
