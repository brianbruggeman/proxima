#!/bin/sh
# prints the make_qkx2_quants rows proxima-numeric's range_fit oracle test holds, from the verbatim copy of
# llama.cpp's fit in quantize_oracle.c built -O3 -ffp-contract=on (the shipped libggml-base is -O3; which loops
# clang vectorizes, and so which multiply-adds stay unfused, changes with the optimization level and with
# including ggml-quants.c whole: proxima-numeric/src/fused.rs `accumulate`).
# usage: scripts/llama_reference/quantize_oracle.sh [contract]   (contract: on | off, default on)
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
clang -O3 -ffp-contract="${1:-on}" "$repo/scripts/llama_reference/quantize_oracle.c" -o "$tmp/quantize_oracle"
"$tmp/quantize_oracle"
