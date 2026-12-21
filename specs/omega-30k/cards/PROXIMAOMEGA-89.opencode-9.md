Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), writer 9: the mlx-gdn build of proxima-model-interop. Budget: 15 minutes.

Every shell command starts with `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 &&` welded in. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current`. The toplevel must be that path and the branch card/proximaomega-88. If either differs, stop and say so.

Edit only proxima-model-interop/src/generate/mod.rs. Do not run rustfmt on it, do not stage, commit, stash or reset.

## The defect

`cargo check -p proxima-model-interop --features mlx-gdn --lib` fails with EXIT=101 (measured 2026-12-20, log /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-6/):

`error: unused import: omega::mlx --> proxima-model-interop/src/generate/mod.rs:65:5`

The workspace denies warnings. The import sits at :64-65 (`#[cfg(feature = "mlx-gdn")]` then `use omega::mlx;`). SPEC.md:77 records it as an unused import with no other use in proxima-model-interop/src/generate/.

## Invariants

- (a) Nothing unused is imported, so the mlx-gdn build compiles.
- (b) Remove only those two lines. Run `git grep -n 'mlx' -- proxima-model-interop/src` first and report every hit, so it is known that no other line uses the module.
- (c) `git diff --numstat -- proxima-model-interop` prints `0	2	proxima-model-interop/src/generate/mod.rs`.

## Checks

Prefix each with `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done;` and run it under `timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/target`. Logs go to /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-9/ (mkdir -p it first).

1. `cargo check -j 4 -p proxima-model-interop --features mlx-gdn --lib > <log> 2>&1; echo EXIT=$?` gives EXIT=0.
2. `cargo check -j 4 -p proxima-model-interop --lib > <log> 2>&1; echo EXIT=$?` gives EXIT=0.

Run each at most twice. If check 1 is still red for another reason, stop and report the first error block and its file:line.

## Report

- the diff;
- the mlx grep hits;
- the literal EXIT lines, in order.
