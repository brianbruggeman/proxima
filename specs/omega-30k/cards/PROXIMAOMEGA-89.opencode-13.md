Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), writer 13: one tolerance in the capability test, then the Mac checks of the final file. Budget: 25 minutes.

Every shell command starts with `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 &&` welded in. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current && wc -l omega/tests/capability.rs`. The toplevel must be that path, the branch card/proximaomega-88 and the file 1698 lines; if not, stop and say so.

Edit only omega/tests/capability.rs, with your edit tool (never sed -i, perl -pi or a script rewrite). Do not stage, commit, stash or reset. Other files in this tree are uncommitted work of other writers: do not touch them.

## The change

The literal `1e-3` appears 5 times (capability.rs:299, :313, :405, :412, :430). `within_tolerance` (:297-300) already exists. Make the tolerance one named const and route every comparison through it:
- one `const TOLERANCE: ConstantLiteral = 1e-3;` near `within_tolerance`;
- `within_tolerance` and `control_differs` (:307-314, a different predicate, `>=`) use `TOLERANCE`;
- the two value checks in the CPU softmax cell (:401-406 and :409-412) and `compare_mlp` (:416-431) call `within_tolerance(...)` instead of their own zip-and-compare.
- Nothing else changes: behaviour, cell counts, report lines; one `#[test]`, no `#[ignore]`; no function over 25 lines; no comments unless one states why; no f16/f32/f64/bf16 type token (the existing API name `read_placed_buffer_f32_into` stays); no `DType::`, `Codec::`, `NumericFormat::` or `FloatLayout::` constant. `grep -c '1e-3' omega/tests/capability.rs` prints 1. `wc -l` goes down.

## Checks

Logs go in /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-13/ (mkdir -p first). Prefix every cargo command with `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done;` and run it with `timeout -k 30s 15m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx`.

1. `rustfmt +nightly --edition 2024 --config skip_children=true omega/tests/capability.rs`, then `--check` on the same file prints nothing.
2. Mac clippy: `<prefix> git wt cargo clippy -p proxima-omega --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability -- -D warnings > <logdir>/clippy-mac.log 2>&1; echo EXIT=$?` prints EXIT=0.
3. CUDA set compiles (the Versailles feature set, with instrument as card 89 runs it, and without): `<prefix> git wt cargo check -p proxima-omega --no-default-features --features std,cpu,cuda-driver,wgpu-backend,train,instrument --tests > <logdir>/check-cuda-i.log 2>&1; echo EXIT=$?` and the same without `,instrument` into check-cuda.log; both EXIT=0.
4. Mac cells: `<prefix> OMEGA_CELLS_OUT=specs/omega-30k/cells-mac.txt git wt cargo val -p proxima-omega --profile gate --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability --output plain > specs/omega-30k/val-mac.log 2>&1; echo EXIT=$?`, then `tail -1 specs/omega-30k/cells-mac.txt; grep -E '^(SUMMARY|FAIL)' specs/omega-30k/val-mac.log; grep -c '^row C' specs/omega-30k/cells-mac.txt; grep -E '^(identity|identities|cache-hit)' specs/omega-30k/cells-mac.txt`. Expected: EXIT=0, `capabilities=24  cells host=mac cpu=5 metal=20 cuda=0 wgpu=8 coreml=1 mlx=1 hip-listed=0 nodevice=0 passed=35 failed=0`, `SUMMARY  passed=1 failed=0`, 24 rows.

If a check fails, report the error text and stop; do not weaken a cell.

## Report

`git diff --stat -- omega/tests/capability.rs`; `grep -c '1e-3'` and `wc -l`; every literal EXIT line; each grep output verbatim.
