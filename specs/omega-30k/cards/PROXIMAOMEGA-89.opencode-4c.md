Card PROXIMAOMEGA-89, writer 4c: one judge fix and the lint gate for omega/tests/capability.rs (part 1). Budget: 15 min.

Worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (cd there first; every git command uses `git -C` with that path). Edit only omega/tests/capability.rs. Do not commit, do not stash, do not touch any other file (omega/tests/support/mod.rs was just rustfmt-formatted by the coordinator; leave it). No Python, no Perl, no sed -i: edit with your editor tool.

moves-GAP: omega/ tracked lines unchanged by this writer (capability.rs is untracked).

Invariants that must hold when you finish:
1. The C12 cell (c12_emit_diagnostics, its helpers emit_diagnostics and emit_diagnostic_lines) asserts `omega::msl::diagnose_tiled_gemm_block` on the bound op that answers for the program's root, the elementwise Add (`BoundOp.node`, proxima-tensor/src/bind/types_layout_boundop.rs:249, equals the root `NodeId`), never on whichever bound op comes first: `bind` (proxima-tensor/src/bind/gdn_moe_fusion_apply.rs:22) returns ops in program order, so the first may be an input leaf, which makes the assertion vacuous. Read the current emit_diagnostic_lines and make it hold; a program with no bound op for its root returns `Err(Outcome::Refused(Refusal::Malformed("program bound no root op")))`.
2. The file carries no `#[rustfmt::skip]` and `rustfmt +nightly --edition 2024 --check omega/tests/capability.rs` exits 0 (it now formats the mounted modules too; they are clean).
3. Clippy is clean for the test target on the full Mac feature set (the workspace denies unwrap_used and expect_used; the file's top `#![allow]` carries its reason).

## Checks (run each; report every command and its literal output)
grep -c 'rustfmt::skip' omega/tests/capability.rs   expect 0 (grep exit 1)
rustfmt +nightly --edition 2024 --check omega/tests/capability.rs; echo rc=$?   expect rc=0, no diff
grep -c 'resolved.first()' omega/tests/capability.rs   expect 0 (grep exit 1)
grep -c '#\[test\]' omega/tests/capability.rs   expect 1
grep -cE '^ *"C([1-9]|1[0-9]|2[0-4])" =>' omega/tests/capability.rs   expect 12
grep -cE '(^|[^A-Za-z0-9_])[0-9_.eE]*(f16|f32|f64|bf16)($|[^A-Za-z0-9_])|(FloatLayout|DType|NumericFormat|Numerics|Codec)::[A-Z]' omega/tests/capability.rs   expect 0
wc -l omega/tests/capability.rs   report the number

## Lint gate (two cargo runs allowed, one at a time, -j 4)
`vm_stat | head -5` and `sysctl -n vm.loadavg` first (first load number must be <= 30, else wait 60 s, up to 15 min, then stop and report).
timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-4/target cargo clippy -j 4 -p proxima-omega --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability -- -D warnings > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-4/clippy4c-mac.log 2>&1; echo EXIT=$?
Expect EXIT=0. Report `grep -c '^error' <log>` and `grep -cE '^warning: (unused|this|function|variable|the|redundant|manual|needless)' <log>` (Rust lint warnings; the mlx C++ build-script warnings are not lint warnings). If red, fix only capability.rs and rerun once; if still red, report the first 30 error lines verbatim.

## Report
The new emit_diagnostic_lines body with its line range, every check above with its literal output, the clippy EXIT and counts.
