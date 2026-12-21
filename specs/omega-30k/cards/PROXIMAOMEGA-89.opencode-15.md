Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), writer 15: the mnist fusion tripwire counts the fusion that happens. Budget: 20 minutes.

Every shell command starts with `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 &&` welded in. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current`. The toplevel must be that path and the branch card/proximaomega-88; if not, stop and say so.

Edit only proxima-onnx/tests/epilogue_fuse_alloc.rs, with your edit tool (never sed -i, perl -pi or a script rewrite). Do not stage, commit, stash, reset, or run rustfmt in write mode on any other file. Other uncommitted files in this tree belong to other writers: do not touch them.

## What was measured (writer 14, 2026-12-20, log /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-14/writer-14.log)

On the real mnist.onnx, the program `proxima_tensor::cpu::evaluate_named` binds has 20 bound ops: 13 `constant` and 7 `reduce`, and all 7 reduces carry a non-empty `epilogue_operands` (for example `epilogue_body=[Identity, Add, Maximum]`, the Gemm bias and Relu). There is no `Elementwise` op left. Since 4fb740150 ("fuse reduce epilogues by the facts, not a feature") the CPU binder fuses those consumers into the `Reduce` at bind time, so the arena's runtime fusion (`epilogue_fuse_plan`, proxima-tensor/src/cpu/arena.rs:2690, which needs an `Elementwise` consumer at :2712) has nothing to fuse, and `epilogue_fuse_totals()` reads hits=0. The test's assertion at :206 (`hits > 0`) therefore fails although the fusion does happen, one layer earlier. The writer-14 log holds the probe source (search `epilogue_fuse_probe.rs`): it bound the program with the public `proxima_tensor::cpu::bind_step_ops`, the call `proxima-onnx/tests/bge_arena_bind_equals_step_bind.rs:57-64` also makes.

## The change

- Keep the allocation measurement and the runtime totals print as they are.
- Replace the tripwire: bind the lowered mnist program the way `evaluate_named` binds it (follow `evaluate_named` to its binder and use the same options; `bind_step_ops` as in the probe), count the bound `BoundOpKind::Reduce` with a non-empty `epilogue_operands` (the match in omega/tests/wgsl_reduce_epilogue_fusion_parity.rs:23-36), and assert that count is greater than 0 with the message that epilogue fusion must fire on the real mnist model (N==0 tripwire). Print the count next to the runtime totals.
- Fix the module doc (:1-32) sentences that are now false: that `apply_epilogue_fused_monomorphic` fires 5 times per image over 26,282 elements per image, and that the test measures that kernel. Say in a sentence or two that since 4fb740150 the CPU binder fuses these epilogues into the reduce at bind time (7 of 7 reduces on mnist), so the loop measures the bind-fused evaluation and the tripwire counts the bound epilogues. Keep everything else in the doc.
- Rules: no new `#[ignore]`; no function over 25 lines (split a helper if the test body grows); no comments unless one states why; imports at the top of the file.

## Checks

Logs go in /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-15/ (mkdir -p first). Source `scripts/host-checkpoint-env.sh` in the same shell before cargo, prefix every cargo command with `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done;`, and run it with `timeout -k 30s 15m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx`.

1. `<prefix> git wt cargo val --profile gate -p proxima-onnx --lib --tests --output plain > <logdir>/onnx.log 2>&1; echo EXIT=$?`, then `grep -E '^(SUMMARY|FAIL)' <logdir>/onnx.log` and `grep -n 'epilogue_fuse_alloc:' <logdir>/onnx.log`. Expected: EXIT=0, failed=0, ignored=0, and the tripwire line printing the bound count 7.
2. `<prefix> git wt cargo clippy -p proxima-onnx --tests -- -D warnings > <logdir>/clippy.log 2>&1; echo EXIT=$?` prints EXIT=0.
3. `rustfmt --edition 2024 --config skip_children=true --check proxima-onnx/tests/epilogue_fuse_alloc.rs | grep -c 'Diff in'` prints 0 (format only this file if needed).
4. `git grep -c '#\[ignore' -- proxima-onnx; echo rc=$?` prints rc=1.

If a test fails, report its panic text and stop; do not weaken it.

## Report

`git diff -- proxima-onnx/tests/epilogue_fuse_alloc.rs`; every literal EXIT line; each grep output verbatim; the SUMMARY test count.
