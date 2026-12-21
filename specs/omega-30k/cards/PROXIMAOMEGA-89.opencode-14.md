Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), writer 14: why the cpu epilogue fusion never fires on real mnist, and the last two proxima-onnx ignores. Budget: 25 minutes.

Every shell command starts with `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 &&` welded in. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current`. The toplevel must be that path and the branch card/proximaomega-88; if not, stop and say so.

Do not stage, commit, stash or reset. Edit only the files named below, with your edit tool. Other uncommitted files in this tree belong to other writers: do not touch them. Logs go in /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-14/ (mkdir -p first). Prefix every cargo command with `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done;`, run it with `timeout -k 30s 15m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx`, and source `scripts/host-checkpoint-env.sh` first in the same shell (it exports PROXIMA_MNIST_ONNX, PROXIMA_MNIST_DIR and BGE_MODEL_PATH from the machine's .cargo/config.toml).

## Part A: diagnose, do not fix

`proxima-onnx/tests/epilogue_fuse_alloc.rs` (its `#[ignore]` was removed this session) fails at :206: after 120 real mnist images through `proxima_tensor::cpu::evaluate_named`, `proxima_tensor::cpu::epilogue_fuse_totals()` reads `hits=0 elements=0 nanos=0`. The counters are not gated: `EPILOGUE_FUSE_HITS` increments at proxima-tensor/src/cpu/arena.rs:1575 and proxima-tensor/src/cpu/quantized_eval.rs:1086 whenever the runtime fusion fires, from `arena.epilogue_fuse_fire_at` / `arena.epilogue_fuse_plan` (arena.rs:1538-1580, plan built by `epilogue_fuse_plan` at :2690).

Hypothesis to test (do not assume it): the binder that `evaluate_named` now uses (recent commits 5b3c9fa70 "delete the cpu default binder", af98bf26a "cpu evaluators read the shapes their binder returns") already fuses the Gemm/Reduce consumer into the bound `Reduce`'s `epilogue_operands` / `epilogue_body` at bind time, so `epilogue_fuse_plan` sees no separate consumer and the runtime path never fires. The other possibility: nothing fuses at all any more.

Measure it on the real model, from data, not by reading:
1. Write a temporary test file `proxima-onnx/tests/epilogue_fuse_probe.rs` (delete it before you finish) that parses and lowers the real mnist.onnx exactly as epilogue_fuse_alloc.rs:144-165 does, then reaches the bound ops the way `evaluate_named` does (follow `proxima_tensor::cpu::evaluate_named` to the binder it calls and call that same public function), and prints: the number of bound ops; how many are `BoundOpKind::Reduce` with a non-empty `epilogue_operands` (see `epilogued_reduce_count` in omega/tests/wgsl_reduce_epilogue_fusion_parity.rs:23-36 for the match); and the `kind` names of the ops in order. Run it with `--nocapture` and save the output.
2. From `epilogue_fuse_plan` (arena.rs:2690), state the exact condition a reduce must meet to enter the plan, and show from step 1's output which part of that condition the mnist ops fail.
3. `git log --oneline -8 -- proxima-tensor/src/cpu/arena.rs proxima-tensor/src/bind.rs proxima-tensor/src/cpu/mod.rs` and name the commit whose diff (read it with `git show <sha> -- <file>`) changed that condition or that binder, if one did.

## Part B: the last two ignores

`proxima-onnx/tests/real_mnist_accuracy.rs:115` and `proxima-onnx/tests/real_mnist_checkpoint.rs:47` are `#[ignore]`d tests that read the same host mnist files the crate's unignored lib tests already need (proxima-onnx/src/census.rs:238-245). Delete each `#[ignore = ...]` line and fix any doc comment in those two files that says the test is ignored or run with `--ignored`. Then run `<prefix> git wt cargo val --profile gate -p proxima-onnx --test real_mnist_accuracy --test real_mnist_checkpoint --output plain > <logdir>/mnist.log 2>&1; echo EXIT=$?` and `grep -E '^(SUMMARY|FAIL)' <logdir>/mnist.log`. If one fails, report its panic text (`grep -n -A15 panicked <logdir>/mnist.log | head -40`); do not re-ignore or weaken it. `git grep -c '#\[ignore' -- proxima-onnx; echo rc=$?` must print rc=1 at the end. `rustfmt --edition 2024 --config skip_children=true --check` on the two files prints no `Diff in` line.

## Report

Part A: the probe output (counts and the op kind list), the plan condition with file:line, which clause fails on mnist, the commit if found, and your one-sentence conclusion with the evidence line that supports it; confirm the probe file is deleted (`git status --short proxima-onnx/tests`). Part B: `git diff` of the two files, the literal EXIT line, the SUMMARY line, and the final ignore grep.
