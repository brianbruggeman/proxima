Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), writer 16: the capability test compiles under every gate feature set, then the land gate again. Budget: 29 minutes.

Every shell command starts with `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 &&` welded in. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current && sed -n 53,54p omega/tests/capability.rs`. The toplevel must be that path, the branch card/proximaomega-88, and the two lines `#[cfg(any(feature = "train", feature = "cuda-driver"))]` then `use proxima_tensor::op::ConstantLiteral;`. If not, stop and say so.

Edit only omega/tests/capability.rs, with your edit tool. Do not stage, commit, stash or reset. Other uncommitted files belong to other writers: do not touch them.

## What broke

The land gate (log /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/gate/gate-2.log) fails 12 proxima-omega `cargo check --all-targets` rows, the default feature set among them, with `could not compile 'proxima-omega' (test "capability") due to 3 previous errors`. `ConstantLiteral` is now used unconditionally (`const TOLERANCE: ConstantLiteral` at :297 and both parameters of `within_tolerance` at :299), but its import at :53-54 is gated on `train` or `cuda-driver`, which the default features (std, metal, cpu; omega/Cargo.toml:21) do not enable.

## The change

Delete line 53, the `#[cfg(any(feature = "train", feature = "cuda-driver"))]` above `use proxima_tensor::op::ConstantLiteral;`. Nothing else.

## Checks

Logs go in /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-16/ (mkdir -p first). Prefix every cargo command with `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done;`.

1. `timeout -k 30s 10m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx git wt cargo check -p proxima-omega --all-targets --message-format short > <logdir>/check-default.log 2>&1; echo EXIT=$?`. If not 0, `grep -E '^(error|warning)' <logdir>/check-default.log | head -20`, report, and stop.
2. The land gate, once, exactly as written, in the foreground (do not move it to a background shell; wait for it):
   `env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx timeout -k 30s 24m scripts/feature-target-gate.sh 86351f7bc > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/gate/gate-3.log 2>&1; echo EXIT=$?`
   124 means the timeout ended it; report how far it got.
3. Report the literal output of each:
   - `grep -c '^== ' /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/gate/gate-3.log`
   - `grep -cE '^== .*\.\.\. ok' /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/gate/gate-3.log`
   - `grep -E '^== .*\.\.\. FAIL|^feature-target-gate: ' /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/gate/gate-3.log`
   - for any FAIL row, rerun that row's own command (scripts/feature-target-gate.sh prints it; for a `cargo check` row drop `--message-format short`) into <logdir>/row.log and give `grep -nE -A6 '^error' <logdir>/row.log | head -40`.

Do not fix anything beyond the one line.

## Report

`git diff --stat -- omega/tests/capability.rs` and `sed -n 50,56p omega/tests/capability.rs`; every literal EXIT line; each step 3 output verbatim.
