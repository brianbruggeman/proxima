Card PROXIMAOMEGA-89, writer 5b: shrink C20 onto omega's own training api, then recheck the CUDA set. Budget: 20 min.

Worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (cd there first; every git command uses `git -C` with that path). Edit only omega/tests/capability.rs, with your editor tool (no sed -i, no Perl, no Python). Do not commit, do not stash, do not touch any other file.

moves-GAP: omega/ tracked lines unchanged by this writer (capability.rs is untracked); the file must get shorter than its 2046 lines.

Why: the owner's ask is the same functionality in far less code. C20 (omega/tests/capability.rs:1287-1697, about 410 lines) hand-builds the backward pass and the Adam update (differentiate, gradients, adam outputs and params, execute and compare helpers). omega already exposes that whole path as its public training api, and C20 is the cell for that capability:
- `omega::train::build_optimizer_step(&program, loss, &PARAMETERS, &config)` (omega/src/train.rs:519) differentiates and appends the optimizer step, returning a `TrainingProgram`;
- `TrainingProgram::plan(&named)` (:386) plans it through plan_named_with_config with the config's runtime and captures the state buffers;
- `TrainingStep::step(&batch)` (:437) runs one step and returns the loss; `TrainingStep::state()` (:484) and `state_value(name)` (:490) expose the updated parameters and Adam moments.
omega/tests/training_api.rs:403-443 is the parity check this api was built for (CPU against Metal, three steps, loss and every state value within 1e-4); its helpers are at :30-32 (IN_DIM, OUT_DIM, PARAMETERS), :82 build_forward, :125 initial_state (state names include `omega::train::adam_first_moment_name`/`adam_second_moment_name`, train.rs:88, :94), :167 batch, :177 cpu_config (TrainConfig::builder().runtime(..).adam(AdamConfig { learning_rate: 0.05, .. })). Do not mount or edit training_api.rs.

Invariants when you finish:
1. c20_training_step(label) for each of its labels (omega/src/capability.rs C20 targets: cpu, metal, cuda, wgpu) builds the forward MLP program with the forward builders this file already has (keep only the ones the forward graph needs), builds one TrainingProgram with a CPU-runtime TrainConfig (the oracle) and one with `label_config(label)` as runtime, plans both on the same initial state, runs three steps with the step counter 1, 2, 3, and asserts each step's loss and every `state()` value of the label run within 1e-4 of the CPU run; as the control, a CPU value altered by +0.5 must differ beyond 1e-4. A `TrainError` maps to an Outcome the way part 1 maps a backend error (`outcome_from_message(&error.to_string())`, which already writes the refusal text to stderr). The cpu label compares CPU with CPU, as every other row's cpu cell does.
2. Every hand-built backward or optimizer helper that build_optimizer_step replaces is deleted (differentiate, gradients, adam outputs and params, execute/compare/push helpers and any now-unused consts or types); no dead code remains under any feature set.
3. Numeric-format rule unchanged: no f16/f32/f64/bf16 token or literal suffix, no DType::/Codec::/NumericFormat::/FloatLayout:: constant, no format-name string. Build state and batch values as `Vec<(String, Vec<_>)>` with untyped literals and Lcg values, and bind them with `support::as_named_blocks` (omega/tests/support/mod.rs:322, whose signature carries the element type); TrainingProgram::plan requires the state blocks to be the scalar layout as_named_blocks produces (train.rs:380-384).
4. C20 stays gated on feature `train` exactly as today; nothing else in the file changes behaviour, and the report lines stay byte-identical.

## Checks (run each; report every command and its literal output)
wc -l omega/tests/capability.rs   expect fewer than 2046; report the number and the C20 block's line range
rustfmt +nightly --edition 2024 --config skip_children=true --check omega/tests/capability.rs; echo rc=$?   expect rc=0
grep -c '#\[test\]' omega/tests/capability.rs   expect 1
grep -cE '^ *"C([1-9]|1[0-9]|2[0-4])" =>' omega/tests/capability.rs   expect 24
grep -cE '(^|[^A-Za-z0-9_])[0-9_.eE]*(f16|f32|f64|bf16)($|[^A-Za-z0-9_])|(FloatLayout|DType|NumericFormat|Numerics|Codec)::[A-Z]' omega/tests/capability.rs   expect 0
grep -ciE 'fn +[A-Za-z0-9_]*(gemm([^a]|$)|gemv|matvec|mat_mul|dot)' omega/tests/capability.rs   expect 0
grep -cE 'fn [a-z0-9_]*(metal|cuda|wgpu|hip)' omega/tests/capability.rs   expect 0
grep -c 'build_optimizer_step' omega/tests/capability.rs   expect at least 1
grep -cE 'fn training_(differentiate|gradients|adam_outputs|adam_param)' omega/tests/capability.rs   expect 0

## Compile and lint (three cargo runs, one at a time, -j 4)
`vm_stat | head -5` and `sysctl -n vm.loadavg` first (first load number <= 30, else wait 60 s, up to 15 min, then stop and report). One cargo build on this machine at a time, other sessions included: prefix every cargo command with `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done;` and give up after 15 min of waiting (report it).
Run in this order (the CUDA set first: writer 5 edited cache_finish_pair's cuda-driver branch after its last CUDA check):
timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/target cargo check -j 4 -p proxima-omega --no-default-features --features std,cpu,cuda-driver,wgpu-backend,train,instrument --tests > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/check5b-cuda.log 2>&1; echo EXIT=$?
timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/target cargo check -j 4 -p proxima-omega --tests > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/check5b-default.log 2>&1; echo EXIT=$?
timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/target cargo clippy -j 4 -p proxima-omega --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability -- -D warnings > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/clippy5b-mac.log 2>&1; echo EXIT=$?
Expect EXIT=0 for each; report `grep -c '^error' <log>` for each. If one is red, fix only capability.rs and rerun that one once (four runs at most); if still red, report the first 30 error lines verbatim and stop. Report every cargo run you made, with its EXIT, in order; runs beyond four are a defect to report, not to hide.

## Report
The new C20 code (line range and full text), every check above with its literal output, the cargo runs in order with EXIT and error counts, final wc -l.
