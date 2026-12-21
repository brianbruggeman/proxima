Card PROXIMAOMEGA-89, writer 4b: judge fixes to omega/tests/capability.rs (part 1). Budget: 20 min.

Worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (cd there first; every git command uses `git -C` with that path). Edit only omega/tests/capability.rs. Do not commit, do not stash, do not touch any other file. No Python, no Perl.

moves-GAP: omega/ tracked lines unchanged (the file is untracked); the file itself must get shorter than its 1071 lines.

The step-6 judge read the file and found four defects. Fix each, keep behaviour and the report format (every `row`, `identity`, `cache-hit`, `wgpu-adapter` and summary line) byte-identical, and keep every cfg gate the file has today.

1. Result form. Today each program returns `Cell` and repeats `match x { Ok(v) => v, Err(e) => return outcome_cell(...) }` blocks. Rewrite every `c<n>_<capability>` and every helper that returns `Cell` (dispatch_cells, carried_cells, refitted_cells, cpu_mlp_cell, emit_diagnostics, todo_part_two) to return `Result<Vec<String>, Outcome>` and use `?` with `map_err(|error| outcome_from_backend(&error))` or `map_err(|error| outcome_from_message(&error.to_string()))`. `Ok(lines)` carries the identity/cache-hit lines the cell contributes (empty for most). `run` alone turns the result into a `Cell`: `Ok(lines)` -> `Cell { outcome: Outcome::Passed, lines }`, `Err(outcome)` -> `outcome_cell(outcome)`. NoDevice and Refused stay as `Err(Outcome::NoDevice)` / `Err(Outcome::Refused(..))`. Keep the names `c1_plan_run` .. `c12_emit_diagnostics` and the 12 `"C<n>" =>` arms in `run`.

2. One prelude. c9_checkpoint_residency, c11_kernel_emit and plan_and_compare each build the CPU oracle and then call `plan_named` with `target_for(label)` and `NumericPolicy::default()`. Add one helper `fn planned(label: &str, program: &[Op], symbols: &[u64], named: &[(&str, QuantizedBlock<'_>)], roots: &[NodeId]) -> Result<(Evaluated, Plan), Outcome>` returning (oracle, plan), and make those three, and any other program with the same oracle-then-plan_named prelude, call it. Target: every fn 5-20 lines where the Result form allows.

3. Refusal cause. `outcome_from_message` maps every non-device error to `Refused(Refusal::Malformed("backend refused plan or execute"))`, which drops the backend's text, so a red cell cannot say why. Before returning that Refused, write the message to stderr: `eprintln!("cell refused: {message}");`. Nothing else in the mapping changes.

4. C12 asserts nothing. `emit_diagnostics` discards `cache_read_renders`, `device_row_store_dtype` and `diagnose_tiled_gemm_block` with `let _ =`. Delete the two `layout_render` calls and the `format` binding they use. Keep the infer/bind of the elementwise Add program and assert on the diagnostic: `omega::msl::diagnose_tiled_gemm_block(bound, &codecs, &[])` (omega/src/msl/emit_and_classify.rs:3644, returns `Result<(), TiledGemmRejection>`) must be `Err` for the bound Add op, because an elementwise op never takes the tiled GEMM kernel; `Ok(())` returns `Err(Outcome::Refused(Refusal::Malformed("elementwise op diagnosed as tiled gemm")))`. The non-(metal, instrument, macos) arm keeps its refusal unchanged.

## Checks (run each; report every command and its literal output)
wc -l omega/tests/capability.rs   expect fewer than 1071; report the number
rustfmt +nightly --edition 2024 --check omega/tests/capability.rs   expect exit 0, no output
grep -c '#\[test\]' omega/tests/capability.rs   expect 1
grep -c '#\[ignore' omega/tests/capability.rs   expect 0 (grep exit 1)
grep -cE 'fn [a-z0-9_]*(metal|cuda|wgpu|hip)' omega/tests/capability.rs   expect 0 (grep exit 1)
grep -cE '^ *"C([1-9]|1[0-9]|2[0-4])" =>' omega/tests/capability.rs   expect 12
grep -cE '(^|[^A-Za-z0-9_])[0-9_.eE]*(f16|f32|f64|bf16)($|[^A-Za-z0-9_])|(FloatLayout|DType|NumericFormat|Numerics|Codec)::[A-Z]' omega/tests/capability.rs   expect 0
grep -ciE 'fn +[A-Za-z0-9_]*(gemm([^a]|$)|gemv|matvec|mat_mul|dot)' omega/tests/capability.rs   expect 0
grep -c 'let _ = omega::msl' omega/tests/capability.rs   expect 0
grep -c 'eprintln!("cell refused: {message}")' omega/tests/capability.rs   expect 1
awk '/^fn /{name=$0; start=NR} /^}/{if (name != "") {len=NR-start+1; if (len > 25) print len, name; name=""}}' omega/tests/capability.rs   report every line it prints (fns over 25 lines)

## Compile check (three cargo runs allowed in total, one at a time, -j 4)
`vm_stat | head -5` and `sysctl -n vm.loadavg` first (load first number must be <= 30, else wait 60 s, up to 15 min, then stop and report).
Run these three, one at a time, the full Mac set LAST so it sees the final file:
timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-4/target cargo check -j 4 -p proxima-omega --tests > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-4/check4b-default.log 2>&1; echo EXIT=$?
timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-4/target cargo check -j 4 -p proxima-omega --no-default-features --features std,cpu,cuda-driver,wgpu-backend,train --tests > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-4/check4b-cuda.log 2>&1; echo EXIT=$?
timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-4/target cargo check -j 4 -p proxima-omega --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-4/check4b-mac.log 2>&1; echo EXIT=$?
Expect EXIT=0 for each. If a check is red, fix only capability.rs and rerun that one check once (four runs at most); if still red, report the first 30 error lines verbatim. Report `grep -c '^warning' <log>` for each log.

## Report
For each of the four defects, the fn names you changed and the new line range. Every check command above with its literal output. Final `wc -l`.
