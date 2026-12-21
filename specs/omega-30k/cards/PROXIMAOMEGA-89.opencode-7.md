Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), writer 7: the capability test's oracle and its failure report. Budget: 25 minutes.

Every shell command starts with `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 &&` welded in. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current && wc -l omega/tests/capability.rs`. The toplevel must be that path and the branch card/proximaomega-88. If either differs, stop and say so. The file is staged; edit the working copy only. Do not stage, commit, stash or reset.

## What the one Mac GPU run showed (2026-12-20 21:51 CST, specs/omega-30k/val-mac.log)

`thread 'cells' panicked at omega/tests/capability.rs:1547:17: row C6 label metal refused: the format description is malformed: device output differs from cpu oracle`, then `SUMMARY passed=0 failed=1`. The run stopped at the first refused cell, so no other cell's outcome is known.

## Cause (read from the code; your run is the proof)

1. The test's oracle `cpu_oracle` (omega/tests/capability.rs:296-313) plans `Engine::Cpu` under `NumericPolicy::default()`.
   - That policy withholds `flash_narrowing` (proxima-numeric/src/numeric.rs:95-101).
   - So the CPU binds cached attention with llama.cpp's f16 flash arithmetic, while the Metal kernels run f32 online softmax.
   - omega/tests/support/mod.rs:376-385 documents exactly this gap and the oracle every existing GPU parity test uses instead: `support::evaluate_gpu_oracle` (:386), under `support::gpu_oracle_numeric_policy()` = `NumericPolicy::bit_exact().with_flash_narrowing(true)` (:875-877).
   - C6 runs `support::real_forward_fixture_with_cached_len(3)`, which has a fused cached-attention op. omega/tests/metal_real_forward.rs:153-183 compares the same fixture with the GPU oracle.
2. `run_all_cells` (:1533-1553) panics on the first `Outcome::Refused`. The summary line hard-codes `failed=0` (:1569), so a run can never report more than one failure.

## Invariants to reach (state, not steps; find what violates them)

- (a) Every cell's expected value comes from `support::evaluate_gpu_oracle`.
  - No cell plans `Engine::Cpu` under `NumericPolicy::default()` as its oracle.
  - C20 training keeps its own CPU `TrainingStep` oracle; it is not an `Evaluated`.
- (b) Every target is planned under one policy, `NumericPolicy::default().with_flash_narrowing(true)`, written once as a function the cells share.
  - No per-label policy.
  - The CPU target then binds the same f32 online-softmax arithmetic the GPU kernels run, so `cpu` cells and GPU cells meet the same oracle.
  - numeric.rs:95-98 says a backend whose kernels are f32 grants it.
- (c) A refused cell never stops the run.
  - Every cell runs.
  - Each refused cell adds one report line `refused C<n>:<label> <shape>` (shape is the Refusal's Display text) to the cell lines, and `Tally` gains a `failed` count.
  - The summary line prints the real count in place of the literal `failed=0`.
  - The test still fails whenever any cell refused. The existing summary assert at :1639-1642 already does that once failed is real, because the expected lines carry failed=0. Do not add a second assert.
- (d) Nothing else changes:
  - the same 24 arms, programs, tolerances (1e-3, +0.5 controls), cfg gates, row lines, identity and cache-hit lines;
  - one `#[test]`, no `#[ignore]`, no new public items;
  - the numeric-format rules (no f16/f32/f64/bf16 tokens; no `DType::`, `Codec::`, `NumericFormat::` or `FloatLayout::` constants);
  - no comments added;
  - functions stay under 25 lines where you touch them.
- (e) `wc -l omega/tests/capability.rs` <= 1650. It is 1643 now; removing the cpu_oracle plan body should pay for (c).

## Checks (in this order; each command once unless it is red)

Prefix every cargo command with `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done;` and run it under `timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/target`. Logs go to /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-7/ (mkdir -p it first).

1. `rustfmt +nightly --edition 2024 --config skip_children=true omega/tests/capability.rs`. Then `--check` on the same file must print nothing, with EXIT=0.
2. `cargo check -j 4 -p proxima-omega --no-default-features --features std,cpu,cuda-driver,wgpu-backend,train,instrument --tests` must print EXIT=0.
3. `cargo check -j 4 -p proxima-omega --tests` must print EXIT=0.
4. `cargo clippy -j 4 -p proxima-omega --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability -- -D warnings` must print EXIT=0.
5. The Mac cell run, the only GPU run, exactly this command once:

   `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done; OMEGA_CELLS_OUT=specs/omega-30k/cells-mac.txt PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx timeout -k 30s 27m bash /Users/brianbruggeman/.claude/projects/-Users-brianbruggeman-repos-slot-0/kv-epic/scripts/qwen4-omlx-yield.sh specs/omega-30k/omlx-yield.log scripts/guard-run.sh 1500 -- timeout -k 30s 25m git wt cargo val -p proxima-omega --profile gate --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability --output plain > specs/omega-30k/val-mac.log 2>&1; echo EXIT=$?`

   Then run `cat specs/omega-30k/cells-mac.txt; grep -E '^(SUMMARY|FAIL)' specs/omega-30k/val-mac.log`.

   If cells refused for a reason that is the oracle or the shared policy, which you must show from the refusal text and the code, fix it and run check 5 once more, at most once.

   If a cell refuses because a backend computes a different value from the oracle, do not loosen a tolerance and do not change the oracle per cell. Stop, and report the row, label, shape and the code path.

Cargo budget: checks 2-4 at most 2 runs each; check 5 at most 2 runs.

## Report

- the diff summary: the functions you changed and their line ranges;
- the literal EXIT line of every cargo run, in order;
- the final `wc -l`;
- the full specs/omega-30k/cells-mac.txt;
- every `refused` line;
- for any refusal you could not fix, the row, the label and the code path you traced.
