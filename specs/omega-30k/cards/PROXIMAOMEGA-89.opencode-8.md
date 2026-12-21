Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), writer 8: the Metal per-op timed path counts its command buffers. Budget: 25 minutes.

Every shell command starts with `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 &&` welded in. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current && git status --short omega`. The toplevel must be that path and the branch card/proximaomega-88. If either differs, stop and say so. Do not stage, commit, stash or reset. Do not edit omega/tests/capability.rs.

## What the Mac GPU run showed (2026-12-20, specs/omega-30k/cells-mac.txt)

34 of 35 cells pass. The one refused line is `refused C16:metal the format description is malformed: timed plan counted no gpu execute`.

The C16 cell (omega/tests/capability.rs, `timing_cells`) does three things:
1. resets the Metal stage totals;
2. runs `omega::backend::execute_plan_named_op_timed` (backend.rs:3225), whose Metal arm reaches `metal::execute_plan_named_op_timed` (metal/dispatch_timed_and_classify.rs:509) and then `execute_op_timed` (:22);
3. reads `metal_stage_totals().gpu_exec_calls`, which is 0.

## The defect

`GPU_EXEC_CALLS` is documented at omega/src/metal/pipeline_buffers_upload.rs:888-894. It is the number of `MTLCommandBuffer`s committed, and the doc says "the flat 1 every other execution path still records".

`execute_op_timed` commits one command buffer per op through `commit_and_wait` (dispatch_timed_and_classify.rs:134), but it records neither `GPU_EXEC_CALLS` nor `GPU_EXEC_TICKS`. Every other commit site does record both. For example, execute_and_hazards.rs:608-611 runs `counter!(GPU_EXEC_CALLS, 1); counter!(GPU_EXEC_TICKS, elapsed_ticks(gpu_exec_started));` after its commit, and dispatch_timed_and_classify.rs:1253-1254 does the same.

So the stage totals undercount every timed run.

## Invariants to reach (find what violates them; this list is a start)

- (a) Every site under omega/src/metal that commits a command buffer for an execution records `GPU_EXEC_CALLS` by the count it commits, and records `GPU_EXEC_TICKS`, the same way execute_and_hazards.rs:608-611 does.
  - Enumerate every `commit_and_wait(` call and every `.commit()` on a command buffer under omega/src/metal. For each one, report whether it records the counters before and after your change.
  - A commit that is not an execution (a blit-only upload or a probe) is out. Name each such site and why.
- (b) The timed path records per committed buffer. n timed ops count n.
- (c) The change is the smallest that reaches (a) and (b). No new types, no new public items, no comments unless one states why. No f16/f32/f64/bf16 token and no `DType::`, `Codec::`, `NumericFormat::` or `FloatLayout::` constant.
- (d) No test or source line relied on the timed path counting 0. Run `git grep -n 'gpu_exec_calls\|GPU_EXEC_CALLS' -- omega proxima-model-interop` and read every reader of the count. Report any that compare it to an exact number, and whether your change moves that number.

## Checks (in order; logs in /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-8/; mkdir -p it first)

Prefix every cargo command with `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done;` and run it under `timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/target`.

1. `rustfmt +nightly --edition 2024 --config skip_children=true --check <each .rs file you changed>` prints nothing, EXIT=0. Format only the files you changed.
2. `cargo clippy -j 4 -p proxima-omega --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --lib --tests -- -D warnings` EXIT=0.
3. `cargo check -j 4 -p proxima-omega --tests` EXIT=0 (default features, no instrument).
4. The Mac cell run, the only GPU run, exactly as written:

   `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done; OMEGA_CELLS_OUT=specs/omega-30k/cells-mac.txt PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx timeout -k 30s 27m bash /Users/brianbruggeman/.claude/projects/-Users-brianbruggeman-repos-slot-0/kv-epic/scripts/qwen4-omlx-yield.sh specs/omega-30k/omlx-yield.log scripts/guard-run.sh 1500 -- timeout -k 30s 25m git wt cargo val -p proxima-omega --profile gate --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability --output plain > specs/omega-30k/val-mac.log 2>&1; echo EXIT=$?`

   Then `cat specs/omega-30k/cells-mac.txt; grep -E '^(SUMMARY|FAIL)' specs/omega-30k/val-mac.log`.

   Expected: EXIT=0, the line `capabilities=24  cells host=mac cpu=5 metal=20 cuda=0 wgpu=8 coreml=1 mlx=1 hip-listed=0 nodevice=0 passed=35 failed=0`, and `SUMMARY  passed=1 failed=0`.

5. Every test file that reads the counter (from (d)) and has a Metal test is run once. Use: `until ...; done; timeout -k 30s 15m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx git wt cargo val -p proxima-omega --profile gate --features std,cpu,metal,instrument --test <name> --output plain > <log> 2>&1; echo EXIT=$?`. Run one at a time, never in parallel with step 4. List each file with its SUMMARY line. If no test file reads it, say so and run none.

Cargo budget: checks 2-3 at most 2 runs each; check 4 at most 2 runs.

If check 4 still refuses a cell, stop and report the refused line and its code path. Do not change the test.

## Report

- the diff of every omega/src file you changed;
- the commit-site table from (a);
- the readers from (d);
- the literal EXIT line of every cargo run, in order;
- the full cells-mac.txt;
- the SUMMARY lines.
