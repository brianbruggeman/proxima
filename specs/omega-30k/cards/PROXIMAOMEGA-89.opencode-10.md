Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), writer 10: the C5 carried-state cell carries real rows. Budget: 28 minutes.

You work in a scratch worktree, not the epic one: a land gate is compiling the epic worktree right now, and this machine runs one cargo build at a time. Run no local cargo at all. Versailles builds and runs the test (check 4), and that run is your compile check too.

Every local shell command starts with `cd /Users/brianbruggeman/repos/mine/proxima/.wt/scratch/p89-w10 &&` welded in. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/scratch/p89-w10 && git rev-parse --show-toplevel && git rev-parse HEAD && wc -l omega/tests/capability.rs`. It must print the toplevel /Users/brianbruggeman/repos/mine/proxima/.wt/scratch/p89-w10 and HEAD feefa780a69f59cac1bee64f7f05c1996f112c52 (a detached snapshot of the card's tree). If not, stop and say so. Never touch /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88. The file paths cited below are the same in this worktree.

Edit only omega/tests/capability.rs. Do not stage, commit, stash (except `git stash create`, which stores nothing) or reset.

## What the Versailles run showed (2026-12-20, specs/omega-30k/cells-versailles.txt)

28 of 29 cells pass. The one failure is `refused C5:cuda the format description is malformed: carried rows on an uncarried plan`.

The cell (`carried_cells`, capability.rs around :536-560) asserts that `omega::backend::carry_cuda_rows(&mut plan, &[], 0)` returns false. That assertion is wrong.
- carry_rows (omega/src/cuda_driver.rs:3896-3945) selects the empty set and returns `drive_rows(...).is_ok()`, which is true.
- The one consumer uses that call to release a carry and ignores the result (proxima-model-interop/src/generate/cuda_resident_plans.rs:113-116).

The cell also never carries a row. So it does not exercise C5 at all. SPEC.md:60 defines C5 as carry_cuda_rows (backend.rs:3270), accept_cuda_rows (:3311), park_cuda_carried (:3330) and drain_cuda_carried (:3351). The real consumer is proxima-model-interop/src/generate/residency_caches.rs:4643 and :5173.

## The incumbent to port

omega/tests/cuda_parity.rs:3571-3660 and :3662-3760 (`appended_rows_stay_on_device_and_drain_equal_to_the_host_append`) carry real rows:
- the program has a `cache` input `[Symbolic(0), W]`, a `row` input `[1, W]`, an `appended` output = row + row, and a `column_sum` reduce of the cache;
- the pair `(cache, appended, NumericFormat::default())` is carried;
- the cache block is uploaded only at step 0, and later steps pass an empty block;
- each step's column sum equals a host plan that appends on the host;
- the appended rows are not read back (`get(APPENDED_ROWS).is_none()`);
- `drain_cuda_appended_rows` returns the cache rows, keyed by the cache input, equal to the host append (:3930-3950).

## Invariants to reach

- (a) C5:cuda carries one real `(cache input, new-rows output, NumericFormat::default())` pair. `carry_cuda_rows` returns true for it.
- (b) The cell runs at least 3 steps with the cache uploaded only at the first step.
  - Each step's column sum agrees with `support::evaluate_gpu_oracle` over the same program, given the host-appended cache padded to the extent. Use the cell's existing `check_agreement` tolerance and its +0.5 control.
  - The appended output is not read back on a carried step.
- (c) After the steps, `omega::backend::drain_cuda_appended_rows` returns exactly one entry, keyed by the cache input, whose values equal the host-appended cache rows within the same tolerance.
- (d) Release the carry as the consumer does, with `carry_cuda_rows(&mut plan, &[], 0)`, and ignore the result. Remove the "carried rows on an uncarried plan" assertion. Keep the existing `accept_cuda_rows` call if the plan still accepts it after the drain, and report what it returned.
- (e) Build the program from `proxima_tensor::spec` primitives (`input_leaf`, `elementwise`, `reduce`; the C20 helpers in this file already use them), with the element type from `NumericFormat::default().to_dtype()`.
  - No f16/f32/f64/bf16 token anywhere in the file.
  - No `DType::`, `Codec::`, `NumericFormat::` or `FloatLayout::` constant.
  - Values are bound through `support::as_named_blocks`.
  - Keep W small (8 is enough) and the extent fixed (8 rows, 2 initial rows, 3 steps), so no refit is needed.
- (f) Nothing else changes:
  - the other 23 rows, the report lines, the tally;
  - one `#[test]`, no `#[ignore]`;
  - no function over 25 lines;
  - no comments unless one states why;
  - `wc -l` <= 1700.

## Checks

No local cargo. Logs go in /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-10/ (mkdir -p first).

1. `rustfmt +nightly --edition 2024 --config skip_children=true omega/tests/capability.rs`, then `--check` on the same file must print nothing.
2. (the coordinator runs the Mac clippy and cuda check after the gate; you do not)
3. (same)
4. Versailles, the only place C5 runs, and your compile check. A compile error shows in val-versailles.log; read it with `grep -nE -A8 '^error' specs/omega-30k/val-versailles.log | head -60`.
   - Snapshot: `W=$(git stash create "w10")`. This stores nothing on the stash list. If it prints nothing, the tree has no change; stop.
   - Ship the snapshot: `git archive $W | ssh versailles 'rm -rf /mnt/data4/bix-onnx/proximaomega-89 && mkdir -p /mnt/data4/bix-onnx/proximaomega-89 && tar -x -C /mnt/data4/bix-onnx/proximaomega-89 2>/dev/null && find /mnt/data4/bix-onnx/proximaomega-89 -type f -exec touch {} +'; echo EXIT=$?`
   - Run it: `timeout -k 30s 30m ssh -n versailles 'cd /mnt/data4/bix-onnx/proximaomega-89 && until [ -z "$(pgrep -x cargo)" ]; do sleep 30; done; PATH=$HOME/.cargo/bin:/opt/cuda/bin:$PATH OMEGA_CELLS_OUT=specs/omega-30k/cells-versailles.txt CARGO_TARGET_DIR=/mnt/data4/bix-onnx/target-89 timeout -k 30s 25m cargo val -p proxima-omega --no-default-features --profile gate --features std,cpu,cuda-driver,wgpu-backend,train,instrument --test capability --output plain > specs/omega-30k/val-versailles.log 2>&1; echo EXIT=$?'`
   - Copy the results back: `scp versailles:/mnt/data4/bix-onnx/proximaomega-89/specs/omega-30k/cells-versailles.txt versailles:/mnt/data4/bix-onnx/proximaomega-89/specs/omega-30k/val-versailles.log specs/omega-30k/; tail -2 specs/omega-30k/cells-versailles.txt; grep -E '^(SUMMARY|FAIL)' specs/omega-30k/val-versailles.log`
   - Expected: `capabilities=24  cells host=versailles cpu=5 metal=0 cuda=16 wgpu=8 coreml=0 mlx=0 hip-listed=3 nodevice=0 passed=29 failed=0` and `SUMMARY  passed=1 failed=0`.

Cargo budget: check 4 at most 3 runs (ship and run again after each fix).

If C5:cuda still refuses, find whether the test or omega is wrong, and show it from the code. If omega is wrong, stop and report: the refused line, the code path with file:line, and the values the cell saw. Do not weaken the cell to pass.

## Report

- the new C5 functions and their line ranges;
- the literal EXIT line of every run, in order;
- the final `wc -l`;
- the last two lines of cells-versailles.txt;
- the SUMMARY line;
- what `accept_cuda_rows` returned.
