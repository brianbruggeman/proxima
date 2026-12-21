Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), writer 11: the C5 cell accepts where the consumer accepts. Budget: 25 minutes.

You work in the scratch worktree, not the epic one. Run no local cargo at all; Versailles builds and runs the test, and that run is your compile check.

Every local shell command starts with `cd /Users/brianbruggeman/repos/mine/proxima/.wt/scratch/p89-w10 &&` welded in. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/scratch/p89-w10 && git rev-parse --show-toplevel && git rev-parse HEAD && wc -l omega/tests/capability.rs`. It must print the toplevel /Users/brianbruggeman/repos/mine/proxima/.wt/scratch/p89-w10, HEAD feefa780a69f59cac1bee64f7f05c1996f112c52 and 1700 lines. If not, stop and say so. Never touch /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88.

Edit only omega/tests/capability.rs. Do not stage, commit, stash (except `git stash create`, which stores nothing) or reset.

## What is wrong with the C5 cell now

`drained_rows` (capability.rs:606-619) calls `omega::backend::accept_cuda_rows(plan, 0)` after the drain and the release, prints its result with `eprintln!`, and returns Ok whatever it says. On Versailles it returned `Err(KvCarry("kv carry: accepted is not legal in the idle phase"))`: the drain leaves the carry Idle (proxima-core/src/kv_carry.rs:337-338). A cell that swallows an error proves nothing about accept.

accept is the verify step of an evaluation that appended rows: `accept_cuda_rows(plan, kept)` keeps `kept` of the rows the last evaluation appended and drops the rest by moving the valid-row count back (omega/src/backend.rs:3305-3311; kv_carry.rs:320-338 issues `KvCommand::Truncate`). The consumer calls it right after an evaluation, before any drain (proxima-model-interop/src/generate/residency_caches.rs:4420-4430).

## Invariants to reach

- (a) After the third `carried_step`, call `omega::backend::accept_cuda_rows(&mut plan, 0).map_err(from_backend)?` — it must succeed — and drop that step's appended row from `host_cache` (its last 8 values, W = 8).
- (b) Then `drained_rows` drains and compares against the shortened `host_cache`: one entry, keyed by the cache input, equal within the tolerance. So the drain proves accept dropped exactly one row.
- (c) Then release the carry with `carry_cuda_rows(plan, &[], 0)` as the consumer does (cuda_resident_plans.rs:115), result ignored. No accept after the drain, no `eprintln!`, no `let accepted`.
- (d) The tolerance `1e-3` appears once: lift the comparison in `agrees` (capability.rs:304) into one small function and use it from `agrees` and `drained_rows`.
- (e) Nothing else changes: the other 23 rows, the report lines, the tally; one `#[test]`, no `#[ignore]`; no function over 25 lines; no comments unless one states why; no f16/f32/f64/bf16 token; no `DType::`, `Codec::`, `NumericFormat::` or `FloatLayout::` constant; `wc -l` <= 1700.

## Checks

Logs go in /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-11/ (mkdir -p first).

1. `rustfmt +nightly --edition 2024 --config skip_children=true omega/tests/capability.rs`, then `--check` on the same file must print nothing.
2. Versailles, your compile check and the only place C5 runs. A compile error shows in val-versailles.log; read it with `grep -nE -A8 '^error' specs/omega-30k/val-versailles.log | head -60`.
   - Snapshot: `W=$(git stash create "w11")`. If it prints nothing, the tree has no change; stop.
   - Ship: `git archive $W | ssh versailles 'rm -rf /mnt/data4/bix-onnx/proximaomega-89 && mkdir -p /mnt/data4/bix-onnx/proximaomega-89 && tar -x -C /mnt/data4/bix-onnx/proximaomega-89 2>/dev/null && find /mnt/data4/bix-onnx/proximaomega-89 -type f -exec touch {} +'; echo EXIT=$?`
   - Run: `timeout -k 30s 30m ssh -n versailles 'cd /mnt/data4/bix-onnx/proximaomega-89 && until [ -z "$(pgrep -x cargo)" ]; do sleep 30; done; PATH=$HOME/.cargo/bin:/opt/cuda/bin:$PATH OMEGA_CELLS_OUT=specs/omega-30k/cells-versailles.txt CARGO_TARGET_DIR=/mnt/data4/bix-onnx/target-89 timeout -k 30s 25m cargo val -p proxima-omega --no-default-features --profile gate --features std,cpu,cuda-driver,wgpu-backend,train,instrument --test capability --output plain > specs/omega-30k/val-versailles.log 2>&1; echo EXIT=$?'`
   - Copy back: `scp versailles:/mnt/data4/bix-onnx/proximaomega-89/specs/omega-30k/cells-versailles.txt versailles:/mnt/data4/bix-onnx/proximaomega-89/specs/omega-30k/val-versailles.log specs/omega-30k/; tail -2 specs/omega-30k/cells-versailles.txt; grep -E '^(SUMMARY|FAIL)|refused' specs/omega-30k/val-versailles.log specs/omega-30k/cells-versailles.txt`
   - Expected: `capabilities=24  cells host=versailles cpu=5 metal=0 cuda=16 wgpu=8 coreml=0 mlx=0 hip-listed=3 nodevice=0 passed=29 failed=0` and `SUMMARY  passed=1 failed=0`.

Cargo budget: at most 3 Versailles runs.

If accept or the drain refuses, find whether the test or omega is wrong and show it from the code. If omega is wrong, stop and report the refused line, the code path with file:line, and the values the cell saw. Do not weaken the cell to pass.

## Report

- the changed functions and their line ranges;
- the literal EXIT line of every run, in order;
- the final `wc -l`;
- the last two lines of cells-versailles.txt;
- the SUMMARY line.
