---
slotid: pending
crumb: ragd.tickets.proximaomega.98
id: PROXIMAOMEGA-98
kind: task
title: the CPU leaf is Executes::CPU over proxima_tensor::cpu, and the differential and snapshot tests retire
goal: PROXIMAOMEGA-88 O1 (lines) and O3 (cpu=5 cells stay)
criteria: O1, O3
requires: PROXIMAOMEGA-89 (TASKS.md:24, S10 deps S1; tests only, so SPEC.md:272 D13 does not hold it for the O5 base)
artifacts:
  - delete omega/src/cpu_bind_differential.rs 1,219 and omega/src/cpu_bind_differential/ (activation_dot.rs, axis_classifier.rs) 860, omega/src/int8_emit_snapshot.rs 254 (2,333 lines); remove their two mod lines in omega/src/lib.rs (:145,239; the golden-case mod lines :139,141 move to card 106)
  - each deleted file has a row in specs/omega-30k/parity-ledger.tsv (C1, C11 or C15)
  - the CPU leaf is Executes::CPU over the proxima-tensor evaluator (backend.rs:116,2892 route to proxima_tensor::cpu); omega adds no CPU kernels and moves none (O2, SPEC.md:116)
ac:
  - (a) the capability line keeps cpu=5 and passed=35 on Mac.
  - (b) every deleted file is in parity-ledger.tsv; a deleted file with no row is red.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the after-line count under Lines, written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88. Cards 102 and 98 land together as one commit: they share omega/src/lib.rs, the ledger and the lowering.rs helper whose last callers were in both, and were tested together.
acceptance_command: OMEGA_CELLS_OUT=specs/omega-30k/cells-mac.txt git wt cargo val -p proxima-omega --profile gate --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability --output plain > specs/omega-30k/val-mac.log 2>&1; echo EXIT=$?
expected_count: the command prints EXIT=0; specs/omega-30k/cells-mac.txt (written by cells() when OMEGA_CELLS_OUT is set) holds exactly the line `capabilities=24  cells host=mac cpu=5 metal=20 cuda=0 wgpu=8 coreml=1 mlx=1 hip-listed=0 nodevice=0 passed=35 failed=0` (grep -cxF prints 1); specs/omega-30k/val-mac.log holds the line `SUMMARY  passed=1 failed=0` (two spaces, cargo val --output plain)
existing ir: backend.rs:116,2892 (CPU is Executes::CPU over proxima_tensor::cpu)
shared lowering: none
unknown: understood
why_right: risk low; pure deletion of tests whose properties the CPU cells assert against the CPU evaluator
epic: PROXIMAOMEGA-88
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (shared epic worktree)
stage: todo
status: open
area_expert: omega-ir-expert
postmortem_expert: postmortem
size: xsmall
risk: low
bound_minutes: 20
worker_tier: sonnet
base: the sha of the previous card landed on main; its omega/ line count is written here before dispatch
---
Slice S10 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 2,333 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 0 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
- omega/ lines after cards 102 and 98 together: 276,694 measured 2026-12-22; pattern A after: 2,959 outside the capability.rs pair

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S10 CPU leaf.** CPU is `Executes::CPU` over `proxima_tensor::cpu` (`backend.rs:116,2892`); omega adds no CPU kernels. Deletes `omega/src/cpu_bind_differential.rs` 1,219 + `omega/src/cpu_bind_differential/` 860, `omega/src/int8_emit_snapshot.rs` 254 = 2,333 (the two golden-case files `reduce_golden_cases_tests.rs` 253 and `leaf_golden_cases_tests.rs` 92 move to S18: the cuda golden tests import them, omega/src/cuda/leaf_golden_tests.rs:6, reduce_golden_tests.rs:15), and the two `mod` lines that declare them (`omega/src/lib.rs:145,239`), each ledgered to C1/C6/C15. Validate: capability `cpu=5`.
