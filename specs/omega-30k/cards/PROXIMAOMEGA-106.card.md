---
slotid: pending
crumb: ragd.tickets.proximaomega.106
id: PROXIMAOMEGA-106
kind: task
title: the CUDA emit group folds into render and the leaf, and its goldens retire
goal: PROXIMAOMEGA-88 O1 and O4 (no cuda files outside leaf/cuda)
criteria: O1, O4, O3
requires: PROXIMAOMEGA-94, PROXIMAOMEGA-105
artifacts:
  - cuda.rs 8,953, cuda/ non-test 4,354, cuda_cached_attention* 1,006, cuda_encode.rs 142, backend/cuda 1,039, cuda_layout.rs 45 (15,539) to 1,500; cuda test-named 1,820, the 3 cuda golden dirs 3,128 and omega/src/reduce_golden_cases_tests.rs 253 + leaf_golden_cases_tests.rs 92 (from S10) deleted (19,332 deleted), with their mod lines (omega/src/lib.rs:139,141)
  - the 16 omega::cuda:: consumer lines rewritten
ac:
  - (a) git ls-files omega/src | grep -cE '^omega/src/(cuda\.rs|cuda/|cuda_[a-z_]+/?)' prints 0.
  - (b) Versailles capability line cuda=16 passed=29 from the S1 Versailles command as written (TASKS.md:50, no instrument; the feature set of 105:23's acceptance_command); gate row proxima-omega:cuda,wgpu-backend (scripts/feature-target-gate.sh:99) ok.
  - (c) pattern A 1,613 or less (the acceptance.sh:46 grep with ':!omega/src/capability.rs' ':!omega/tests/capability.rs' added: card 89's two files, whose gates card 121 removes, 121:16); O5 Versailles 24 re-measured.
  - (w) R14 doc and comment cites: git grep -nE 'omega/(src|tests|examples|benches)/[A-Za-z0-9_./-]+' -- . ':!omega' ':!specs/omega-30k' ':!docs/omega' ':!docs/proxima-vs-x' names no file this card deleted or moved (every such cite in ai_docs/*.jsonl, proxima-tensor/docs/discipline.md, docs/model-interop, code doc comments, scripts and tools READMEs is repointed to the tip path or written as <path>@86351f7bc in the same commit, line for line, so O2 nets zero); the worker lists the deleted or moved paths and runs git grep -nF on each, exit 1.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git ls-files omega/src | grep -cE '^omega/src/(cuda\.rs|cuda/|cuda_[a-z_]+/?)'
expected_count: 1 line, exactly 0
existing ir: cuda.rs:149-170 CudaKernel, backend/cuda/dialect.rs:1-7
shared lowering: render over Dialect (CUDA dialect)
unknown: understood
why_right: risk high because emit text is the kernel identity; run on Versailles
epic: PROXIMAOMEGA-88
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (shared epic worktree)
stage: todo
status: open
area_expert: omega-ir-expert
postmortem_expert: postmortem
size: xsmall
risk: high
bound_minutes: 20
worker_tier: sonnet
base: the sha of the previous card landed on main; its omega/ line count is written here before dispatch
---
Slice S18 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 19,332 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 150 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 16
- omega/ lines after this slice: 168,665 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 1,613 outside the capability.rs pair (card 121 removes its gates)

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S17-S19 CUDA/HIP.** HIP is the CUDA dialect plus wave width (`backend/cuda/dialect.rs:1-7`); `cuda_admits (cuda_driver.rs:2615)` and by-name dtype checks become `Executes` rows. Retained code moves to `omega/src/leaf/cuda/`.
- S17: `cuda_driver.rs` 8,615 (`CudaDeviceSnapshot :384`, `probe_bound_graph :2416`); retained 1,200. Rows C5, C13. The CUDA owner behaviour stays with S8 (D7). Pattern A -52 (1,812).
- S18: `cuda.rs` 8,953, `cuda/` non-test 4,354, `cuda_cached_attention*` 1,006, `cuda_encode.rs` 142, `backend/cuda` 1,039, `cuda_layout.rs` 45 = 15,539 retained 1,500 (not `cuda_kernel_cache.rs` or `cuda_ptx_store/`, deleted in S5); plus cuda test-named 1,820, the 3 cuda golden dirs 3,128 and `reduce_golden_cases_tests.rs` 253 + `leaf_golden_cases_tests.rs` 92 (moved from S10, their cuda importers go here) = 19,332 deleted. Rewrites the 16 `omega::cuda::` lines. The kept `.cu` file `omega/src/cuda_cached_attention_tiled_paired_128.cu` (156 lines, read by `include_str!` at `cuda.rs:4784`) moves to `omega/src/leaf/cuda/` together with its `include_str!` user, so the emptiness check below prints 0. Pattern A -199 (1,613).
- S19: `backend/hip/` 1,423 + hip tests 590 + `ffi/{cuda,hip}.rs` dedup 144; retained 500 and 700 ffi. Cell: HIP listed, never run (`hip-listed=3`). Pattern A -5 (1,608).
Validate (Versailles, base names): the S1 Versailles command expects `cuda=16 hip-listed=3 passed=29`; gate row `proxima-omega:cuda,wgpu-backend` (`scripts/feature-target-gate.sh:99`; the `leaf-*` names exist only after S27) prints `ok` in `scripts/feature-target-gate.sh 86351f7bc`. S18 also `git ls-files omega/src | grep -cE '^omega/src/(cuda\.rs|cuda/|cuda_[a-z_]+/?)'` expects 0 after the move to `leaf/cuda`. Perf: CUDA rows, section 4.
