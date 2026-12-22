---
slotid: pending
crumb: ragd.tickets.proximaomega.105
id: PROXIMAOMEGA-105
kind: task
title: the CUDA driver folds into one leaf behind Device
goal: PROXIMAOMEGA-88 O1 and O4 (CUDA driver leaves the shared tree)
criteria: O1, O4, O3
requires: PROXIMAOMEGA-95, PROXIMAOMEGA-96, PROXIMAOMEGA-104
artifacts:
  - omega/src/cuda_driver.rs 8,615 (CudaDeviceSnapshot :384, probe_bound_graph :2416) to 1,200 under omega/src/leaf/cuda/
  - rows C5, C13; CUDA owner behaviour stays as the device owner card keeps it (D7)
  - C13 device-open-probe spoken in the owner form (SPEC.md:68; surface-tip.txt:57,58,75,126): Device::open(&Config), device.facts(), device.snapshot() and Config::facts(); CudaDeviceSnapshot becomes the device.snapshot() result and CudaDriver::new, CudaPlan, WgpuPlan, hip::HipPlan are reached only through Device::open
ac:
  - (a) Versailles capability line cuda=16 hip-listed=3 passed=29.
  - (b) pattern A 1,812 or less (the acceptance.sh:46 grep with ':!omega/src/capability.rs' ':!omega/tests/capability.rs' added: card 89's two files, whose gates card 121 removes, 121:16).
  - (c) O5: Versailles 24 re-measured.
  - (w) R14 doc and comment cites: git grep -nE 'omega/(src|tests|examples|benches)/[A-Za-z0-9_./-]+' -- . ':!omega' ':!specs/omega-30k' ':!docs/omega' ':!docs/proxima-vs-x' names no file this card deleted or moved (every such cite in ai_docs/*.jsonl, proxima-tensor/docs/discipline.md, docs/model-interop, code doc comments, scripts and tools READMEs is repointed to the tip path or written as <path>@86351f7bc in the same commit, line for line, so O2 nets zero); the worker lists the deleted or moved paths and runs git grep -nF on each, exit 1.
  - (d) C13 device-open-probe (SPEC.md:68): git grep -cE "fn (open|facts|snapshot)" -- omega/src/device.rs prints at least 3 and git grep -c "fn facts" -- omega/src/config.rs prints at least 1; the C13 cell opens a Device from Config::targets() on each host and asserts facts() and snapshot() non-empty in the C13 cell on CUDA, HIP (listed) and wgpu, and Refused(shape) on Metal and CPU.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: OMEGA_CELLS_OUT=specs/omega-30k/cells-versailles.txt PATH=$HOME/.cargo/bin cargo val -p proxima-omega --no-default-features --profile gate --features std,cpu,cuda-driver,wgpu-backend,train --test capability --output plain > specs/omega-30k/val-versailles.log 2>&1; echo EXIT=$?
expected_count: the command prints EXIT=0; specs/omega-30k/val-versailles.log holds the line `SUMMARY  passed=1 failed=0` (two spaces); specs/omega-30k/cells-versailles.txt (written by cells() when OMEGA_CELLS_OUT is set) holds exactly one line, `capabilities=24  cells host=versailles cpu=5 metal=0 cuda=16 wgpu=8 coreml=0 mlx=0 hip-listed=3 nodevice=0 passed=29 failed=0` (grep -cxF prints 1), where that line is the one matching the adapter recorded in host-facts.txt: the wgpu=8 passed=29 line above, or `capabilities=24  cells host=versailles cpu=5 metal=0 cuda=16 wgpu=0 coreml=0 mlx=0 hip-listed=3 nodevice=8 passed=21 failed=0` when it records no wgpu adapter
existing ir: cuda_driver.rs:384,2416,2615
shared lowering: lower and render shared; the leaf keeps only driver calls
unknown: understood
why_right: risk high because it is the CUDA path; run on Versailles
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
Slice S17 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 7,415 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 150 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
- omega/ lines after this slice: 187,847 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 1,812 outside the capability.rs pair (card 121 removes its gates)

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S17-S19 CUDA/HIP.** HIP is the CUDA dialect plus wave width (`backend/cuda/dialect.rs:1-7`); `cuda_admits (cuda_driver.rs:2615)` and by-name dtype checks become `Executes` rows. Retained code moves to `omega/src/leaf/cuda/`.
- S17: `cuda_driver.rs` 8,615 (`CudaDeviceSnapshot :384`, `probe_bound_graph :2416`); retained 1,200. Rows C5, C13. The CUDA owner behaviour stays with S8 (D7). Pattern A -52 (1,812).
- S18: `cuda.rs` 8,953, `cuda/` non-test 4,354, `cuda_cached_attention*` 1,006, `cuda_encode.rs` 142, `backend/cuda` 1,039, `cuda_layout.rs` 45 = 15,539 retained 1,500 (not `cuda_kernel_cache.rs` or `cuda_ptx_store/`, deleted in S5); plus cuda test-named 1,820 and the 3 cuda golden dirs 3,128 = 19,332 deleted. Rewrites the 16 `omega::cuda::` lines. Pattern A -199 (1,613).
- S19: `backend/hip/` 1,423 + hip tests 590 + `ffi/{cuda,hip}.rs` dedup 144; retained 500 and 700 ffi. Cell: HIP listed, never run (`hip-listed=3`). Pattern A -5 (1,608).
Validate (Versailles, base names): the S1 Versailles command expects `cuda=16 hip-listed=3 passed=29`; gate row `proxima-omega:cuda,wgpu-backend` (`scripts/feature-target-gate.sh:99`; the `leaf-*` names exist only after S27) prints `ok` in `scripts/feature-target-gate.sh 86351f7bc`. S18 also `git ls-files omega/src | grep -cE '^omega/src/(cuda\.rs|cuda/|cuda_[a-z_]+/?)'` expects 0 after the move to `leaf/cuda`. Perf: CUDA rows, section 4.
