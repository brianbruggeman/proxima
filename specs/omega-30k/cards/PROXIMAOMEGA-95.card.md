---
slotid: pending
crumb: ragd.tickets.proximaomega.95
id: PROXIMAOMEGA-95
kind: task
title: device verbs for alloc, read, write, carry, refit, map, counters and timing replace the free functions
goal: PROXIMAOMEGA-88 O4 (one api; backend free functions reached only through Device)
criteria: O4, O3
requires: PROXIMAOMEGA-92, PROXIMAOMEGA-94
artifacts:
  - the 3 release_resident_ranges consumer lines (proxima-model-interop/src/generate/mod.rs:116, generate/load_model.rs:1230, cuda_async.rs:905 inside the Command::ReleaseRanges arm at :903, re-pointed if card 96 changes the variant) rewritten onto release_names
  - Device verbs alloc, alloc_over, read, write, zero, copy, carry, map, release_names (one verb, names or byte ranges, surface-tip.txt:76), refit, timing, counters (C3-C9, C16, C17 (C23 is read-only Plan methods, card 92))
  - omega/src/op_timing.rs 74, backend/stage_totals.rs 134, resident_identity.rs 334, gpu_runtime.rs 441 deleted; metal/mod.rs 581 stays until the Metal pipeline card
  - generate/device_kv.rs:425-430 store_f32 type-checks with block_on(device.write(buffer).call(..)) (D11)
  - allocate_placed_buffer_over stays an unsafe constructor device.alloc_over(), body in leaf/ (arch_data_baseline.rs:2349, SPEC.md:262); cuda_refit_counters [u64; 5] and cuda_kernel_identities Option<Vec<String>> stay per plan and typed (D3b)
  - one private Handle enum in leaf/; CapturedDispatch, StageTotals, Placed compile cuda-only (D12); stubs Refused in leaf/mod.rs (D6); Placed, Counters, Error, Carry, Map and Refit are neutral data with one Error enum, and selector enums appear only where a verb takes several argument shapes (SPEC.md:112)
  - C12 emit-diagnostics (SPEC.md:67): Device verbs (device.layout_load_msl() and the diagnose_tiled_gemm_block, TiledGemmRejection, Grid2DForm, pipeline_for and pack_uniforms_for equivalents) over msl::layout_render and metal::{pipeline_for, pack_uniforms_for}, returning Error::Refused(shape) off Metal (D6); consumers diffusion/dit.rs:1028 and kv_cache_format.rs:336-337 rewritten
ac:
  - (a) capability lines as S1 unchanged on Mac and Versailles.
  - (b) for Carry, Map, Refit, Counters both call sites are written before the type is kept (D6). (b2) no silent fallback (SPEC.md:116): a leaf not compiled in answers Error::Refused(shape): git grep -nE "fallback" -- omega/src/leaf/mod.rs exits 1 and each stub arm returns Refused(shape). (b3) backend free functions stay inside leaf modules and are reached only through Device verbs (SPEC.md:116): git grep -nE "^[[:space:]]*pub fn (metal|cuda|msl|wgsl)_" -- "omega/src/*.rs" ":!omega/src/leaf" ":!omega/src/ffi" exits 1, and card 114 (e) makes every other non-surface item pub(crate).
  - (c) O5: Mac 24 re-measured (timing, counters, placed io are hot).
  - (d) C17 counters: the Counters type exposes the allocation counters (allocated_device_bytes, plan_arena_allocated_bytes, current_allocated_size; SPEC.md:72) that cell c17_alloc_counts of card 110 reads; the worker greps each name in omega/src and prints at least 1 hit per name.
  - (e) C12 emit-diagnostics (SPEC.md:67): git grep -c "layout_load_msl" -- omega/src prints at least 1 hit, diffusion/dit.rs:1028 and kv_cache_format.rs:336-337 call the Device verbs, and the C12 cell asserts the Metal result and a Refused(shape) on CPU, CUDA and wgpu.
  - (f) C3 and C16 timing (SPEC.md:58,71): `device.timing()`, `device.memory()`, `device.time_empty()` and `device.flush_caches()` exist (git grep -cE "pub fn (timing|memory|time_empty|flush_caches)" -- omega/src/device.rs prints at least 4); C3 cell on Metal, C16 cell on Metal and CUDA. The C16 verb and its CUDA arm need no `instrument` feature: SPEC.md:163's tip Versailles run leaves it out yet expects cuda=16 (SPEC.md:165), SPEC.md:97 declares `pub fn timing` and its Out type DispatchTimedOutcome with no gate, and D12 (SPEC.md:271) has StageTotals compile in a cuda-only build with no cfg above leaf/. So the verb, DispatchTimedOutcome, OpGpuTiming and StageTotals carry no instrument gate, and the CUDA timed path runs without it. At base that path is gated at backend.rs:3224 (execute_plan_named_op_timed), cuda_driver.rs:24, :4226 and :4242 (execute_named_op_timed, op_timing), the cuda-driver arm of lowering.rs:1020-1023 (contraction_token_total), lib.rs:120 and :131 (op_timing, OpGpuTiming, wherever that type lands after op_timing.rs is deleted), any gate card 92 put on device.timing, and in the test the gated_cell! line and timing_cells gate of c16_timing (omega/tests/capability.rs); that list is the start, the checks decide when it is complete. The Metal arm, inside leaf/, either runs without instrument or answers Error::Refused(shape) when instrument is off (SPEC.md:116 keeps instrument as a tier gate; the owner's Mac run, SPEC.md:162, carries it). Checks: git grep -c "timing needs instrument" -- omega/tests exits 1; the default-feature build of gate row `proxima-omega:` (scripts/feature-target-gate.sh:96; std, metal, cpu, no instrument) `cargo check -p proxima-omega --tests` exits 0; on Versailles card 89's cell run with `,instrument` dropped from its features prints card 89's Versailles line.
  - (g) C4 placed-buffers (SPEC.md:59): `device.alloc()`, `device.alloc_over()` (unsafe), `device.read()`, `device.write()`, `device.zero()` and `device.copy()` exist (git grep -cE "pub (unsafe )?fn (alloc|alloc_over|read|write|zero|copy)\b" -- omega/src/device.rs prints at least 6); C4 cell on Metal.
  - (h) C5 carried-state and C6 refit (SPEC.md:60,61): `device.carry()` over `Carry` (C5 cell on CUDA); `device.refit()` over `Refit::{Symbols(&[u64], NumericPolicy), Template, EncodedOutputs}` (C6 cell on CPU, Metal and CUDA; git grep -c "Refit::Symbols" -- omega/src prints at least 1).
  - (i) C7, C8, C9 (SPEC.md:62-64): `device.pads_kv()` (C7 cell); registration is `device.map()` (C8 cell, expert_sources is in RunIn); `device.map()`, `device.release_names()` with names or byte ranges, `device.page_size()` and `device.weight_family()` (C9 cell); C7, C8, C9 cells on Metal and CUDA.
  - (j) C17 counters (SPEC.md:72): `device.counters()` returns `Counters`; C17 cell on Metal and CUDA.
  - (k) D11 (SPEC.md:270): the callers stay synchronous: store_f32 (generate/device_kv.rs:425-430) type-checks with block_on(device.write(buffer).call(..)) and git grep -c "block_on(device.write" -- proxima-model-interop/src/generate/device_kv.rs prints at least 1.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: OMEGA_CELLS_OUT=specs/omega-30k/cells-mac.txt git wt cargo val -p proxima-omega --profile gate --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability --output plain > specs/omega-30k/val-mac.log 2>&1; echo EXIT=$?
expected_count: the command prints EXIT=0; specs/omega-30k/cells-mac.txt (written by cells() when OMEGA_CELLS_OUT is set) holds exactly the line `capabilities=24  cells host=mac cpu=5 metal=20 cuda=0 wgpu=8 coreml=1 mlx=1 hip-listed=0 nodevice=0 passed=35 failed=0` (grep -cxF prints 1); specs/omega-30k/val-mac.log holds the line `SUMMARY  passed=1 failed=0` (two spaces, cargo val --output plain)
existing ir: omega/src/backend/stage_totals.rs, omega/src/op_timing.rs, resident_identity.rs, gpu_runtime.rs
shared lowering: none; verbs sit on the Device from the api card
unknown: understood
why_right: risk medium; the verbs are hot (timing, counters, placed io) so O5 Mac 24 gates the commit
epic: PROXIMAOMEGA-88
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (shared epic worktree)
stage: todo
status: open
area_expert: omega-ir-expert
postmortem_expert: postmortem
size: small
risk: med
bound_minutes: 20
worker_tier: sonnet
base: the sha of the previous card landed on main; its omega/ line count is written here before dispatch
---
Slice S7 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 983 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 600 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 147 (144 omega::metal:: lines, derived, plus 3 release_resident_ranges lines)
- omega/ lines after this slice: 292,505 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 3,156 outside the capability.rs pair (card 121 removes its gates)

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S7 device verbs.** Free functions C3-C9, C16, C17 (C23 is read-only Plan methods, card 92) onto `Device` verbs (`alloc`, `alloc_over`, `read`, `write`, `zero`, `copy`, `carry`, `map`, `release_names` for names or ranges, `refit`, `timing`, `counters`). Owns: D6 (stubs `Refused` in `leaf/mod.rs`; for `Carry`, `Map`, `Refit`, `Counters` both call sites are written before the type is kept; capture is per run, S4), D11 (`store_f32` at `generate/device_kv.rs:425-430` type-checks with `block_on(device.write(buffer).call(..))`), D12 (`CapturedDispatch`, `StageTotals`, `Placed` compile cuda-only, one private `Handle` enum in `leaf/`), D3b (`allocate_placed_buffer_over` stays an unsafe constructor `device.alloc_over()`, body in `leaf/`, `arch_data_baseline.rs:2349`; `cuda_refit_counters` `[u64; 5]` and `cuda_kernel_identities` `Option<Vec<String>>` stay per plan and typed, not folded into `Counters`). Rewrites the 384 `omega::metal::` lines (171 in 52 files of tests/examples/benches, 213 in consumers) that name what S7 moves: 144 (derived; S11-S13 take 80 each). Deleted 983: `omega/src/op_timing.rs` 74 (src root, not under metal/), `backend/stage_totals.rs` 134, `resident_identity.rs` 334, `gpu_runtime.rs` 441 (`metal/mod.rs` 581 is NOT here, it goes in S13). Added 600. Rows: C3-C9, C16, C17, C23, C24. Validate: capability lines. Perf hot path (timing, counters, placed read/write); section 4.
