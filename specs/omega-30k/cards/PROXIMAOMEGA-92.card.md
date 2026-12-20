---
slotid: pending
crumb: ragd.tickets.proximaomega.92
id: PROXIMAOMEGA-92
kind: task
title: one Device with plan, run and timing verbs over the existing path replaces the Plan enum, GpuDriver and the execute_ wrappers
goal: PROXIMAOMEGA-88 O4 (one api; no GpuDriver:: above the leaf)
criteria: O4, O3
requires: PROXIMAOMEGA-91
artifacts:
  - omega/src/device.rs (new, 500), plan.rs (250), error.rs fold (150): Device with plan/run/timing returning impl Pipe<In, Out, Err = Error> (proxima-primitives/src/pipe/primitives.rs:91-102)
  - omega/src/backend.rs:778-789 Plan, :234 GpuDriver, :561 device_facts onto Device; the seven execute_ wrappers (:2060,2076,2090,3135,3165,3197,3225) onto RunIn
  - RunIn input_placements and output_placements as (NodeId, &PlacedBuffer, usize) byte offsets (placements_execute_named.rs:2424-2429) and an overlap continuation (while_gpu_runs: impl FnOnce()) run while the GPU executes (:2458-2464 only; consumer residency_caches.rs:5756-5771); the expert_sources map (:2485-2491, execute_plan_named_with_placements_and_expert_sources) lands in RunIn as its own optional field, not as the overlap
  - RunIn capture_step per run (decode.rs:3422-3426, device_buffers_arena_plan.rs:666-672); take_captured_dispatches drains it
  - Error variants a consumer matches or builds stay (D3a): MetalError::Tensor, RouteCompactionMismatch, EmitError::CachedAttentionKvCodecNotSupported, CudaDriverError::UnsupportedGraph, PlanRegistryError::{Stale,ServiceClosed,OwnerStopped}
  - the 384 lines naming omega::backend:: rewritten to Device calls (e.g. examples/loopcd_lab.rs:11)
ac:
  - (a) capability lines as S1 on both hosts unchanged.
  - (b) the git grep in acceptance_command exits 1.
  - (c) O5: Mac 24 and Versailles 24 rows re-measured with O5-compare.sh; tip <= base per row (every decode step awaits run).
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the after-line count under Lines, written into the card at land.
  - (y) O2: git diff --numstat 86351f7bc HEAD -- . ':!omega' ':!specs/omega-30k' | awk '{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git grep -c 'pub fn execute_' -- omega/src/backend.rs
expected_count: exit status 1 with no output (zero matches)
existing ir: backend.rs:778-789 Plan, :234 GpuDriver, :561 device_facts; proxima-primitives/src/driver.rs:13 block_on
shared lowering: runs over the existing lower path; the next card folds it
unknown: understood
why_right: risk high because every decode step awaits run on a synchronous device; the per-call overhead is what the O5 re-measure watches
epic: PROXIMAOMEGA-88
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (shared epic worktree)
stage: todo
status: open
area_expert: omega-ir-expert
postmortem_expert: postmortem
size: medium
risk: high
bound_minutes: 20
worker_tier: sonnet
base: the sha of the previous card landed on main; its omega/ line count is written here before dispatch
---
Card 118 adds TrainingProgram to Request; Card 120 rewrites the root-re-export consumer lines. Slice S4 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 3,964 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 900 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 384
- omega/ lines after this slice: 307,005 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 3,303

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S4 one api.** Enum `Plan` (`backend.rs:778-789`) + `GpuDriver (:234)` + `device_facts (:561)` onto `Device` with `plan/run/timing` verbs returning `impl Pipe<In, Out, Err = Error>` (`proxima-primitives/src/pipe/primitives.rs:91-102`); the seven `execute_*` wrappers (`backend.rs:2060,2076,2090,3135,3165,3197,3225`) onto `RunIn`. Owns: r7 #2, #3, and D3a (the `Error` variants a consumer matches or builds stay: `MetalError::Tensor`, `RouteCompactionMismatch`, `EmitError::CachedAttentionKvCodecNotSupported`, `CudaDriverError::UnsupportedGraph`, `PlanRegistryError::{Stale,ServiceClosed,OwnerStopped}` and `PlanRegistryError` stays a type). r7 #2: `RunIn` carries `input_placements`/`output_placements` as `(NodeId, &PlacedBuffer, usize)` byte offsets (`placements_execute_named.rs:2424-2429`) and an optional overlap continuation run while the GPU executes (`:2458-2464`, `:2485-2491`; consumer `residency_caches.rs:5756-5771` passes `move || drop(retired_plans)`). r7 #3: capture is keyed by a per-run `capture_step` supplied in `RunIn` (consumer `decode.rs:3422-3426`, `device_buffers_arena_plan.rs:666-672`), `take_captured_dispatches` drains it; see D6. No shim: the 384 lines naming `omega::backend::` (234 in 39 files of tests/examples/benches, 150 in consumers) are rewritten to `Device` calls, e.g. `examples/loopcd_lab.rs:11`. Deleted 3,964: ~2,200 of `backend.rs` (derived) + `backend/{programmable_tests,typed_tests,attention_sink_tests}.rs` 1,764. Added 900 (`device.rs` 500, `plan.rs` 250, `error.rs` fold 150), above 300 because it is the whole api type set. Rows: C1, C2, C19, C23, C24. Validate: capability lines; `git grep -c 'pub fn execute_' -- omega/src/backend.rs` expects exit 1. Perf: hot path (every decode step awaits `run`, `block_on` at `proxima-primitives/src/driver.rs:13`); section 4. Risk high: per-call overhead on a synchronous device.
