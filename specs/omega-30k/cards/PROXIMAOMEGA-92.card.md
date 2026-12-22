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
  - omega/src/device.rs (new, 500), plan.rs (250), error.rs fold (150): Device with plan/run/timing returning impl Pipe<In, Out, Err = Error> (proxima-primitives/src/pipe/primitives.rs:91-102); Device is the one entry value and each verb returns an opaque impl Pipe (RPITIT), with no public type per verb (SPEC.md:87)
  - omega/src/backend.rs:778-789 Plan, :234 GpuDriver, :561 device_facts onto Device; the seven execute_ wrappers (:2060,2076,2090,3135,3165,3197,3225) onto RunIn; Device is one discriminated enum with one match in omega/src/leaf/mod.rs and consumers never match (SPEC.md:106); RunIn is the argument tuple of run and timing into which the seven execute_* wrappers collapse (SPEC.md:109)
  - RunIn input_placements and output_placements as (NodeId, &PlacedBuffer, usize) byte offsets (placements_execute_named.rs:2424-2429) and an overlap continuation (while_gpu_runs: impl FnOnce()) run while the GPU executes (:2458-2464 only; consumer residency_caches.rs:5756-5771); the expert_sources map (:2485-2491, execute_plan_named_with_placements_and_expert_sources) lands in RunIn as its own optional field, not as the overlap
  - RunIn capture_step per run (decode.rs:3422-3426, device_buffers_arena_plan.rs:666-672); take_captured_dispatches drains it
  - Error variants a consumer matches or builds stay (D3a): MetalError::Tensor, RouteCompactionMismatch, EmitError::CachedAttentionKvCodecNotSupported, CudaDriverError::UnsupportedGraph, PlanRegistryError::{Stale,ServiceClosed,OwnerStopped}
  - the 384 lines naming omega::backend:: rewritten to Device calls (e.g. examples/loopcd_lab.rs:11)
  - C2 candidate-report (SPEC.md:57): Plan::report() returns the CandidateMeasurement, whose engine: Engine and driver: Option<GpuDriver> fields (backend.rs:794-797 at 86351f7bc) become executes: Executes, leaf: &'static str; consumer examples/ouro_loopcd_lab/engine.rs:67,85-108 rewritten
  - C23 plan-introspection (SPEC.md:78): the nine read-only Plan methods arena_peak_bytes, arena_slot_bytes, arena_slot_count, arena_transient_buffer_id, bound_symbols, dispatch_type, math_mode, numeric_policy, kernel_grids (surface-tip.txt:79-87) are methods of the new Plan in omega/src/plan.rs; consumer residency_caches.rs:6232 reads them
ac:
  - (a) capability lines as S1 on both hosts unchanged (Versailles with `,instrument` until card 95, TASKS.md:50).
  - (b) the git grep in acceptance_command exits 1.
  - (c) O5: Mac 24 and Versailles 24 rows re-measured with O5-compare.sh; tip <= base per row (every decode step awaits run).
  - (d) C2 candidate-report (SPEC.md:57): git grep -nE "engine: Engine|driver: Option<GpuDriver>" -- omega/src/backend.rs exits 1 (base backend.rs:794-797), git grep -c "fn report" -- omega/src/plan.rs omega/src/device.rs prints at least 1 hit, and examples/ouro_loopcd_lab/engine.rs:67,85-108 reads executes and leaf; the C2 cell asserts Plan::report() carries executes and leaf for each candidate on Metal, CUDA and wgpu.
  - (e) C23 plan-introspection (SPEC.md:78): for each of the nine method names git grep -cE "fn <name>" -- omega/src prints at least 1 hit, and the C23 cell calls each on a Metal Plan and asserts a value (arena_slot_count equals the count of arena_slot_bytes entries).
  - (f) C1 plan-run (SPEC.md:56), C1 cell on CPU, Metal, CUDA, HIP (listed) and wgpu: `device.plan()` then `device.run()` are Device methods (git grep -cE "pub fn (plan|run)\b" -- omega/src/device.rs prints at least 2); `Plan::executes()` replaces `is_cpu_plan` (git grep -c "fn executes" -- omega/src/plan.rs prints at least 1 and git grep -n is_cpu_plan -- omega/src proxima-model-interop examples tools exits 1); `Device::open(&Config)` replaces `GpuDriver::{for_target,from_config,name,warm,admits_kv_cache}` (git grep -nE "GpuDriver::(for_target|from_config|name|warm|admits_kv_cache)" -- omega/src proxima-model-interop examples tools exits 1). (f2) verb signatures (SPEC.md:91-97): Device::open is sync and returns Result<Device, Error>, facts returns &Executes, run takes RunIn and returns Evaluated, timing returns DispatchTimedOutcome (git grep -cE "pub fn (open|facts|run|timing)" -- omega/src/device.rs prints at least 4). (f3) Plan is one struct { lowered, rendered, report, state } that replaces the enum (SPEC.md:111): git grep -c "pub struct Plan" -- omega/src/plan.rs prints 1 and git grep -n "pub enum Plan" -- omega/src exits 1. (f4) Device holds only what the device fixes, the leaf, the Executes facts and the device-wide Config defaults (SPEC.md:114). (f5) Device::open(&Config) picks the arm from Config.target and Executes, with the one match in omega/src/leaf/mod.rs (SPEC.md:116): git grep -c "match" -- omega/src/leaf/mod.rs prints at least 1 and git grep -nE "match .*(GpuDriver|target)" -- omega/src/device.rs omega/src/plan.rs exits 1.
  - (g) C6 refit and C17 counters on the Plan (SPEC.md:61,72): `Plan::refit_counters()` and per-plan `Plan::kernel_identities()` are methods of the new Plan (git grep -cE "fn (refit_counters|kernel_identities)" -- omega/src/plan.rs prints at least 2); the C6 cell and C17 cell read them.
  - (h) C19 errors and C24 dispatch-replay (SPEC.md:74,79): `Error` is the one error type (C19 cell, all backends) and `PlanRegistryError` stays (D3); `CapturedDispatch` keeps its consumer-called methods, each run supplies RunIn.capture_step and Device::take_captured_dispatches drains the results (C24 cell on Metal).
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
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
- omega/ lines after this slice: 307,005 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 3,303 outside the capability.rs pair (card 121 removes its gates)

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S4 one api.** Enum `Plan` (`backend.rs:778-789`) + `GpuDriver (:234)` + `device_facts (:561)` onto `Device` with `plan/run/timing` verbs returning `impl Pipe<In, Out, Err = Error>` (`proxima-primitives/src/pipe/primitives.rs:91-102`); the seven `execute_*` wrappers (`backend.rs:2060,2076,2090,3135,3165,3197,3225`) onto `RunIn`. Owns: r7 #2, #3, and D3a (the `Error` variants a consumer matches or builds stay: `MetalError::Tensor`, `RouteCompactionMismatch`, `EmitError::CachedAttentionKvCodecNotSupported`, `CudaDriverError::UnsupportedGraph`, `PlanRegistryError::{Stale,ServiceClosed,OwnerStopped}` and `PlanRegistryError` stays a type). r7 #2: `RunIn` carries `input_placements`/`output_placements` as `(NodeId, &PlacedBuffer, usize)` byte offsets (`placements_execute_named.rs:2424-2429`) and an optional overlap continuation run while the GPU executes (`:2458-2464`, `:2485-2491`; consumer `residency_caches.rs:5756-5771` passes `move || drop(retired_plans)`). r7 #3: capture is keyed by a per-run `capture_step` supplied in `RunIn` (consumer `decode.rs:3422-3426`, `device_buffers_arena_plan.rs:666-672`), `take_captured_dispatches` drains it; see D6. No shim: the 384 lines naming `omega::backend::` (234 in 39 files of tests/examples/benches, 150 in consumers) are rewritten to `Device` calls, e.g. `examples/loopcd_lab.rs:11`. Deleted 3,964: ~2,200 of `backend.rs` (derived) + `backend/{programmable_tests,typed_tests,attention_sink_tests}.rs` 1,764. Added 900 (`device.rs` 500, `plan.rs` 250, `error.rs` fold 150), above 300 because it is the whole api type set. Rows: C1, C2, C19, C23, C24. Validate: capability lines; `git grep -c 'pub fn execute_' -- omega/src/backend.rs` expects exit 1. Perf: hot path (every decode step awaits `run`, `block_on` at `proxima-primitives/src/driver.rs:13`); section 4. Risk high: per-call overhead on a synchronous device.
