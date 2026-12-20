---
slotid: pending
crumb: ragd.tickets.proximaomega.91
id: PROXIMAOMEGA-91
kind: task
title: one Config and one Request replace the scattered runtime, owner, emit and plan option structs
goal: PROXIMAOMEGA-88 O4 (one api, degenerate variants by config) and O3 rows C7, C10, C15
criteria: O4, O3
requires: PROXIMAOMEGA-89, PROXIMAOMEGA-90, PROXIMAOMEGA-123
artifacts:
  - omega/src/config.rs:23 RuntimeConfig, owner_config.rs:41 OwnerConfig, msl/emit_knobs.rs:56 EmitKnobs, kernel_cache_config.rs folded into one Config
  - omega/src/backend.rs:474 PlanInputs, metal/configured.rs:34 PlacedPlanOptions, backend.rs:425 Submission folded into one Request
  - Request fields dense_mma_input_layout and wavefront_schedule (placements_execute_named.rs:2377-2385, residency_caches.rs:5905-5913, decode.rs:2310-2311)
  - Config::targets() fold for SelectionMode::MinimumMeasuredWallTime (config.rs:637-638, backend.rs:910-916)
  - the 45 cfg(feature = "<one of 7 variant features>") lines in omega/*.rs rewritten; 29 config consumer lines repointed
ac:
  - (a) capability lines as S1 (Mac and Versailles) unchanged.
  - (b) the git grep in acceptance_command exits 1 (base 45 lines in 25 files).
  - (c) selection measures candidates sequentially in ordered_candidates order, rejected configured driver recorded first, earlier index wins ties (r7 #9).
  - (d) D4 equal samples (SPEC.md:263): a C1/C2 cell asserts MinimumMeasuredWallTime takes the same number of samples per candidate (CandidateMeasurement.samples equal across candidates, else the cell fails), measures them without overlap, fills CandidateMeasurement in ordered_candidates order, and keeps the incumbent on a tie; the cell id is recorded in the card at land.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the after-line count under Lines, written into the card at land.
  - (y) O2: git diff --numstat 86351f7bc HEAD -- . ':!omega' ':!specs/omega-30k' | awk '{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git grep -cE 'feature = "(cached-attention-streaming|gated-delta-net-fusion|moe-stacked-experts|top-fraction-fusion|identity-copy-alias|twin-elementwise-fusion|kv-capacity-bucket)"' -- 'omega/*.rs'
expected_count: exit status 1 with no output (zero matches; base 45)
existing ir: omega/src/config.rs:23, owner_config.rs:41, msl/emit_knobs.rs:56, backend.rs:474,425, metal/configured.rs:34
shared lowering: lowered_cache.rs:26-37 LoweredKey is untouched; this card is plan-time only
unknown: understood
why_right: risk medium; plan-time only, no hot path, and every variant becomes a Config field with a degenerate default or is deleted with the C10 cell showing nothing lost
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
Cards 117 (metal-* variants), 119 (struct-literal fields) extend this card; Slice S3 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 1,787 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 300 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 74
- omega/ lines after this slice: 310,069 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 3,384

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S3 config and request.** `RuntimeConfig (config.rs:23)` + `OwnerConfig (owner_config.rs:41)` + `EmitKnobs (msl/emit_knobs.rs:56)` + `kernel_cache_config.rs` onto one `Config`; `PlanInputs (backend.rs:474)`, `PlacedPlanOptions (metal/configured.rs:34)`, `Submission (backend.rs:425)` onto one `Request`. Owns: D4, D5; r7 #1 and #9. r7 #1: `Request` gets `dense_mma_input_layout: Option<DenseMmaInputLayout>` and `wavefront_schedule: bool` (positional args at `metal/placements_execute_named.rs:2377-2385`; consumer `residency_caches.rs:5905-5913`; `decode.rs:2310-2311`), C7 no longer maps the layout to `Config.kv_padding`; S3 reads every planner signature (`placements_execute_named.rs:2317,2347,2377`, `backend.rs:860,878,1727,2709,2731`) and each positional per-plan argument has a `Request` field. r7 #9 / D4: `SelectionMode::MinimumMeasuredWallTime` (`config.rs:637-638`, `backend.rs:910-916`) measures candidates sequentially, never overlapping, in `ordered_candidates` order, a rejected configured driver recorded first, the earlier index wins ties; the mechanism is a fold over `Config::targets()`, not a concurrent `FanIn`. D5: the 7 non-`metal-` variant features become `Config`/`Executes` fields with degenerate defaults or are deleted with the C10 cell showing nothing is lost; all 45 `cfg(feature = "<one of the 7>")` lines in `omega/*.rs` (16 in src: `backend.rs` 2, `bind_plan.rs` 6, `bind_inputs_tests.rs` 1, `lib.rs` 1, `metal/{mod 1, prepare_uniforms_pack 3, wavefront_schedule 1}`, `msl/executes.rs` 1; 29 in `omega/tests` and `examples`) are rewritten (rew 45) and the 29 config consumer lines (`omega::config::` 11 in tests/examples/benches, 18 in consumers) repointed. Deleted 1,787: `config_tests.rs` 1,087, `owner_config.rs` 224, `kernel_cache_config.rs` 176, `config.rs` 300 of 1,120. Added 300 (fields only). Rows: C7, C10, C15. Validate: capability lines as S1; `git grep -cE 'feature = "(cached-attention-streaming|gated-delta-net-fusion|moe-stacked-experts|top-fraction-fusion|identity-copy-alias|twin-elementwise-fusion|kv-capacity-bucket)"' -- 'omega/*.rs'` expects exit 1 (base 45 lines in 25 files). Perf: S3 touches no hot path (plan-time only).
