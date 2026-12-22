---
slotid: pending
crumb: ragd.tickets.proximaomega.101
id: PROXIMAOMEGA-101
kind: task
title: Metal leaf part 3 folds pipeline, uniforms and residency, and metal/mod.rs becomes the leaf root
goal: PROXIMAOMEGA-88 O1 and O4 (omega/src/metal is gone)
criteria: O1, O4, O3
requires: PROXIMAOMEGA-100
artifacts:
  - omega/src/metal/pipeline_buffers_upload 2,396, prepare_uniforms_pack 1,994, resident_nocopy_cache 1,956, pipeline_disk_cache 748, omega/src/metal_diagnostics.rs 436, metal/mod.rs 581 (mod and pub use list :259-315 becomes the leaf/metal root); retained 700
  - 80 consumer lines naming omega::metal:: rewritten
ac:
  - (a) Mac capability line: metal=20 passed=35 (rows C9, C12, C17).
  - (b) git ls-files omega/src/metal | wc -l prints 0 (base 28).
  - (c) O4 pattern A after: 2,852 or less (the acceptance.sh:46 grep with ':!omega/src/capability.rs' ':!omega/tests/capability.rs' added: card 89's two files, whose gates card 121 removes, 121:16); O5: Mac 24 re-measured.
  - (w) R14 doc and comment cites: git grep -nE 'omega/(src|tests|examples|benches)/[A-Za-z0-9_./-]+' -- . ':!omega' ':!specs/omega-30k' ':!docs/omega' ':!docs/proxima-vs-x' names no file this card deleted or moved (every such cite in ai_docs/*.jsonl, proxima-tensor/docs/discipline.md, docs/model-interop, code doc comments, scripts and tools READMEs is repointed to the tip path or written as <path>@86351f7bc in the same commit, line for line, so O2 nets zero); the worker lists the deleted or moved paths and runs git grep -nF on each, exit 1.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git ls-files omega/src/metal | wc -l
expected_count: 1 line, exactly 0
existing ir: metal/mod.rs:259-315
shared lowering: pipeline and uniforms behind Device verbs
unknown: understood
why_right: risk high because it is the Metal pipeline; the file count is exactly 0 and the capability line unchanged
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
Slice S13 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 7,411 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 100 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 80
- omega/ lines after this slice: 257,672 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 2,852 outside the capability.rs pair (card 121 removes its gates)

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S11-S13 Metal leaf** (base `metal/` non-test 31,108 + 2,162 tests + `metal_diagnostics.rs` 436 + `mod.rs` 581; retained 3,000 total, moved to `omega/src/leaf/metal/`). Collapses Metal's own planning onto the shared `lower`. D2 is not owned here (S27).
- S11: `arena_encode_dispatch_finish.rs` 9,049 (`CapturedDispatch :2082` stays), `device_buffers_arena_plan.rs` 3,074, `arena_layout` 564, `wavefront_schedule` 496, `refit_rows` 167 (`:70`), `warm_resident_buffers` 438, `encoded_outputs` 135, `shared_transient` 107, `executes` 22 = 14,052, plus metal tests 2,162 = 16,214; retained 1,400. Rows C6, C23, C24. Pattern A -125 (2,947).
- S12: `placements_execute_named` 3,273, `execute_and_hazards` 2,731 (`PlacedBuffer :1189`), `dispatch_timed_and_classify` 2,389, `configured` 494, `metal_device` 261, `metal_context` 233 = 9,381; retained 900. Rows C3, C4, C16. Pattern A -55 (2,892).
- S13: `pipeline_buffers_upload` 2,396, `prepare_uniforms_pack` 1,994, `resident_nocopy_cache` 1,956, `pipeline_disk_cache` 748, `metal_diagnostics.rs` 436, `mod.rs` 581 (every `mod` and `pub use` of the leaf, `mod.rs:259-315`, now a `leaf/metal` root) = 8,111; retained 700. Rows C9, C12, C17. Pattern A -40 (2,852).
Validate each: capability `metal=20`; S13 also `git ls-files omega/src/metal | wc -l` expects 0 (base 28, `git ls-files omega/src/metal | wc -l`). Perf: the Metal decode path; section 4. Risk high.
Own slice: - S13: `pipeline_buffers_upload` 2,396, `prepare_uniforms_pack` 1,994, `resident_nocopy_cache` 1,956, `pipeline_disk_cache` 748, `metal_diagnostics.rs` 436, `mod.rs` 581 (every `mod` and `pub use` of the leaf, `mod.rs:259-315`, now a `leaf/metal` root) = 8,111; retained 700. Rows C9, C12, C17. Pattern A -40 (2,852).
