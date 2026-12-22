---
slotid: pending
crumb: ragd.tickets.proximaomega.94
id: PROXIMAOMEGA-94
kind: task
title: one render pipe over a Dialect replaces per-dialect emit under render/
goal: PROXIMAOMEGA-88 O1 (lines) and O3 rows C11, C18 (kernel identity unchanged)
criteria: O1, O3
requires: PROXIMAOMEGA-93, PROXIMAOMEGA-132
artifacts:
  - omega/src/render/ (7,141 lines) to <= 1,250: one render pipe over Dialect
  - Lowered, Rendered and Launch are each the union of the three kernel structs: Lowered is the alias (bind_plan.rs:498-499), Rendered is the union of Kernel (msl/kernel_types_identity.rs:202), CudaKernel (cuda.rs:149-170) and WgslKernel (wgsl.rs:127-140), and Launch (the grid specs) is separate from Rendered; a leaf fills the fields its dialect has (SPEC.md:110)
ac:
  - (a) capability lines as S1 (Versailles with `,instrument` until card 95, TASKS.md:50); emitted kernel text and kernel_identities unchanged for every shape.
  - (b) OMEGA_CELLS_OUT=specs/omega-30k/cells-mac.txt git wt cargo val -p proxima-omega --profile gate --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability --output plain > specs/omega-30k/val-mac.log 2>&1; echo EXIT=$?; grep -c 'SUMMARY  passed=1 failed=0' specs/omega-30k/val-mac.log; grep -c "^identity " specs/omega-30k/cells-mac.txt; grep "^identity " specs/omega-30k/cells-mac.txt | sort | diff - specs/omega-30k/identities-base.txt | wc -l prints exactly EXIT=0, 1, n (equal to the n in identities-count.txt, n >= 1) and 0, in that order; a failed build leaves the previous card's cells-mac.txt, so EXIT=0 and the SUMMARY line gate the diff.
  - (c) [ "$(git ls-files omega/src/render | xargs cat | wc -l)" -le 1250 ] && echo ok prints exactly ok.
  - (d) O5: Mac core12 re-measured.
  - (f) C11 kernel-emit (SPEC.md:66): `device.render()` is the Device verb (git grep -c "pub fn render" -- omega/src/device.rs prints at least 1) and the `executes` fns are `device.facts()`; C11 cell on Metal, CUDA, HIP and wgpu.
  - (k) kernel text guard: specs/omega-30k/kernel-text.sh (card 132), run on granite, gemma4 and flint one at a time, prints the sorted unique "model entry msl_sha256" lines; diff of that output against grep -v "^#" specs/omega-30k/kernel-text-base.txt prints 0 lines, and the line count per model equals the base count, which is above 0. The C11 identity lines alone come from one 8-element Add.
  - (l) each form card 132 lists under "Not covered by this guard" that this card's rewrite touches gets a capability cell asserting its value or refusal, green before the rewrite; the card lists each form with its cell, or "not touched".
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: [ "$(git ls-files omega/src/render | xargs cat | wc -l)" -le 1250 ] && echo ok
expected_count: 1 line, exactly ok (the measured line count is written into the card at land); the identity step of ac (b) is a second literal check printing exactly EXIT=0, 1, n, 0 (n from identities-count.txt)
existing ir: msl/kernel_types_identity.rs:202, cuda.rs:149-170, wgsl.rs:127-140
shared lowering: render over Dialect; consumes the lower pipe from the previous card
unknown: understood
why_right: risk high because kernel identity is the cache key; the identity diff is zero or the card stops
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
Slice S6 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 6,041 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 150 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
- omega/ lines after this slice: 292,888 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 3,162 outside the capability.rs pair (card 121 removes its gates)

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S6 render.** Per-dialect emit under `render/` (7,141 lines in the dir including `run_plan_examples.txt`) onto one `render` pipe over `Dialect`; `Rendered` is the union of `Kernel (msl/kernel_types_identity.rs:202)`, `CudaKernel (cuda.rs:149-170)`, `WgslKernel (wgsl.rs:127-140)`. Behaviour to keep: emitted kernel text and `kernel_identities` unchanged for every shape (identity is the cache key). Deleted 6,041 of 7,141 (retained 1,100). Added 150. Rows: C11, C18. Validate: capability lines; identity diff (S15); `git ls-files omega/src/render | xargs cat | wc -l` expects 1,250 or less (derived). Perf hot path: kernel identity.
