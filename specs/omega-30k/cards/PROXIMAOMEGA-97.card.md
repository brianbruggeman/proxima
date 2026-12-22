---
slotid: pending
crumb: ragd.tickets.proximaomega.97
id: PROXIMAOMEGA-97
kind: task
title: the shared residual (identity, bind_plan, geometry, error, block contract, epilogue) folds into lower and render
goal: PROXIMAOMEGA-88 O4 (proxima_lower_front and the pattern A cfg lines leave omega)
criteria: O1, O4
requires: PROXIMAOMEGA-93, PROXIMAOMEGA-94, PROXIMAOMEGA-96
artifacts:
  - omega/src/identity.rs 1,377, bind_plan.rs 772, attention_geometry.rs 839, error.rs 501, block_contract.rs 330, epilogue.rs 258 onto the lower and render identity (retained about 600, 400, 400, 300, 200, 150)
  - the 22 pattern A lines of route_compaction, grid, sized (cfg only) removed
  - omega/build.rs:21-34 and omega/src/lib.rs edited to drop proxima_lower_front
ac:
  - (a) capability lines as S1 unchanged.
  - (b) git grep -c proxima_lower_front -- omega exits 1.
  - (c) the O4 4th count (cfg\((not\()?proxima_ in omega/*.rs) prints 2 (proxima_mlx in lib.rs and build.rs:42).
  - (d) the O4 pattern A command prints at least 80 less than at the base of this card (TASKS.md:22-23, 3,156 to 3,076) (the acceptance.sh:46 grep with ':!omega/src/capability.rs' ':!omega/tests/capability.rs' added: card 89's two files, whose gates card 121 removes, 121:16).
  - (k) kernel text guard: specs/omega-30k/kernel-text.sh (card 132), run on granite, gemma4 and flint one at a time, prints the sorted unique "model entry msl_sha256" lines; diff of that output against grep -v "^#" specs/omega-30k/kernel-text-base.txt prints 0 lines, and the line count per model equals the base count, which is above 0. The C11 identity lines alone come from one 8-element Add.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git grep -c proxima_lower_front -- omega
expected_count: exit status 1 with no output (zero matches)
existing ir: omega/src/identity.rs, bind_plan.rs, attention_geometry.rs, error.rs
shared lowering: lower and render identity from the lower and render cards
unknown: partial (deleted 2,027 is a derived estimate of the retained split)
why_right: risk medium; identity is the cache key and is guarded by the identity diff, and the card owns no hot path of its own
epic: PROXIMAOMEGA-88
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (shared epic worktree)
stage: todo
status: open
area_expert: omega-ir-expert
postmortem_expert: postmortem
size: xsmall
risk: med
bound_minutes: 20
worker_tier: sonnet
base: the sha of the previous card landed on main; its omega/ line count is written here before dispatch
---
Slice S9 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 2,027 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 0 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
- omega/ lines after this slice: 290,311 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 3,076 outside the capability.rs pair (card 121 removes its gates)

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S9 shared residual.** `identity.rs` 1,377, `bind_plan.rs` 772, `attention_geometry.rs` 839, `error.rs` 501, `block_contract.rs` 330, `epilogue.rs` 258 onto the `lower`/`render` identity; also removes the 22 pattern A lines of `route_compaction`, `grid`, `sized` (cfg only) and edits `build.rs:21-34` and `lib.rs` to drop `proxima_lower_front`. Deleted 2,027 (derived estimate: retained 600, 400, 400, 300, 200, 150). Rows: C15, C19. Validate: capability lines; `git grep -c proxima_lower_front -- omega` expects exit 1 (build.rs edited here, so it is included); O4 proxima cfg count expects 2 (`proxima_mlx` in `lib.rs`, `build.rs:42`); pattern A expects 3,076 or less.
