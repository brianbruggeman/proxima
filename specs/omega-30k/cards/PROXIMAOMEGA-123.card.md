---
slotid: pending
crumb: ragd.tickets.proximaomega.123
id: PROXIMAOMEGA-123
kind: task
title: surface-tip.txt is kept equal to the surface the fold cards leave public, OwnerConfig included
goal: PROXIMAOMEGA-88 O4 (reachable API matches surface-tip.txt)
criteria: O4
requires: PROXIMAOMEGA-89
artifacts:
  - surface-tip.txt:31 OwnerConfig and :131 OwnerConfig::layered: kept as public items on one named path that card 91 does not delete, or both rows rewritten to Config and Config::layered with the file total held at 200
  - consumers of OwnerConfig repointed to that path: proxima-model-interop/src/cuda_async.rs:21,769,809 and cuda_async/owner_failure_tests.rs:6, plus the 4 omega::owner_config lines card 120 names
  - owner_config.rs (224 lines) is deleted by card 91 only after this card names the target path
ac:
  - (a) awk -F'|' '!/^#/{n++} END{print n+0}' specs/omega-30k/surface-tip.txt prints 200 after the edit.
  - (b) every row of surface-tip.txt resolves to a pub item in omega/src (card 116's two-way check) and git grep -nE 'omega::owner_config' -- proxima-model-interop examples tools exits 1.
  - (c) cards 91 and 120 name the same target path for OwnerConfig and OwnerConfig::layered; capability lines unchanged (Versailles with `,instrument` until card 95, TASKS.md:50).
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the after-line count under Lines, written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git grep -nE 'omega::owner_config' -- proxima-model-interop examples tools; [ $? -eq 1 ] && [ "$(awk -F'|' '!/^#/{n++} END{print n+0}' specs/omega-30k/surface-tip.txt)" -eq 200 ] && echo ok
expected_count: exactly ok
existing ir: omega/src/lib.rs:90-236 root re-exports; omega/src/device_owner.rs:451-461 RegisterRequest
shared lowering: none touched
unknown: understood
why_right: risk medium; card 91 deletes owner_config.rs and nothing owned the matching surface-tip.txt edit, so card 116's two-way check would fail with nobody owning the fix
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
Added by the PROXIMAOMEGA-88 triage pass 2 (ids continue sequentially after 121; not a TASKS.md slice). Trailer on every commit: Epic: PROXIMAOMEGA-88.

**Gap closed.** O4 ownership of surface-tip.txt sync. Cards 89 and 96 only verify the file; this card is the sole editor besides card 118 (TrainConfig). Rows: C14, C15. Perf: none.
