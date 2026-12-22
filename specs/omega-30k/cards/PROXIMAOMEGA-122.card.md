---
slotid: pending
crumb: ragd.tickets.proximaomega.122
id: PROXIMAOMEGA-122
kind: task
title: the per-request dialect selector and per-register policy fields are owned and checked
goal: PROXIMAOMEGA-88 R11 (a Request field never moves to Config; each register honours its own numeric policy, exactness, config override and HIP choice)
criteria: O3, O4
requires: PROXIMAOMEGA-91, PROXIMAOMEGA-96
artifacts:
  - Request keeps the dialect selector (HIP or CUDA, read only inside leaf/cuda) per surface-tip.txt:5; card 107's wave-width Config value is the HIP parameter only, the choice of HIP stays a Request field
  - RegisterRequest.{numeric_policy, exact_activations, config} (omega/src/device_owner.rs:451-461) map to Request fields numeric_policy, exact, config override; consumer selects_hip at proxima-model-interop/src/cuda_async.rs:370,481 repointed to the Request dialect field
  - cell file for C13 and C14 under the S1 cell driver
ac:
  - (a) a C13 cell plans a HIP-selected register and a CUDA-selected register in one owner and asserts each plans with its own dialect.
  - (b) a C14 cell registers two plans with different numeric_policy, exact_activations and config override and asserts each plan uses its own setting, not a shared Config value.
  - (c) git grep -nE 'dialect' -- omega/src/config.rs exits 1 (no dialect on Config); selects_hip in proxima-model-interop/src/cuda_async.rs reads the Request field.
  - (d) specs/omega-30k/surface-tip.txt line 5 unchanged; capability lines unchanged on both hosts.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git grep -nE 'dialect' -- omega/src/config.rs; [ $? -eq 1 ] && echo ok
expected_count: exactly ok, plus the C13 and C14 cells passing on the capability line (worker runs them)
existing ir: omega/src/lib.rs:90-236 root re-exports; omega/src/device_owner.rs:451-461 RegisterRequest
shared lowering: none touched
unknown: understood
why_right: risk medium; frozen SPEC R11 forbids moving a Request field into Config and no earlier card (91 covers positional planner arguments only, 96 has no RegisterRequest check, 107 makes HIP a Config wave width) owned it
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
Added by the PROXIMAOMEGA-88 triage pass 2 (ids continue sequentially after 121; not a TASKS.md slice). Trailer on every commit: Epic: PROXIMAOMEGA-88.

**Gap closed.** R11 (SPEC.md:114, :238) and surface-tip.txt:5. Rows: C13, C14. Perf: none (plan-time field).
