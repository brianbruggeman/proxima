---
slotid: pending
crumb: ragd.tickets.proximaomega.121
id: PROXIMAOMEGA-121
kind: task
title: O4 pattern C and the cfg!/cfg_attr count are driven to zero
goal: PROXIMAOMEGA-88 O4 (pattern C base 2; cfg!/cfg_attr supplemental base 97)
criteria: O4
requires: PROXIMAOMEGA-113
artifacts:
  - the 2 pattern C lines and 97 cfg!/cfg_attr lines rewritten into leaf-level gating or Config values
  - the two incidental model matches TASKS.md assigns to S26 (TASKS.md:97, 116)
ac:
  - (a) pattern C hits omega/examples/q8_0_flat_gate.rs:255 and omega/tests/format_matrix.rs:45 resolved (the fixtures are deleted or rewritten) and the pattern C count of SPEC section 6 prints 0.
  - (b) git grep -cE 'cfg!\(|cfg_attr\(' -- 'omega/*.rs' excluding the lib.rs:43 no_std attribute prints 0 (base 97: msl 66, tests 15, backend.rs 9, route_compaction 3, identity 2, cuda_driver 1, examples 1).
  - (c) the five O4 counts (A, B, cfg-macro, C, proxima_cfg) are 0 apart from pattern B, which card 115 closes.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the after-line count under Lines, written into the card at land.
  - (y) O2: git diff --numstat 86351f7bc HEAD -- . ':!omega' ':!specs/omega-30k' | awk '{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0 (consumer rewrites replace lines one for one).
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git grep -nE 'cfg!\(|cfg_attr\(' -- 'omega/*.rs' | grep -v 'omega/src/lib.rs:43' | wc -l
expected_count: 0 (base 97), and the pattern C count prints 0 (base 2)
existing ir: SPEC section 6 O4 counts; omega/src/lib.rs:43; card 114 (S26) which TASKS.md:97,116 credits but gives no artifact for this
shared lowering: none touched; plan-time and call-site only
unknown: understood
why_right: risk medium; mechanical cfg rewriting after the leaf folds, so most hits already vanish with deleted files; the card exists so the remainder has an owner and card 116 can assume zero
epic: PROXIMAOMEGA-88
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (shared epic worktree)
stage: todo
status: open
area_expert: omega-ir-expert
postmortem_expert: postmortem
size: medium
risk: med
bound_minutes: 20
worker_tier: sonnet
base: the sha of the previous card landed on main; its omega/ line count is written here before dispatch
---
Added by the PROXIMAOMEGA-88 triage pass (card id continues the sequence after 116; not a TASKS.md slice number). Cut from SPEC.md rev 8 on disk (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8); SPEC rev 8 governs and is frozen (ruling R13), see TASKS.md Provenance. Trailer on every commit: Epic: PROXIMAOMEGA-88.

**Gap closed.** TASKS.md:97 and :116 assign pattern C and cfg!/cfg_attr to S26 (card 114), which has no artifact for either, and card 116 requires both to be 0 while writing only rewrite-table.tsv and paths-tip.txt. This card owns both counts. Perf: none.
