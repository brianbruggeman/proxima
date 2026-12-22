---
slotid: pending
crumb: ragd.tickets.proximaomega.113
id: PROXIMAOMEGA-113
kind: task
title: the benches become one scoreboard bench
goal: PROXIMAOMEGA-88 O1 (benches 1,713 to about 600)
criteria: O1, O5
requires: PROXIMAOMEGA-112
artifacts:
  - omega/benches 1,713 lines to one scoreboard bench (about 600 added)
  - scripts/omega-train-gate.sh:113 (--bench train_step_llama) and .github/workflows/proxima-tensor.yml:231 (--bench metal_vs_cpu) repointed to the scoreboard bench with the feature name that exists when this card lands (card 115 renames it; absorbed from the dropped card 128; counted one for one in O2)
ac:
  - (a) git ls-files omega/benches | wc -l prints 1.
  - (c) git grep -nE 'train_step_llama|metal_vs_cpu' -- scripts .github exits 1, and sh -n scripts/omega-train-gate.sh exits 0.
  - (b) pattern A 43 or less (the acceptance.sh:46 grep with ':!omega/src/capability.rs' ':!omega/tests' added: card 89's table and the kept omega/tests files, whose gates card 121 removes, 121:16).
  - (d) O5 (PROXIMAOMEGA-88.card.md:31): compare 48 distinct host/model/KV/prompt keys with sh specs/omega-30k/O5-compare.sh base.tsv tip.tsv; neither prefill nor decode time may regress; one model-loading run at a time.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git ls-files omega/benches | wc -l
expected_count: 1 line, exactly 1
existing ir: kv_scoreboard.rs
shared lowering: none
unknown: understood
why_right: risk low; benches are not part of any consumer build path that O6 checks except tools/*-arm, whose bench lines are rewritten one for one
epic: PROXIMAOMEGA-88
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (shared epic worktree)
stage: todo
status: open
area_expert: omega-ir-expert
postmortem_expert: postmortem
size: small
risk: low
bound_minutes: 20
worker_tier: sonnet
base: the sha of the previous card landed on main; its omega/ line count is written here before dispatch
---
Slice S25 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 1,713 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 600 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
- omega/ lines after this slice: 31,186 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 43 outside omega/src/capability.rs and omega/tests (card 121 owns both)

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S24-S25 examples and benches.** 56 examples (25,137) to 24, one per row, about 65 lines (ladders and probes become `kv_scoreboard` rows or cell timings, listed in a ledger; pattern A -311, 140); benches 1,713 to one scoreboard bench (pattern A -97, 43). Added 1,560 and 600, above 300 because each example is a real consumer of the one api. Validate: `git ls-files omega/examples | wc -l` expects 24; `git ls-files omega/benches | wc -l` expects 1.
