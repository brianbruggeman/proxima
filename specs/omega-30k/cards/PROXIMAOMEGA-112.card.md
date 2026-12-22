---
slotid: pending
crumb: ragd.tickets.proximaomega.112
id: PROXIMAOMEGA-112
kind: task
title: the 56 examples become 24, one per capability row, about 65 lines each
goal: PROXIMAOMEGA-88 O1 (examples 25,137 to about 1,560) and O3 (one example per row)
criteria: O1, O3
requires: PROXIMAOMEGA-111, PROXIMAOMEGA-131 (it deletes 39 of the files below first, 23,199 lines; what is left here is its kept list)
artifacts:
  - omega/examples 56 files (25,137) to 24 files, each a real consumer of the one api; ladders and probes become kv_scoreboard rows or cell timings, listed in a ledger
  - named survivors read by docs (docs/omega/00-hello-tensor.md:11,59,97,152,213,225,237; 01-config.md:27,40,120,135; 02-programs-as-data.md:14; docs/proxima-vs-x/omega-vs-llvmlite.md:44-46): omega/examples/omega_hello_tensor.rs, omega_hello_tensor.toml, hello_add.plan.toml, config_layers.rs, run_plan.rs, configs/gpu.toml, configs/bad_engine.toml, configs/bad_workers.toml, configs/typo.toml, real_forward_packed_probe.rs, cuda_smoke.rs, wgpu_smoke.rs; or, per doc line, the line is rewritten one for one to a survivor or dropped with its sentence; ledger specs/omega-30k/doc-example-refs.tsv (new) holds one row per doc line: old, new or dropped
ac:
  - (a) git ls-files omega/examples | wc -l prints 24.
  - (b) pattern A 140 or less (the acceptance.sh:46 grep with ':!omega/src/capability.rs' ':!omega/tests' added: card 89's table and the kept omega/tests files, whose gates card 121 removes, 121:16); every kept example compiles against the one api.
  - (c) every example, config and TOML that docs/omega and docs/proxima-vs-x name for proxima-omega exists at HEAD: for each --example name on a -p proxima-omega command and each omega/examples/[A-Za-z0-9_./-]+ cite, git ls-files prints the path; the worker lists 0 missing; the 24 of ac (a) includes these survivors.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git ls-files omega/examples | wc -l
expected_count: 1 line, exactly 24
existing ir: omega/examples, kv_scoreboard.rs
shared lowering: none
unknown: understood
why_right: risk medium; added 1,560 is above 300 because each example is a real consumer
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
Slice S24 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 1,938 (25,137 at base 86351f7bc less the 23,199 card 131 removes)
- added: 1,560 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
- omega/ lines after this slice: 32,299 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 140 outside omega/src/capability.rs and omega/tests (card 121 owns both)

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S24-S25 examples and benches.** 55 examples (25,137; the 56th, record_attn_goldens.rs, goes in S14) to 24, one per row, about 65 lines (ladders and probes become `kv_scoreboard` rows or cell timings, listed in a ledger; pattern A -311, 140); benches 1,713 to one scoreboard bench (pattern A -97, 43). Added 1,560 and 600, above 300 because each example is a real consumer of the one api. Validate: `git ls-files omega/examples | wc -l` expects 24; `git ls-files omega/benches | wc -l` expects 1.
