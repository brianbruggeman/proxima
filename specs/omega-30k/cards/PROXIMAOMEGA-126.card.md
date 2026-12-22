---
slotid: pending
crumb: ragd.tickets.proximaomega.126
id: PROXIMAOMEGA-126
kind: task
title: consumer targets that name omega files by path are repointed to retained tip files
goal: PROXIMAOMEGA-88 O6 (proxima-model-interop --all-targets compiles) and O2
criteria: O2, O6
requires: PROXIMAOMEGA-94, PROXIMAOMEGA-102
artifacts:
  - proxima-model-interop/examples/norm_variant_ab.rs:62 and proxima-model-interop/tests/gemma4_cuda_emit_reuse.rs:24: #[path = "../../omega/tests/fixture_format/mod.rs"] stays valid because omega/tests/fixture_format/mod.rs (23 lines) is one of the 1,700 lines card 110 retains; card 110 now requires this card and keeps the file
  - proxima-model-interop/tests/float_layout_parity/main.rs:273: include_str!("../../../omega/src/msl/layout_render.rs") is repointed (one line, same count) to the tip file that holds the float-layout render code (omega/src/render/...) and the e4m3 occurrence assertion at :275-277 is re-measured against it
  - specs/omega-30k/path-refs.tsv (new): one row per consumer line naming an omega/ path via #[path], include_str!, include_bytes! or include!, with the tip target
ac:
  - (a) git grep -nE '(#\[path *= *"|include(_str|_bytes)?! *\( *")[^"]*omega/' -- . ':!omega' ':!specs' | wc -l equals the row count of path-refs.tsv (3 at base 86351f7bc), and every target path in path-refs.tsv exists: for file in $(cut -f2 path-refs.tsv); do test -f $file || echo missing; done prints nothing.
  - (b) git grep -nE 'omega/src/msl' -- proxima-model-interop examples tools prints 0 lines once cards 103 and 104 land.
  - (c) cargo check -p proxima-model-interop --all-targets with the gate's feature sets (scripts/feature-target-gate.sh:422-429) prints Finished for each, run by the worker.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git grep -nE 'omega/src/msl' -- proxima-model-interop examples tools
expected_count: exit status 1 with no output (base 1 line, proxima-model-interop/tests/float_layout_parity/main.rs:273)
existing ir: omega/tests/fixture_format/mod.rs:1-23; omega/src/msl/layout_render.rs
shared lowering: none touched
unknown: understood
why_right: risk medium; scan.sh and cards 120 and 124 match only omega:: paths, so three targets fail to compile once cards 103, 104 and 110 delete the files they read by path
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
Added by the PROXIMAOMEGA-88 triage pass 3 (ids continue sequentially after 124; not a TASKS.md slice). Trailer on every commit: Epic: PROXIMAOMEGA-88. Source revision: SPEC.md rev 8 (blob 7d2fec9d1152ff10452119fc75faa87a979a92b8), which governs and is frozen (ruling R13); this card cites no decision absent from it.

**Gap closed.** O6 consumer references into omega by file path. Dispatch before card 103.
