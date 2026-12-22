---
slotid: pending
crumb: ragd.tickets.proximaomega.125
id: PROXIMAOMEGA-125
kind: task
title: every gate row outside the proxima-omega rows is mapped or retired and the whole gate exits 0
goal: PROXIMAOMEGA-88 O6 (gate rows all ok, exit status 0) and O2 (doc cites rewritten one for one)
criteria: O2, O6
requires: PROXIMAOMEGA-100, PROXIMAOMEGA-104, PROXIMAOMEGA-109, PROXIMAOMEGA-110, PROXIMAOMEGA-111, PROXIMAOMEGA-112, PROXIMAOMEGA-115, PROXIMAOMEGA-117, PROXIMAOMEGA-124
artifacts:
  - proxima-numeric:@testrun:doc_citations (scripts/feature-target-gate.sh:123): the 337 omega/...rs cites in 22 files under docs/omega and docs/proxima-vs-x (proxima-numeric/tests/doc_citations.rs:483-489) are rewritten one for one to the tip file:line, or the cite is dropped with its sentence; specs/omega-30k/doc-cite-rewrites.tsv (new) holds one row per cite: old, new or dropped
  - proxima-numeric:@testrun:source_rules_scan (:122): the two pinned paths omega/src/metal/execute_and_hazards.rs and omega/src/msl/cached_attention_render.rs (proxima-numeric/tests/source_rules_scan.rs:26-27,272) are repointed to the tip files that hold that code, or the pin is removed with a written reason in the card
  - omega fixture-test block (scripts/feature-target-gate.sh:462-465): the 9 omega test targets under features metal and metal,metal-grouped-gemm are each mapped to a retained test and tip features, or deleted with the ledger row that covers them; the block is rewritten to the tip feature names from card 115
  - specs/omega-30k/O6-gate.txt (regenerated, card 115 wrote the first copy before the folds broke the doc_citations and source_rules_scan rows) and specs/omega-30k/O6-gate-all.txt (new), from one gate run after this card's repairs: scripts/feature-target-gate.sh 86351f7bc > specs/omega-30k/O6-gate.txt 2>&1; echo "exit=$?" > specs/omega-30k/O6-exit.txt; { cat specs/omega-30k/O6-gate.txt; cat specs/omega-30k/O6-exit.txt; } > specs/omega-30k/O6-gate-all.txt (O6-exit.txt is deleted afterwards). acceptance.sh reads the verdict line `feature-target-gate: ok (` and the row failures from O6-gate.txt (acceptance.sh:82-85) and FAILED and `exit=0` from O6-gate-all.txt (:86-87), so both must come from the repaired run, never from card 115's earlier log
  - repo-wide R14 cite sweep: every omega/(src|tests|examples|benches)/... cite outside omega/ and specs/omega-30k (2,367 lines in 267 files at base: proxima-tensor/specs 926 and docs/bench-campaigns 774 historical; ai_docs/*.jsonl 59 lines in 7 files; proxima-tensor/docs/discipline.md 402; docs/model-interop 15; code doc comments such as proxima-tensor/src/bind/activation_quantize.rs:644-645, bind/tests.rs:634,8644,8661, proxima-model-interop/benches/gemma4_forward_decomposition.rs:13,20,65, src/generate/residency_caches.rs:884, tests/gemma4_tiled_gemm_defaults_full_logit_vector_diff.rs:17,22,29, scripts/llama_reference/README.md:85, tools/torch-arm/benches/torch_jobs.rs:314) is rewritten one for one to a tip path or to <path>@86351f7bc (historical specs and bench campaigns take the @86351f7bc form), logged in specs/omega-30k/repo-cite-rewrites.tsv (new: file, line, old, new); plus the 21 comment-only consumer omega:: item lines outside the card 120 and 124 regexes (card 124 ac (c) and scan.sh s1 skip comment lines), rewritten to tip item paths
ac:
  - (a) the repaired run regenerates specs/omega-30k/O6-gate.txt: grep -c '^feature-target-gate: ok (' on it prints 1 and grep -c '^== .* \.\.\. FAIL' on it prints 0; and on O6-gate-all.txt: grep -cE '^== .* \.\.\. (FAILED|failed)' specs/omega-30k/O6-gate-all.txt prints 0 and grep -c '^exit=0$' specs/omega-30k/O6-gate-all.txt prints 1; the count of rows run is written here and is greater than 14 (every row, not only the proxima-omega rows).
  - (b) git grep -nE 'omega/(src|tests|examples|benches)/[A-Za-z0-9_/]+\.rs' -- docs/omega docs/proxima-vs-x | wc -l equals the count of non-dropped rows in doc-cite-rewrites.tsv, and every cited path exists: the worker lists 0 missing.
  - (c) git grep -nE 'execute_and_hazards|cached_attention_render' -- proxima-numeric/tests prints 0 lines.
  - (d) repo-wide: git grep -noE 'omega/(src|tests|examples|benches)/[A-Za-z0-9_./-]+' -- . ':!omega' ':!specs/omega-30k' | awk -F: '{p=$3; sub(/[.,;:)`]+$/,"",p); print p}' | sort -u, then for each path, git cat-file -e HEAD:<path> exits 0 or the cite line ends in @86351f7bc; the worker lists 0 failures and the row count of repo-cite-rewrites.tsv equals the base 2,367 less dropped lines. (e) git grep -nE 'omega::[A-Za-z_]+' -- . ':!omega' ':!specs/omega-30k' | grep -E ':[0-9]+:[[:space:]]*(//|///|//!|*)' lists no item path absent from surface-tip.txt (comment-only consumer lines, base 21).
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: grep -c '^exit=0$' specs/omega-30k/O6-gate-all.txt
expected_count: 1 (exit status 0 of the whole gate), with 0 FAILED rows from ac (a); N==0 rows run is red
existing ir: scripts/feature-target-gate.sh:122-123,340,462-465,483,490; proxima-numeric/tests/doc_citations.rs:483-489; proxima-numeric/tests/source_rules_scan.rs:26-27,272
shared lowering: none touched
unknown: partial (the 337 and 22 are triage counts, recount before editing)
why_right: risk high; a @testrun row runs whenever any crate is selected (:340), so folds that delete cited or pinned files turn the gate red even when every proxima-omega row is ok; card 115 ac (a) and acceptance.sh count only the proxima-omega rows
epic: PROXIMAOMEGA-88
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (shared epic worktree)
stage: todo
status: open
area_expert: omega-ir-expert
postmortem_expert: postmortem
size: medium
risk: high
bound_minutes: 20
worker_tier: sonnet
base: the sha of the previous card landed on main; its omega/ line count is written here before dispatch
---
Added by the PROXIMAOMEGA-88 triage pass 3 (ids continue sequentially after 124; not a TASKS.md slice). Trailer on every commit: Epic: PROXIMAOMEGA-88. Source revision: SPEC.md rev 8 (blob 7d2fec9d1152ff10452119fc75faa87a979a92b8), which governs and is frozen (ruling R13); this card cites no decision absent from it.

**Gap closed.** O6 gate rows outside the proxima-omega rows. Any fold card (100, 104, 109, 110, 115, 117) whose land turns doc_citations, source_rules_scan or a fixture block red lists the row here instead of loosening it; the gate guard stays. Card 116 reads O6-gate-all.txt in acceptance.sh (O6 needs ok on the 14 rows and exit=0 here).
