---
slotid: pending
crumb: ragd.tickets.proximaomega.119
id: PROXIMAOMEGA-119
kind: task
title: every struct-literal field a consumer writes into an omega struct becomes a Request or Config field or a SPEC row
goal: PROXIMAOMEGA-88 D16 (SPEC.md:275) and O2
criteria: O2, O3, O4
requires: PROXIMAOMEGA-89, PROXIMAOMEGA-91, PROXIMAOMEGA-92
artifacts:
  - specs/omega-30k/struct-fields.tsv (new)
  - Request and Config gain the fields the tsv names (beyond the positional planner arguments card 91 covers)
  - scan.sh struct-literal pass output consumed by this card (card 89 only adds the scan, card 89:14)
ac:
  - (a) specs/omega-30k/struct-fields.tsv (new): one row per (omega struct, field) the card 89 struct-literal scan reports, with the Request field, Config field or capability row that carries it; rows count equals the scan's output line count. (a2) the struct-literal scan is a scan.sh rule tracked separately from the frozen five scans (SPEC.md:275): the five-scan tally printed by scan.sh without --struct-literals is identical before and after the mode exists.
  - (b) the struct-literal pass joined to struct-fields.tsv: sh specs/omega-30k/scan.sh --struct-literals "$TMPDIR/struct-literals-119.txt" | tail -1 prints UNMAPPED=0 (the card 89 mode, which never touches the five frozen scans), and awk -F'\t' 'NR==FNR {key[$1 FS $2]; next} !(($1 FS $2) in key)' specs/omega-30k/struct-fields.tsv "$TMPDIR/struct-literals-119.txt" | wc -l prints 0 (every struct and field the pass reports has a row in struct-fields.tsv; columns struct, field are the first two tab-separated fields of both files, card 89), and wc -l < "$TMPDIR/struct-literals-119.txt" equals wc -l < specs/omega-30k/struct-fields.tsv, N >= 1.
  - (c) has_output_placements and fuse_cached_attention are rows in the tsv.
  - (d) every field marked Request or Config exists on that type in omega/src (git grep finds it).
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0 (consumer rewrites replace lines one for one).
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: sh specs/omega-30k/scan.sh --struct-literals "$TMPDIR/struct-literals-119.txt" | tail -1; awk -F'\t' 'NR==FNR {key[$1 FS $2]; next} !(($1 FS $2) in key)' specs/omega-30k/struct-fields.tsv "$TMPDIR/struct-literals-119.txt" | wc -l; wc -l < "$TMPDIR/struct-literals-119.txt"; wc -l < specs/omega-30k/struct-fields.tsv
expected_count: 4 lines, in order: `UNMAPPED=0`; `0` (struct-literal lines with no struct-fields.tsv row); N, the struct-literal pass's output line count recorded in the card at land (N >= 1; zero is red); and the same N for struct-fields.tsv. The default five-scan mode prints UNMAPPED=0 at base and proves nothing for this card
existing ir: specs/omega-30k/scan.sh struct-literal pass (card 89); card 91 Request/Config; card 92 RunIn
shared lowering: none touched; plan-time and call-site only
unknown: understood
why_right: risk medium; plan-time only; the struct-literal scan found fields no planner-argument pass can see, and each one is a consumer-visible knob that must survive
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

**Gap closed.** D16 (SPEC.md:275) requires each field a consumer writes into an omega struct to be a Request or Config field or a row. Card 89 adds the scan, card 91 covers only positional planner arguments; this card takes the scan output and resolves every line. Rows: C7, C10, C15 as the scan dictates. Perf: none.
