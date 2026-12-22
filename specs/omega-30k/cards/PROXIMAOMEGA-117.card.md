---
slotid: pending
crumb: ragd.tickets.proximaomega.117
id: PROXIMAOMEGA-117
kind: task
title: the 18 metal-* features become Config or Executes values with degenerate defaults, each with a cell
goal: PROXIMAOMEGA-88 O4 (variants as degenerate config cases; SPEC.md:122) and O3 row C10
criteria: O3, O4
requires: PROXIMAOMEGA-104, PROXIMAOMEGA-91
artifacts:
  - omega/Cargo.toml features: metal-attn-split-decode, metal-attn-split-rows, metal-attn-variants, metal-core, metal-tiled-gemm, metal-q4k-mask-fma, metal-buffer-pool, metal-plan-stable-buffers, metal-q4_0-grouped, metal-packed-row-nsg2, metal-gathered-packed-row, metal-grouped-gemm, metal-output-placement, metal-q4_0-native, metal-algebra-monomorph, metal-reduction-literal, metal-horizontal-merge, metal-moe-mul-mat-id (cargo deletion itself stays card 115)
  - specs/omega-30k/metal-features.tsv (new), 18 rows
  - omega/tests/capability.rs: per-value assertions for each non-deleted feature value, default and non-default, inside the existing C10/C12 cells (no new cells; cells = rows x targets, SPEC.md:52; as card 127 ac (b))
  - the 1,134 feature = "metal- lines rewritten or deleted with their gated code
  - scripts/sealed-pass.sh:229-235 (example q4k_matvec_nsg_probe with feature metal-packed-row-nsg2) repointed to the retained example and the Config value of this card, or the step deleted with the cell id that covers it (absorbed from the dropped card 128; counted one for one in O2)
ac:
  - (a) a table specs/omega-30k/metal-features.tsv with 18 rows (feature, Cargo.toml line, Config or Executes field or deleted, default, capability cell that shows nothing is lost); the 18 are the metal-* features at omega/Cargo.toml:32-451 at 86351f7bc.
  - (b) git grep -cE 'feature = "metal-' -- 'omega/*.rs' exits 1 (base 1,134 lines: msl 739, metal 191, tests 87, examples 60, lowering.rs 23, benches 10, backend.rs 6, route_compaction 4, lib.rs 4).
  - (c) every row marked deleted names the cell (row C10 or C12 variant cell) that still passes, so deleting a variant outright cannot satisfy (b) alone; the tsv row count is 18 and no row has an empty cell column.
  - (d) capability lines as card 89 (Mac) unchanged: metal=20 passed=35.
  - (e) git grep -nE 'q4k_matvec_nsg_probe|metal-packed-row-nsg2' -- scripts .github exits 1, and sh -n scripts/sealed-pass.sh exits 0.
  - (w) R14 doc and comment cites: git grep -nE 'omega/(src|tests|examples|benches)/[A-Za-z0-9_./-]+' -- . ':!omega' ':!specs/omega-30k' ':!docs/omega' ':!docs/proxima-vs-x' names no file this card deleted or moved (every such cite in ai_docs/*.jsonl, proxima-tensor/docs/discipline.md, docs/model-interop, code doc comments, scripts and tools READMEs is repointed to the tip path or written as <path>@86351f7bc in the same commit, line for line, so O2 nets zero); the worker lists the deleted or moved paths and runs git grep -nF on each, exit 1.
  - (k) D5 (SPEC.md:264): the 7 non-metal- variant features (cached-attention-streaming, gated-delta-net-fusion, moe-stacked-experts, top-fraction-fusion, identity-copy-alias, twin-elementwise-fusion, kv-capacity-bucket) become Config or Executes fields with a degenerate default, or are deleted with a cell showing nothing is lost; git grep -nE "feature = \"(cached-attention-streaming|gated-delta-net-fusion|moe-stacked-experts|top-fraction-fusion|identity-copy-alias|twin-elementwise-fusion|kv-capacity-bucket)\"" -- omega/src exits 1; pass-through lines proxima-model-interop/Cargo.toml:202,226,235,248,288 map in card 127.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0 (consumer rewrites replace lines one for one).
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git grep -cE 'feature = "metal-' -- 'omega/*.rs'
expected_count: exit status 1 with no output (zero matches; base 1,134) and awk 'END{print NR}' specs/omega-30k/metal-features.tsv prints 18
existing ir: omega/Cargo.toml:32-451, msl/emit_knobs.rs:35,59,65 (cards 104 and 91 own packed_rows, packed_k_split, ReductionLiteral and the 7 non-metal variants; this card owns the other metal-* gates)
shared lowering: none touched; plan-time and call-site only
unknown: understood
why_right: risk high; 1,134 gated lines across msl, metal, tests, examples and benches; each feature gets a cell, so removal cannot silently lose a capability, and card 115 then only deletes the empty Cargo features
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
Added by the PROXIMAOMEGA-88 triage pass (card id continues the sequence after 116; not a TASKS.md slice number). Cut from SPEC.md rev 8 on disk (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8); SPEC rev 8 governs and is frozen (ruling R13), see TASKS.md Provenance. Trailer on every commit: Epic: PROXIMAOMEGA-88.

**Gap closed.** SPEC.md:122 says each of the 18 metal-* features becomes a Config or Executes value whose default makes the path degenerate. No earlier card named the 18, mapped each to a field, or carried a cell. Features: metal-attn-split-decode, metal-attn-split-rows, metal-attn-variants, metal-core, metal-tiled-gemm, metal-q4k-mask-fma, metal-buffer-pool, metal-plan-stable-buffers, metal-q4_0-grouped, metal-packed-row-nsg2, metal-gathered-packed-row, metal-grouped-gemm, metal-output-placement, metal-q4_0-native, metal-algebra-monomorph, metal-reduction-literal, metal-horizontal-merge, metal-moe-mul-mat-id. Same check as card 91 (cell shows nothing is lost) through C10, C12, C15. Rows: C10, C12, C15. Perf: gated kernel text must stay identical on defaults, so run the identity diff of card 104 and Mac core12 O5 rows after the last commit.
