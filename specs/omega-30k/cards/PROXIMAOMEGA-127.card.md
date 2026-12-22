---
slotid: pending
crumb: ragd.tickets.proximaomega.127
id: PROXIMAOMEGA-127
kind: task
title: every consumer feature that forwards to an omega feature maps to a Config or Request value and a cell that reports it
goal: PROXIMAOMEGA-88 O4 rows C4 and C10, D5 consumer pass-through, SPEC.md:122 variants are Config values
criteria: O2, O4, O6
requires: PROXIMAOMEGA-91, PROXIMAOMEGA-117, PROXIMAOMEGA-120
artifacts:
  - specs/omega-30k/consumer-features.tsv (new): one row per feature in proxima-model-interop/Cargo.toml and tools/proxima-cli/Cargo.toml that forwards to omega (24 distinct names at base; 14 metal-* plus cached-attention-streaming, gated-delta-net-fusion, moe-stacked-experts, identity-copy-alias, kv-capacity-bucket have no tip feature): consumer feature, Config or Request field and value it must set, cell id that reports it, or decision delete with the reason
  - the 434 consumer cfg(feature = ...) lines in 44 files of proxima-model-interop, examples and tools (metal-output-placement 336, metal-attn-variants 65 at triage) are rewritten one for one: each gate becomes a Config or Request value set by the consumer, or the line is deleted with its feature when the tsv says delete
  - the Cargo.toml forward lines are deleted or renamed per the tsv; no forward is dropped without a tsv row
ac:
  - (a) tsv row count equals the distinct forwarded names at base (24, recounted by the worker and written here); every row names a cell or a delete reason.
  - (b) for every non-delete row the named cell runs the value off and on in one process and asserts a differing Counters value or output hash, so turning the value on cannot silently select the default path; the worker lists the cell ids and the two observed values per row here.
  - (c) git grep -nE 'cfg\(.*feature *= *"(metal-[a-z0-9-]+|cached-attention-streaming|gated-delta-net-fusion|moe-stacked-experts|identity-copy-alias|kv-capacity-bucket)"' -- proxima-model-interop examples tools | wc -l prints 0.
  - (d) the forwards-resolve command of card 115 prints 0 and no tsv row has a consumer feature that still forwards to a name absent from omega/Cargo.toml.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git grep -nE 'cfg\(.*feature *= *"(metal-[a-z0-9-]+|cached-attention-streaming|gated-delta-net-fusion|moe-stacked-experts|identity-copy-alias|kv-capacity-bucket)"' -- proxima-model-interop examples tools | wc -l
expected_count: 0 (base 434 lines in 44 files at triage, recounted by the worker)
existing ir: proxima-model-interop/Cargo.toml:165,205-295; omega/src/config.rs
shared lowering: none touched
unknown: partial (434 and 24 are triage counts)
why_right: risk high; card 115 renames forwards to tip features that do not exist for 19 of the 24 names, and its resolve check passes when a forward is deleted, so a consumer feature could be turned on and select the default path with nothing reporting it
epic: PROXIMAOMEGA-88
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (shared epic worktree)
stage: todo
status: open
area_expert: omega-ir-expert
postmortem_expert: postmortem
size: large
risk: high
bound_minutes: 20
worker_tier: sonnet
base: the sha of the previous card landed on main; its omega/ line count is written here before dispatch
---
Added by the PROXIMAOMEGA-88 triage pass 3 (ids continue sequentially after 124; not a TASKS.md slice). Trailer on every commit: Epic: PROXIMAOMEGA-88. Source revision: SPEC.md rev 8 (blob 7d2fec9d1152ff10452119fc75faa87a979a92b8), which governs and is frozen (ruling R13); this card cites no decision absent from it.

**Gap closed.** D5 consumer pass-through and SPEC.md:122. Must land before card 115 and before card 114.
