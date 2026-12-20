---
slotid: 01a294d2-2610-70b2-a07e-559f40c49676
crumb: ragd.tickets.proximaomega.88
id: PROXIMAOMEGA-88
kind: epic
title: omega to ~30k lines - one api, one path for every hardware target, degenerate variants by config
stage: epic
status: open
children:
criteria: O1,O2,O3,O4,O5,O6
area_expert: omega-ir-expert
postmortem_expert: postmortem
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (branch card/proximaomega-88, locked; every child card reuses it and lands to main before the next starts)
base: 86351f7bc
acceptance_command: specs/omega-30k/acceptance.sh (written by the Cut tickets stage; prints one line per criterion)
expected_count: 6 criterion lines, each ok
goal: >- owner 2026-12-20: "I need proxima's omega piece of the code (it's like 300k lines ...) to ~30k without losing any features of the apis (though we can definitely reduce apis so they're consistent, salient, succinct and grokable to a human). I basically want 10% of the code base with the same functionality and better performance." / "I want a single api built out just like we did with the pipe on the async runtime side." / "omega should have a single path for all hardware targets that then gets optimized down and has variants that are degenerate based on conflaguration choices due to hardware, model, etc." / "please use the workflows that are in ragd ... every time we write, we need to _reuse_ ... gather -> write -> judge ... plan, breakdown, build workflows ... minimize code output." / "we keep spinning out new wt's and we don't reuse."
workflows: ragd dashboard.ragd.ai/ragd_desktop/data/workflows.toml - planning (Ask, Break down, Size, Cut tickets), then software per card; every write is reviewed-draft (Gather, Write, Judge)
size: xlarge
risk: high
unknown: partial
why_right: risk high because omega is the one front every model and backend runs through; unknown partial because the capability count N and the per-row perf base are measured by the planning cycle, not yet
---

| criterion | statement | measured by |
|---|---|---|
| O1 | lines tracked under omega/ fall from 310,656 (260,074 .rs + 50,582 other) at 86351f7bc to <= 31,500 | `git ls-files omega \| xargs cat \| wc -l` |
| O2 | Outside Omega, count all edits except the planning directory. Require a nonempty diff with additions <= deletions. | `git diff --numstat 86351f7bc HEAD -- . ':!omega' ':!specs/omega-30k'` |
| O3 | Exercise all 24 capabilities across the host matrix. Count listed HIP cells separately. | SPEC §6 host summaries with zero failures |
| O4 | One API with no forbidden branches. The reachable API must match surface-tip.txt. | SPEC §6 pattern counts zero, <= 200 items, <= 3 re-export statements, <= 8 public modules |
| O5 | Compare 48 distinct host/model/KV/prompt keys. Neither prefill nor decode time may regress. | O5-compare.sh and the SPEC §6 parity matrix |
| O6 | Consumers pass the feature gate and five build checks. Account for every base key and compile each rewrite. | SPEC §6 gate counts, check-rewrites.awk returns 729 0, zero unmapped tip entries |
