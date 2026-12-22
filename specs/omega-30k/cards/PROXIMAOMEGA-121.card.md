---
slotid: pending
crumb: ragd.tickets.proximaomega.121
id: PROXIMAOMEGA-121
kind: task
title: O4 pattern C, the cfg!/cfg_attr count and the backend gates in omega/tests and the capability table are driven to zero
goal: PROXIMAOMEGA-88 O4 (pattern C base 2; cfg!/cfg_attr supplemental base 97; the backend gates in omega/tests and omega/src/capability.rs, pattern A there 0)
criteria: O4
requires: PROXIMAOMEGA-113, PROXIMAOMEGA-128, PROXIMAOMEGA-117
artifacts:
  - the 2 pattern C lines and 97 cfg!/cfg_attr lines rewritten into leaf-level gating or Config values, and the pattern A lines of omega/tests and omega/src/capability.rs (ac (c)) removed
  - the two incidental model matches TASKS.md assigns to S26 (TASKS.md:99, 118)
ac:
  - (a) pattern C hits omega/examples/q8_0_flat_gate.rs:255 and omega/tests/format_matrix.rs:45 resolved (the fixtures are deleted or rewritten) and the pattern C count of SPEC section 6 prints 0.
  - (b) git grep -hE 'cfg!\(|cfg_attr\(' -- 'omega/*.rs' ':!omega/src/leaf' ':!omega/src/ffi' ':!omega/build.rs' (the acceptance.sh:53 exclusions, SPEC.md:173,176) | grep -vxF '#![cfg_attr(not(feature = "std"), no_std)]' | wc -l (the no_std attribute dropped by content, as acceptance.sh:55 does) prints 0 (base 97: msl 66, tests 15, backend.rs 9, route_compaction 3, identity 2, cuda_driver 1, examples 1).
  - (c) the cfg-macro, C and proxima_cfg counts are 0 over omega/*.rs, and pattern A over omega/tests and omega/src/capability.rs prints 0; pattern A in omega/src/lib.rs closes at card 114 (114:11) and pattern B at card 115. The counts scan omega/*.rs (acceptance.sh:46), so they include omega/tests, which this card makes clean per SPEC.md:160 "never a cfg-gated test function, so O4 holds with no backend name in `omega/tests`", SPEC.md:180 "Cells open leaves through `Config::targets()`, so `omega/tests` holds no backend name and no `Target::`" and SPEC.md:116 "Outside `omega/src/leaf`, `omega/src/ffi` and `omega/build.rs` the tip holds no feature `cfg` except the four tier gates (`std`, `instrument`, `train`, `alloc`) and `cfg(test)`": omega/src/capability.rs compiled_in (card 89's cfg! lines) and omega/tests/capability.rs take their labels from Config::targets() (card 91) with no per-label cfg gate, no `feature = "cpu"` header and no Engine::, GpuDriver:: or Target:: form; omega/tests/support/shared_path.rs:17,52-68 (its Target struct over Engine and GpuDriver and the cfg(feature = "metal") METAL const) becomes a Config::targets() entry that the C1 and C21 cells pass; omega/tests/training_api.rs:11 keeps only `feature = "train"`; omega/tests/support/mod.rs (capability.rs mounts it) loses its `feature = "metal-attn-variants"` gate at :354 to card 117, which this card requires; git grep -hE with the acceptance.sh:46 alternation over omega/tests and omega/src/capability.rs prints 0 lines and the capability line is unchanged on both hosts.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0 (consumer rewrites replace lines one for one).
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git grep -hE 'cfg!\(|cfg_attr\(' -- 'omega/*.rs' ':!omega/src/leaf' ':!omega/src/ffi' ':!omega/build.rs' | grep -vxF '#![cfg_attr(not(feature = "std"), no_std)]' | wc -l
expected_count: 0 (base 97); the pattern C count (ac (a), base 2) and the acceptance.sh:46 pattern A grep over omega/tests and omega/src/capability.rs (ac (c)) are checked on their own ac lines, each printing 0
existing ir: SPEC section 6 O4 counts; omega/src/lib.rs:43; card 114 (S26) which TASKS.md:99,118 credits but gives no artifact for this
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

**Gap closed.** TASKS.md:99 and :118 assign pattern C and cfg!/cfg_attr to S26 (card 114), which has no artifact for either, and card 116 requires both to be 0 while writing only rewrite-table.tsv and paths-tip.txt. This card owns both counts. Perf: none.
