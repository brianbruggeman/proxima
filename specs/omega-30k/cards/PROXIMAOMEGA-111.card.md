---
slotid: pending
crumb: ragd.tickets.proximaomega.111
id: PROXIMAOMEGA-111
kind: task
title: the test fixtures (msl, proto, other) are deleted
goal: PROXIMAOMEGA-88 O1 (35,767 lines leave)
criteria: O1
requires: PROXIMAOMEGA-110, PROXIMAOMEGA-133 (it deletes msl_layout, attn_split_decode, index32, tiled_gemm_kernels, top_fraction_select and two scaled_e3m2 files first, 16,793 lines)
artifacts:
  - omega/tests/fixtures 35,865 (msl_layout, attn_split_decode, index32, packed_row_codecs, tiled_gemm_kernels, int8_emit, coreml-lane 9,639, ...) to 100 retained (SPEC.md:139 estimate; the slice's measured retained count replaces it), and the loose rope.toml (2 lines). The coreml-lane probe pair: nothing outside the fixtures reads mil_ops_probe.pbtxt (78 lines; `git grep -c pbtxt 86351f7bc -- omega ':!omega/tests/fixtures'` exits 1), so it goes; mil_ops_probe.txt (65 lines) goes too if `git grep -c mil_ops_probe -- omega ':!omega/tests/fixtures'` exits 1 at this card's base (card 110 moved or deleted its one reader, omega/tests/mil_census.rs, 110:32), and otherwise stays within the retained count. The C21 cell reads neither: it builds its package from the lowered mlp (mlp_mil_package in omega/tests/capability.rs)
  - proxima-mil/src/wire.rs:8 and proxima-mil/src/writer/message.rs:5 name omega/tests/fixtures/coreml-lane/proto/coreml/ as the reference; both comments are repointed to omega/tests/fixtures/coreml-lane/proto/coreml@86351f7bc (comment-only edits, one for one)
ac:
  - (a) git ls-files omega/tests | grep -cE '\.(msl|proto)$' prints 0.
  - (b) capability lines unchanged.
  - (w) R14 doc and comment cites: git grep -nE 'omega/(src|tests|examples|benches)/[A-Za-z0-9_./-]+' -- . ':!omega' ':!specs/omega-30k' ':!docs/omega' ':!docs/proxima-vs-x' names no file this card deleted or moved (every such cite in ai_docs/*.jsonl, proxima-tensor/docs/discipline.md, docs/model-interop, code doc comments, scripts and tools READMEs is repointed to the tip path or written as <path>@86351f7bc in the same commit, line for line, so O2 nets zero); the worker lists the deleted or moved paths and runs git grep -nF on each, exit 1.
  - (v) git grep -nE 'fixtures/coreml-lane/proto' -- proxima-mil prints only lines ending in @86351f7bc or naming a file that exists at HEAD.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git ls-files omega/tests | grep -cE '\.(msl|proto)$'
expected_count: 1 line, exactly 0
existing ir: omega/tests/fixtures
shared lowering: none
unknown: understood
why_right: risk low; fixtures are read only by the deleted tests (the coreml-lane probe pair as the artifacts line states, gated on its reader's fate in card 110), and the capability line proves nothing else read them
epic: PROXIMAOMEGA-88
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (shared epic worktree)
stage: todo
status: open
area_expert: omega-ir-expert
postmortem_expert: postmortem
size: xsmall
risk: low
bound_minutes: 20
worker_tier: sonnet
base: the sha of the previous card landed on main; its omega/ line count is written here before dispatch
---
Slice S23 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 16,515 (35,767 at base 86351f7bc less the 2,459 int8_emit lines card 131 removes and the 16,793 card 133 removes)
- added: 0 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
- omega/ lines after this slice: 55,876 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 451 outside omega/src/capability.rs and omega/tests (card 121 owns both)

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S21-S23 delete tests.** S21: the 77 `*parity*` files (39,293; cuda 9,937, wgpu 1,412) after `parity-ledger.tsv` shows every file has a row (pattern A -368, 689). S22: other `omega/tests/*.rs` 30,789 less 1,236 retained (e.g. `training_api.rs`, `alloc_count` files folded into cells; `backend_last_counts.rs` 464 is deleted here with its ledger row because it reads source paths and counts that the fold slices move, `backend_last_counts.rs:14,70-76,128-131,397-405`); `alloc-count` tests fold into a `Counters` assertion (SPEC section 4); pattern A -238 (451). S23: fixtures 35,865 (`msl_layout`, `attn_split_decode`, `index32`, `packed_row_codecs`, `tiled_gemm_kernels`, `int8_emit`, `coreml-lane` 9,639, ...) and the 1 loose file (`rope.toml`, 2 lines); retained 100. Validate: `git ls-files omega/tests | grep -c parity` expects 0 after S21 (77 at base); `git ls-files omega/tests | grep -cE '\.(msl|proto)$'` expects 0 after S23; capability lines unchanged.
