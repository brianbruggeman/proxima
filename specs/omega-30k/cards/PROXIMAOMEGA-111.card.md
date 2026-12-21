---
slotid: pending
crumb: ragd.tickets.proximaomega.111
id: PROXIMAOMEGA-111
kind: task
title: the test fixtures (msl, proto, other) are deleted
goal: PROXIMAOMEGA-88 O1 (35,767 lines leave)
criteria: O1
requires: PROXIMAOMEGA-110
artifacts:
  - omega/tests/fixtures 35,865 (msl_layout, attn_split_decode, index32, packed_row_codecs, tiled_gemm_kernels, int8_emit, coreml-lane 9,639, ...) to 100 retained (including omega/tests/fixtures/coreml-lane/mil_ops_probe.pbtxt, 78 lines, which the kept coreml c21 cell compiles to c21.mlpackage: TASKS.md:87, card 108 ac (a)), and the loose rope.toml (2 lines)
  - proxima-mil/src/wire.rs:8 and proxima-mil/src/writer/message.rs:5 name omega/tests/fixtures/coreml-lane/proto/coreml/ as the reference; both comments are repointed to omega/tests/fixtures/coreml-lane/proto/coreml@86351f7bc (comment-only edits, one for one)
ac:
  - (a) git ls-files omega/tests | grep -cE '\.(msl|proto)$' prints 0.
  - (b) capability lines unchanged.
  - (w) R14 doc and comment cites: git grep -nE 'omega/(src|tests|examples|benches)/[A-Za-z0-9_./-]+' -- . ':!omega' ':!specs/omega-30k' ':!docs/omega' ':!docs/proxima-vs-x' names no file this card deleted or moved (every such cite in ai_docs/*.jsonl, proxima-tensor/docs/discipline.md, docs/model-interop, code doc comments, scripts and tools READMEs is repointed to the tip path or written as <path>@86351f7bc in the same commit, line for line, so O2 nets zero); the worker lists the deleted or moved paths and runs git grep -nF on each, exit 1.
  - (v) git grep -nE 'fixtures/coreml-lane/proto' -- proxima-mil prints only lines ending in @86351f7bc or naming a file that exists at HEAD.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the after-line count under Lines, written into the card at land.
  - (y) O2: git diff --numstat 86351f7bc HEAD -- . ':!omega' ':!specs/omega-30k' | awk '{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git ls-files omega/tests | grep -cE '\.(msl|proto)$'
expected_count: 1 line, exactly 0
existing ir: omega/tests/fixtures
shared lowering: none
unknown: understood
why_right: risk low; fixtures are read only by the deleted tests except omega/tests/fixtures/coreml-lane/mil_ops_probe.pbtxt (78 lines, retained within the 100 lines because the kept coreml c21 cell builds from it), and the capability line proves nothing else read them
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
- removed: 35,767 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 0 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
- omega/ lines after this slice: 55,876 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 451 outside omega/src/capability.rs and omega/tests (card 121 owns both)

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S21-S23 delete tests.** S21: the 77 `*parity*` files (39,293; cuda 9,937, wgpu 1,412) after `parity-ledger.tsv` shows every file has a row (pattern A -368, 689). S22: other `omega/tests/*.rs` 30,789 less 1,236 retained (e.g. `training_api.rs`, `alloc_count` files folded into cells; `backend_last_counts.rs` 464 is deleted here with its ledger row because it reads source paths and counts that the fold slices move, `backend_last_counts.rs:14,70-76,128-131,397-405`); `alloc-count` tests fold into a `Counters` assertion (SPEC section 4); pattern A -238 (451). S23: fixtures 35,865 (`msl_layout`, `attn_split_decode`, `index32`, `packed_row_codecs`, `tiled_gemm_kernels`, `int8_emit`, `coreml-lane` 9,639, ...) and the 1 loose file (`rope.toml`, 2 lines); retained 100. Validate: `git ls-files omega/tests | grep -c parity` expects 0 after S21 (77 at base); `git ls-files omega/tests | grep -cE '\.(msl|proto)$'` expects 0 after S23; capability lines unchanged.
