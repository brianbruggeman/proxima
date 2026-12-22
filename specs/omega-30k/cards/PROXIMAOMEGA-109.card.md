---
slotid: pending
crumb: ragd.tickets.proximaomega.109
id: PROXIMAOMEGA-109
kind: task
title: the 77 parity test files are deleted once the ledger maps each to a row
goal: PROXIMAOMEGA-88 O1 (39,293 lines leave)
criteria: O1, O3
requires: PROXIMAOMEGA-98, PROXIMAOMEGA-101, PROXIMAOMEGA-104, PROXIMAOMEGA-106, PROXIMAOMEGA-107, PROXIMAOMEGA-108, PROXIMAOMEGA-118
artifacts:
  - delete the 77 *parity* files under omega/tests (39,293 lines; cuda 9,937, wgpu 1,412)
  - specs/omega-30k/parity-ledger.tsv shows every file has a row first
  - .config/nextest.toml:41 (packed_row_multi_row_index32_ab), :49 (selection_fold_parity), :93 (onnx_door_bge), :98 (onnx_door_generic) filter overrides on proxima-omega binaries; the :49 selection_fold_parity override is removed in this card's deleting commit; the other three are removed by card 110
ac:
  - (a) git ls-files omega/tests | grep -c parity prints 0 (base 77).
  - (b0) in the same commit, every omega/tests file this card deletes is removed from the omega_fixture_sets block of scripts/feature-target-gate.sh:462-465 (packed_row_codecs_msl_identity, packed_row_blocked_s1_byte_identity, q4k_rendered_matvec_parity, q56k_rendered_matvec_parity, q6k_multi_row_rendered_parity, block_codec_render_parity, level_codec_tiled_gemm_parity, bf16_projection_ouro_q_proj, expert_grouped_gemm_stacked_parity; card 125 verifies the whole gate), so no land is blocked by a fixture row naming a deleted file: git grep -nE for the deleted names -- scripts/feature-target-gate.sh exits 1.
  - (b) capability lines unchanged on both hosts; pattern A 689 or less (the acceptance.sh:46 grep with ':!omega/src/capability.rs' ':!omega/tests/capability.rs' added: card 89's two files, whose gates card 121 removes, 121:16).
  - (w) R14 doc and comment cites: git grep -nE 'omega/(src|tests|examples|benches)/[A-Za-z0-9_./-]+' -- . ':!omega' ':!specs/omega-30k' ':!docs/omega' ':!docs/proxima-vs-x' names no file this card deleted or moved (every such cite in ai_docs/*.jsonl, proxima-tensor/docs/discipline.md, docs/model-interop, code doc comments, scripts and tools READMEs is repointed to the tip path or written as <path>@86351f7bc in the same commit, line for line, so O2 nets zero); the worker lists the deleted or moved paths and runs git grep -nF on each, exit 1.
  - (n) git grep -nE 'selection_fold_parity' -- .config/nextest.toml exits 1 (base :49) in the deleting commit.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git ls-files omega/tests | grep -c parity
expected_count: 1 line, exactly 0
existing ir: specs/omega-30k/parity-ledger.tsv
shared lowering: none
unknown: understood
why_right: risk medium because these files were an oracle; the ledger row per file is the guard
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
Slice S21 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 39,293 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 0 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
- omega/ lines after this slice: 121,196 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 689 outside the capability.rs pair (card 121 removes its gates)

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S21-S23 delete tests.** S21: the 77 `*parity*` files (39,293; cuda 9,937, wgpu 1,412) after `parity-ledger.tsv` shows every file has a row (pattern A -368, 689). S22: other `omega/tests/*.rs` 30,789 less 1,236 retained (e.g. `training_api.rs`, `alloc_count` files folded into cells; `backend_last_counts.rs` 464 is deleted here with its ledger row because it reads source paths and counts that the fold slices move, `backend_last_counts.rs:14,70-76,128-131,397-405`); `alloc-count` tests fold into a `Counters` assertion (SPEC section 4); pattern A -238 (451). S23: fixtures 35,865 (`msl_layout`, `attn_split_decode`, `index32`, `packed_row_codecs`, `tiled_gemm_kernels`, `int8_emit`, `coreml-lane` 9,639, ...) and the 1 loose file (`rope.toml`, 2 lines); retained 100. Validate: `git ls-files omega/tests | grep -c parity` expects 0 after S21 (77 at base); `git ls-files omega/tests | grep -cE '\.(msl|proto)$'` expects 0 after S23; capability lines unchanged.
