---
slotid: pending
crumb: ragd.tickets.proximaomega.110
id: PROXIMAOMEGA-110
kind: task
title: the other omega test files are deleted except 1,236 retained lines, alloc-count folded into a Counters assertion
goal: PROXIMAOMEGA-88 O1 (29,553 lines leave)
criteria: O1, O3
requires: PROXIMAOMEGA-109, PROXIMAOMEGA-126
artifacts:
  - omega/tests/*.rs other than parity (30,789) less 1,236 retained (training_api.rs, ...); backend_last_counts.rs (464) deleted with its ledger row
  - alloc-count tests fold into a Counters assertion (SPEC section 4)
  - scripts/omega-train-gate.sh:71 (--test training_api, kept) and :100 (doc test on src/train.rs, path re-measured at the tip) repointed in the commit that moves them (absorbed from the dropped card 128; edits counted one for one in O2)
  - .config/nextest.toml:41,93,98 overrides on packed_row_multi_row_index32_ab, onnx_door_bge, onnx_door_generic removed in the commit that deletes those omega/tests files; any other override naming a proxima-omega test binary not kept (training_api, fixture_format) is removed too
  - omega/tests/capability.rs cell c17_alloc_counts (a Counters allocation assertion, SPEC.md:122 and D2 SPEC.md:261) carries the three allocation checks of omega/tests/attn_single_row_alloc_count.rs (89 lines; asserts :61,77,81), named_placement_alloc_count.rs (77; :72) and plan_pipeline_alloc_count.rs (532; :118,219), each bound copied from the deleted assert; written and green before those three files are deleted
ac:
  - (a) capability lines unchanged on both hosts.
  - (b0) in the same commit, every omega/tests file this card deletes is removed from the omega_fixture_sets block of scripts/feature-target-gate.sh:462-465 (the 9 names are listed in card 109 ac (b0); card 125 verifies the whole gate): git grep -nE for the deleted names -- scripts/feature-target-gate.sh exits 1.
  - (b) pattern A 451 or less.
  - (c) git grep -nE 'training_api|src/train' -- scripts .github names only files that exist at HEAD (ls each), and sh -n scripts/omega-train-gate.sh exits 0.
  - (w) R14 doc and comment cites: git grep -nE 'omega/(src|tests|examples|benches)/[A-Za-z0-9_./-]+' -- . ':!omega' ':!specs/omega-30k' ':!docs/omega' ':!docs/proxima-vs-x' names no file this card deleted or moved (every such cite in ai_docs/*.jsonl, proxima-tensor/docs/discipline.md, docs/model-interop, code doc comments, scripts and tools READMEs is repointed to the tip path or written as <path>@86351f7bc in the same commit, line for line, so O2 nets zero); the worker lists the deleted or moved paths and runs git grep -nF on each, exit 1.
  - (n) git grep -nE 'packed_row_multi_row_index32_ab|selection_fold_parity|onnx_door_bge|onnx_door_generic' -- .config/nextest.toml exits 1, and every binary or test name in a .config/nextest.toml override that targets proxima-omega resolves to a file in git ls-files omega/tests (the worker lists each and ls's it).
  - (m) git ls-files omega/tests | grep -c alloc_count prints 0 and git grep -c 'c17_alloc_counts' -- omega/tests prints at least 1; the capability line counts the cell (cells-mac.txt passed=35 includes it). Falsifiable: with the cell's allocation bound lowered by one the cell run prints failed=1 (worker pastes that SUMMARY line into the card, then restores the bound); at the copied bound it is green. Card 115 maps feature-target-gate.sh:102 (alloc-count) to instrument only after this ac holds.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the after-line count under Lines, written into the card at land.
  - (y) O2: git diff --numstat 86351f7bc HEAD -- . ':!omega' ':!specs/omega-30k' | awk '{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: OMEGA_CELLS_OUT=specs/omega-30k/cells-mac.txt git wt cargo val -p proxima-omega --profile gate --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability --output plain > specs/omega-30k/val-mac.log 2>&1; echo EXIT=$?
expected_count: the command prints EXIT=0; specs/omega-30k/cells-mac.txt (written by cells() when OMEGA_CELLS_OUT is set) holds exactly the line `capabilities=24  cells host=mac cpu=5 metal=20 cuda=0 wgpu=8 coreml=1 mlx=1 hip-listed=0 nodevice=0 passed=35 failed=0` (grep -cxF prints 1); specs/omega-30k/val-mac.log holds the line `SUMMARY  passed=1 failed=0` (two spaces, cargo val --output plain)
existing ir: omega/tests/training_api.rs (kept); backend_last_counts.rs (deleted)
shared lowering: none
unknown: understood
why_right: risk medium; deletions are ledgered and the capability line is unchanged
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
Slice S22 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 29,553 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 0 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
- omega/ lines after this slice: 91,643 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 451

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S21-S23 delete tests.** S21: the 77 `*parity*` files (39,293; cuda 9,937, wgpu 1,412) after `parity-ledger.tsv` shows every file has a row (pattern A -368, 689). S22: other `omega/tests/*.rs` 30,789 less 1,236 retained (e.g. `training_api.rs`, `alloc_count` files folded into cells; `backend_last_counts.rs` 464 is deleted here with its ledger row because it reads source paths and counts that the fold slices move, `backend_last_counts.rs:14,70-76,128-131,397-405`); `alloc-count` tests fold into a `Counters` assertion (SPEC section 4); pattern A -238 (451). S23: fixtures 35,865 (`msl_layout`, `attn_split_decode`, `index32`, `packed_row_codecs`, `tiled_gemm_kernels`, `int8_emit`, `coreml-lane` 9,639, ...) and the 1 loose file (`rope.toml`, 2 lines); retained 100. Validate: `git ls-files omega/tests | grep -c parity` expects 0 after S21 (77 at base); `git ls-files omega/tests | grep -cE '\.(msl|proto)$'` expects 0 after S23; capability lines unchanged.
