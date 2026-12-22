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
  - omega/tests/*.rs other than parity (30,789) less 1,236 retained (training_api.rs; support/shared_path.rs 186, door_support/mod.rs 129 and support/mod.rs 877, all three of which capability.rs mounts, support/mod.rs trimmed to the items capability.rs and the kept files still call; ...; the slice's measured retained count replaces 1,236); backend_last_counts.rs (464) deleted with its ledger row
  - alloc-count tests fold into a Counters assertion (SPEC section 4)
  - scripts/omega-train-gate.sh:71 (--test training_api, kept) and :100 (doc test on src/train.rs, path re-measured at the tip) repointed in the commit that moves them (absorbed from the dropped card 128; edits counted one for one in O2)
  - .config/nextest.toml:41,93,98 overrides on packed_row_multi_row_index32_ab, onnx_door_bge, onnx_door_generic removed in the commit that deletes those omega/tests files; any other override naming a proxima-omega test binary not kept (training_api, fixture_format) is removed too
  - omega/tests/capability.rs cell c17_alloc_counts (a Counters allocation assertion, SPEC.md:122 and D2 SPEC.md:261) carries the three allocation checks of omega/tests/attn_single_row_alloc_count.rs (89 lines; asserts :61,77,81), named_placement_alloc_count.rs (77; :72) and plan_pipeline_alloc_count.rs (532; :118,219), each bound copied from the deleted assert; written and green before those three files are deleted
ac:
  - (a) capability lines unchanged on both hosts.
  - (b0) in the same commit, every omega/tests file this card deletes is removed from the omega_fixture_sets block of scripts/feature-target-gate.sh:462-465 (the 9 names are listed in card 109 ac (b0); card 125 verifies the whole gate): git grep -nE for the deleted names -- scripts/feature-target-gate.sh exits 1.
  - (b) pattern A 451 or less (the acceptance.sh:46 grep with ':!omega/src/capability.rs' ':!omega/tests' added: card 89's table and the kept omega/tests files, whose gates card 121 removes, 121:16).
  - (c) git grep -nE 'training_api|src/train' -- scripts .github names only files that exist at HEAD (ls each), and sh -n scripts/omega-train-gate.sh exits 0.
  - (w) R14 doc and comment cites: git grep -nE 'omega/(src|tests|examples|benches)/[A-Za-z0-9_./-]+' -- . ':!omega' ':!specs/omega-30k' ':!docs/omega' ':!docs/proxima-vs-x' names no file this card deleted or moved (every such cite in ai_docs/*.jsonl, proxima-tensor/docs/discipline.md, docs/model-interop, code doc comments, scripts and tools READMEs is repointed to the tip path or written as <path>@86351f7bc in the same commit, line for line, so O2 nets zero); the worker lists the deleted or moved paths and runs git grep -nF on each, exit 1.
  - (n) git grep -nE 'packed_row_multi_row_index32_ab|selection_fold_parity|onnx_door_bge|onnx_door_generic' -- .config/nextest.toml exits 1, and every binary or test name in a .config/nextest.toml override that targets proxima-omega resolves to a file in git ls-files omega/tests (the worker lists each and ls's it).
  - (m) git ls-files omega/tests | grep -c alloc_count prints 0 and git grep -c 'c17_alloc_counts' -- omega/tests prints at least 1; the capability line counts the cell (cells-mac.txt passed=35 includes it). Falsifiable: with the cell's allocation bound lowered by one the cell run prints failed=1 (worker pastes that SUMMARY line into the card, then restores the bound); at the copied bound it is green. Card 115 maps feature-target-gate.sh:102 (alloc-count) to instrument only after this ac holds.
  - (g) D9 (SPEC.md:268): the O3 cells are data rows of one test function, cells() in omega/tests/capability.rs, and no per-backend test names exist in the cell driver: git grep -nE "fn [a-z0-9_]*(metal|cuda|wgpu|hip)" -- omega/tests/capability.rs omega/tests/support/shared_path.rs exits 1 (training_api.rs, kept, has metal_config at :193 and metal_and_cpu_run_the_same_training_step_at_parity at :405 until card 128 ac (e) rewrites it). SPEC.md:52 section 3: omega/src/capability.rs holds CAPABILITIES: &[Capability] (name, consumers, backends: data); SPEC.md:52 reads: Two deviations from the precedent (AGENTS.md "Non-negotiable": no `#[ignore]`, no deferral): no `Unimplemented` status (the precedent's ignored cell is `tests/capability_matrix.rs:241`); a leaf that lacks a fact returns `Error::Refused(shape)` and the cell asserts the refusal; so every cell that meets a missing fact asserts `Error::Refused(shape)` and never skips; SPEC.md:81 reads: `tests/door_support/mod.rs` has no `omega::` consumer path (it becomes the cell driver); card 89's capability.rs mounts it and omega/tests/support/shared_path.rs (the onnx_door.rs:13-16 form) and drives C1 and C21 with its two-layer MLP, so this card keeps both as mounted files (door_support/mod.rs holds `f32` tokens at :14 and :16, which moved into capability.rs would raise numeric-format-guard counts; its inner `#![allow(dead_code)]` (:6) cannot sit mid-file in capability.rs, and symbolic, untyped_output and encode (:30-35, :116-129), called only from onnx_door.rs, would be dead code there) and deletes its other consumers (mil_writer.rs, mil_sink.rs, onnx_door.rs): git ls-files omega/tests/door_support | wc -l prints 1, git ls-files omega/tests/support/shared_path.rs | wc -l prints 1, and the capability line is unchanged; and git grep -nE "#\[ignore\]|Unimplemented" -- omega/tests omega/src/capability.rs exits 1; cells assert numbers against the CPU evaluator (proxima_tensor::cpu, Executes::CPU), not a recorded fixture; a row whose cells ran on zero backends on every host is red.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: OMEGA_CELLS_OUT=specs/omega-30k/cells-mac.txt git wt cargo val -p proxima-omega --profile gate --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability --output plain > specs/omega-30k/val-mac.log 2>&1; echo EXIT=$?
expected_count: the command prints EXIT=0; specs/omega-30k/cells-mac.txt (written by cells() when OMEGA_CELLS_OUT is set) holds exactly the line `capabilities=24  cells host=mac cpu=5 metal=20 cuda=0 wgpu=8 coreml=1 mlx=1 hip-listed=0 nodevice=0 passed=35 failed=0` (grep -cxF prints 1); specs/omega-30k/val-mac.log holds the line `SUMMARY  passed=1 failed=0` (two spaces, cargo val --output plain)
existing ir: omega/tests/training_api.rs (kept); backend_last_counts.rs (deleted)
shared lowering: none
unknown: partial; omega/tests/mil_census.rs (563 lines) tests proxima-mil's census, not an omega item (no omega path; it imports proxima_onnx, proxima_mil::census and proxima_tensor, :20-23), and its 15 checks are required outside this epic by proxima-tensor/specs/coreml-ane-lane/SPEC.md:40 (R2) and :201 (AC2, `15 passed`); it reads omega/tests/fixtures/coreml-lane/mil_ops_probe.txt at :141, :157 and :186. It also mounts omega/tests/support/bge.rs (261 lines, `#[path]` at :11-13, bge::read_model at :485), which the retained list above does not name. Intake decides: keep mil_census.rs and support/bge.rs in omega/tests within the measured retained count, or move mil_census.rs, mil_ops_probe.txt and the two bge.rs items it calls (model_path and read_model, support/bge.rs:17-30, which use only std and anyhow) to proxima-mil's tests. The moved test needs proxima_mil::census, compiled only under proxima-mil's alloc feature (proxima-mil/src/lib.rs:19-20), and proxima_tensor, optional and enabled by alloc (proxima-mil/Cargo.toml:13, :21), while proxima-mil's default is empty (:12; in omega it compiles because omega's dev-dependency turns on proxima-mil's std, omega/Cargo.toml:771), so it carries a file-level `#![cfg(feature = "std")]` or a `[[test]] required-features = ["std"]` entry plus a gate row that runs it. Its dev-dependencies: anyhow (mil_census.rs:19, support/bge.rs:5; proxima-mil/Cargo.toml:31-35 has proxima-onnx with std but not anyhow), and sha2 and moe_test_json (support/bge.rs:6-7) only if all of support/bge.rs moves. Every moved or added line is counted in O2; card 111 deletes the probe pair only if no omega/ reader remains (111:11)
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
- omega/ lines after this slice: 91,643 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 451 outside omega/src/capability.rs and omega/tests (card 121 owns both)

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S21-S23 delete tests.** S21: the 77 `*parity*` files (39,293; cuda 9,937, wgpu 1,412) after `parity-ledger.tsv` shows every file has a row (pattern A -368, 689). S22: other `omega/tests/*.rs` 30,789 less 1,236 retained (e.g. `training_api.rs`, `alloc_count` files folded into cells; `backend_last_counts.rs` 464 is deleted here with its ledger row because it reads source paths and counts that the fold slices move, `backend_last_counts.rs:14,70-76,128-131,397-405`); `alloc-count` tests fold into a `Counters` assertion (SPEC section 4); pattern A -238 (451). S23: fixtures 35,865 (`msl_layout`, `attn_split_decode`, `index32`, `packed_row_codecs`, `tiled_gemm_kernels`, `int8_emit`, `coreml-lane` 9,639, ...) and the 1 loose file (`rope.toml`, 2 lines); retained 100. Validate: `git ls-files omega/tests | grep -c parity` expects 0 after S21 (77 at base); `git ls-files omega/tests | grep -cE '\.(msl|proto)$'` expects 0 after S23; capability lines unchanged.
