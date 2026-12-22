---
slotid: pending
crumb: ragd.tickets.proximaomega.102
id: PROXIMAOMEGA-102
kind: task
title: msl in-module tests and all msl golden text retire against ledgered properties
goal: PROXIMAOMEGA-88 O1 (33,745 lines leave)
criteria: O1, O3
requires: PROXIMAOMEGA-89 (TASKS.md:28, S14 deps S1; tests and golden text only, so SPEC.md:272 D13 does not hold it for the O5 base)
artifacts:
  - delete omega/examples/record_attn_goldens.rs 83 (its omega::msl::attn_golden_tests import, omega/examples/record_attn_goldens.rs:15, would not compile after the module goes; ledger row C10; S24 no longer counts it) and the 25,685 test-named lines in omega/src/msl (tests.rs 14,938, attn_rows_tests 3,692, layout_render_tests 1,204, {elementwise,leaf,reduce}_golden_tests.rs, ...); three of these files stay, cut to builders, under ac (a)
  - delete msl/{contraction_pin,encode,tiled_key}_golden.txt 4,952 and omega/src/msl_{elementwise,leaf,reduce}_golden/ (40 files, 3,025 lines)
  - each deleted file ledgered to a row (properties against the CPU evaluator, not text)
ac:
  - (a) git ls-files omega/src/msl | grep -E 'tests|golden' prints exactly attn_golden_tests.rs, golden_support.rs and tests.rs (744 lines together at land; 26 files at base), holding only op builders that other modules still call (identity.rs, lowering.rs, lowering/token_split.rs, lowering_quantize_tests.rs, metal/arena_encode_dispatch_finish.rs, msl/cached_attention_render.rs, msl/kernel_types_identity.rs, examples/record_scaled_e3m2_fixtures.rs) and no #[test]. They keep their names because numeric-format-guard counts a new or renamed file of format-typed builders as growth; card 104 deletes them with their last callers.
  - (b) git ls-files omega/src | grep -cE '^omega/src/msl_[a-z]+_golden/' prints 0 (base 40).
  - (c) Mac capability line metal=20; pattern A 2,993 or less, the 3,388 at e82ab86a7 less the 395 this slice plans (the acceptance.sh:46 grep with the exclusions ':!omega/src/capability.rs' ':!omega/tests/capability.rs': card 89's two files, whose gates card 121 removes, 121:16). TASKS.md:28 says 2,457 because its running total counts S3-S13 first; this card lands before them.
  - (d) git wt cargo val -p proxima-omega --test backend_last_counts --output plain, failed=0.
  - (w) R14 doc and comment cites: git grep -nE 'omega/(src|tests|examples|benches)/[A-Za-z0-9_./-]+' -- . ':!omega' ':!specs/omega-30k' ':!docs/omega' ':!docs/proxima-vs-x' names no file this card deleted or moved, except as <path>@86351f7bc and except in dated records, which keep the path that was true when written (proxima-tensor/specs, specs/proxnum-775-backend-last) (every such cite in ai_docs/*.jsonl, proxima-tensor/docs/discipline.md, docs/model-interop, code doc comments, scripts and tools READMEs is repointed to the tip path or written as <path>@86351f7bc in the same commit, line for line, so O2 nets zero); the worker lists the deleted or moved paths and runs git grep -nF on each, exit 1.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the after-line count under Lines, written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88. Cards 102 and 98 land together as one commit: they share omega/src/lib.rs, the ledger and the lowering.rs helper whose last callers were in both, and were tested together.
acceptance_command: git ls-files omega/src/msl | grep -E 'tests|golden' | tr '\n' ' '; git grep -cE '#\[(test|proxima::test)' -- omega/src/msl/tests.rs omega/src/msl/attn_golden_tests.rs omega/src/msl/golden_support.rs; echo EXIT=$?
expected_count: omega/src/msl/attn_golden_tests.rs omega/src/msl/golden_support.rs omega/src/msl/tests.rs EXIT=1
existing ir: omega/src/msl/tests.rs, parity-ledger.tsv
shared lowering: none
unknown: understood
why_right: risk medium because these files were the only oracle for some shapes; the ledger row per file and the unchanged identity lines are the guard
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
Slice S14 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 33,873 and added 330, net 33,543 (33,745 planned; the difference is the kept builders less the test-only helpers that lost their last caller)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
- omega/ lines after cards 102 and 98 together: 276,694 measured 2026-12-22; pattern A after: 2,959 outside the capability.rs pair

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S14 retire msl tests.** Deletes `omega/examples/record_attn_goldens.rs` 83 (ledger row C10; it imports `omega::msl::attn_golden_tests`, `omega/src/msl/mod.rs:266`, and S24 deletes the other 55 examples, 25,137), and 25,685 test-named lines in `msl/` (`tests.rs` 14,938, `attn_rows_tests` 3,692, `layout_render_tests` 1,204, `{elementwise,leaf,reduce}_golden_tests.rs`, ...), `msl/{contraction_pin,encode,tiled_key}_golden.txt` 4,952 and the three dirs `omega/src/msl_{elementwise,leaf,reduce}_golden/` (40 files, 3,025 lines; read only by the msl golden tests and `msl/tests.rs`) = 33,745, each ledgered to a row (properties against the CPU evaluator, not text). Validate: `git ls-files omega/src/msl | grep -cE 'tests|golden'` expects 0; `git ls-files omega/src | grep -cE '^omega/src/msl_[a-z]+_golden/'` expects 0 (base 40); capability `metal=20`; pattern A expects 2,457 or less.
