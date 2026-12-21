---
slotid: pending
crumb: ragd.tickets.proximaomega.102
id: PROXIMAOMEGA-102
kind: task
title: msl in-module tests and all msl golden text retire against ledgered properties
goal: PROXIMAOMEGA-88 O1 (33,745 lines leave)
criteria: O1, O3
requires: PROXIMAOMEGA-89, PROXIMAOMEGA-101
artifacts:
  - delete omega/examples/record_attn_goldens.rs 83 (its omega::msl::attn_golden_tests import, omega/examples/record_attn_goldens.rs:15, would not compile after the module goes; ledger row C10; S24 no longer counts it) and the 25,685 test-named lines in omega/src/msl (tests.rs 14,938, attn_rows_tests 3,692, layout_render_tests 1,204, {elementwise,leaf,reduce}_golden_tests.rs, ...)
  - delete msl/{contraction_pin,encode,tiled_key}_golden.txt 4,952 and omega/src/msl_{elementwise,leaf,reduce}_golden/ (40 files, 3,025 lines)
  - each deleted file ledgered to a row (properties against the CPU evaluator, not text)
ac:
  - (a) git ls-files omega/src/msl | grep -cE 'tests|golden' prints 0.
  - (b) git ls-files omega/src | grep -cE '^omega/src/msl_[a-z]+_golden/' prints 0 (base 40).
  - (c) Mac capability line metal=20; pattern A 2,457 or less (the acceptance.sh:46 grep with ':!omega/src/capability.rs' ':!omega/tests/capability.rs' added: card 89's two files, whose gates card 121 removes, 121:16).
  - (w) R14 doc and comment cites: git grep -nE 'omega/(src|tests|examples|benches)/[A-Za-z0-9_./-]+' -- . ':!omega' ':!specs/omega-30k' ':!docs/omega' ':!docs/proxima-vs-x' names no file this card deleted or moved (every such cite in ai_docs/*.jsonl, proxima-tensor/docs/discipline.md, docs/model-interop, code doc comments, scripts and tools READMEs is repointed to the tip path or written as <path>@86351f7bc in the same commit, line for line, so O2 nets zero); the worker lists the deleted or moved paths and runs git grep -nF on each, exit 1.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the after-line count under Lines, written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git ls-files omega/src/msl | grep -cE 'tests|golden'
expected_count: 1 line, exactly 0 (grep exit 1 is a valid zero)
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
- removed: 33,745 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 0 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
- omega/ lines after this slice: 223,927 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 2,457 outside the capability.rs pair (card 121 removes its gates)

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S14 retire msl tests.** Deletes `omega/examples/record_attn_goldens.rs` 83 (ledger row C10; it imports `omega::msl::attn_golden_tests`, `omega/src/msl/mod.rs:266`, and S24 deletes the other 55 examples, 25,137), and 25,685 test-named lines in `msl/` (`tests.rs` 14,938, `attn_rows_tests` 3,692, `layout_render_tests` 1,204, `{elementwise,leaf,reduce}_golden_tests.rs`, ...), `msl/{contraction_pin,encode,tiled_key}_golden.txt` 4,952 and the three dirs `omega/src/msl_{elementwise,leaf,reduce}_golden/` (40 files, 3,025 lines; read only by the msl golden tests and `msl/tests.rs`) = 33,745, each ledgered to a row (properties against the CPU evaluator, not text). Validate: `git ls-files omega/src/msl | grep -cE 'tests|golden'` expects 0; `git ls-files omega/src | grep -cE '^omega/src/msl_[a-z]+_golden/'` expects 0 (base 40); capability `metal=20`; pattern A expects 2,457 or less.
