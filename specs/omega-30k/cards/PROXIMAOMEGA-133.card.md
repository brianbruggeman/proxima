---
slotid: pending
crumb: ragd.tickets.proximaomega.133
id: PROXIMAOMEGA-133
kind: task
title: the test fixtures that no code reads are deleted ahead of card 111
goal: PROXIMAOMEGA-88 O1 (16,793 lines leave)
criteria: O1
requires: PROXIMAOMEGA-102, PROXIMAOMEGA-131 (card 102 deleted the tests that read these files; fixtures are not production code, so SPEC.md:272 D13 does not hold them)
artifacts:
  - git rm 171 files, 16,793 lines, under omega/tests/fixtures: msl_layout (94 files, 1,265 lines), tiled_gemm_kernels (15, 2,952), index32 (24, 7,772), attn_split_decode (33, 4,168), top_fraction_select (3, 404), scaled_e3m2_row_blocked_1024x512.msl and scaled_e3m2_row_blocked_1536x6144.msl (232)
  - kept until card 111: every other file under omega/tests/fixtures; each has a reader at this card's base or is a provenance, license or readme text, except four under coreml-lane that nothing reads (mil_ops_probe.pbtxt, mil_refusal_cumsum_no_reverse.pbtxt, mil_refusal_neg.pbtxt, card_1_1_floor.txt; 113 lines), which stay with the coreml-lane spec's evidence until card 111 deletes them
  - live cites proxima-tensor/specs/decode-prefill-parity/SPEC.md:4686 and :4806, proxima-tensor/specs/fsm-techniques/tasks-recut/06-read-sets.md:703 and proxima-tensor/specs/mlir-interop/SPEC.md:261 are written as <path>@86351f7bc, line for line; specs/ at the root and docs/bench-campaigns keep their text
  - one parity-ledger.tsv row per deleted directory and per loose file: C11
ac:
  - (a) git ls-files omega/tests/fixtures/{msl_layout,tiled_gemm_kernels,index32,attn_split_decode,top_fraction_select} 'omega/tests/fixtures/scaled_e3m2_row_blocked_*' prints nothing.
  - (b) no reader: git grep -nE '(tests/)?fixtures/(msl_layout|tiled_gemm_kernels|index32|attn_split_decode|top_fraction_select|scaled_e3m2_row_blocked)' -- '*.rs' '*.sh' '*.toml' '*.yml' prints 0 lines, and no .rs file joins a fixtures directory with one of those names.
  - (c) omega clippy over all targets with warnings denied exits 0 on default, cuda-driver and wgpu-backend (a missing include_str! file fails the build); omega lib and the Metal fixture tests of scripts/feature-target-gate.sh failed=0 with passed > 0; doc_citations failed=0.
  - (w) R14: git grep -nE 'omega/tests/fixtures/(msl_layout|tiled_gemm_kernels|index32|attn_split_decode|top_fraction_select|scaled_e3m2_row_blocked)' -- . ':!specs' ':!docs/bench-campaigns' | grep -vF '@86351f7bc' prints 0 lines.
  - (x) O1: git ls-files omega | xargs cat | wc -l equals the count at this card's parent commit less 16,793.
  - (y) O2 over the epic's own commits (TASKS.md:188) prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88.
acceptance_command: git ls-files omega/tests/fixtures | wc -l
expected_count: exactly 103 (274 before)
existing ir: none touched
shared lowering: none
unknown: understood
why_right: these files are emitted text whose comparing tests are already gone, so they check nothing; the text stays readable at 86351f7bc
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
base: 895e185f5; omega/ 250,923 lines
---
Split out of card 111 (S23) on 2026-12-22 so the lines leave now. Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 16,793 in 171 files
- added: 0
- omega/ lines after this card: 234,130 on 895e185f5
