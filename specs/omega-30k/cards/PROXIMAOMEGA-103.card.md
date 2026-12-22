---
slotid: pending
crumb: ragd.tickets.proximaomega.103
id: PROXIMAOMEGA-103
kind: task
title: the msl emit group folds into render over Dialect
goal: PROXIMAOMEGA-88 O1 and O4 (no backend cfg in retained emit code)
criteria: O1, O4, O3
requires: PROXIMAOMEGA-94, PROXIMAOMEGA-102, PROXIMAOMEGA-126
artifacts:
  - emit group 16,457 lines (emit_and_classify 3,970, signature_tokens_prelude 2,869, kernel_types_identity 2,394, emit_knobs 1,578 into Config, layout_render 1,363, dialect 1,045, executes 557, ...); retained 1,800
  - rows C10 (AttentionVariant and 8 axis enums, omega/src/msl/signature_tokens_prelude.rs:1444-1460), C11, C12
  - 52 of the 104 omega::msl:: consumer lines rewritten
ac:
  - (a) Mac capability line metal=20 passed=35.
  - (b) the acceptance_command prints exactly 0; grep -c '^identity ' specs/omega-30k/identities-base.txt equals the n in specs/omega-30k/identities-count.txt (`identities=<n>`; the capabilities line has no such field), n >= 1.
  - (c) pattern A 2,106 or less (the acceptance.sh:46 grep with ':!omega/src/capability.rs' ':!omega/tests/capability.rs' added: card 89's two files, whose gates card 121 removes, 121:16); O5 Mac core12 re-measured.
  - (e) kernel text guard: specs/omega-30k/kernel-text.sh (card 132), run on granite, gemma4 and flint one at a time, prints the sorted unique "model entry msl_sha256" lines; diff of that output against grep -v "^#" specs/omega-30k/kernel-text-base.txt prints 0 lines, and the line count per model equals the base count, which is above 0. The C11 identity lines alone come from one 8-element Add.
  - (w) R14 doc and comment cites: git grep -nE 'omega/(src|tests|examples|benches)/[A-Za-z0-9_./-]+' -- . ':!omega' ':!specs/omega-30k' ':!docs/omega' ':!docs/proxima-vs-x' names no file this card deleted or moved (every such cite in ai_docs/*.jsonl, proxima-tensor/docs/discipline.md, docs/model-interop, code doc comments, scripts and tools READMEs is repointed to the tip path or written as <path>@86351f7bc in the same commit, line for line, so O2 nets zero); the worker lists the deleted or moved paths and runs git grep -nF on each, exit 1.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: OMEGA_CELLS_OUT=specs/omega-30k/cells-mac.txt git wt cargo val -p proxima-omega --profile gate --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability --output plain > specs/omega-30k/val-mac.log 2>&1; echo EXIT=$?; grep -c 'SUMMARY  passed=1 failed=0' specs/omega-30k/val-mac.log; grep -c "^identity " specs/omega-30k/cells-mac.txt; grep "^identity " specs/omega-30k/cells-mac.txt | sort | diff - specs/omega-30k/identities-base.txt | wc -l
expected_count: 4 lines, in order: `EXIT=0`; `1` (the log holds `SUMMARY  passed=1 failed=0`); n, the count of `^identity ` lines in the fresh cells-mac.txt, equal to the n in specs/omega-30k/identities-count.txt (`identities=<n>`, recorded by card 89; the capabilities line has no identities= field; zero identities is red); and `0` (differing identity lines). A failed build leaves cells-mac.txt from the previous card, so EXIT=0 and the SUMMARY line are required before the diff counts; the identities-base.txt line count also equals n
existing ir: msl/emit_knobs.rs:35,59,65, msl/dialect.rs
shared lowering: render over Dialect
unknown: understood
why_right: risk high because emit text is the kernel identity; zero differing identity lines is the gate
epic: PROXIMAOMEGA-88
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (shared epic worktree)
stage: todo
status: open
area_expert: omega-ir-expert
postmortem_expert: postmortem
size: xsmall
risk: high
bound_minutes: 20
worker_tier: sonnet
base: the sha of the previous card landed on main; its omega/ line count is written here before dispatch
---
Slice S15 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 14,657 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 200 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 52
- omega/ lines after this slice: 209,470 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 2,106 outside the capability.rs pair (card 121 removes its gates)

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S15-S16 msl into render.** `KERNEL_BODY_FILES = 16` become `render::*` over `Dialect`; no retained line carries a backend cfg.
- S15: emit group 16,457 (`emit_and_classify` 3,970, `signature_tokens_prelude` 2,869, `kernel_types_identity` 2,394, `emit_knobs` 1,578 into `Config`, `layout_render` 1,363, `dialect` 1,045, `executes` 557, ...); retained 1,800. Row C10 (`AttentionVariant` and 8 axis enums (`omega/src/msl/signature_tokens_prelude.rs:1444-1460`)), C11, C12. Rewrites 52 of the 104 `omega::msl::` lines (78 in 35 files of tests/examples/benches, 26 in consumers). Pattern A -351 (2,106).
- S16: bodies 15,558 (`tiled_gemm_cooperative_scan` 3,890, `elementwise_reduce_core` 1,958, `expert_grouped_gemm` 1,866, `cached_attention_*` 4,129, `packed_row_blocked_ggml` 1,312, ...); retained 1,000; the other 52 lines. Behaviour to keep: `packed_rows`, `packed_k_split`, `ReductionLiteral` (`emit_knobs.rs:35,59,65`) are `Config` values with degenerate defaults. Pattern A -242 (1,864).
Validate: capability `metal=20 passed=35`; identity diff `OMEGA_CELLS_OUT=specs/omega-30k/cells-mac.txt git wt cargo val -p proxima-omega --profile gate --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability --output plain > specs/omega-30k/val-mac.log 2>&1; echo EXIT=$?; grep -c 'SUMMARY  passed=1 failed=0' specs/omega-30k/val-mac.log; grep -c "^identity " specs/omega-30k/cells-mac.txt; grep "^identity " specs/omega-30k/cells-mac.txt | sort | diff - specs/omega-30k/identities-base.txt | wc -l` expects `0`, and `grep -c '^identity ' specs/omega-30k/identities-base.txt` equals the `identities=<n>` of the S1 line (n >= 1; zero is red); S16 also `git ls-files omega/src/msl | wc -l` expects 0 (a `.cc` or leftovers fail it). Perf hot path: kernel text; section 4.
