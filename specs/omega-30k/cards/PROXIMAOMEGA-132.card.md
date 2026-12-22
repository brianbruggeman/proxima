---
slotid: pending
crumb: ragd.tickets.proximaomega.132
id: PROXIMAOMEGA-132
kind: task
title: the Metal kernel text of three real models is recorded once, so every later rewrite is compared with it
goal: PROXIMAOMEGA-88 O3 (behaviour kept through the render rewrites) and O5
criteria: O3, O5
requires: PROXIMAOMEGA-102, PROXIMAOMEGA-98 (they changed no kernel text, review of 2026-12-22, so their commit records the same text as 86351f7bc)
artifacts:
  - specs/omega-30k/kernel-text-base.txt: per model (granite, gemma4, flint) the sorted unique "model entry msl_sha256" lines of one short Metal run, taken from the pipeline_create debug events omega already emits for every kernel it compiles, prefill and decode (omega/src/metal/pipeline_buffers_upload.rs:251-267); no product code changes
  - specs/omega-30k/kernel-text.sh <binary> <model> <checkpoint>: runs the built example gemma4_decode_kernel_census (proxima-model-interop, features std,metal,instrument) with M0_MODEL_GGUF=<checkpoint>, M0_MAX_TOKENS=4, M0_ITERS=1 and a fresh M0_OUT_DIR, then prints the sorted unique lines from the pipeline_create events in $M0_OUT_DIR/decode_telemetry.log; checkpoint paths are SPEC.md:204-206; used unchanged by cards 94, 97, 103 and 104
  - the header of the base file names the commit, date, machine and the sha256 of each checkpoint
ac:
  - (a) two runs of the script on one binary give byte-equal output, so the record does not depend on timing or cache state.
  - (b) each of the three models has more than 0 lines, and the count per model is written in the header.
  - (c) a changed character in one emitted kernel, made in a scratch edit and reverted, makes the diff non-empty.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88.
acceptance_command: awk '!/^#/{n[$1]++} END{for (m in n) print m, n[m]}' specs/omega-30k/kernel-text-base.txt | sort
expected_count: 3 lines, one per model, each count above 0
existing ir: none touched
shared lowering: none
unknown: whether one short run of each model fits the Mac's memory beside other sessions; run them one at a time; whether the census, written for gemma4, finishes on granite and flint (the telemetry file is written before its replay stage)
why_right: the C11 identity cells render one 8-element Add, and cards 102 and 98 removed the kernel text goldens, so without this file a rewrite of the emitters has no text check on real models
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
base: the commit of cards 102 and 98; omega/ 276,694 lines
---
Added 2026-12-22 from the review of card 102. Lands before card 94. It moves 0 omega/ lines, so its dispatch needs the owner's yes. Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Not covered by this guard
Forms no real model uses: refusals, the 32-bit to 64-bit index fallback, GPU encode against the host codec, and the CPU binder against the tensor crate's default binder. Each is a value or refusal property, so it belongs in a capability cell; card 94 adds the cells for the ones its rewrite touches.
