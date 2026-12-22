---
slotid: pending
crumb: ragd.tickets.proximaomega.120
id: PROXIMAOMEGA-120
kind: task
title: consumer call sites outside config, backend, metal, msl and cuda are rewritten to the one api
goal: PROXIMAOMEGA-88 O6 and O2 (207 consumer lines in 52 files)
criteria: O2, O6
requires: PROXIMAOMEGA-119, PROXIMAOMEGA-113
artifacts:
  - consumer lines: omega::MathMode 25, omega::Attention* 62, omega::DispatchType 15, omega::Codec 8, omega::CudaDriver 6, omega::plan_named, omega::try_write_placed_buffer_f32, omega::cpu_step 15 (residency_caches.rs:5388, tools/proxima-cli/src/tensor_run.rs:10, tools/torch-arm/benches/torch_jobs.rs:55), omega::device_owner 8 (cuda_async.rs:16, residency_caches.rs:21, error.rs:119), omega::owner_config 4 (card 91 repoints these to omega::config::OwnerConfig when it moves the struct, before this card), omega::probe_wgpu 4, omega::bind_plan 2, plus cuda_driver, gpu_runtime, wgsl, mlx
  - specs/omega-30k/consumer-rewrites.tsv (new); rewrite-table.tsv rows of card 116 join against it
ac:
  - (a) specs/omega-30k/consumer-rewrites.tsv (new): one row per consumer line at 86351f7bc (207 lines in 52 files of proxima-model-interop, examples and tools, measured by git grep -nE with the acceptance regex at 86351f7bc) with its replacement; rows count 207, the same number as the expected_count.
  - (b) git grep -nE 'omega::(MathMode|Attention[A-Za-z]*|DispatchType|Codec|CudaDriver|plan_named|try_write_placed_buffer_f32|cpu_step|device_owner|owner_config|probe_wgpu|bind_plan|cuda_driver|gpu_runtime|wgsl|mlx)([^A-Za-z0-9_]|$)' -- proxima-model-interop examples tools exits 1.
  - (c) r7 #8 Codec: examples/norm_variant_ab.rs:83,182,321,529,573,578,579,580 and src/serving_settings.rs:1938 (and proxima-model-interop/tests/gemma4_cuda_emit_reuse.rs:13 msl::Codec) rewritten to proxima_numeric::codec::Codec (SPEC.md:48,120), the ten cited lines in three files are checked by git grep -nE 'omega::(msl::)?Codec' -- proxima-model-interop/examples/norm_variant_ab.rs proxima-model-interop/src/serving_settings.rs proxima-model-interop/tests/gemma4_cuda_emit_reuse.rs exiting 1 with no output (base: 10 lines, measured), and git grep -l 'proxima_numeric::codec::Codec' -- proxima-model-interop/examples/norm_variant_ab.rs proxima-model-interop/src/serving_settings.rs proxima-model-interop/tests/gemma4_cuda_emit_reuse.rs | wc -l printing 3 (base: 0, measured); the target is proxima_numeric::codec::Codec (proxima-numeric/src/lib.rs:49-50); the numeric Codec re-export is the extra NOT-OMEGA exclusion of the 67 (reviews/README.md:7; 116:12); these 10 lines are counted here, card 89 only verifies the scan rule.
  - (d) the five O6 cargo check lines of SPEC section 6 print 5 Finished in total (run by the worker; this triage ran no cargo).
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0 (consumer rewrites replace lines one for one).
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git grep -cE 'omega::(MathMode|Attention[A-Za-z]*|DispatchType|Codec|CudaDriver|plan_named|try_write_placed_buffer_f32|cpu_step|device_owner|owner_config|probe_wgpu|bind_plan|cuda_driver|gpu_runtime|wgsl|mlx)([^A-Za-z0-9_]|$)' -- proxima-model-interop examples tools
expected_count: exit status 1 with no output (zero matches; the regex was measured at base 86351f7bc to match 207 lines in 52 files, and the earlier \b form matched 0, so it passed with zero work); wc -l specs/omega-30k/consumer-rewrites.tsv prints the base match count of the fixed regex (207), and the remaining consumer lines are owned by PROXIMAOMEGA-124
existing ir: omega/src/lib.rs:90-236 root re-exports; cards 96 (device_owner, states 0 rewrites) and 114 (closes lib.rs, states 0 at card 114:44) rely on this card
shared lowering: none touched; plan-time and call-site only
unknown: understood
why_right: risk high; 79 files across the workspace, and card 114 makes the old paths private, so any unrewritten line breaks the build; every rewrite replaces a line one for one so O2 net stays <= 0
epic: PROXIMAOMEGA-88
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (shared epic worktree)
stage: todo
status: open
area_expert: omega-ir-expert
postmortem_expert: postmortem
size: large
risk: high
bound_minutes: 20
worker_tier: sonnet
base: the sha of the previous card landed on main; its omega/ line count is written here before dispatch
---
Added by the PROXIMAOMEGA-88 triage pass (card id continues the sequence after 116; not a TASKS.md slice number). Cut from SPEC.md rev 8 on disk (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8); SPEC rev 8 governs and is frozen (ruling R13), see TASKS.md Provenance. Trailer on every commit: Epic: PROXIMAOMEGA-88.

**Gap closed.** Every other card's rewrite count covers only omega::{config,backend,metal,msl,cuda}:: lines (TASKS.md:9, the older omega::<mod>:: count). 207 lines in 52 files name omega through the root re-exports or modules no card counts. This card rewrites them to the tip surface before card 114 makes the old modules private. It owns r7 #8 (Codec) rewrite lines; card 96 and card 114 zero counts are correct for their own prefixes only. Rows: C14, C10, C15, C23 as each line maps. Perf: none.

**Correction (triage 2).** git grep -E here does not honour \b: the original acceptance matched nothing at base and exited 1 with zero work. The fixed terminator is ([^A-Za-z0-9_]|$). The 349 non-comment consumer lines in 84 files that name omega:: outside config|backend|metal|msl|cuda:: are split: this card owns the lines its regex matches (207 including comments, 52 files), PROXIMAOMEGA-124 owns the rest (omega::sized stays public and is excluded).
