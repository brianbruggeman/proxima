---
slotid: pending
crumb: ragd.tickets.proximaomega.124
id: PROXIMAOMEGA-124
kind: task
title: consumer lines naming omega:: items outside the fold prefixes and card 120's regex are rewritten to the tip surface
goal: PROXIMAOMEGA-88 O6 and O2 (349 non-comment consumer lines in 84 files outside config|backend|metal|msl|cuda::)
criteria: O2, O6
requires: PROXIMAOMEGA-120, PROXIMAOMEGA-113
artifacts:
  - consumer lines naming omega::MetalError (16 incl. comments), omega::emit (12), omega::execute* (22), omega::take_captured_dispatches (9), omega::OpGpuTiming (9), placed-buffer free functions and PlacedBuffer (35), omega::device_row_store_dtype (6), omega::CudaDriverError (4), omega::set_capture_step (3); the residual root-path items no tip re-export keeps (measured at base: CapturedDispatch 5, Binding 3, discard_checkpoint_mmap_range and _immediate 6, flush_gpu_caches 2, time_empty_command_buffer_gpu_ns 2, omega::plan( calls 3, lower 1, EmitError 1, CudaPlan, CudaDeviceSnapshot, emit_cuda_with_policy, page_size, pipeline_key_audit_counts, checkpoint_mmap_resident_pages, plan_named_with_placed_inputs and _laid_out, cached_attention_* 3); omega::sized stays public and is excluded; the root re-exports kept at the tip (Config, Device, Lowered, Plan, Rendered, Request, RunIn, SPEC.md:118) are not rewritten
  - specs/omega-30k/consumer-rewrites-2.tsv (new): one row per such line with its replacement
  - card 114 makes these root paths private, so every line must be rewritten first
ac:
  - (a) consumer-rewrites-2.tsv row count equals the lines the acceptance grep matches at base 86351f7bc (worker measures it before editing and writes it here; 159 lines in 45 files at triage with the extended regex; 123 of them are the first nine item families).
  - (b) the acceptance grep exits 1 after the card.
  - (c) coverage: git grep -nE 'omega::' -- proxima-model-interop examples tools, minus omega::(config|backend|metal|msl|cuda|sized)::, minus comment-only lines, minus card 120's regex, minus this card's extended regex, minus the root re-exports the tip keeps (`omega::(Config|Device|Lowered|Plan|Rendered|Request|RunIn)` followed by a non-identifier character, surface-tip.txt and SPEC.md:118), prints 0 lines; at base the lines left after the first four subtractions are exactly 2 `omega::Plan` lines (proxima-model-interop/examples/q4_0_dram_streaming_bench.rs:539 and src/serving_settings.rs:1886), which the last subtraction removes. Every other residual name measured at base (46 lines) is in the extended regex, so each has a row in consumer-rewrites-2.tsv.
  - (d) the five O6 cargo check lines of SPEC section 6 print 5 Finished in total (run by the worker).
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git grep -nE 'omega::(MetalError|emit|execute[A-Za-z0-9_]*|take_captured_dispatches|OpGpuTiming|device_row_store_dtype|CudaDriverError|set_capture_step|[a-z_]*placed_buffer[a-z_0-9]*|PlacedBuffer|CapturedDispatch|Binding|flush_gpu_caches|time_empty_command_buffer_gpu_ns|discard_checkpoint_mmap_range[a-z_]*|checkpoint_mmap_resident_pages|pipeline_key_audit_counts|page_size|plan_named_with_placed_inputs[a-z_]*|emit_cuda_with_policy|CudaPlan|CudaDeviceSnapshot|EmitError|cached_attention_[a-z_]*|lower|plan\()([^A-Za-z0-9_]|$)' -- proxima-model-interop examples tools
expected_count: exit status 1 with no output (base 159 matching lines, measured at triage with the extended regex; consumer-rewrites-2.tsv has 159 rows)
existing ir: omega/src/lib.rs:90-236 root re-exports; omega/src/device_owner.rs:451-461 RegisterRequest
shared lowering: none touched
unknown: understood
why_right: risk high; card 120 covered only 213 of the lines outside the five prefixes and its acceptance grep matched nothing, so 144 non-comment lines had no owner and card 114 would break the build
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
Added by the PROXIMAOMEGA-88 triage pass 2 (ids continue sequentially after 121; not a TASKS.md slice). Trailer on every commit: Epic: PROXIMAOMEGA-88.

**Gap closed.** O6/O2 consumer lines outside the five fold prefixes. Rows: C4, C11, C14, C17 as each line maps. Perf: none.
