---
slotid: pending
crumb: ragd.tickets.proximaomega.93
id: PROXIMAOMEGA-93
kind: task
title: one lower pipe and one cache replace the four planners and the per-backend kernel caches
goal: PROXIMAOMEGA-88 O1 and O4 (plan_ and proxima_lower_front forms leave backend.rs)
criteria: O1, O4
requires: PROXIMAOMEGA-92
artifacts:
  - omega/src/backend.rs:1906,1953,1218,1314 plan_{cpu,gpu}_{named,configured} and :1785 lower_under onto one lower pipe plus through (lowered_cache.rs:71); device.lower() is the Request to (ops, Lowered) pipe and device.render() the pipe to Vec<Rendered>, and plan = device.lower().and_then(device.render()) (SPEC.md:92-95); this Size stage proves by code that infer, bind and lower are transform pipes, cache is an and_then around lower and render, and driver.run is a sink (SPEC.md:85)
  - cuda_kernel_cache.rs 571 and cuda_ptx_store/ 299 deleted; wgpu per-plan map folded behind through keyed by LoweredKey (lowered_cache.rs:26-37); LoweredKey keeps all ten key parts: program, symbols, blocks, outputs, numeric policy, layout, fusion, activation storage, placed nodes and facts: Executes (SPEC.md:73)
  - lowering.rs and lowering/ 4,413 of 5,613 deleted; shared tests bind_inputs_tests 1,466, layout_text_tests 360, lowering_quantize_tests 67 deleted
  - backend.rs stays (declares pub mod cuda; hip; wgpu; stage_totals at :70-75 and typed_feeds at :3373) until the wgpu, coreml and mlx card
ac:
  - (a) capability lines as S1 unchanged (Versailles with `,instrument` until card 95, TASKS.md:50); OMEGA_CELLS_OUT=specs/omega-30k/cells-mac.txt run as in card 94 ac (b) (EXIT=0, SUMMARY passed=1 failed=0); grep -c '^cache-hit ' specs/omega-30k/cells-mac.txt equals grep -c . specs/omega-30k/cache-hits-base.txt (card 89 ac (f), n >= 1; zero is red) and the cell names in both files are the same sorted set.
  - (b) the git grep in acceptance_command exits 1.
  - (c) git grep -c proxima_lower_front -- omega/src/backend.rs exits 1 (base 16); the O4 4th count (cfg\((not\()?proxima_) prints 21 (base 43).
  - (d) O5: Mac core12 re-measured.
  - (e) D14, a hit skips render as well as lower: the C18 cells (card 89) plan the same Request twice; grep '^cache-hit ' specs/omega-30k/cells-mac.txt | grep -vc ' hits=1 lowers=0 renders=0' prints 0 (every second run is a LoweredKey hit with no lower call and no render call, counted at the render pipe), grep -c '^cache-hit ' there prints n >= 1, and the cell fails the test (not only the file) when renders > 0 on a hit; negative test recorded in the card: a hit path that calls render makes the cell fail. The C18 cell runs on Metal, CUDA and wgpu: Mac cache-hit lines in specs/omega-30k/cells-mac.txt and Versailles cache-hit lines in specs/omega-30k/cells-versailles.txt (grep -c "^cache-hit " there prints n >= 1).
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git grep -cE 'fn plan_(cpu|gpu)_(named|configured)' -- omega/src
expected_count: exit status 1 with no output (zero matches)
existing ir: lowered_cache.rs:26-37 LoweredKey, :71 through
shared lowering: this card creates the one lower pipe the leaf cards fold into
unknown: understood
why_right: risk high because plan time and cache-hit behaviour are on every load; the cell count equal to base and core12 timings guard it
epic: PROXIMAOMEGA-88
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (shared epic worktree)
stage: todo
status: open
area_expert: omega-ir-expert
postmortem_expert: postmortem
size: small
risk: high
bound_minutes: 20
worker_tier: sonnet
base: the sha of the previous card landed on main; its omega/ line count is written here before dispatch
---
Slice S5 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 8,676 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 450 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
- omega/ lines after this slice: 298,779 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 3,197 outside the capability.rs pair (card 121 removes its gates)

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S5 lower and cache fold.** `plan_{cpu,gpu}_{named,configured}` (`backend.rs:1906,1953,1218,1314`) and `lower_under (:1785)` onto one `lower` pipe plus `through (lowered_cache.rs:71)`; CUDA `CacheKey` (`cuda_kernel_cache.rs`), `cuda_ptx_store`, wgpu per-plan map fold behind `through` keyed by `LoweredKey (lowered_cache.rs:26-37)`. Owns: D14 (a hit skips `render` as well as `lower`). Deleted 8,676: `backend.rs` planners ~1,500 (derived; the file itself stays until S20 because it declares `pub mod cuda; pub mod hip; pub mod wgpu; mod stage_totals` at `backend.rs:70-75` and `mod typed_feeds` at `:3373`), `lowering.rs`+`lowering/` 4,413 of 5,613, `cuda_kernel_cache.rs` 571 + `cuda_ptx_store/` 299 (`lowered_cache.rs` 122 stays, it hosts `through`), shared tests `bind_inputs_tests` 1,466 + `layout_text_tests` 360 + `lowering_quantize_tests` 67. Added 450 (cache key + pipe). Rows: C1, C18. Validate: capability lines; `git grep -cE 'fn plan_(cpu|gpu)_(named|configured)' -- omega/src` expects exit 1; `git grep -c proxima_lower_front -- omega/src/backend.rs` expects exit 1 (base 16, S5 owns these cfg lines); O4 proxima cfg count (`cfg\((not\()?proxima_`, base 43) expects 21. Perf hot path (plan time and cache hit rate); section 4.
