---
slotid: pending
crumb: ragd.tickets.proximaomega.108
id: PROXIMAOMEGA-108
kind: task
title: wgpu, coreml and mlx become one render leaf each and backend.rs is deleted
goal: PROXIMAOMEGA-88 O1 and O4 (backend.rs and the proxima_mlx cfg gone)
criteria: O1, O4, O3
requires: PROXIMAOMEGA-97, PROXIMAOMEGA-101, PROXIMAOMEGA-106, PROXIMAOMEGA-107
artifacts:
  - wgpu 4,567 to 1,200, wgsl and wgpu tests 1,221 and the 3 wgsl golden dirs 1,214 deleted, coreml and mlx 552 to 450, backend.rs remainder 750 and backend/typed_feeds.rs 65 deleted
  - UnsupportedOpKind by name (wgsl.rs:244-248) becomes Refused(shape); wgpu reduce uses the shared fold
  - D15: C21 oracle is xcrun coremlcompiler plus the CPU evaluator (coreml/mod.rs:1-4, coreml/compile.rs:10,82); proxima_mlx (lib.rs:118, build.rs:42) removed
ac:
  - (a) Mac capability line wgpu=8 coreml=1 mlx=1; the coreml cell writes <repo>/target/coreml-cell/c21.mlpackage via concat!(env!("CARGO_MANIFEST_DIR"), "/../target/coreml-cell/c21.mlpackage") (absolute, not cwd-relative) and xcrun coremlcompiler compile <repo>/target/coreml-cell/c21.mlpackage <repo>/target/coreml-cell/out exits 0.
  - (b) git ls-files omega/src/backend.rs | wc -l prints 0; O4 4th count prints 0.
  - (c) pattern A 1,057 or less (the acceptance.sh:46 grep with ':!omega/src/capability.rs' ':!omega/tests/capability.rs' added: card 89's two files, whose gates card 121 removes, 121:16).
  - (w) R14 doc and comment cites: git grep -nE 'omega/(src|tests|examples|benches)/[A-Za-z0-9_./-]+' -- . ':!omega' ':!specs/omega-30k' ':!docs/omega' ':!docs/proxima-vs-x' names no file this card deleted or moved (every such cite in ai_docs/*.jsonl, proxima-tensor/docs/discipline.md, docs/model-interop, code doc comments, scripts and tools READMEs is repointed to the tip path or written as <path>@86351f7bc in the same commit, line for line, so O2 nets zero); the worker lists the deleted or moved paths and runs git grep -nF on each, exit 1.
  - (f) C21 coreml-edge and C22 mlx-edge (SPEC.md:76,77): one `render` leaf each; C21 cell on macOS, C22 cell on MLX; D15 (SPEC.md:274): no field check only a proto decode could make is lost (the CPU evaluator checks the values, xcrun coremlcompiler checks the format).
  - (g) one path for every target (SPEC.md:16, :133 "reduce uses the shared fold"): a Reduce with a non-empty `epilogue_broadcast_axes` renders on wgpu from the shared fold, as CUDA already renders it (`omega/src/cuda.rs:3820-3915`, render_reduce declaring broadcast_out_strides; `:3641-3762`, the broadcast write in push_cooperative_reduce_body; `:2698-2806`, the serial form; uniforms packed at `:1444-1503`); the program of `omega/tests/wgsl_reduce_epilogue_fusion_parity.rs:49-60`, `#[ignore]`d at base (:47, "broadcast-reduce epilogue WGSL renderer not yet landed"), runs inside the existing C11 wgpu cell and agrees with the CPU oracle (one cell per row and target, so the Mac capability line keeps wgpu=8 failed=0); that program checks agreement only and adds no identity line, so cells-mac.txt keeps `identities=2` and its sorted `^identity ` lines diff clean with identities-base.txt (the check 115:28 makes); the refusal at `omega/src/wgsl.rs:707-712` ("has no WGSL renderer yet") is gone, and the unit test that asserts it (`render_reduce_rejects_a_broadcast_reduce_epilogue`, wgsl.rs:1517-1540) is deleted with it, so `git grep -c 'has no WGSL renderer' -- omega/src` exits 1.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git ls-files omega/src/backend.rs | wc -l
expected_count: 1 line, exactly 0
existing ir: wgsl.rs:244-248, coreml/mod.rs:1-4, coreml/compile.rs:10,82, lib.rs:118, build.rs:42
shared lowering: render leaf per target over Dialect
unknown: understood
why_right: risk medium; wgpu has cell timing only (kv_scoreboard.rs:2601) so no scoreboard row can regress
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
Slice S20 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 6,719 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 150 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
- omega/ lines after this slice: 160,489 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 1,057 outside the capability.rs pair (card 121 removes its gates)

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S20 wgpu, coreml, mlx; backend.rs.** `UnsupportedOpKind` by name (`wgsl.rs:244-248`) becomes `Refused(shape)`; wgpu reduce uses the shared fold, so the broadcast-reduce epilogue that `omega/tests/wgsl_reduce_epilogue_fusion_parity.rs:47` ignores at base (WGSL refuses it, CUDA renders it, `cuda.rs:3820-3915` and `:3641-3762`, uniforms packed at `:1444-1503`) renders on wgpu too; coreml and mlx are one `render` leaf each; every remaining line of `backend.rs` (750, derived) and `backend/typed_feeds.rs` 65 goes (the cuda/hip/wgpu mods it declared were folded by S18-S19 and here), `backend.rs` itself is deleted. Owns D15 (C21 oracle is `xcrun coremlcompiler` plus the CPU evaluator, `coreml/mod.rs:1-4`, `coreml/compile.rs:10,82`) and `proxima_mlx` (`lib.rs:118`, `build.rs:42`). Deleted 6,719: wgpu 4,567 to 1,200 (3,367), wgsl/wgpu tests 1,221, wgsl goldens 1,214 (these are the 3 wgsl dirs; S1 ledger row C-wgpu), coreml+mlx 552 to 450 (102), `backend.rs` remainder 750, `typed_feeds.rs` 65. Validate: capability `wgpu=8 coreml=1 mlx=1` on Mac; the coreml cell writes the package to the absolute path `concat!(env!("CARGO_MANIFEST_DIR"), "/../target/coreml-cell/c21.mlpackage")` (cargo runs tests with omega/ as cwd; the edge today stages under a sha256 name, `omega/src/coreml/compile.rs:150`, so no fixed path exists unless this slice creates it), built by the coreml render leaf, and `xcrun coremlcompiler compile <repo>/target/coreml-cell/c21.mlpackage <repo>/target/coreml-cell/out; echo $?` expects `0`; `git ls-files omega/src/backend.rs | wc -l` expects 0; O4 proxima cfg count expects 0; pattern A expects 1,057 or less (= tests 606 + examples 311 + benches 97 + `lib.rs` 43).
