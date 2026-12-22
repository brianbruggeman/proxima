---
slotid: pending
crumb: ragd.tickets.proximaomega.89
id: PROXIMAOMEGA-89
kind: task
title: one capability table and one cell driver replace the per-backend parity matrix as the oracle
goal: PROXIMAOMEGA-88 O3 (every capability is a row with a cell-driving test)
criteria: O3
requires: none (first card)
artifacts:
  - omega/src/capability.rs (new): CAPABILITIES table of 24 rows, one Capability type; precedent proxima-model-interop/src/capability.rs:91,72,63,232
  - omega/tests/capability.rs (new): one #[test] fn cells(), rows x Config::targets(); cargo val shows no passing test output and rejects -- --nocapture, so cells() writes the `capabilities=24 ...` line, the `identity <cell> <hash>` lines, an `identities=<n>` line and, for every C18 cell, a `cache-hit <cell> hits=<h> lowers=<l> renders=<r>` line to the file named by env OMEGA_CELLS_OUT (each C18 cell plans the same Request twice and records the second run's deltas read from the kernel-cache and render counters that exist at base: lowered_cache stats, CUDA CacheKey hits, the wgpu per-plan map hits, Metal kernel_identity cache), and asserts the host's expected capabilities line itself (a mismatch fails the test)
  - specs/omega-30k/{host-facts.txt,parity-ledger.tsv,identities-base.txt,identities-count.txt,struct-literals-base.txt,cache-hits-base.txt} (new). identities-base.txt is written by `grep "^identity " specs/omega-30k/cells-mac.txt | sort > specs/omega-30k/identities-base.txt` on the Mac cells file of the base run (sorted, so cards 94, 103 and 104 diff a sorted stream); identities-count.txt is `grep "^identities=" specs/omega-30k/cells-mac.txt` (its own line, the capabilities line has no identities= field)
  - specs/omega-30k/scan.sh: struct-literal pass (D16) only, a separate mode `sh specs/omega-30k/scan.sh --struct-literals specs/omega-30k/struct-literals-base.txt` that writes struct-literals-base.txt (tab-separated: struct, field, target; one line per struct-literal field, so card 119 joins struct-fields.tsv on the first two columns) and never the five frozen scans (so ac (c) stays 729); every line names a Request or Config field or a C-row and the output includes has_output_placements and fuse_cached_attention (ac (e)); the Codec rule is present at scan.sh:77 (NOT-OMEGA ^(msl::)?Codec) before the C11 rule at :115 and paths-base.txt:195 reads msl::Codec NOT-OMEGA; verify, do not append
  - specs/omega-30k/surface-tip.txt: present at :199-202 (Capability, Outcome, CAPABILITIES, cells; 200 items in the file); verify, do not append, or card 96 counts 204
ac:
  - (r7 #8 note) the 10 Codec rewrite lines are rewritten by card 120; this card verifies the scan rule only.
  - (a) Mac, base feature names: the acceptance command prints the line under expected_count.
  - (b) Versailles, base names: OMEGA_CELLS_OUT=specs/omega-30k/cells-versailles.txt PATH=$HOME/.cargo/bin cargo val -p proxima-omega --no-default-features --profile gate --features std,cpu,cuda-driver,wgpu-backend,train,instrument --test capability --output plain > specs/omega-30k/val-versailles.log 2>&1; echo EXIT=$? prints EXIT=0 and cells-versailles.txt holds capabilities=24  cells host=versailles cpu=5 metal=0 cuda=16 wgpu=8 coreml=0 mlx=0 hip-listed=3 nodevice=0 passed=29 failed=0 (wgpu=0 nodevice=8 passed=21 when host-facts.txt records no wgpu adapter).
  - (c) scan: sh specs/omega-30k/scan.sh "$TMPDIR/paths-s1.txt" 2>&1 >/dev/null | tail -1 prints UNMAPPED=0; the tally prints C11 29, NOT-OMEGA 67, 729.
  - (e) sh specs/omega-30k/scan.sh --struct-literals specs/omega-30k/struct-literals-base.txt prints UNMAPPED=0 and grep -cE "has_output_placements|fuse_cached_attention" specs/omega-30k/struct-literals-base.txt is at least 2.
  - (f) D14 baseline: grep '^cache-hit ' specs/omega-30k/cells-mac.txt | sort > specs/omega-30k/cache-hits-base.txt; grep -c . specs/omega-30k/cache-hits-base.txt prints n >= 1 (zero is red) and the file records the base hits, lowers and renders per cell (the base renders value is whatever the leaf does today, not asserted); the count and the cell names are what card 93 compares, and card 93 asserts renders=0 on every hit at the tip (D14, SPEC.md:273).
  - (d) a row with zero cells on every host is red; no #[ignore], no Unimplemented; a missing fact is Refused(shape).
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2: git diff --numstat 86351f7bc HEAD -- . ':!omega' ':!specs/omega-30k' | awk '{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: OMEGA_CELLS_OUT=specs/omega-30k/cells-mac.txt git wt cargo val -p proxima-omega --profile gate --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability --output plain > specs/omega-30k/val-mac.log 2>&1; echo EXIT=$?
expected_count: the command prints EXIT=0; specs/omega-30k/cells-mac.txt (written by cells() when OMEGA_CELLS_OUT is set) holds exactly the line `capabilities=24  cells host=mac cpu=5 metal=20 cuda=0 wgpu=8 coreml=1 mlx=1 hip-listed=0 nodevice=0 passed=35 failed=0` (grep -cxF prints 1); specs/omega-30k/val-mac.log holds the line `SUMMARY  passed=1 failed=0` (two spaces, cargo val --output plain)
existing ir: proxima-model-interop/src/capability.rs:91,72,63,232 (the one-table, one-driver precedent)
shared lowering: none touched; cells assert against the CPU evaluator
unknown: partial (the Versailles wgpu adapter is unmeasured; host-facts.txt records it first)
why_right: risk medium because the C12 and C24 Metal-only cells need real device state; every later card is validated by this oracle, so it lands first and its numbers are recorded at base before any code moves
epic: PROXIMAOMEGA-88
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (shared epic worktree)
stage: todo
status: open
area_expert: omega-ir-expert
postmortem_expert: postmortem
size: small
risk: med
bound_minutes: 20
worker_tier: sonnet
base: 86351f7bc (main and merge-base on 2026-12-20; omega/ 310656 lines by git ls-files omega | xargs cat | wc -l)
---
Slice S1 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 0 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 900 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
- omega/ lines after this slice: 311,556 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 3,388 outside the capability.rs pair; the pair's own lines (omega/src/capability.rs 6 and omega/tests/capability.rs 36 in the tree on 2026-12-20, both files still in progress) are measured and written here at land, and card 121 removes them (121:16). Measured at land on 2026-12-20 (PROXIMAOMEGA-89.land.md): omega/ 312,570 lines, 1,014 above 311,556, so (x) is red and card 90 re-sizes from 312,570; the pair holds 1,902 lines (src 211, tests 1,691) and 91 pattern A lines (src 6, tests 85), with 3,388 outside it

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S1 oracle.** Collapses the per-backend `omega/tests` parity matrix onto one `CAPABILITIES: &[Capability]` table and one `fn cells()` (precedent `proxima-model-interop/src/capability.rs:91,72,63,232`). Owns: D9, D10, D16; r7 #8 (Codec: rewrite lines are `omega::msl::Codec` at `proxima-model-interop/tests/gemma4_cuda_emit_reuse.rs:13`, `omega::Codec` at `examples/norm_variant_ab.rs:83,182,321,529,573,578,579,580` and `src/serving_settings.rs:1938` = 10 lines in 3 files; the `scan.sh` Codec rule already sits at `scan.sh:77`, mapping `paths-base.txt:195`) and r7 #12 (C10 cite `examples/ouro_loopcd_lab.rs:61`, C17 cite `examples/gguf_generate.rs:897`, both in the table's `consumers` data, SPEC §3). Behaviour to keep: a row with zero cells on every host is red; no `#[ignore]`, no `Unimplemented`; a missing fact is `Refused(shape)`; cells assert against the CPU evaluator; the C11 cells print `identity <cell> <hash>` lines and `identities=<n>`, recorded at base in `specs/omega-30k/identities-base.txt`. Files: new `omega/src/capability.rs`, `omega/tests/capability.rs`, `specs/omega-30k/{host-facts.txt,parity-ledger.tsv,identities-base.txt}`; S1 implements the four capability items already listed in `surface-tip.txt:199-202`. Ledger: each of the 77 parity files and each of the 9 golden dirs (`cuda_{elementwise,leaf,reduce}_golden`, `msl_{elementwise,leaf,reduce}_golden`, `wgsl_{elementwise,leaf,reduce}_golden`) maps to a C-row; a deleted file with no row is red. `scan.sh` gains the struct-literal pass (D16: fields consumers write into omega structs, each becomes a `Request`/`Config` field or a row). Added 900: capability.rs 300 (24 rows of data) + cell driver 600 (24 programs, one per row), above 300 because each row needs its own program and the driver iterates rows x targets. Rows: all 24. Validate (Mac, base feature names, because `leaf-*` exist only after S27): `git wt cargo val -p proxima-omega --profile gate --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability` expects `capabilities=24  cells host=mac cpu=5 metal=20 cuda=0 wgpu=8 coreml=1 mlx=1 hip-listed=0 nodevice=0 passed=35 failed=0`. Validate (Versailles, base names): `PATH=$HOME/.cargo/bin cargo val -p proxima-omega --no-default-features --profile gate --features std,cpu,cuda-driver,wgpu-backend,train --test capability` expects `capabilities=24  cells host=versailles cpu=5 metal=0 cuda=16 wgpu=8 coreml=0 mlx=0 hip-listed=3 nodevice=0 passed=29 failed=0` (cards that run it before card 95 lands add `,instrument`, as PROXIMAOMEGA-89.card.md:19 does: 89, 91-94 and 123, which card 95 requires, and 118, which may land first; at base the C16 CUDA cell needs it, backend.rs:3224; card 95 removes that need, 95:24 and SPEC.md:163, so from card 95 on this command runs as written); when `host-facts.txt` records no wgpu adapter the line is `wgpu=0 nodevice=8 passed=21`. Scan: `sh specs/omega-30k/scan.sh "$TMPDIR/paths-s1.txt" 2>&1 >/dev/null | tail -1` expects `UNMAPPED=0` (the count goes to stderr, `scan.sh`); tally `awk -F'\t' '!/^#/{c[$3]++; n++} END{for(k in c) print k, c[k]; print n}' "$TMPDIR/paths-s1.txt" | grep -E '^(C11 |NOT-OMEGA |729$)'` expects `C11 29`, `NOT-OMEGA 67`, `729` (regenerated after the Codec rule). Risk: medium, the C12/C24 Metal-only cells need real device state.
