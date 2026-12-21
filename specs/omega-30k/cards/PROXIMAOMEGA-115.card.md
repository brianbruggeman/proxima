---
slotid: pending
crumb: ragd.tickets.proximaomega.115
id: PROXIMAOMEGA-115
kind: task
title: cleanups cut 39 Cargo features to 12 tiers and leaves, runtime toml to Config defaults, and build.rs to leaf cfgs
goal: PROXIMAOMEGA-88 O4 (pattern B 0) and O6 (gate rows ok)
criteria: O1, O4, O6
requires: PROXIMAOMEGA-110, PROXIMAOMEGA-114, PROXIMAOMEGA-127, PROXIMAOMEGA-128
artifacts:
  - omega/Cargo.toml:15-459 39 features to 12 (std, instrument, train, alloc, cpu, cuda, leaf-{metal,cuda,hip,wgpu,coreml,mlx}); omega-runtime.toml 867 to Config defaults; build.rs 969 to 150; mlx-gdn (Cargo.toml:23, passed through at proxima-model-interop/Cargo.toml:154) becomes leaf-mlx (SPEC.md:122)
  - specs/algebra-monomorphization.md 288 shrinks; README
  - 26 forward lines in proxima-model-interop/Cargo.toml (:82,142,154,165,172,192,205,212,218,221,229,238,250,255,265,267,269,271,273,275,278,290,293,295) and tools/proxima-cli/Cargo.toml:26,28 renamed
  - scripts/feature-target-gate.sh:96-111,127,148-150 (20 rows) mapped per D2; 6 rows go, 14 remain (D2 mapping, TASKS.md:95)
  - Cargo.toml:503 (root [dev-dependencies], omega = { package = "proxima-omega", features = ["metal", "instrument"] }) renamed to features = ["leaf-metal", "instrument"]; one line, nets zero in O2
  - every manifest that depends on proxima-omega resolves against the 12 tip features: Cargo.toml:503, proxima-model-interop/Cargo.toml:319, tools/candle-arm/Cargo.toml:25, tools/proxima-cli/Cargo.toml:45, tools/proxima-vm/Cargo.toml:54, tools/torch-arm/Cargo.toml:24 (the last four list only cpu and std, which stay; renamed where not)
  - scripts/omega-feature-matrix.sh (run by .github/workflows/proxima-tensor.yml:215) probes the 12 tip features instead of the metal-* features, and the feature name on .github/workflows/proxima-tensor.yml:231 and scripts/omega-train-gate.sh is renamed to leaf-metal (absorbed from the dropped card 128; counted one for one in O2)
  - the 6 sized constants of card 128 take their values from Config defaults or literals in omega/src/sized.rs before build.rs is cut to 150 lines (card 128 owns the choice; this card only deletes the generator)
  - specs/omega-30k/O3-mac.txt and O3-versailles.txt (new): the S1 capability commands with the tip feature names; cargo val rejects -- --nocapture, so each runs with OMEGA_CELLS_OUT=specs/omega-30k/O3-<host>.txt (cells() writes the capabilities=24 line there, card 89) and --output plain > specs/omega-30k/O3-<host>.log 2>&1 (commands under ac (c) and (d)); acceptance.sh:38-39 greps the capabilities=24 line in O3-<host>.txt
  - specs/omega-30k/O6-gate.txt (new): scripts/feature-target-gate.sh 86351f7bc > specs/omega-30k/O6-gate.txt 2>&1; acceptance.sh counts the 14 proxima-omega row results and zero SELECTED-NOTHING
  - specs/omega-30k/O6-checks.txt (new): the five O6 cargo check lines of SPEC section 6, run as one block that truncates first: { check1; check2; check3; check4; check5; } > specs/omega-30k/O6-checks.txt 2>&1 (a rerun never doubles the Finished lines), rerun here after the feature rename; 5 Finished
  - docs lines naming omega features, repointed to the tip feature names one for one: docs/omega/03-train.md:67 and docs/proxima-vs-x/omega-vs-pytorch.md:192 (--features metal on proxima-omega to leaf-metal), docs/proxima-vs-x/omega-vs-llvmlite.md:44-46 (alloc, cuda-driver, wgpu-backend to alloc, leaf-cuda, leaf-wgpu); docs/omega/00-hello-tensor.md:88,104 and README.md:58 name the proxima-cli feature metal (tools/proxima-cli/Cargo.toml:28), which keeps resolving; the env names OMEGA_ENGINE and OMEGA_GPU_DRIVER (docs/omega/00-hello-tensor.md:89, 01-config.md:40) are read by Config at the tip or the doc lines are rewritten
  - specs/omega-30k/O5-base.tsv (rewritten only for slowed keys): the row of each one-run base repeat at 86351f7bc replaces that key's row; the file keeps 48 rows (SPEC.md:225)
ac:
  - (a) scripts/feature-target-gate.sh --list 86351f7bc | grep -c 'proxima-omega:' prints 14 (the base argument keeps the list stable once origin/main holds the epic, scripts/feature-target-gate.sh:61,328-334); grep -E '^== proxima-omega ' specs/omega-30k/O6-gate.txt | grep -v 'fixture tests' | grep -cE ' \.\.\. ok( |$)' prints 14; grep -c SELECTED-NOTHING specs/omega-30k/O6-gate.txt prints 0.
  - (b) the forwards-resolve command prints 0 unresolved names, and every forward deleted instead of renamed has a row in consumer-features.tsv (card 127).
  - (f) every manifest naming proxima-omega resolves: for each of the 6 manifests above, grep -E 'proxima-omega|package = "proxima-omega"' <manifest> | grep -oE 'features = \[[^]]*\]' | grep -oE '"[a-z0-9_-]+"' | tr -d '"' | sort -u | comm -23 - <(awk '/^\[features\]/{f=1;next}/^\[/{f=0} f&&/^[a-z0-9_-]+ *=/{sub(/ *=.*/,"");print}' omega/Cargo.toml | sort -u) prints nothing; git grep -n 'features = \["metal"' -- Cargo.toml exits 1; and the five O6 cargo check lines in O6-checks.txt are 5 Finished (cargo resolves the workspace, so a stale feature on any dependency line fails them).
  - (h) O5 (final, after the last code-changing card; 115 turns omega-runtime.toml and build.rs sizing into Config defaults, omega/omega-runtime.toml:1-2, omega/build.rs:239-259): re-run the Mac 24 and Versailles 24 scoreboard loop of SPEC section 6, reduce each run directory with sh specs/omega-30k/O5-reduce.sh, write specs/omega-30k/O5-tip.tsv, and sh specs/omega-30k/O5-compare.sh specs/omega-30k/O5-base.tsv specs/omega-30k/O5-tip.tsv prints exactly O5 ok; the identity diff of card 103 run on this card's own capability run (grep "^identity " specs/omega-30k/O3-mac.txt, the file ac (c) writes, sorted, diffed with identities-base.txt) prints 0 lines, and grep -c "^identity " specs/omega-30k/O3-mac.txt equals the count in identities-count.txt (zero lines is red, not a vacuous 0). Repeat rule (SPEC.md:225): for a slowdown within 5% of base the repeat is exactly one base run at 86351f7bc (the card 90 binaries, rebuilt from that sha if reaped) and one tip run, alternating, on the same host, one model load at a time under scripts/guard-run.sh (Mac model loads serialized); the O5-reduce.sh row of each repeat run replaces that key's row in O5-base.tsv and O5-tip.tsv, and each file keeps 48 rows, one per key; the first-run rows are logged in the card at land; acceptance.sh:70-72 then reads the replaced rows and O5-compare.sh is applied to them, and missing evidence blocks acceptance until remeasured. O5-compare.sh fails a key whose prefill_ms or decode_ms_per_token is above its base value (O5-compare.sh:20), so each of the two timings is <= base.
  - (i) the omega fixture block scripts/feature-target-gate.sh:462-465 (omega_fixture_sets) no longer names a deleted omega/tests file or the feature metal-grouped-gemm (card 125 verifies the whole gate; this card removes the feature name), git grep -c omega_fixture_sets -- scripts/feature-target-gate.sh prints a block that names only files that exist.
  - (g) git grep -nE 'metal-packed-row-nsg2|train_step_llama|metal_vs_cpu|q4k_matvec_nsg_probe' -- scripts .github exits 1, sh -n on each edited script exits 0, and the omega features named in scripts/omega-feature-matrix.sh all appear in omega/Cargo.toml.
  - (c) Mac: OMEGA_CELLS_OUT=specs/omega-30k/O3-mac.txt git wt cargo val -p proxima-omega --profile gate --features std,cpu,leaf-metal,leaf-wgpu,leaf-coreml,leaf-mlx,instrument,train --test capability --output plain > specs/omega-30k/O3-mac.log 2>&1; echo EXIT=$? prints EXIT=0, O3-mac.txt holds the line capabilities=24  cells host=mac cpu=5 metal=20 cuda=0 wgpu=8 coreml=1 mlx=1 hip-listed=0 nodevice=0 passed=35 failed=0 and O3-mac.log holds `SUMMARY  passed=1 failed=0` (two spaces); pattern B 0.
  - (d) Versailles: OMEGA_CELLS_OUT=specs/omega-30k/O3-versailles.txt PATH=$HOME/.cargo/bin cargo val -p proxima-omega --no-default-features --profile gate --features std,cpu,leaf-cuda,leaf-hip,leaf-wgpu,train --test capability --output plain > specs/omega-30k/O3-versailles.log 2>&1; echo EXIT=$? prints EXIT=0, O3-versailles.txt holds the Versailles line of card 89 (the wgpu=8 passed=29 line, or the nodevice=8 passed=21 line host-facts.txt selects) and O3-versailles.log holds `SUMMARY  passed=1 failed=0`. The Versailles line holds hip-listed=3, the listed HIP cells, counted outside passed (SPEC.md:160,165).
  - (j) docs features resolve: every --features list on a command with -p proxima-omega in docs/omega and docs/proxima-vs-x names only features in the omega/Cargo.toml [features] table (the awk of ac (f)); git grep -nE 'proxima-omega.*--features[ =]"?(metal|wgpu-backend|cuda-driver)' -- docs exits 1; git grep -c 'OMEGA_ENGINE' -- omega/src prints at least 1 whenever docs/omega/01-config.md names it.
  - (k) D2 (SPEC.md:261) row :102: scripts/feature-target-gate.sh:102 `instrument,alloc-count,metal-attn-variants` becomes `instrument` (the zero-allocation checks ride the cell test via the Counters allocation counters, the attention variants are Config values): git grep -nE "alloc-count|metal-attn-variants" -- scripts/feature-target-gate.sh exits 1.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the after-line count under Lines, written into the card at land.
  - (y) O2: git diff --numstat 86351f7bc HEAD -- . ':!omega' ':!specs/omega-30k' | awk '{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: scripts/feature-target-gate.sh --list 86351f7bc | grep -c 'proxima-omega:'
expected_count: 1 line, exactly 14 (20 - 2 - 4 per TASKS.md:95; if a recount differs the card stops and changes acceptance.sh:95 in the same commit; the 14 is pinned there as `"$rows" -eq 14 ] && [ "${gate:-0}" -eq 14`, the row count is read at :79)
existing ir: omega/Cargo.toml:15-459, scripts/feature-target-gate.sh:96-111,127,148-150
shared lowering: none
unknown: partial (14 is derived)
why_right: risk medium; every consumer feature forward is renamed and checked to resolve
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
Card 117 owns the metal-* feature values; this card deletes the now-empty Cargo features. Slice S27 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 2,485 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 0 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 26
- omega/ lines after this slice: 28,581 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 0

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S27 cleanups.** 39 features (`Cargo.toml:15-459`) become tiers (`std`, `instrument`, `train`, `alloc`), `cpu` (`Cargo.toml:75`), the alloc-only emit `cuda` (`Cargo.toml:215`) plus `leaf-{metal,cuda,hip,wgpu,coreml,mlx}` = 12; `omega-runtime.toml` 867 to `Config` defaults; `build.rs` 969 to 150 (leaf cfgs only, check-cfg for `proxima_*` gone; the proxima cfg count has no `build.rs` exclusion); `specs/algebra-monomorphization.md` 288 shrinks; README. Owns D2 and the 26 forward lines in `proxima-model-interop/Cargo.toml:82,142,154,165,172,192,205,212,218,221,229,238,250,255,265,267,269,271,273,275,278,290,293,295` and `tools/proxima-cli/Cargo.toml:26,28` (rew 26, counted in O2, renamed to the tip features; 24 distinct names at base). Gate rows `scripts/feature-target-gate.sh:96-111,127,148-150` (20) map per D2: `:98 @nodefault:std,cuda`, `:105 train,cpu` and `:149 @nostd:alloc,cuda` are unchanged because `cuda` and `cpu` stay; `:99` to `leaf-cuda,leaf-wgpu`, `:100` to `leaf-wgpu`, `:101` to `leaf-cuda`, `:103` to `leaf-coreml`; `:102,:104,:106` to one `instrument`, `:107-:111` to one `leaf-metal`; 6 rows go, 14 remain (derived). Deleted 2,485 (measured total; the split 1,467 + 819 + 199 is derived, an estimate). Validate: `grep -c "\"proxima-omega:" scripts/feature-target-gate.sh` prints 20 at base (measured; recount before S27 starts) and exactly 14 after (20 - 6 rows removed; acceptance.sh:95 pins 14), all rows `ok`, zero `SELECTED-NOTHING`; forwards resolve: `cat proxima-model-interop/Cargo.toml tools/proxima-cli/Cargo.toml | grep -vE '^[[:space:]]*#' | grep -oE '"(omega[?]?|proxima-omega)/[a-z0-9_-]+"' | tr -d '"' | sed 's#.*/##' | sort -u | comm -23 - <(awk '/^\[features\]/{f=1;next}/^\[/{f=0} f&&/^[a-z0-9_-]+ *=/{sub(/ *=.*/,"");print}' omega/Cargo.toml | sort -u) | wc -l` expects `0` (base: 24 names, 39 features, 0 unresolved); capability command with `std,cpu,leaf-metal,leaf-wgpu,leaf-coreml,leaf-mlx,instrument,train`; pattern B 0.
