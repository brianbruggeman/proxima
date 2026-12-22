# PROXIMAOMEGA-130 land record

Measured 2026-12-22 at 187853b97 (the gated commit) over card base c154a7cb5; main was 8a18bbb93. Code commits: 63da6abd1 (the llama wait ends when the server exits), c6040a6bf (same-output trim). 63da6abd1 replaced 28825cdab before any land: the same kv_scoreboard.rs, with the doc page's citations added. `omega/` is unchanged by this card. Logs under ~/.cache/proxima-onnx/proximaomega-130/.

| row | measured | source |
|---|---|---|
| (a) the new test | `SUMMARY  passed=1 failed=0 ignored=0 not_run=0`, run by writer 1 and again by the reviewer | writer-1/check2.log, review-1/a1.log |
| (a) whole example | 146 passed at the base, 147 passed and 0 failed after each commit | writer-1/check3.log, review-1/a2.log, review-7/kv-scoreboard.log |
| (b) Mac rebuild | EXIT=0, `Finished` in 53.79 s; kv_scoreboard 0ad87a77a094a5aea7ea2007c375f096ba1ec8ca6cea49fb294886a25077b066; decode_gbps_baseline cb284b3b... unchanged | land/mac-build.log, land-notes.txt |
| (b) Versailles rebuild | CARGO_EXIT=0, `Finished` in 1m 10s; kv_scoreboard a5d835d65727f579840587111eecc57f6e33b940cc5224aea9e2741fa70a2582; decode_gbps_baseline 0f46ba26... unchanged | /mnt/data4/bix-onnx/omega-base-86351f7bc/card130-build.log, land-notes.txt |
| (b) Mac flint run | rc=0, wall 354 s; 4 llama `run` records of 0.538, 0.536, 0.528 and 0.537 s (180 s each before), exit_status 1; 3 raw.tsv llama rows (the warm-up has none) with exit_code 1 and `exited before /health answered`; `never became healthy` on 0; the same 26 keys as card 90's records | runs/O5-mac-flint-130check-F32-short |
| (c) no reflow | every old range inside ac (c)(1)'s list, the test one pure insertion; added lines 47 and 47 for the first commit, 69 and 69 for both, cmp 0 | reviews/card-130-commit-2-r1.review.json |
| (d) O2, trailer sum | `15 -3` (n > 0, a-d <= 0); kv_scoreboard.rs `47 13`, then `22 48`, net +8 | the ac (d) command at 187853b97 |
| (e) clippy | `--features std --examples -- -D warnings` EXIT=0 after each commit | writer-1/check1.log, writer-2/clippy.log |
| (e) land gate | `187853b97 clean`; 66 rows, 0 FAIL, `ok (66 checks run)`; proxima-model-interop lib `--features std` ok (1184 tests run), doc_citations ok (34 tests run), both omega Metal fixture rows ok | land/feature-target-gate.log |
| doc cites, per commit | `passed=34 failed=0` with each commit's own code and page | ~/repos/proximaomega-130-work/cites/c1.log, c2.log |
| format guard | `numeric-format-guard: files=1 increases=0` on each code commit | run at each commit |

The Mac flint run holds no timing comparison: b11671 cannot load flint, so all 6 raw.tsv rows are marked INVALID, and the run shows only how fast and under what note a llama row that cannot start is recorded. Not measured: a mutation run of the test's `cat` half (reading waitid's return value in place of `si_pid()`); two reviewers judged by reading that it fails.

The owner approved running this card and card 90's remaining runs through Workflow agents on 2026-12-22, without a push (cycle.md).
