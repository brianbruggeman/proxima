# PROXIMAOMEGA-129 land record

Measured 2026-12-21 on the Mac at 57544a8b5ff26ce05a292e3c7bf6fb834ddfc8bc, the card's HEAD over base 756a0726c (card 89's land; main and the merge-base). Commits: 385a4fbf5 (host-file tests run behind host-checkpoints), ec51ce940 (drop the unused omega::mlx import), 57544a8b5 (records and the O2 trailer form). `HEAD:omega` is 2a9183aefbb7a00ccf8595a5a8128c0d160b7fdb, unchanged from card 89. Rows (e)-(i), (z) and the doc cites: land runner 3b (PROXIMAOMEGA-129.opencode-3.md; the coordinator opened each log); the gate: runner 4 (PROXIMAOMEGA-129.opencode-4.md). Logs under ~/.cache/proxima-onnx/proximaomega-129/ (land/, writer-1/, writer-2/).

| row | measured | source |
|---|---|---|
| (a) host run | `SUMMARY  passed=1816 failed=0 ignored=0 not_run=0`, the 8 host-file tests PASS | writer-2/check5.log:1819 |
| (b) CI run | `SUMMARY  passed=1808 failed=0 ignored=0 not_run=0`, none of the 8 compiled; `#[ignore` grep and the case-insensitive skip grep both exit 1 | writer-2/check6.log:1812, land/i-greps.log |
| (c) tripwire | `epilogue_fuse_alloc: bound_epilogued_reduces=7`, assert N > 0 at epilogue_fuse_alloc.rs:203-206 | writer-2/check4.log |
| (d) consumers | proxima-model-interop `--features mlx-gdn --lib` and default `--lib` both Finished, EXIT=0 | writer-1/interop-mlxgdn.log, interop-default.log |
| (e) O2, trailer sum | `11 -11` (n > 0, a-d <= 0); `git diff --numstat 756a0726c HEAD` also `11 -11`; the owner's form from 86351f7bc prints `38 1488`, which is the 11 commits without the trailer (`49 1499` by --invert-grep) plus this card's -11 (TASKS.md:188) | land/e-o2.log |
| (f) format guard | `numeric-format-guard: files=8 increases=0` over 756a0726c..HEAD | land/f-guard.log |
| (g) scan | UNMAPPED=0; the diff with paths-base.txt prints exactly `> s1	mlx	C22` | land/g-scan.log, land/g-diff.log |
| (h) format and gate rows | rustfmt --check on the 8 files EXIT=0, 0 `Diff in`; generate/mod.rs numstat from 86351f7bc `28	28`; gate :116 holds `"proxima-onnx:std,host-checkpoints"`, :139 `"proxima-onnx:@libtestrun:host-checkpoints"`; 507 lines at base and HEAD; `bash -n` EXIT=0; clippy default and host-checkpoints EXIT=0 | land/h-fmt.log, writer-2/check3-default.log, check3-host.log |
| (i) records | `generate/mod.rs:118` grep exits 1; 39 cards 90-128 carry the trailer (y) row; only cards 89 and 129 hold `git diff --numstat 86351f7bc HEAD` | land/i-greps.log |
| (z) trailers | 3 of the 3 commits over 756a0726c carry `Epic: PROXIMAOMEGA-88` | runner 3b step 6 |
| omega/ | `HEAD:omega` 2a9183aefbb7a00ccf8595a5a8128c0d160b7fdb; 312,570 lines, unchanged (card 90 re-sizes from it) | runner 3b step 7 |
| doc cites | `SUMMARY  passed=34 failed=0 ignored=0 not_run=0` (docs/proxima-vs-x/omega-vs-mlx.md:20 changed) | land/step8-doc-citations.log |
| land gate | `feature-target-gate: 57544a8b5 clean`; `gate script changed; selecting every crate`; 66 rows, 0 FAIL, `ok (66 checks run)`; `proxima-onnx --features std,host-checkpoints ... ok` and `proxima-onnx lib test --features host-checkpoints ... ok (281 tests run)`; the omega Metal fixture rows ok | land/step9-feature-target-gate.log |

Runner 3 stopped at its first command on a correct tree: the brief listed "the card branch's HEAD, 756a0726c... and 0", which it read as one expected sha. The line now numbers the three values (opencode-3.md:5) and runner 3b ran every step. The push of local main to origin was refused twice by the auto-mode classifier on 2026-12-21; local main carries cards 89 and 129 until the owner approves it.
