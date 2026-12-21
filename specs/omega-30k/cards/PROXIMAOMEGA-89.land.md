# PROXIMAOMEGA-89 land record

Measured 2026-12-20 on the Mac (versailles where named), epic worktree on 51466624a plus the card's uncommitted change after writer 17, the last omega/ edit; the commit hashes are written below as they land.

| row | measured | source |
|---|---|---|
| (x) omega/ lines | 312,570, red: 1,014 above the 311,556 under Lines (allowed 300); card 90 re-sizes from 312,570 (89:51) | `git ls-files omega \| xargs cat \| wc -l` |
| the pair's own lines | omega/src/capability.rs 211, omega/tests/capability.rs 1,691, 1,902 together (planned 280 and 600) | `wc -l` |
| O4 pattern A | 3,479 in omega, of which the pair holds 91 (src 6, tests 85) and 3,388 sit outside it, as 89:51 plans | acceptance.sh:46 regex, `grep -cE` per file |
| (a) Mac cells | `capabilities=24  cells host=mac cpu=5 metal=20 cuda=0 wgpu=8 coreml=1 mlx=1 hip-listed=0 nodevice=0 passed=35 failed=0`; val SUMMARY passed=1 (writer 17's run, after the codec read) | cells-mac.txt, val-mac.log |
| (b) versailles cells | `capabilities=24  cells host=versailles cpu=5 metal=0 cuda=16 wgpu=8 coreml=0 mlx=0 hip-listed=3 nodevice=0 passed=29 failed=0`; val SUMMARY passed=1; run by runner 18 on a scratch commit whose omega/ tree is 2a9183aefbb7a00ccf8595a5a8128c0d160b7fdb, card 89's whole code change | cells-versailles.txt, val-versailles.log |
| (d) rows | 24 rows; Mac zero-cell rows 1, versailles 8, zero on both hosts 0 | plan step 7 |
| identities | `identities=2` on each host (mac C11:metal and C11:wgpu; versailles C11:cuda and C11:wgpu); the C11:wgpu hash 36b504d1... is the same on both hosts | identities-base.txt, identities-count.txt, cells-versailles.txt |
| (f) cache hits | C18:metal hits=1 lowers=0 renders=0; C18:wgpu hits=0 lowers=0 renders=1 | cache-hits-base.txt |
| (c) scan | UNMAPPED=0, cmp with paths-base.txt 0, C11 29, NOT-OMEGA 67, 729 | plan step 3 |
| (e) struct literals | UNMAPPED=0, the rescan matches struct-literals-base.txt, 37 data lines, 2 with has_output_placements or fuse_cached_attention, 0 rows outside C1-C24 | plan step 4 |
| ledger | 86 rows, 0 outside C1-C24; the comm check against the parity test files runs at the card's HEAD, written below | plan step 5 |
| scan.sh | `git hash-object` ec90736f0bdc10fd2b6df1f34baf21efc8037552 | plan step 7 |
| rustfmt | EXIT=0, 0 `Diff in` lines on the pair | plan verification 1 |
| format guard | `numeric-format-guard: files=4 increases=0` over the whole code change as one commit (before writer 17: `omega/tests/capability.rs scalar-name +1 -0`) | plan step 6, run on the scratch commit |
| land gate | `feature-target-gate: ok (65 checks run)`, 0 FAIL (gate-3.log, after the default-feature fix, before writer 17); rerun at the card's HEAD written below | plan step 12 |

Split out on 2026-12-20: the proxima-onnx host-file test changes (net +62 lines outside omega/, which (y) forbids) and the unused `omega::mlx` import (whose removal drops the one C22 consumer key, so (c) would read 728) moved to PROXIMAOMEGA-129, which lands after this card and before card 90.

## At the card's HEAD

Measured 2026-12-21 on the Mac at ef1537fbc296ac3461607fc7a27b36f385d900a4. The card's commits over 51466624a: e3769935a (metal timed paths count their command buffers), 6367a4054 (the mlx cfg only with the bridge, built as c++20), 4f9904e20 (the capability test), ef1537fbc (these records). `HEAD:omega` is 2a9183aefbb7a00ccf8595a5a8128c0d160b7fdb, the tree runner 18 ran on versailles. Runner 19 (PROXIMAOMEGA-89.opencode-19.md) ran every row; the coordinator re-ran every row but the ledger, the doc cites and the gate.

| row | measured at HEAD | source |
|---|---|---|
| (x) omega/ lines | 312,570, unchanged and red as above | `git ls-files omega \| xargs cat \| wc -l` |
| (y) outside omega/ | `0 0` | `git diff --numstat 86351f7bc HEAD`, 89:25 form |
| (z) trailers | 42 of the 42 commits since 86351f7bc carry `Epic: PROXIMAOMEGA-88` | `git log --format=%B`, `git rev-list --count` |
| format guard | `numeric-format-guard: files=6 increases=0` over 86351f7bc..HEAD | runner 19 step 4 |
| (c) scan | UNMAPPED=0, cmp with paths-base.txt 0 | runner 19 step 5 |
| ledger | comm check prints 0 lines | runner 19 step 6 |
| doc cites | `SUMMARY  passed=34 failed=0 ignored=0 not_run=0` | ~/.cache/proxima-onnx/proximaomega-89/land/step7-doc-citations.log |
| land gate | `feature-target-gate: ef1537fbc clean`, 65 rows, 0 FAIL, `ok (65 checks run)` | ~/.cache/proxima-onnx/proximaomega-89/land/step8-feature-target-gate.log |

## After the rebase onto the moved main

Main moved to 731143eb30822a141f84ea64503d5b865fefe81c before the fast-forward: 11 commits from another session (proxima-protocols, docs/proxima-vs-x, ai_docs, Cargo.lock), none touching omega/ or specs/omega-30k and none cited by these records. The card branch was rebased onto it on 2026-12-21, so the hashes above are pre-rebase: the card's commits are now d4f9a733b, de00e5350, c04a4896e and f9530eb42, and a96977736 became e7b03f9d3. `HEAD:omega` is still 2a9183aefbb7a00ccf8595a5a8128c0d160b7fdb, and every omega/ and specs/ file equals the pre-rebase tree.

| row | measured at e7b03f9d3 against merge-base 731143eb3 | source |
|---|---|---|
| (x) omega/ lines | 312,570 | coordinator |
| (y) outside omega/ | `0 0` | coordinator |
| (z) trailers | 43 of 43 | coordinator |
| format guard | `numeric-format-guard: files=6 increases=0` | coordinator |
| doc cites | `SUMMARY  passed=34 failed=0 ignored=0 not_run=0` | runner 20 (PROXIMAOMEGA-89.opencode-20.md), ~/.cache/proxima-onnx/proximaomega-89/land/step7-doc-citations-rebased.log |
| land gate | `feature-target-gate: e7b03f9d3 clean`, 65 rows, 0 FAIL, `ok (65 checks run)` | runner 20, ~/.cache/proxima-onnx/proximaomega-89/land/step8-feature-target-gate-rebased.log |
