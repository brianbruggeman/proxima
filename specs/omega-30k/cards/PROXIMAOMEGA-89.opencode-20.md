Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), runner 20: the doc cites and the land gate again, on the card branch rebased onto the moved main. Budget: 20 minutes of your own work; the gate itself may take up to 30.

Why: runner 19 passed every land check at ef1537fbc on base 86351f7bc. Main then gained 11 commits from another session (proxima-protocols, docs/proxima-vs-x, ai_docs, Cargo.lock; none touches omega/ or specs/omega-30k), so the card branch was rebased onto main 731143eb30822a141f84ea64503d5b865fefe81c. The omega/ tree is unchanged (2a9183aefbb7a00ccf8595a5a8128c0d160b7fdb), but the comparison pages the doc-cite test reads changed, and the gate must run against the new merge-base.

You run commands and report; you edit, commit, rebase, merge and push nothing. No Perl, no Python. Logs go under /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/land/. Weld `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 &&` onto every command.

First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse HEAD HEAD:omega && git merge-base main HEAD && git status --short --untracked-files=no | grep -c .` must print e7b03f9d380ee06ab8daf98c7e85a13185c10ecb, 2a9183aefbb7a00ccf8595a5a8128c0d160b7fdb, 731143eb30822a141f84ea64503d5b865fefe81c and 0. If HEAD or the merge-base differ, stop and say so.

Pin `base=731143eb30822a141f84ea64503d5b865fefe81c`.

Before each cargo command wait for other builds: `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done;`.

1. doc cites: `timeout -k 30s 15m git wt cargo val -p proxima-numeric --test doc_citations --output plain > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/land/step7-doc-citations-rebased.log 2>&1; echo EXIT=$?` = EXIT=0, and `grep -c '^SUMMARY  passed=34 failed=0 ignored=0 not_run=0 ' <that log>` = 1. If the count differs, report the SUMMARY line and every FAIL line.
2. land gate: `PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx timeout -k 30s 30m scripts/feature-target-gate.sh $base > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/land/step8-feature-target-gate-rebased.log 2>&1; echo EXIT=$?` = EXIT=0; report `grep -c '^== ' <log>` (N, zero is red), `grep -c 'FAIL' <log>` (must be 0), the line naming the tree as `clean` or `dirty` (it must say `e7b03f9d3 clean`), the `selected` lines, and the last line (`feature-target-gate: ok (N checks run)`).

A red step is reported with its first 20 error lines; do not fix anything. Report each step's command, EXIT and printed lines.
