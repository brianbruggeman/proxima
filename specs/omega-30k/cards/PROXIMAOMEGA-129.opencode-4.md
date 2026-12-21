Card PROXIMAOMEGA-129 (epic PROXIMAOMEGA-88), runner 4: the land gate only (brief opencode-3 step 9). Budget: 2 minutes of your own work; the gate itself takes up to 28 minutes, because the card changes scripts/feature-target-gate.sh and the gate then selects every crate.

You run commands and report; you edit, commit, merge and push nothing. No Perl, no Python. Weld `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 &&` onto every command.

First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse HEAD && git status --porcelain | grep -c .` must print two lines: (1) 57544a8b5ff26ce05a292e3c7bf6fb834ddfc8bc; (2) 0 (grep -c exits 1 on a count of 0; that is the clean answer). Any other line: stop and say so.

Then run exactly one command, once:
`cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done; PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx timeout -k 30s 28m scripts/feature-target-gate.sh 756a0726cb7125fc688fc35a724f2bc0da6aed13 > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-129/land/step9-feature-target-gate.log 2>&1; echo EXIT=$?`

Do not run it twice, and run nothing else that builds.

Report: EXIT; `grep -c '^== '` on the log (N, zero is red); `grep -c 'FAIL'` on the log (must be 0); the line starting `feature-target-gate: 57544a8b5` (it must say `clean`); the `selected` lines; the lines for rows `proxima-onnx:std,host-checkpoints` and `proxima-onnx:@libtestrun:host-checkpoints`; and the last line of the log. A red run is reported with its first 20 error lines; fix nothing.
