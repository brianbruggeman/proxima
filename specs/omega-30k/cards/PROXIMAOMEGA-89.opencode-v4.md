Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), verification runner 4: doc citations (plan verification 9). Budget: 20 minutes.

You are a runner. You must not edit, create, format, stage, commit or delete any file in the repository. Run only the commands below, then report.

Every shell command starts with `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 &&` welded in. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current && git diff --stat`. The toplevel must be that path and the branch card/proximaomega-88; if not, stop and say so.

Run once, exactly as written, as one shell command:

`mkdir -p /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/verify && until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done; timeout -k 30s 15m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx git wt cargo val -p proxima-numeric --test doc_citations --output plain > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/verify/doc.log 2>&1; echo EXIT=$?`

Then run:
- `grep -c '^SUMMARY  passed=35 failed=0 ignored=0 not_run=0 ' /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/verify/doc.log`
- `grep -E '^(SUMMARY|FAIL)' /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/verify/doc.log`

If EXIT is not 0, also run `grep -nE 'panicked|stale|cite|expected|found' /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/verify/doc.log | head -60`.

Do not rerun anything. Do not try to fix anything.

Report: the literal EXIT line, both grep outputs, and for a failure every doc file:line the log names, with the source file:line it cites.
