Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), verification runner 7: the two red land-gate rows, with their failure text. Budget: 20 minutes.

You are a runner. You must not edit, create, format, stage, commit or delete any file in the repository. Run only the commands below, then report.

Every shell command starts with `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 &&` welded in. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current && git diff --stat`. The toplevel must be that path and the branch card/proximaomega-88; if not, stop and say so.

Run 1, once, exactly as written, as one shell command (the omega test that failed in the gate's `proxima-omega lib test (default features)` row, alone, with its panic text):

`mkdir -p /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/verify && until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done; timeout -k 30s 15m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx git wt cargo test --profile gate -p proxima-omega --lib -- msl::tests::flat_grid_form::cached_attention_with_grouped_queries_past_the_thread_index_launches_its_pinned_width_and_compiles --exact --nocapture > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/verify/msl-one.log 2>&1; echo EXIT=$?`

Then run:
- `grep -E '^test result|^test msl|running [0-9]+ test' /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/verify/msl-one.log`
- `grep -n -A40 'panicked' /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/verify/msl-one.log | grep -v '^[0-9]*-\s*$' | head -80`
- `grep -n -B2 -A30 -- '--- stderr ---' /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/verify/msl-one.log | head -60`

Run 2, once, exactly as written, as one shell command (the gate's `proxima-onnx lib test (default features)` row, now that the bge-small model file it reads is back in the Hugging Face cache; the gate sources the checkpoint env at scripts/feature-target-gate.sh:43, so this does too):

`until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done; . scripts/host-checkpoint-env.sh && timeout -k 30s 15m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx git wt cargo val --profile gate -p proxima-onnx --lib --output plain > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/verify/onnx-lib.log 2>&1; echo EXIT=$?`

Then run:
- `grep -E '^(SUMMARY|FAIL)' /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/verify/onnx-lib.log`
- `grep -n -A12 'panicked' /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/verify/onnx-lib.log | head -40`

Do not rerun anything. Do not try to fix anything.

Report: both literal EXIT lines, every grep output verbatim (the metal compiler stderr in full if Run 1 failed), and the test counts each run printed.
