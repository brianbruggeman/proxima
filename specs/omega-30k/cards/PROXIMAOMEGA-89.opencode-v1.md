Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), verification runner 1: compile coverage (plan verification 2). Budget: 25 minutes.

You are a runner. Do not edit, create, format, stage, commit or delete any file in the repository. Only run the commands below and report.

Every shell command starts with `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 &&` welded in. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current && sysctl -n vm.loadavg`. The toplevel must be that path and the branch card/proximaomega-88; otherwise stop and say so.

Logs go under `/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/verify/` (run `mkdir -p` on it first). Use this target dir for every run: `CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/target` (it is warm from the writers).

Run these three, in this order, one at a time. Each command must be run exactly as written, as a single shell command:

(b) `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done; timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/target cargo check -j 4 -p proxima-omega --tests > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/verify/check-default.log 2>&1; echo EXIT=$?`

(c) `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done; timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/target cargo check -j 4 -p proxima-omega --no-default-features --features std,cpu,cuda-driver,wgpu-backend,train --tests > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/verify/check-cuda.log 2>&1; echo EXIT=$?`

(a) `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done; timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/target cargo clippy -j 4 -p proxima-omega --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --tests -- -D warnings > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/verify/clippy-mac-tests.log 2>&1; echo EXIT=$?`

Each command is run once. Do not rerun anything, and do not try to fix a failure.

After each one, run `grep -cE '^(error|warning)(\[|:)' <its log>` and, if EXIT is not 0, `grep -nE -A6 '^error(\[|:)' <its log> | head -60`.

Report: the literal EXIT line of each run, the error and warning counts, and for each failing run the first error blocks, each with the file:line it names. For clippy (a), also list every distinct file path named in an error line: `grep -oE '^ *--> [^:]+' <log> | sort | uniq -c`.
