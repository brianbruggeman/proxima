Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), verification runner 2: the Mac prebuild of plan verification 6. Budget: 28 minutes.

You are a runner. You may create only the log file named below. Do not edit, format, stage, commit or delete any file.

Every shell command starts with `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 &&` welded in. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current && sysctl -n vm.loadavg`. The toplevel must be that path and the branch card/proximaomega-88. If either differs, stop and say so.

Run this once, exactly as written, as one shell command. It builds the test binary and does not run it:

`until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done; timeout -k 30s 25m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx git wt cargo build -j 4 --profile gate -p proxima-omega --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability > specs/omega-30k/build-mac.log 2>&1; echo EXIT=$?`

Then run `grep -cE '^error(\[|:)' specs/omega-30k/build-mac.log; tail -3 specs/omega-30k/build-mac.log`.

If the EXIT line is not 0, also run `grep -nE -A6 '^error(\[|:)' specs/omega-30k/build-mac.log | head -60`.

Do not rerun the build and do not try to fix anything.

Report the literal EXIT line, the error count, the last 3 log lines, and, on failure, the first error blocks with the file:line each names.
