Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), verification runner 3: the one Mac GPU run of plan verification 6. Budget: 28 minutes.

You are a runner. You may create only the files named below (omlx-before.txt, omlx-yield.log, val-mac.log, cells-mac.txt under specs/omega-30k). Do not edit, format, stage, commit or delete any other file. One GPU run only; never start a second.

Every shell command starts with `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 &&` welded in. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current && sysctl -n vm.loadavg && vm_stat | head -6`. The toplevel must be that path and the branch card/proximaomega-88. If either differs, stop and say so.

Step 1. Record which omlx models are loaded: `curl -s --noproxy '*' http://127.0.0.1:8907/v1/models/status | jq -r '.models[]|select(.loaded)|.id' > specs/omega-30k/omlx-before.txt; grep -c . specs/omega-30k/omlx-before.txt`

Step 2. The run, once, exactly as written, as one shell command:

`until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done; OMEGA_CELLS_OUT=specs/omega-30k/cells-mac.txt PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx timeout -k 30s 27m bash /Users/brianbruggeman/.claude/projects/-Users-brianbruggeman-repos-slot-0/kv-epic/scripts/qwen4-omlx-yield.sh specs/omega-30k/omlx-yield.log scripts/guard-run.sh 1500 -- timeout -k 30s 25m git wt cargo val -p proxima-omega --profile gate --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability --output plain > specs/omega-30k/val-mac.log 2>&1; echo EXIT=$?`

(124 means it timed out; 75 means the job yielded to an omlx load.)

Step 3. Restore omlx. For each id in specs/omega-30k/omlx-before.txt, if any, run:

`curl -s --noproxy '*' -o /dev/null -w '%{http_code}\n' --max-time 180 -X POST -H "Authorization: Bearer $(jq -r '.auth.api_key // empty' $HOME/.omlx/settings.json)" http://127.0.0.1:8907/v1/models/<id>/load`

If the file is empty, make no POST.

Step 4. Report these, as their literal output:
- `grep -cxF 'capabilities=24  cells host=mac cpu=5 metal=20 cuda=0 wgpu=8 coreml=1 mlx=1 hip-listed=0 nodevice=0 passed=35 failed=0' specs/omega-30k/cells-mac.txt`
- `grep -E '^(SUMMARY|capabilities=)' specs/omega-30k/val-mac.log specs/omega-30k/cells-mac.txt`
- `cat specs/omega-30k/cells-mac.txt`
- `grep -nE 'cell refused|panicked|FAILED|failed' specs/omega-30k/val-mac.log | head -40`
- `tail -5 specs/omega-30k/omlx-yield.log`

Do not rerun anything and do not try to fix anything.

Report the EXIT line, every output above, and the omlx load HTTP codes.
