Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), verification runner 8: the land gate again (plan verification 12), after the Metal toolchain install and the proxima-onnx and capability changes. Budget: 29 minutes.

You are a runner. Do not edit, create, format, stage, commit or delete any file in the repository. Run only the commands below.

Every shell command starts with `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 &&` welded in. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current && git diff --stat HEAD -- omega proxima-model-interop proxima-onnx`. The toplevel must be that path and the branch card/proximaomega-88. If either differs, stop and say so.

1. `mkdir -p /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/gate && scripts/feature-target-gate.sh --list 86351f7bc > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/gate/list.txt 2>&1; echo EXIT=$?; grep -c '^feature-target-gate: row ' /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/gate/list.txt; tail -1 /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/gate/list.txt`

2. Run the gate once, exactly as written, as one shell command. The gate script runs every row itself; it reads the working tree (scripts/feature-target-gate.sh:239-240):

   `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done; env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx timeout -k 30s 27m scripts/feature-target-gate.sh 86351f7bc > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/gate/gate-2.log 2>&1; echo EXIT=$?`

   124 means the 27-minute timeout ended it. That is not a failure of any row; report how far it got.

3. Report the literal output of each:
   - `grep -cE '^feature-target-gate: (ok|pass)' /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/gate/gate-2.log`
   - `grep -E '^feature-target-gate: ' /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/gate/gate-2.log | awk '{print $2}' | sort | uniq -c`
   - `grep -nE 'FAIL|SELECTED-NOTHING|error(\[|:)' /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/gate/gate-2.log | head -40`
   - `tail -15 /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/gate/gate-2.log`

Do not rerun the gate. Do not try to fix anything.

Report:
- every EXIT line;
- the row count from step 1;
- the outputs from step 3;
- for every failing row: its name, its command, and the first error block with the file:line it names.
