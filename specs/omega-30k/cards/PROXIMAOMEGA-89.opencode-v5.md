Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), verification runner 5: the Versailles cell run (plan verification 11). Budget: 28 minutes.

You are a runner. In the repository you may create only specs/omega-30k/cells-versailles.txt, specs/omega-30k/val-versailles.log and specs/omega-30k/host-facts.txt, by the copy-back below. Edit, stage, commit and delete nothing. Run each command once, exactly as written, as one shell command.

Every local command starts with `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 &&` welded in. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current && git cat-file -t feefa780a69f59cac1bee64f7f05c1996f112c52`. It must print the toplevel path, then `card/proximaomega-88`, then `commit`. If it does not, stop and say so.

feefa780a69f59cac1bee64f7f05c1996f112c52 is a snapshot of the card's working tree: the capability test, the Metal counter fix, build.rs and the interop import. It is not a commit on any branch. Ship it, not HEAD.

1. Ship the tree. Remove the old copy first so no stale file survives, and touch every file so cargo cannot reuse a stale binary:

   `git archive feefa780a69f59cac1bee64f7f05c1996f112c52 | ssh versailles 'rm -rf /mnt/data4/bix-onnx/proximaomega-89 && mkdir -p /mnt/data4/bix-onnx/proximaomega-89 && tar -x -C /mnt/data4/bix-onnx/proximaomega-89 && find /mnt/data4/bix-onnx/proximaomega-89 -type f -exec touch {} +'; echo EXIT=$?`

   Expect EXIT=0.

2. Check the host:

   `ssh versailles 'uptime; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; pgrep -fa "cargo|rustc" | head -5'`

   If another cargo or rustc is running there, wait for it: `ssh versailles 'until [ -z "$(pgrep -x cargo)" ]; do sleep 30; done; echo idle'`.

3. The run. This is card 89's own command (PROXIMAOMEGA-89.card.md:19, with instrument):

   `timeout -k 30s 35m ssh -n versailles 'cd /mnt/data4/bix-onnx/proximaomega-89 && PATH=$HOME/.cargo/bin:/opt/cuda/bin:$PATH OMEGA_CELLS_OUT=specs/omega-30k/cells-versailles.txt CARGO_TARGET_DIR=/mnt/data4/bix-onnx/target-89 timeout -k 30s 25m cargo val -p proxima-omega --no-default-features --profile gate --features std,cpu,cuda-driver,wgpu-backend,train,instrument --test capability --output plain > specs/omega-30k/val-versailles.log 2>&1; echo EXIT=$?'`

4. Copy the results back:

   `scp versailles:/mnt/data4/bix-onnx/proximaomega-89/specs/omega-30k/cells-versailles.txt versailles:/mnt/data4/bix-onnx/proximaomega-89/specs/omega-30k/val-versailles.log specs/omega-30k/; echo EXIT=$?`

   Then: `grep '^wgpu-adapter=' specs/omega-30k/cells-versailles.txt > specs/omega-30k/host-facts.txt; cat specs/omega-30k/host-facts.txt`

5. Report the literal output of each of these:
   - `cat specs/omega-30k/cells-versailles.txt`
   - `grep -E '^(SUMMARY|FAIL)' specs/omega-30k/val-versailles.log`
   - `grep -cxF 'capabilities=24  cells host=versailles cpu=5 metal=0 cuda=16 wgpu=8 coreml=0 mlx=0 hip-listed=3 nodevice=0 passed=29 failed=0' specs/omega-30k/cells-versailles.txt`
   - `grep -cxF 'capabilities=24  cells host=versailles cpu=5 metal=0 cuda=16 wgpu=0 coreml=0 mlx=0 hip-listed=3 nodevice=8 passed=21 failed=0' specs/omega-30k/cells-versailles.txt`
   - `grep -c '^row C[0-9]* cells=0$' specs/omega-30k/cells-versailles.txt`
   - `grep -nE 'refused|panicked|error(\[|:)' specs/omega-30k/val-versailles.log | head -40`

Do not rerun the build or the test, and do not try to fix anything.

If step 3's EXIT is not 0, include the first 40 lines that follow the first `error` or `refused` in val-versailles.log.

Report: every EXIT line, in order, and the outputs above.
