Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), writer 6: the MLX bridge in omega/build.rs. Budget: 25 minutes.

Every shell command starts with `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 &&` welded in. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current && git status --short omega`. The toplevel must be that path and the branch card/proximaomega-88. If either differs, stop and say so.

Edit only omega/build.rs. Do not stage, commit, stash or reset. Do not run rustfmt on any file but omega/build.rs. If build.rs is not rustfmt-clean at HEAD, do not format it at all: match the surrounding style by hand.

## Two measured defects, both in `emit_mlx_presence` (omega/build.rs:40-72)

1. **The cfg says MLX is present when the bridge was never built.**
   - build.rs:56 emits `cargo:rustc-cfg=proxima_mlx` whenever PROXIMA_MLX_PREFIX holds the header and dylib.
   - But src/mlx_bridge.cc is compiled, and libmlx linked, only when feature `mlx-gdn` is on (:58-70).
   - `proxima_mlx` turns on `pub mod mlx` (omega/src/lib.rs:118). That module calls the bridge's extern functions (omega/src/mlx.rs:17-18, :38, :60).
   - So a Mac build with the prefix set and without mlx-gdn fails to link anything that calls `omega::mlx`. Measured 2026-12-20: `cargo val -p proxima-omega --features std,cpu,metal,instrument --test capability` gave EXIT=3, `undefined symbol _proxima_mlx_bridge_name`.
   - The only consumer outside omega, proxima-model-interop/src/generate/mod.rs:64-65, already gates `use omega::mlx;` on its own feature `mlx-gdn`, which turns on `omega/mlx-gdn` (proxima-model-interop/Cargo.toml:154).
2. **The bridge is compiled under the wrong C++ standard, and its headers are not treated as system headers.**
   - Every Mac build with mlx-gdn prints 46 `warning: proxima-omega@0.1.0:` lines (log: /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/verify/clippy-mac-tests.log). They are 7 clang diagnostics, all inside /opt/homebrew/opt/mlx/include:
     - 3 `-Wc++20-extensions`: defaulted comparison operators at mlx/device.h:29, mlx/stream.h:20 and mlx/backend/common/metal_kernel.h:17;
     - 3 `-Wunused-parameter` at mlx/allocator.h:50 and :53;
     - 1 `-Wdeprecated-copy` at mlx/types/bf16.h:29.
   - The cause is in build.rs: `.flag_if_supported("-std=c++17")` and `.include(prefix.join("include"))`. The headers are C++20 code, and they are included as a user path.

## Invariants to reach

- (a) `proxima_mlx` is emitted only when the bridge is compiled and libmlx is linked. The cfg means "the bridge is linked", and `omega::mlx` exists exactly then.
  - The `rustc-check-cfg` line stays.
  - The `PROXIMA_MLX_PREFIX` rustc-env line goes with the cfg, because omega/src/mlx.rs:8 reads it via env!.
  - The existing panics for mlx-gdn without a prefix or files stay.
- (b) The bridge compiles under the C++ standard its headers are written in.
- (c) The mlx headers are system headers to clang, so their own diagnostics are not printed. Warnings in omega/src/mlx_bridge.cc itself stay visible.
  - No `-w`, and no `-Wno-*` flag.
  - Find how the `cc` crate passes a system include. Run `cargo metadata --format-version 1 | jq -r '.packages[]|select(.name=="cc")|.manifest_path'` and read that crate's Build API. Report the method and its file:line.
- (d) Lines: replace or move lines; add none net. Check with `git diff --numstat -- omega/build.rs`: added <= deleted.

## Checks (in order; logs in /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-6/, mkdir -p it first)

Prefix every cargo command with `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done;` and run it under `timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/target`.

1. `cargo clippy -j 4 -p proxima-omega --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --lib --tests -- -D warnings > <log> 2>&1; echo EXIT=$?`
   - EXIT=0.
   - `grep -c 'warning: proxima-omega@0.1.0:' <log>` prints 0.
2. `cargo build -j 4 -p proxima-omega --features std,cpu,metal,instrument --test capability > <log> 2>&1; echo EXIT=$?`
   - EXIT=0. This links the test without mlx-gdn and with the prefix set, which is the defect 1 case.
3. `cargo check -j 4 -p proxima-omega --tests > <log> 2>&1; echo EXIT=$?`
   - EXIT=0 (default features).
4. `cargo check -j 4 -p proxima-model-interop --features mlx-gdn --lib > <log> 2>&1; echo EXIT=$?`
   - EXIT=0 (the one outside consumer of omega::mlx).
5. The Mac cell run, the only GPU run, exactly as written:

   `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done; OMEGA_CELLS_OUT=specs/omega-30k/cells-mac.txt PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx timeout -k 30s 27m bash /Users/brianbruggeman/.claude/projects/-Users-brianbruggeman-repos-slot-0/kv-epic/scripts/qwen4-omlx-yield.sh specs/omega-30k/omlx-yield.log scripts/guard-run.sh 1500 -- timeout -k 30s 25m git wt cargo val -p proxima-omega --profile gate --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability --output plain > specs/omega-30k/val-mac.log 2>&1; echo EXIT=$?`

   - EXIT=0.
   - `tail -1 specs/omega-30k/cells-mac.txt` prints `capabilities=24  cells host=mac cpu=5 metal=20 cuda=0 wgpu=8 coreml=1 mlx=1 hip-listed=0 nodevice=0 passed=35 failed=0`.
   - `grep '^SUMMARY' specs/omega-30k/val-mac.log` prints `SUMMARY  passed=1 failed=0 ...`.
6. `rustfmt +nightly --edition 2024 --check omega/build.rs; echo EXIT=$?`
   - EXIT=0, or, if HEAD's build.rs already fails this check, the same Diff count as `git show HEAD:omega/build.rs | rustfmt +nightly --edition 2024 --check 2>&1 | grep -c 'Diff in'`.
   - Report both numbers.

Cargo budget: each of checks 1-4 at most 2 runs, check 5 at most 2 runs.

## Report

- the diff of omega/build.rs;
- the cc API you used, with its file:line;
- the literal EXIT line and the counted value of every check, in order;
- the last line of cells-mac.txt;
- the SUMMARY line.
