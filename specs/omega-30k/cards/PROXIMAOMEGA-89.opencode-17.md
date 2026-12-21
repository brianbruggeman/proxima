Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), writer 17: the placed-buffer cell reads through the format codec. Budget: 20 minutes.

Work only in /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current` must print that path and `card/proximaomega-88`; otherwise stop and say so. Weld `cd <that path> &&` onto every command. Do not commit, stash, reset or checkout. No Perl, no Python. Edit only omega/tests/capability.rs.

## The defect (measured)
The numeric-format guard, run on card 89's change as one commit, prints `numeric-format-guard: omega/tests/capability.rs scalar-name +1 -0` and `increases=1`. The one token is the scalar-named API at omega/tests/capability.rs:515:
`omega::read_placed_buffer_f32_into(&buffer, 0, &mut destination).map_err(from_display)?;`

## The fix
In `placed_round_trip` (capability.rs:506-521), read through the format codec instead, the way omega's own placed-buffer tests do (omega/src/metal/execute_and_hazards.rs:2388-2389 and :2464):
- the codec: `proxima_numeric::FormatCodec::for_format(&proxima_numeric::NumericFormat::default())`, a None mapped to `refused("...")` with a lowercase message;
- the read: `omega::read_placed_buffer(&buffer, 0, &codec, 16).map_err(from_display)?` (root export at omega/src/lib.rs:196; same `metal-output-placement` gate as the old call, and `metal` turns it on, omega/Cargo.toml:182), which returns the decoded values;
- keep the zero check on the decoded values and the length check.
Use inline `proxima_numeric::` paths as the file already does (e.g. :251); add no `use` line and no cfg line, so the file's pattern A count stays 85. No scalar type token and no `_f32`/`f32_` name may appear.

## Checks (prefix every cargo with `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done;`, logs under /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-17/)
1. `grep -c 'read_placed_buffer_f32_into' omega/tests/capability.rs` prints 0; `grep -cE '_(bf16|f16|f32|f64)|(bf16|f16|f32|f64)_' omega/tests/capability.rs` prints 0; `grep -cE 'feature = "(metal|cuda|wgpu|hip|coreml|mlx|cpu)|target_os|cfg\((all|any|not|target_|proxima_)|GpuDriver::|Driver::|Engine::|match engine|is_metal|Device::(Cpu|Metal|Cuda|Wgpu|Hip|Coreml|Mlx)|Backend::|Target::' omega/tests/capability.rs` prints 85.
2. `rustfmt +nightly --edition 2024 --config skip_children=true --check omega/tests/capability.rs; echo EXIT=$?` = EXIT=0.
3. `timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx git wt cargo clippy -j 4 -p proxima-omega --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --tests -- -D warnings > <log> 2>&1; echo EXIT=$?` = EXIT=0.
4. `timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx git wt cargo check -j 4 -p proxima-omega --all-targets > <log> 2>&1; echo EXIT=$?` = EXIT=0 (default features; the gate's first proxima-omega row).
5. Mac cells, one GPU run: `OMEGA_CELLS_OUT=specs/omega-30k/cells-mac.txt timeout -k 30s 25m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx git wt cargo val -p proxima-omega --profile gate --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability --output plain > specs/omega-30k/val-mac.log 2>&1; echo EXIT=$?` = EXIT=0; `grep -c '^SUMMARY  passed=1 failed=0' specs/omega-30k/val-mac.log` = 1; `grep -cxF 'capabilities=24  cells host=mac cpu=5 metal=20 cuda=0 wgpu=8 coreml=1 mlx=1 hip-listed=0 nodevice=0 passed=35 failed=0' specs/omega-30k/cells-mac.txt` = 1; `grep '^identity ' specs/omega-30k/cells-mac.txt | sort | diff - specs/omega-30k/identities-base.txt; echo DIFF=$?` = DIFF=0; `grep '^cache-hit ' specs/omega-30k/cells-mac.txt | sort | diff - specs/omega-30k/cache-hits-base.txt; echo DIFF=$?` = DIFF=0.

Report: the new `placed_round_trip` body, each check's command, EXIT and printed line, and `git diff --stat -- omega/tests/capability.rs`. A red check you cannot fix is reported with its first 20 error lines, not worked around.
