Card PROXIMAOMEGA-89 (epic PROXIMAOMEGA-88), writer 12: three proxima-onnx host-file tests run instead of hiding behind #[ignore]. Budget: 20 minutes.

Every shell command starts with `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 &&` welded in. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current`. The toplevel must be that path and the branch card/proximaomega-88; if not, stop and say so.

Edit only the three files below, with your edit tool (never sed -i, perl -pi or a script rewrite). Do not stage, commit, stash, reset or run rustfmt in write mode. Other files in this tree are uncommitted work of other writers: do not touch them.

## Why

AGENTS.md bans `#[ignore]`. These three tests read host files that the crate's unignored lib tests already need on every gate host: `census::tests::onnx_census_mnist_reports_13_nodes_6_distinct_0_unlowerable` reads `PROXIMA_MNIST_ONNX` and `onnx_census_bge_small_reports_1244_nodes_19_distinct_0_unlowerable` reads the bge-small model (proxima-onnx/src/census.rs:221-245). Each ignored test already fails loudly when its file is missing, so the attribute only hides it. The paths reach the process through `scripts/host-checkpoint-env.sh`, which exports the `[env]` table of each `.cargo/config.toml` above the cwd; on this Mac that table now carries `PROXIMA_MNIST_ONNX`, `PROXIMA_MNIST_DIR` and `BGE_MODEL_PATH`.

## Changes

- proxima-onnx/src/tests.rs:733: delete the `#[ignore = ...]` line of `parses_a_real_onnx_file_if_one_is_present`. The section comment above `real_onnx_bytes` (:696, "best effort, never fails the suite if absent") is now false; make it say the file comes from PROXIMA_MNIST_ONNX and that a missing file fails the suite (lowercase, one line).
- proxima-onnx/tests/bge_arena_bind_equals_step_bind.rs:29: delete the `#[ignore = ...]` line. Rewrite the module doc lines 6-9, which describe the test as `#[ignore]`d and run with `--ignored`, to say it reads `BGE_MODEL_PATH` (exported by scripts/host-checkpoint-env.sh) and that an unset or missing path fails loudly, and zero bound ops compared is a failure.
- proxima-onnx/tests/epilogue_fuse_alloc.rs:136: delete the `#[ignore = ...]` line.

## Checks

Logs go in /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-12/ (mkdir -p first). Prefix every cargo command with `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done;` and run it with `timeout -k 30s 15m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx`.

1. `git grep -c '#\[ignore' -- proxima-onnx; echo rc=$?` prints rc=1.
2. `. scripts/host-checkpoint-env.sh && <prefix> git wt cargo val --profile gate -p proxima-onnx --lib --test bge_arena_bind_equals_step_bind --test epilogue_fuse_alloc --output plain > <logdir>/onnx.log 2>&1; echo EXIT=$?`, then `grep -E '^(SUMMARY|FAIL|IGNORED)' <logdir>/onnx.log`. Expected: EXIT=0 and `SUMMARY  passed=283 failed=0 ignored=0` (281 lib tests, of which 280 passed and 1 was ignored before, plus 1 test in each integration file).
3. `<prefix> git wt cargo clippy -p proxima-onnx --tests -- -D warnings > <logdir>/clippy.log 2>&1; echo EXIT=$?` prints EXIT=0.
4. `rustfmt --edition 2024 --config skip_children=true --check proxima-onnx/src/tests.rs proxima-onnx/tests/bge_arena_bind_equals_step_bind.rs proxima-onnx/tests/epilogue_fuse_alloc.rs | grep -c 'Diff in'` prints 0. If not, run the same check on the HEAD versions (`git show HEAD:<path> > <logdir>/<name>.rs`) and report both counts; do not reformat.
5. The Metal toolchain is installed now (it was missing during the land gate). `<prefix> git wt cargo test --profile gate -p proxima-omega --lib -- msl::tests::flat_grid_form::cached_attention_with_grouped_queries_past_the_thread_index_launches_its_pinned_width_and_compiles --exact > <logdir>/msl-one.log 2>&1; echo EXIT=$?`, then `grep -E '^test result' <logdir>/msl-one.log`. Expected: EXIT=0, `1 passed; 0 failed`.

If a test fails, report its panic text (`grep -n -A15 panicked <log> | head -40`) and do not weaken or re-ignore it.

## Report

`git diff --stat` and `git diff` of the three files; every literal EXIT line; each grep output verbatim.
