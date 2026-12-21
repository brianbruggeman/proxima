Card PROXIMAOMEGA-89, writer 5c: cut the boilerplate out of omega/tests/capability.rs without losing a check. Budget: 20 min.

Worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (cd there first; every git command uses `git -C` with that path). Edit only omega/tests/capability.rs, with your editor tool (no sed -i, no Perl, no Python). Do not commit, do not stash, do not touch any other file.

moves-GAP: omega/ tracked lines unchanged by this writer (capability.rs is untracked); target: the file at or below 1,650 lines from 1,899.

Why: the owner's ask is the same functionality in a tenth of the code, and this file is permanent: it stays in the 31,500-line tip. Measured repetition today: 50 `Outcome::Refused(Refusal::Malformed(..))` constructions that rustfmt wraps over 3-4 lines although `fn refused(reason: &'static str) -> Outcome` already exists; 32 `.map_err(|error| outcome_from_backend(&error))` and 28 `.map_err(|error| outcome_from_message(&error.to_string()))` closures; 19 copies of the three-line fixture prelude (`let fixture = elementwise_fixture(); let (program, symbols, roots, owned) = &fixture; let named = support::as_named_blocks(owned);`); and C20's forward builders re-implement proxima_tensor::spec helpers.

Invariants when you finish:
1. Every refusal is `refused("...")` (or `Err(refused("..."))`); the text of every reason string is unchanged.
2. Error conversion goes through named functions passed by path, e.g. `.map_err(from_backend)` with `fn from_backend(error: BackendError) -> Outcome` and `.map_err(from_display)` with a generic `fn from_display(error: impl Display) -> Outcome` that calls outcome_from_message (which keeps writing the refusal text to stderr). No closure that only forwards to these remains.
3. The fixture prelude exists once: one helper that builds the elementwise fixture and hands the cell its program, symbols, roots and named blocks (a closure parameter or a small owned struct with a method returning the named blocks; your choice, the borrow of `owned` by `named` decides it). Every cell that used the prelude calls it.
4. C20's forward graph uses `proxima_tensor::spec::input_leaf` (primitives.rs:613, already imported) instead of training_leaf/training_matrix/training_vector, and `proxima_tensor::spec::elementwise` / `proxima_tensor::spec::reduce` (primitives.rs:173, :266; notation strings parsed by parse_operand_pattern, see their existing callers with `git grep -n "spec::elementwise(\|spec::reduce(" -- proxima-tensor proxima-autograd`) where they express the same op with the same index maps; keep a hand-built op only where the notation cannot express its map, and say which in the report. training_cells is split so no C20 function exceeds 25 lines.
5. Behaviour is unchanged: the same 24 dispatch arms, the same programs, oracles, tolerances and controls, the same cfg gates, the same report lines byte for byte. No new public item, no #[ignore], one #[test].

## Checks (run each; report every command and its literal output)
wc -l omega/tests/capability.rs   expect <= 1650; report the number
grep -c 'Outcome::Refused(Refusal::Malformed(' omega/tests/capability.rs   expect 1 (inside fn refused only)
grep -cE 'map_err\(\|error\| outcome_from_(backend|message)' omega/tests/capability.rs   expect 0
grep -c 'let fixture = elementwise_fixture();' omega/tests/capability.rs   expect at most 1
grep -cE 'fn training_(leaf|matrix|vector)' omega/tests/capability.rs   expect 0
rustfmt +nightly --edition 2024 --config skip_children=true --check omega/tests/capability.rs; echo rc=$?   expect rc=0
grep -c '#\[test\]' omega/tests/capability.rs   expect 1; grep -c '#\[ignore' omega/tests/capability.rs   expect 0
grep -cE '^ *"C([1-9]|1[0-9]|2[0-4])" =>' omega/tests/capability.rs   expect 24
grep -cE '(^|[^A-Za-z0-9_])[0-9_.eE]*(f16|f32|f64|bf16)($|[^A-Za-z0-9_])|(FloatLayout|DType|NumericFormat|Numerics|Codec)::[A-Z]' omega/tests/capability.rs   expect 0
grep -ciE 'fn +[A-Za-z0-9_]*(gemm([^a]|$)|gemv|matvec|mat_mul|dot)' omega/tests/capability.rs   expect 0
grep -cE 'fn [a-z0-9_]*(metal|cuda|wgpu|hip)' omega/tests/capability.rs   expect 0
grep -c 'scoped\|isolated' omega/tests/capability.rs   expect 0
awk '/^fn /{name=$0; start=NR} /^}/{if (name != "") {len=NR-start+1; if (len > 25) print len, name; name=""}}' omega/tests/capability.rs   report every line

## Compile and lint (three cargo runs, one at a time, -j 4)
`vm_stat | head -5` and `sysctl -n vm.loadavg` first (first load number <= 30, else wait 60 s, up to 15 min, then stop and report). One cargo build on this machine at a time, other sessions included: prefix every cargo command with `until [ -z "$(pgrep -x cargo; pgrep -x cargo-val)" ]; do sleep 30; done;` and give up after 15 min of waiting (report it).
timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/target cargo check -j 4 -p proxima-omega --no-default-features --features std,cpu,cuda-driver,wgpu-backend,train,instrument --tests > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/check5c-cuda.log 2>&1; echo EXIT=$?
timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/target cargo check -j 4 -p proxima-omega --tests > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/check5c-default.log 2>&1; echo EXIT=$?
timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/target cargo clippy -j 4 -p proxima-omega --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability -- -D warnings > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-5/clippy5c-mac.log 2>&1; echo EXIT=$?
Expect EXIT=0 for each; report `grep -c '^error' <log>`. If one is red, fix only capability.rs and rerun that one once (four runs at most); if still red, report the first 30 error lines verbatim and stop. Report every cargo run with its EXIT, in order.

## Report
For each invariant, the helper names and line ranges; every check with its literal output; the cargo runs in order; final wc -l.
