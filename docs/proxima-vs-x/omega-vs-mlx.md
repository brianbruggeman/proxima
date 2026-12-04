# omega vs mlx

Counterpart of Apple's MLX array framework. Omega does not compete with MLX across a model. What is in the tree is narrower: omega calls into MLX for exactly one piece, the gated-delta-net (GDN) prefill recurrence, behind an off-by-default feature, and proxima writes MLX-format model directories. The one head-to-head arm is an output-agreement test of that recurrence; no timing arm exists.

## Answer table

Incumbent: MLX, no local checkout and no version recorded in the tree. Every MLX cell is "upstream docs, not verified here" except the C++ calls the bridge makes and the header and library paths omega's build script looks for.

| question | omega / proxima | mlx |
|---|---|---|
| what omega borrows | one op: the GDN prefill scan. FFI `proxima_mlx_gdn_scan`, `omega/src/mlx.rs:16-31`; C++ body `omega/src/mlx_bridge.cc:13-55`; Rust wrapper `run_gdn_prefill_scan`, `omega/src/mlx.rs:42` | MLX C++ array ops (`mlx::core::exp`, `sum`, `reshape`, `eval`), used at `mlx_bridge.cc:39-48` |
| what the bridge computes | per position: `decay = exp(gate)`, `predicted = sum(state * decay * key)`, `delta = (value - predicted) * beta`, `state = state * decay + key * delta`, `readout = sum(state * query) * inv_sqrt_key_dim`, then `eval()` and `memcpy` back into the caller's buffers, `mlx_bridge.cc:39-52` | n/a |
| when it is built | only when `PROXIMA_MLX_PREFIX` holds `include/mlx/mlx.h` and `lib/libmlx.dylib` (`omega/build.rs:52-53`); then `cfg(proxima_mlx)` is set (`:55`) in `emit_mlx_presence` (`:40-76`), and `pub mod mlx` compiles, `omega/src/lib.rs:118-119` | upstream docs, not verified here |
| how it is switched on | feature `mlx-gdn`: `omega/Cargo.toml:23` (`["std"]`), `proxima-model-interop/Cargo.toml:161` (`["metal", "omega/mlx-gdn"]`), root `./Cargo.toml:527`. Comment at `./Cargo.toml:524-526`: compile-time capability, no runtime env switch. With the feature on and no prefix, the build panics, `omega/build.rs:44-48`; with a prefix that lacks the header or library it panics at `:72-75` | n/a |
| runtime selection | none: "Neither is a `RuntimeConfig` value", `omega/README.md:31`. `ServingConfig` carries a `gdn_prefill_backend` of `Cpu` or `Mlx` (`proxima-model-interop/src/serving.rs:150-153`); selecting `Mlx` without the feature is refused, `serving.rs:1397-1400` | n/a |
| default GDN path | `proxima_tensor::gdn::run_gdn_prefill_scan` CPU reference, `proxima-tensor/src/gdn.rs:78`; omega's own Metal kernel `render_gated_delta_net`, `omega/src/msl/signature_tokens_prelude.rs:1082`, checked against the CPU path by `omega/tests/gated_delta_net_parity.rs:278-279` | n/a |
| model format | writes MLX plain and affine 4-bit directories: `export_mlx_directory`, `proxima-model-interop/src/transform/mlx_directory.rs:61`; `export_affine`, `mlx_affine.rs:284`. Reads MLX plain through the HF path; refuses MLX affine quantized by design, `MlxQuantizedNotLoadable`, `proxima-model-interop/src/error.rs:671`, `TODO.md:269-270` | MLX / mlx-lm directories, upstream docs, not verified here |
| array API | none; program as data, `omega/README.md:35` | lazy arrays with `eval()`, upstream docs, not verified here beyond the two `eval()` calls at `mlx_bridge.cc:47-48` |

Call site: a search of the tree (excluding `.wt/`, `.claude/` and `target/`) for `run_gdn_prefill_scan` finds the MLX wrapper's own definition and tests (`omega/src/mlx.rs:42`, `:106`, `:198`), the CPU reference, and no other caller of the MLX one. The only other `mlx` module reference is the import at `proxima-model-interop/src/generate/mod.rs:64-65` (under `feature = "mlx-gdn"`); no `mlx::` call follows it in `proxima-model-interop/src`. I found no code that dispatches `GdnPrefillBackend::Mlx` to the bridge.

## Measured

Every cell below reads `rerun pending`: the rerun fills every cell, and no number from an earlier run is carried here. The one arm is an output-agreement test, MLX against the proxima CPU reference on one fixed shape: 3 positions, key_dim 4, value_dim 5, heads 2, kv_heads 2 (`omega/src/mlx.rs:162-168`), asserting state and output differ by at most 1e-5 (`:222-223`). No arm times MLX, so there is no timing row.

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| parity: GDN prefill scan state and output, `mlx_matches_cpu_on_multi_position_scan` `omega/src/mlx.rs:160-161` | f32 | cpu (omega reference) vs mlx | rerun pending | rerun pending | rerun pending | agree within 1e-5 | rerun pending | rerun pending | rerun pending | rerun pending |

## Run it

The parity test needs an MLX install under `PROXIMA_MLX_PREFIX` (`omega/build.rs:43`) providing `include/mlx/mlx.h` and `lib/libmlx.dylib` (`omega/build.rs:52-53`). MLX runs on the GPU, so it goes through the guard:

```
cd <repo root>
PROXIMA_MLX_PREFIX=<mlx install prefix> scripts/guard-run.sh 600 -- cargo test -p proxima-omega --features mlx-gdn mlx_matches_cpu_on_multi_position_scan
```

- Feature `mlx-gdn`: `omega/Cargo.toml:23`. The test sits in `omega/src/mlx.rs`, so it is gated by `cfg(proxima_mlx)`, not only by the feature (`omega/src/lib.rs:118-119`). The test filter is a substring of the test name at `omega/src/mlx.rs:161`.
- The repo's other pages use `cargo val` for omega tests (`docs/omega/03-train.md:67-68`); it is not defined in `.cargo/config.toml`, so the command above uses plain `cargo test`.

## Gaps

| missing comparison | artifact that closes it |
|---|---|
| bridge covers kv_heads < heads | the MLX bridge computes key heads as `key_dim * heads` (`omega/src/mlx_bridge.cc:27`, indexing query and key at `:31-34`) and takes no `kv_heads`: its FFI declaration `proxima_mlx_gdn_scan` (`omega/src/mlx.rs:18-31`) lists only `heads`, while `GdnPrefillShape` (`proxima-tensor/src/gdn.rs:21-27`) carries `kv_heads` and the CPU reference accepts any `kv_heads` that divides `heads` (`gdn.rs:91-96`); the Rust wrapper `run_gdn_prefill_scan` (`omega/src/mlx.rs:42-94`) refuses `kv_heads != heads` before the call (`omega/src/mlx.rs:44-46`) with an error naming the shape, `UnsupportedGdnPrefillLayout` (`:48-57`; test `mlx_refuses_grouped_kv_heads_and_names_the_shape`, `:122-123`), so a grouped-head scan gets an error, not a wrong answer. Closing it: a `kv_heads` argument in the bridge and a parity test with `kv_heads < heads` |
| bridge honors the scan's strides | `GdnPrefillScan` carries `query_key_head_stride` and `query_key_dim_stride` (the fixture sets 1 and 2, `omega/src/mlx.rs:188-189`); the wrapper refuses any pair other than head stride 1 and dim stride `heads` (`omega/src/mlx.rs:44-46`; test `mlx_refuses_non_contiguous_strides_and_names_them`, `:145-146`), because the bridge wraps the raw pointers as `{key_dim, heads}` arrays and has no stride input (`mlx_bridge.cc:31-34`); stride arguments in the bridge and a parity test at another stride pair close it |
| MLX GDN scan vs omega's Metal GDN kernel, timed | a bench of `omega/src/mlx.rs:42` against `render_gated_delta_net` (`omega/src/msl/signature_tokens_prelude.rs:1082`) on one shape; none exists |
| any end-to-end omega-vs-MLX number | an MLX arm in `proxima-model-interop/examples/kv_scoreboard.rs`, the cross-engine decode harness, with token ids matched before any timing; none exists |
| MLX directories read by mlx-lm | the integration check named at `TODO.md:275` (exported directories "never yet loaded by mlx-lm"); no mlx-lm check is in the tree |
| MLX affine quantized read | refused by design; a native affine-with-bias codec is "a separate spec" (`TODO.md:270`) |
| MLX install and version | no MLX install is provisioned in the tree and nothing records the version a run used; each run records it |

## Where the designs differ

| aspect | omega | mlx |
|---|---|---|
| where MLX sits | a leaf for one recurrence, linked in at build time, outside `RuntimeConfig` (`omega/README.md:31`) | the whole framework |
| device choice | config value, `omega/README.md:10`; MLX is not one of the `GpuDriver` variants, `omega/src/backend.rs:236-247` | upstream docs, not verified here |
| bridge granularity | one `eval()` pair per position inside a Rust-called C function, `mlx_bridge.cc:26-52` | lazy graph, upstream docs, not verified here |
| model interchange | proxima exports to MLX bytes and refuses affine MLX on load | n/a |
