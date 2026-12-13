# omega vs onnxruntime

Counterpart of onnxruntime 1.20.1 (CPU execution provider): `proxima-onnx` parses an ONNX file and lowers it to `proxima_tensor::Op`, which the `proxima-tensor` CPU evaluator runs; onnxruntime runs the graph through its own optimizer and MLAS kernels. The one model compared is BGE-small-en-v1.5 on CPU, one thread, batch 1. No GPU or omega backend run against onnxruntime exists: every row below is the generic CPU evaluator (`evaluate_named` or the `StaticArena` path), not an omega GPU lowering. This page carries no measured number. Every value cell in Measured reads `rerun pending`; the rerun named under the table fills each one with a fresh run at a known commit.

## Answer table

Pinned incumbent: `libonnxruntime.1.20.1.dylib`, sha256 `530cdb5a0de774677d369a83ec8912b0242e9769acd12d34b61412ee6ae368ae` (`tools/ort-arm/src/lib.rs:39-41`). No onnxruntime source checkout at 1.20.1 is used here, so every onnxruntime cell is "upstream docs, not verified here".

| question | omega / proxima | onnxruntime |
|---|---|---|
| input format | `proxima_onnx` sans-IO `ModelProto` parser, `proxima-onnx/src/lib.rs:1-2` | native; upstream docs, not verified here |
| execution | parse, then to `Op` by `lower_graph` (`proxima-onnx/src/lower.rs:365`), then `proxima_tensor::cpu::evaluate_named` or a `StaticArena` (`proxima-onnx/examples/bge_eval.rs:1-5`) | a session over a graph the runtime rewrites first; upstream docs, not verified here |
| ops supported | the count is line 5 of `proxima-onnx/docs/op_coverage.md:5` and grows as ops land, so this page does not copy it; that list is generated from `lower_node`'s match arms and guarded by `tests/op_coverage_doc_drift.rs` (`op_coverage.md:3`); an op outside the list returns `LowerError::UnsupportedOp` | 197 operator names for the CPU execution provider in the `ai.onnx` domain, `onnxruntime@ef965a9/docs/OperatorKernels.md:27-540`; that is a 2026-09-01 checkout, and the timing arm loads 1.20.1, whose list can differ |
| `no_std` | the crate root is `#![cfg_attr(not(feature = "std"), no_std)]` (`proxima-onnx/src/lib.rs:57`); the parser core never performs IO (`:12-17`); `lower` has no cfg gate (`:67`), so it is inside the `@nostd:alloc` row the feature gate builds (`scripts/feature-target-gate.sh:146`) with `--lib --no-default-features --features alloc` (`:377-378`) | no: a C++ library the arm loads at run time with `libloading` (`tools/ort-arm/src/bindings.rs:3049`), and its build links `Threads::Threads` and the dl library, `onnxruntime@ef965a9/cmake/CMakeLists.txt:1773` |
| new op policy | an op that cannot be composed is a recorded gap, never a new `Op` form, `proxima-onnx/src/lib.rs:8-11` | execution providers per backend; upstream docs, not verified here |
| CPU kernels | NEON tiles, plus an Accelerate GEMM route that is default-off: `ACCELERATE_GEMM_ENABLED` starts `false` (`proxima-tensor/src/cpu/arena.rs:3051-3052`), switched by `set_accelerate_gemm_enabled` (`proxima-tensor/src/cpu/arena.rs:3061`) | MLAS; upstream docs, not verified here |
| who is faster | Measured | Measured |

## Use it

Two jobs people use onnxruntime for: open an ONNX file and run it, and choose how it executes. Each job shows onnxruntime's code, then proxima's, then what to know before swapping.

How to read the blocks. Proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation is stripped and `// ...` marks lines left out, nothing else is changed. The onnxruntime blocks are the in-tree wrapper `tools/ort-arm/src/session.rs`, which calls the pinned onnxruntime 1.20.1 C API through its function table (`tools/ort-arm/src/lib.rs:1-4`); it is a script that calls the incumbent, not onnxruntime's own source, and none of onnxruntime's source is on this page. The `ort` crate 2.0.0-rc.15 is in the cargo registry on this machine, but no lockfile in the root workspace locks it and this page does not copy from it. No cargo ran for this page's commands, so none of them was run here. The tree's one model server is `examples/openai_serve_gguf.rs`, and it serves GGUF checkpoints, not ONNX models, so there is no ONNX serving example and this page has no serving job; that server is started through `serve_http` (`examples/openai_serve_gguf.rs:374`) and the llama.cpp page's "Serve a model over HTTP" job shows it.

### Open a model and run it

onnxruntime: create a session over the file path. This wrapper does it through the C API, checking each status.

```rust
check(api, "CreateSession", create_session(this.env, path.as_ptr(), this.options, &raw mut this.session))?;
```

Source: `CreateSession` (`tools/ort-arm/src/session.rs:128`). Build and run: `cd tools/ort-arm && cargo build --release --bin bge_ort`, then the command in Run it (`tools/ort-arm` is its own workspace, `tools/ort-arm/Cargo.toml:8-9`; the package is `ort-arm`, `tools/ort-arm/Cargo.toml:2`).

proxima: parse the file with the sans-IO parser, lower the graph to `Op`, then evaluate it on the CPU.

```rust
let model =
    proxima_onnx::pipe::parse_complete(&bytes).expect("parse the real mnist.onnx checkpoint");
let graph = model.graph.as_ref().expect("real mnist model has a graph");
let lowered =
    proxima_onnx::lower::lower_graph(graph).expect("lower the real mnist.onnx graph to Op");
```

Source: `parse_complete` (`proxima-onnx/benches/mnist_f32_lane.rs:151-153`).

```rust
let evaluated =
    proxima_tensor::cpu::evaluate_named(&lowered.program, &[], &named, &[output_node])
        .expect("evaluate real mnist image");
```

Source: `evaluate_named` (`proxima-onnx/benches/mnist_f32_lane.rs:200-202`). Run: `cargo bench -p proxima-onnx --bench mnist_f32_lane --features mnist-f32-bench` (`proxima-onnx/Cargo.toml:92-95`, feature at `:23`, package `:2`). It needs `mnist.onnx` and idx files at the paths in `PROXIMA_MNIST_ONNX` and `PROXIMA_MNIST_DIR` and clean-skips when they are missing (`proxima-onnx/benches/mnist_f32_lane.rs:139-147`).

What proxima adds or lacks for this job:

- Adds: the parser core is `no_std + alloc` and never performs IO (`proxima-onnx/src/lib.rs:12-17`).
- Lacks: ops outside the generated coverage list. They return `LowerError::UnsupportedOp` (`proxima-onnx/docs/op_coverage.md:3`).
- Lacks: onnxruntime's graph optimizer. Whether onnxruntime rewrites the graph first is upstream docs, not verified here.

Microbench: both timers start after the model is open, so opening (`CreateSession`, `parse_complete` plus `lower_graph`) is not timed; they time one run of BGE-small.

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| timer window `proxima-onnx/examples/bge_eval.rs:279-291` / `tools/ort-arm/src/bin/bge_ort.rs:65-67` | one BGE-small-en-v1.5 sentence, f32, CPU, batch 1, three fixed sentences with one warm-up; both windows cover the token id slice, the input tensors, the run, the CLS pool plus L2 normalize, and the embedding on the host (proxima: `dynamic_inputs` (`bge_eval.rs:280`) through `cls_normalize` (`bge_eval.rs:290`); onnxruntime: `embed`, `tools/ort-arm/src/session.rs:232`) | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |

The Measured table below holds the same two loops as its ms-per-sentence rows.

### Choose threads and execution mode

onnxruntime: set options before creating the session. This is how the arm sets the intra-op thread count, one inter-op thread and sequential execution.

```rust
check(api, "SetIntraOpNumThreads", set_intra(this.options, intra_threads))?;
check(api, "SetInterOpNumThreads", set_inter(this.options, 1))?;
check(api, "SetSessionExecutionMode", set_mode(this.options, ExecutionMode_ORT_SEQUENTIAL))?;
```

Source: `SetIntraOpNumThreads` (`tools/ort-arm/src/session.rs:121`). The count comes from `BGE_ORT_THREADS` (`tools/ort-arm/src/bin/bge_ort.rs:20`), parsed at `:47`; it defaults to 1.

proxima: the engine and driver are data in a `RuntimeConfig`, not calls.

```toml
engine = "cpu"
gpu_driver = "auto"
```

Source: `engine` (`omega/examples/omega_hello_tensor.toml:1-2`), loaded by `RuntimeConfig::from_file` (`omega/examples/omega_hello_tensor.rs:19`). Run: `cargo run -p proxima-omega --example omega_hello_tensor` (package `omega/Cargo.toml:2`).

What proxima adds or lacks for this job:

- Adds: moving from CPU to a GPU driver is a config edit (`omega/README.md:10`).
- Lacks: a thread count for f32 graphs. The example config sets only `engine` and `gpu_driver`. The CPU evaluator's worker count is `matmul_worker_count` (`proxima-tensor/src/cpu/gemm_q8k.rs:126-143`). It reads `PROXIMA_MATMUL_WORKERS` and otherwise uses the performance-core count. An f32 graph evaluated with `evaluate_named_with_arena` never reaches it: that function hands an empty packed-weight map to `run_resolved_nodes_in_arena` (`proxima-tensor/src/cpu/arena.rs:1462`), and no matmul session is entered without packed (quantized) weights (`:1402-1405`). Without a session, the elementwise kernel returns to its one-thread path before it asks for a worker count: `run_elementwise_dispatch_planned` (`proxima-tensor/src/cpu/elementwise_matmul.rs:56-65`).

Microbench: a thread sweep. onnxruntime takes its count from `BGE_ORT_THREADS` (`tools/ort-arm/src/bin/bge_ort.rs:20`), parsed at `:47`. The proxima side has no f32 thread count (see above), so every row holds proxima on one thread and varies onnxruntime only; the proxima cell is the same one-thread run in each row.

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `bge_eval` NEON arm, `neon_run_means` (`proxima-onnx/examples/bge_eval.rs:358`), one thread / `bge_ort` with `BGE_ORT_THREADS=1` | ms per sentence: one BGE-small-en-v1.5 embed, f32, CPU, the three fixed sentences, one warm-up embed then 5 runs, mean of the run means (`tools/ort-arm/src/bin/bge_ort.rs:1-3`) | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| the same proxima run / `bge_ort` with `BGE_ORT_THREADS=2` | the same embed, onnxruntime on 2 intra-op threads | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| the same proxima run / `bge_ort` with `BGE_ORT_THREADS=4` | the same embed, onnxruntime on 4 intra-op threads | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| the same proxima run / `bge_ort` with `BGE_ORT_THREADS=8` | the same embed, onnxruntime on 8 intra-op threads | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |

Run: the `bge_eval` and `bge_ort` commands under "Run it" below, once for proxima and once per `BGE_ORT_THREADS` value for onnxruntime. The parity rows under "Measured" gate these timings. Every cell reads `rerun pending` until the sweep runs on the current commit; no number from an earlier run is carried here.

## Measured

Model: BGE-small-en-v1.5, three fixed sentences, CLS pool and L2 normalize; both arms run one warm-up embed of sentence 0, then `BGE_*_RUNS` runs (default 5) and report per-run means and CoV across run means (`tools/ort-arm/src/bin/bge_ort.rs:1-3`; omega arm `proxima-onnx/examples/bge_eval.rs:323-326`). onnxruntime CPU EP with `intra_op=1`, `inter_op=1`, sequential (`tools/ort-arm/src/session.rs:110-114`). Numeric is f32 for both. Every value cell, and date, machine, commit and runs, reads `rerun pending`. The rerun fills them all: date, machine, omega commit hash plus the onnxruntime library sha, and run count. Ratio is omega over onnxruntime. A row is qualified by `{numeric, backend, model}` (`AGENTS.md`, "Long runs"). The parity rows come first and gate the timing rows. Cite format: `file:line` of the harness code that produces the cell.

### BGE-small-en-v1.5, f32, CPU

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| parity: NEON arm embeddings against onnxruntime, cosine and max abs diff per sentence (`tools/ort-arm/src/bin/emb_diff.rs:1-2`; files `proxima-onnx/examples/bge_eval.rs:86-88`) | f32 | CPU, NEON | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| parity: Accelerate arm embeddings against onnxruntime (`emb_diff.rs:1-2`; `bge_eval.rs:86-88`) | f32 | CPU, Accelerate | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| ms per sentence, NEON arm (`bge_eval.rs:341`; incumbent `bge_ort.rs:1-3`) | f32 | CPU, NEON | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| ms per sentence, Accelerate arm (`bge_eval.rs:52-56,246,341`; incumbent `bge_ort.rs:1-3`) | f32 | CPU, Accelerate | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |

## Run it

Model runs go through `scripts/guard-run.sh SECONDS -- COMMAND [ARG...]` (`scripts/guard-run.sh:2,4`). Build first, with no model loaded; run the built binaries under the guard.

Prerequisites, all outside this repo:

- Model: BGE-small-en-v1.5, public name `BAAI/bge-small-en-v1.5` (https://huggingface.co/BAAI/bge-small-en-v1.5); the repo records the name only (`bge_eval.rs:1`), so the choice of its `onnx/model.onnx` file is an assumption. Set `BGE_MODEL_PATH` to it (`bge_ort.rs:5`; `bge_eval.rs:85`).
- Incumbent: the prebuilt onnxruntime 1.20.1 CPU library for the host. `https://github.com/microsoft/onnxruntime/releases` answered 404 on 2026-12-04, so the source is the NuGet package `Microsoft.ML.OnnxRuntime` 1.20.1 (https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime/1.20.1): on Apple silicon its `runtimes/osx-arm64/native/libonnxruntime.dylib`, copied to `lib/libonnxruntime.1.20.1.dylib` (`ORT_LIB_FILE`, `tools/ort-arm/src/lib.rs:37`), hashes to the pinned sha256 (`tools/ort-arm/src/lib.rs:38`). `OrtRuntime::load` hashes the dylib against the pinned sha256 before any symbol is requested, then checks the reported version (`tools/ort-arm/src/lib.rs:144-162`); a mismatch is an error naming expected and actual. Point `ORT_LIB_DIR` at that `lib/` directory (`tools/ort-arm/src/lib.rs:36`).
- `tools/ort-arm` is its own workspace and lockfile, so onnxruntime never reaches the root `Cargo.lock` (`tools/ort-arm/Cargo.toml:8-9`); it dlopens the library and compiles no onnxruntime source (`tools/ort-arm/src/lib.rs:1-4`).

Features: `bge_eval` has no `[[example]]` entry in `proxima-onnx/Cargo.toml`, so it is auto-discovered with no required-features and builds under the default `std` (`proxima-onnx/Cargo.toml:12`). `bge_ort` and `emb_diff` are binaries of `tools/ort-arm` with no features.

```sh
cargo build --release -p proxima-onnx --example bge_eval
cd tools/ort-arm && cargo build --release --bin bge_ort --bin emb_diff
```

Incumbent arm (env `BGE_MODEL_PATH` required, `ORT_LIB_DIR`, `BGE_ORT_RUNS` default 5, `BGE_ORT_EMB_DIR`, `BGE_ORT_PROFILE_PREFIX` for the per-node profiler; `bge_ort.rs:5-6`):

```sh
BGE_MODEL_PATH=MODEL.onnx ORT_LIB_DIR=ORT_LIB BGE_ORT_EMB_DIR=EMB_ORT \
  scripts/guard-run.sh 300 -- tools/ort-arm/target/release/bge_ort
```

Omega arm, same protocol; it writes `prox_neon_emb_<n>.f32` and `prox_accel_emb_<n>.f32` into `BGE_EVAL_EMB_DIR` (`bge_eval.rs:86-88`) and takes the run count from `BGE_EVAL_RUNS` (`:323`):

```sh
BGE_MODEL_PATH=MODEL.onnx BGE_EVAL_RUNS=5 BGE_EVAL_EMB_DIR=EMB_PROX \
  scripts/guard-run.sh 300 -- target/release/examples/bge_eval
```

Parity: `emb_diff <dir_a> <prefix_a> <dir_b> <prefix_b>` reads `<dir>/<prefix>_{0,1,2}.f32` from each side and prints max abs diff and cosine per sentence (`emb_diff.rs:1-2`). The ort arm writes `ort_emb_<n>.f32` (`tools/ort-arm/src/bin/bge_ort.rs:103`).

```sh
scripts/guard-run.sh 60 -- tools/ort-arm/target/release/emb_diff EMB_PROX prox_neon_emb EMB_ORT ort_emb
scripts/guard-run.sh 60 -- tools/ort-arm/target/release/emb_diff EMB_PROX prox_accel_emb EMB_ORT ort_emb
```

The two arms are alternated by hand; no `proxima-onnx` bench calls the incumbent.

## Gaps

Only arms, harness flags and installs that do not exist yet:

| missing | what closes it |
|---|---|
| any omega GPU backend vs onnxruntime | an onnxruntime arm with a GPU execution provider (`coreml` or `cuda`) in `tools/ort-arm`, plus an omega lowering run of the same graph; neither exists |
| multi-thread onnxruntime | `ort-arm` pins `intra_op=1` (`tools/ort-arm/src/session.rs:112`); a thread-count env on `EmbedSession` would add the arm |
| thread count on both sides | closes the Microbench of "Choose threads and execution mode": onnxruntime already takes one (`BGE_ORT_THREADS`), but the proxima CPU evaluator has none for f32 graphs (see that job), so it needs a worker count on the f32 path through `run_resolved_nodes_in_arena`, then a `bge_eval` setting run at the same count |
| sequence-length and batch arms | `bge_ort` and `bge_eval` run the three fixed sentences only; a length and batch sweep with an onnxruntime counterpart does not exist (the old harness path `scripts/onnx_reference/` is not in this tree) |
| driver that alternates the two arms | one script that runs `bge_eval` and `bge_ort` in alternating rounds, records date, machine and both commits, and calls `emb_diff` |
| onnxruntime 1.20.1 source | only a 1.30.0 checkout is available locally; the 1.20.1 tag is needed to cite kernels for the measured binary |
| MNIST vs onnxruntime | `ort-arm`'s `EmbedSession` is BGE-shaped, its `embed` (`tools/ort-arm/src/session.rs:232`) takes token ids; an MNIST session is not written |
| quantized models | no onnxruntime arm on a quantized graph |
| download source for the ONNX file | the repo names the model, not the file; a manifest line naming the repository path closes it |
| tokenization | BGE's token ids are hand-built because `proxima-tokenizer` has no WordPiece (`bge_eval.rs:17-24`); both arms receive the same ids |

## Where the designs differ

| aspect | omega / proxima | onnxruntime |
|---|---|---|
| lowering time | `lower_graph_pinned_cached` (`proxima-onnx/src/lower.rs:1048`) amortizes the per-call re-decode that `lower_graph_pinned` alone would pay (`bge_eval.rs:12-14`) | graph optimized once at session creation; upstream docs, not verified here |
| arena | one `StaticArena` per distinct pinned sentence length, with the graph's initializers as constants (`bge_eval.rs:6-8`) | upstream docs, not verified here |
| Accelerate | default-off route, switched by `set_accelerate_gemm_enabled` (`proxima-tensor/src/cpu/arena.rs:3061`); the `bge_eval` arm runs with it off and on (`bge_eval.rs:52-56,246`) | not used |
