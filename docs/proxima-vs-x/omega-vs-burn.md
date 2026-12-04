# omega vs burn

Counterpart of burn 0.19.1: omega lowers a program-as-data (`proxima-tensor` ops) to Metal, CUDA, WGSL or CPU; burn is a generic `Tensor<B, D>` over swappable `Backend` types, with autodiff as a backend decorator. One head-to-head lane exists in the tree: ONNX MNIST inference, proxima's CPU evaluator against burn's single-thread NdArray, through `scripts/burn_reference` on one side and `proxima-onnx`'s `mnist_f32_lane` bench on the other. Training has no head-to-head arm: burn's own MNIST example is a different network from the one omega trains.

## Answer table

Incumbent: burn 0.19.1, a local checkout (workspace version at `burn@993e212d/Cargo.toml:27` in that checkout, branch `release/0.19`, revision `993e212d`, so every incumbent citation below is rooted as `burn@993e212d/`). Paths in the burn column are relative to that checkout. The checkout's commit hash is recorded with each run, see Measured.

| question | omega / proxima | burn 0.19.1 |
|---|---|---|
| tensor type | none; a program is a `Vec<Op>`, `proxima-autograd/src/lib.rs:4-6`, `omega/README.md:35` | `Tensor<B, const D: usize, K = Float>`, `burn@993e212d/crates/burn-tensor/src/tensor/api/base.rs:73` |
| autograd | graph transform `differentiate`, `proxima-autograd/src/adjoint.rs:214` | `Autodiff<B, C = NoCheckpointing>`, "a backend decorator, extending the functionality of any backend with backpropagation", `burn@993e212d/crates/burn-autodiff/src/backend.rs:16-19` |
| backends | `Engine::{Cpu, Gpu}` `omega/src/backend.rs:152`; `GpuDriver::{Metal, Wgpu, Cuda, Hip}` `:236` | feature-selected crates: `ndarray`, `wgpu`, `cuda`, `rocm`, `tch`, `candle`, `cpu`, `vulkan`, `webgpu`, `metal`, `burn@993e212d/crates/burn/Cargo.toml:127-138` |
| model definition | `Vec<Op>` with `Op::Input` leaves; no `Module` | `#[derive(Module)]` structs generic over `B: Backend`, `burn@993e212d/examples/mnist/src/model.rs:13-14` |
| optimizer | no trait; Adam as nine graph nodes, `proxima-autograd/src/optimizer.rs:1-8`, `:364` | `AdamWConfig` with `with_cautious_weight_decay`, used at `burn@993e212d/examples/mnist/src/training.rs:63-65` |
| train loop | `train_step` `proxima-autograd/src/train.rs:69`, `fit` `:171` | `LearnerBuilder` from `burn-train`, `burn@993e212d/examples/mnist/src/training.rs:97` |
| ONNX in | `proxima_onnx::lower::lower_graph` to `Op`, `proxima-onnx/src/lower.rs:203-211`; "48 ops" is `TODO.md:271`, a plan file, not re-counted here | `burn-import` code-generates a Rust model from `.onnx` at build time, `scripts/burn_reference/build.rs:7-14` |
| fusion | a pass over the algebra, not a recognizer (owner goal, `TODO.md:290`) | `fusion` feature, `burn@993e212d/crates/burn/Cargo.toml:107`; nothing further verified |

## Use it

Two jobs people use burn for: run a model on a backend you pick, and train one with autodiff. Each job shows burn's code, then omega's, then what to know before swapping.

How to read the blocks. Omega and proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation is stripped and `// ...` marks lines left out, nothing else is changed. Burn blocks are copied from `scripts/burn_reference/src/bin/mnist_bench.rs`, an in-tree binary that calls burn (package `burn-reference`, `scripts/burn_reference/Cargo.toml:4`), not from a burn checkout. No cargo ran for this page's commands, so none of them was run here. The tree's one model server is `examples/openai_serve_gguf.rs`: GGUF only, one route, started through `serve_http` (`examples/openai_serve_gguf.rs:374`); the llama.cpp page's "Serve a model over HTTP" job shows it, so this page has no serving job of its own.

### Run a model on a chosen backend

burn: the backend is a type. `NdArray<f32>` is the CPU backend; the model is generic over it and every tensor carries it.

```rust
type Backend = NdArray<f32>;
// ...
let device = <Backend as burn::tensor::backend::Backend>::Device::default();
let model: Model<Backend> = Model::default();
```

```rust
let image_data: Vec<f32> = raw_image.iter().map(|&pixel| pixel as f32).collect();
let input = Tensor::<Backend, 1>::from_floats(image_data.as_slice(), &device).reshape([1, 1, 28, 28]);
let input = ((input / 255) - 0.1307) / 0.3081;
let output = model.forward(input);
```

Source: `NdArray` (`scripts/burn_reference/src/bin/mnist_bench.rs:89,98-99`) and `from_floats` (`scripts/burn_reference/src/bin/mnist_bench.rs:119-122`). Run, from `scripts/burn_reference`: `cargo run --release --bin mnist_bench -- 1000 5` (arguments `mnist_bench.rs:91-92`). That crate's burn dependencies are git dependencies pinned to one burn revision, fetched by cargo (`scripts/burn_reference/Cargo.toml:17,26`), and the model and dataset paths come from `PROXIMA_MNIST_ONNX` and `PROXIMA_MNIST_DIR`, so export them first (see Run it).

proxima: the same ONNX file is parsed, lowered to `Op`, and evaluated by the `proxima-tensor` CPU evaluator. The backend is not a type parameter.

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

Source: `evaluate_named` (`proxima-onnx/benches/mnist_f32_lane.rs:200-202`). Run: `cargo bench -p proxima-onnx --bench mnist_f32_lane --features mnist-f32-bench` (`proxima-onnx/Cargo.toml:92-95`, feature at `:23`, package `:2`). It needs `mnist.onnx` and idx files at the paths in `PROXIMA_MNIST_ONNX` and `PROXIMA_MNIST_DIR`, and clean-skips when they are missing (`proxima-onnx/benches/mnist_f32_lane.rs:139-147`).

What omega and proxima add or lack for this job:

- Adds: no `Tensor<B, D>` type to thread through your code. A program is a `Vec<Op>` (`proxima-autograd/src/lib.rs:4-6`, `omega/README.md:35`), so the backend is a `RuntimeConfig` field (`omega/README.md:10`), not a generic parameter.
- Lacks: burn's typed tensors. Burn's tensor type is `Tensor<B, const D: usize, K = Float>` (`burn@993e212d/crates/burn-tensor/src/tensor/api/base.rs:73`), so backend and rank are in the type; a `Vec<Op>` carries its shape as data, `Extent` in `Op::Input` (`omega/examples/omega_hello_tensor.rs:21-25`).
- Caveat: this proxima arm is the CPU evaluator, not an omega GPU lowering, and burn's arm is single-threaded NdArray (`scripts/burn_reference/Cargo.toml:17`). It is a surface comparison, not a speed claim; the page's Measured table holds the numbers.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| timer window `proxima-onnx/benches/mnist_f32_lane.rs:249-261` / `scripts/burn_reference/src/bin/mnist_bench.rs:138-144`, per-image mean and p50 | one MNIST image through the same `mnist.onnx`, f32, CPU, batch 1, 1000 t10k images; both windows cover one image's raw idx pixel bytes, the conversion and normalization (proxima `normalize_pixels`, `mnist_f32_lane.rs:177-181` called at `:250`; burn `from_floats` and the divide and mean/std steps, `mnist_bench.rs:139-141`), the run (`evaluate_named` `mnist_f32_lane.rs:253-255` / `forward` `mnist_bench.rs:142`), and the logits read on the host (`get` `mnist_f32_lane.rs:256-258` / `into_data` `mnist_bench.rs:143`) | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |

Measured below holds the same two loops as its inference rows.

### Train with autodiff

burn: autodiff is a backend decorator, `Autodiff<B>`, wrapped around any backend (`burn@993e212d/crates/burn-autodiff/src/backend.rs:16-19`). No in-tree script trains with burn, so no burn training code is shown; upstream docs, not verified here.

proxima: `differentiate` takes the program and the loss node and returns a new backward program, built once. Gradients are looked up by the leaf's name.

```rust
let network = build_network();
let differentiated =
    differentiate(&network.program, network.loss).expect("scalar loss differentiates");
let grad_w1 = differentiated
    .gradient_of_named("w1")
    .expect("w1 feeds the loss");
let grad_b1 = differentiated
    .gradient_of_named("b1")
    .expect("b1 feeds the loss");
```

Source: `fit_trains_the_same_mlp_training_loop_rs_trains_by_hand` (`proxima-autograd/tests/train_fit.rs:153-161`). Run: `cargo test -p proxima-autograd --test train_fit fit_trains_the_same_mlp_training_loop_rs_trains_by_hand` (package `proxima-autograd/Cargo.toml:2`; no `required-features`). `differentiate` is `proxima-autograd/src/adjoint.rs:214`.

What proxima adds or lacks for this job:

- Adds: the backward pass is a program, planned and lowered like the forward one, rather than a decorator over a backend.
- Adds: Adam is a graph over `(param, grad, m, v)`, `proxima-autograd/src/optimizer.rs:1-8`.
- Training has no head-to-head arm: burn's own MNIST example is a different network from the one omega trains (see the page header).

Microbench: none in the tree yet. A bench must time one training step (forward, backward, Adam update) through proxima's `differentiate` program run by `train_step` and through burn's `Autodiff` backend with an Adam optimizer step, same 784-128-10 MLP, batch 32, f32, CPU. The proxima side exists: `train_step` is timed at `proxima-autograd/benches/train_step_lane.rs:619`. No burn side does.

## Measured

Every cell below reads `rerun pending`: the rerun fills every cell, and no number from an earlier run is carried here. The proxima side is the generic CPU evaluator `proxima_tensor::cpu::evaluate_named` (`proxima-onnx/benches/mnist_f32_lane.rs:253-255`), not omega's GPU path. The burn side is NdArray with burn's default features off, so single-thread and no SIMD, a choice its source records (`scripts/burn_reference/src/bin/mnist_bench.rs:10-17`). Both arms read the same `mnist.onnx` and the same t10k idx files, 1000 images (`mnist_f32_lane.rs:38`, `mnist_bench.rs:31`). Each run also records the commit of the burn checkout beside the proxima commit.

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| parity: ONNX MNIST t10k accuracy, 1000 images; harness `mnist_f32_lane.rs:210-214` vs `mnist_bench.rs:129` | f32 | cpu | rerun pending | rerun pending | rerun pending | equal | rerun pending | rerun pending | rerun pending | rerun pending |
| ONNX MNIST inference, per image, mean; `mnist_f32_lane.rs:272-278` vs `mnist_bench.rs:166` | f32 | cpu | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| ONNX MNIST inference, per image, p50; same lines | f32 | cpu | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |

The proxima bench asserts accuracy at or above `MIN_ACCURACY` (`mnist_f32_lane.rs:44`, assert at `:215-219`) and prints the value; the burn harness prints its accuracy once, before the timed rounds (`mnist_bench.rs:129`). The two must agree before any timing row is read. Burn runs `round_count` rounds, default 5 (`mnist_bench.rs:92`), and prints a mean and p50 per round plus a `SUMMARY` line; the proxima bench prints one manual sweep line plus criterion's own estimate. Which proxima figure sits against which burn figure is decided when the rerun is written down, so both are recorded.

Burn's own MNIST training example (`examples/mnist` in the burn checkout) is not an arm of this lane: it trains a two-convolution CNN with dropout and AdamW (`burn@993e212d/examples/mnist/src/model.rs:13-22`), while omega's page-03 workload is a 784-128-10 MLP (`docs/omega/03-train.md:81`). Different network, schedule and optimizer, so no row exists for it.

## Run it

Both arms read a model and idx files, so both go through the guard.

Burn arm, `scripts/burn_reference` (inference only; it adapts burn's `onnx-inference` example, `mnist_bench.rs:1-8`):

```
cd <repo root>/scripts/burn_reference
<repo root>/scripts/guard-run.sh 900 -- cargo run --release --bin mnist_bench -- 1000 5
```

- Arguments are image count (default 1000) and round count (default 5), `mnist_bench.rs:91-92`. It prints an `accuracy=` line, per-round lines and a `SUMMARY` line on stderr (`:129`, `:151`, `:166`).
- The crate has its own `[workspace]` (`scripts/burn_reference/Cargo.toml:1`) and is in the root `exclude` (`./Cargo.toml:68-76`). It declares no `[[bin]]` or `required-features`; the default feature is `embedded-model` (`scripts/burn_reference/Cargo.toml:11-12`).
- Its burn and burn-import dependencies are git deps pinned to one burn revision that cargo fetches (`scripts/burn_reference/Cargo.toml:17,26`), and the model and dataset locations come from `PROXIMA_MNIST_ONNX` and `PROXIMA_MNIST_DIR` (`MODEL_ENV` and `DATASET_ENV` in `mnist_bench.rs:29-30`, `MODEL_ENV` in `scripts/burn_reference/build.rs:5`). Export both before running; the binary panics when either is unset.
- It builds NdArray with `default-features = false` (`scripts/burn_reference/Cargo.toml:17`).

Proxima arm (CPU, same `mnist.onnx` and idx files), command from `proxima-onnx/benches/mnist_f32_lane.rs:21`, `[[bench]]` at `proxima-onnx/Cargo.toml:92-95` with `required-features = ["mnist-f32-bench"]`, feature at `:23`:

```
cd <repo root>
scripts/guard-run.sh 900 -- cargo bench -p proxima-onnx --bench mnist_f32_lane --features mnist-f32-bench -- --save-baseline mnist-f32-lane
```

`proxima-onnx/benches/mnist_f32_lane.rs` reads the same two variables through `model_path` (`:32-34`) and `dataset_dir` (`:35-37`) and clean-skips when either is missing (`:139-147`); a skipped run measured nothing. Run the two arms in one interleaved window on a quiet host (`mnist_f32_lane.rs:19-20`).

## Gaps

| missing comparison | artifact that closes it |
|---|---|
| portable harness paths | the model and dataset paths come from `PROXIMA_MNIST_ONNX` and `PROXIMA_MNIST_DIR` in both arms (`mnist_f32_lane.rs:32-37`, `mnist_bench.rs:29-30`, `scripts/burn_reference/build.rs:5`), and the burn crates are git dependencies pinned by revision (`scripts/burn_reference/Cargo.toml:17,26`), so no sibling checkout is needed |
| training, same workload; also the Microbench of "Train with autodiff" | a burn arm (a second bin in `scripts/burn_reference`, per-step timer around one `Autodiff` step) configured to 784-128-10, 8,000 examples, batch 32, 4 epochs, built by editing `burn@993e212d/examples/mnist/src/model.rs` and `training.rs`, reporting the three numbers of `docs/omega/03-train.md:89-91` (first-epoch mean loss, last-epoch mean loss, test accuracy) |
| burn at its default features | `scripts/burn_reference` disables rayon and SIMD (`mnist_bench.rs:10-17`); an arm with burn-ndarray's defaults (`std`, `simd`, `multi-threads`) is not in the tree |
| omega GPU vs burn wgpu or cuda | no arm exists on either side; both existing arms are CPU |
| MNIST bench on the burn side as a criterion bench | the burn arm is a hand-timed binary, the proxima arm has criterion; a matching harness shape does not exist |

## Where the designs differ

| aspect | omega / proxima | burn |
|---|---|---|
| what is compiled | one op algebra lowered per backend by emitters (`omega/src/msl/`, `omega/src/wgsl.rs`, `omega/src/cuda.rs`) | generic Rust monomorphized per `B: Backend` (`burn@993e212d/examples/mnist/src/model.rs:14`) |
| ONNX | lowered at run time to `Op` | translated at build time to Rust source by `burn-import` (`scripts/burn_reference/build.rs:7-14`) |
| backward pass | built once as a program; nothing recorded per step, `docs/omega/03-train.md:24` | decorator backend; `NoCheckpointing` is the default strategy (`burn@993e212d/crates/burn-autodiff/src/backend.rs:19`) |
| device choice | config value, `omega/README.md:10` | type parameter `B: AutodiffBackend`, `burn@993e212d/examples/mnist/src/training.rs:60` |
| dtype in training | float32 activations and gradients; moments carry configurable layouts, `docs/omega/03-train.md:58,105` | not checked |
