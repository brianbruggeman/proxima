# omega vs pytorch

Counterpart of PyTorch's tensor, autograd and optimizer stack: `proxima-tensor` (the op algebra, a program as data), `proxima-autograd` (reverse-mode adjoint transform, Adam as a graph) and `omega` (lowering to Metal, CUDA, WGSL, CPU). Both halves of the head-to-head lanes are in the tree: `tools/torch-arm/benches/torch_jobs.rs` times proxima and PyTorch (libtorch through the `tch` crate) side by side on each job. One timed run of all 16 ids is recorded (2026-12-04, commit 22edf3026c4, Apple M1 Max 10 cores, macOS 15.8, taken while another session loaded the machine). On it, proxima is 147 to 153 times slower than libtorch on the 64x64 and 256x256 matmuls and 7.85 times slower on the training step, and within 16% on loading weights.

## Answer table

Incumbent: PyTorch. No PyTorch source is in this tree; the bench arm links a libtorch binary (see Run it). The cells below are not bench output, so every PyTorch cell is "upstream docs, not verified here".

| question | proxima / omega | pytorch |
|---|---|---|
| tensor type | none. A program is a `Vec<Op>`; "there is no `Tensor<B, D>` value type", `proxima-autograd/src/lib.rs:3`; `Op` enum at `proxima-tensor/src/op.rs:208`; omega has "no tensor object and no operators", `omega/README.md:35` | `torch.Tensor`, upstream docs, not verified here |
| autograd | `differentiate(program, loss)` returns a backward program, built once, nothing recorded per step, `proxima-autograd/src/adjoint.rs:214`; `docs/omega/03-train.md:24` | tape recorded while the forward runs, upstream docs, not verified here |
| optimizer | no trait; Adam is nine elementwise nodes over `(param, grad, m, v)`, `proxima-autograd/src/optimizer.rs:1-8`, built by `adam_step` at `:364` | `torch.optim.Optimizer` classes, upstream docs, not verified here |
| train loop | `train_step` `proxima-autograd/src/train.rs:69`, `fit` `:171`; omega adds a `TrainConfig` seam behind the default-off `train` feature, `omega/Cargo.toml:471` | `loss.backward(); opt.step()`, upstream docs, not verified here |
| backends | `Engine::{Cpu, Gpu}` `omega/src/backend.rs:152`; `GpuDriver::{Metal, Wgpu, Cuda, Hip}` `:236` (Cuda and Hip behind `cuda-driver`); emitters `omega/src/msl/`, `omega/src/wgsl.rs`, `omega/src/cuda.rs` | CUDA, ROCm, MPS, CPU, upstream docs, not verified here |
| backend selection | config edit (`RuntimeConfig` engine and driver), not a code change, `omega/README.md:10` | `.to(device)` on tensors, upstream docs, not verified here |
| model interchange in | ONNX: `proxima_onnx::lower::lower_graph` (`proxima-onnx/src/lower.rs:310`) to `proxima_tensor::Op`; GGUF type table `GgmlType`, `proxima-gguf/src/types.rs:111`. MLIR / torch import: none, see below | `torch.onnx.export`, `torch.load`, upstream docs, not verified here |
| MLIR | `proxima-mlir` is a stub: `src/lib.rs` is one line (`#![cfg_attr(not(feature = "std"), no_std)]`) and `torch` occurs in the crate only in two description strings, `proxima-mlir/Cargo.toml:3` and `proxima-mlir/README.md:3`, which promise Linalg export plus torch and StableHLO import. `TODO.md:285` says "none; card above" | `torch.export`, upstream docs, not verified here |

The `proxima-mlir` README and Cargo description promise a torch import path. The code does not contain one. The import card is `TODO.md:246`: count how many ops of a torch-mlir dump map to omega's op set with no new op. The only test file in the crate is `proxima-mlir/tests/mlir_tool.rs`, a pinned `mlir-opt` / `mlir-runner` harness (`mlir_tool.rs:1-2`), which exercises the tools, not an importer.

## Use it

Three jobs people use PyTorch for: do tensor math, train a network, and load a saved model. Each job shows omega's and proxima's code and what to know before swapping. No python source in the tree imports PyTorch, so every PyTorch side below reads "upstream docs, not verified here" and carries no code; the Microbench of each job names the `tch` call that stands in for it.

Omega and proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation is stripped and `// ...` marks lines left out, nothing else is changed. No cargo ran for this page's commands, so none of them was run here. The tree's one model server is `examples/openai_serve_gguf.rs`: GGUF only, one route, started through `serve_http` (`examples/openai_serve_gguf.rs:374`); the llama.cpp page's "Serve a model over HTTP" job shows it, so this page has no serving job of its own.

### Tensor math

PyTorch: upstream docs, not verified here.

omega: there is no tensor value. The program is a `Vec<Op>` built first, bound to named buffers, planned once from a `RuntimeConfig`, then executed.

```rust
let input = |name: &str| Op::Input {
    dtype: DType::FLOAT32,
    shape: vec![Extent::Static(4)],
    name: Some(name.into()),
};
let identity = || IndexMap::Affine(map::projection(1, &[0]));
let program = vec![
    input("a"),
    input("b"),
    Op::Elementwise {
        dtype: DType::FLOAT32,
        body: ScalarOp::Add,
        operands: vec![(NodeId(0), identity()), (NodeId(1), identity())],
        name: None,
    },
];
let left = [1.0_f32, 2.0, 3.0, 4.0];
let right = [10.0_f32, 20.0, 30.0, 40.0];
let named = [
    ("a", QuantizedBlock::Float32(&left)),
    ("b", QuantizedBlock::Float32(&right)),
];

let (mut plan, report) = plan_named_with_config(&config, &program, &[], &named, &[NodeId(2)])?;
let result = execute_plan_named(&mut plan, &named)?;
```

Source: `input` (`omega/examples/omega_hello_tensor.rs:21-45`; `config` comes from a two-line TOML, `engine = "cpu"` and `gpu_driver = "auto"`, `omega/examples/omega_hello_tensor.toml:1-2`). Run: `cargo run -p proxima-omega --example omega_hello_tensor` (package `omega/Cargo.toml:2`; no `[[example]]` entry or required feature, `omega/examples/omega_hello_tensor.rs:5`).

What omega adds or lacks for this job:

- Adds: the backend is a config edit, not a `.to(device)` call on each tensor (`omega/README.md:10`).
- Lacks: any tensor object or operator. Omega has "no tensor object and no operators" (`omega/README.md:35`), so you build `Op` values.

Microbench: `tools/torch-arm/benches/torch_jobs.rs`, group `torch_jobs/tensor_math`. Both arms run on CPU, one intra-op thread and one interop thread (`one_thread`, `torch_jobs.rs:109-113`), and a parity assert runs before any timing. The add is `bench_add` (`torch_jobs.rs:314`): `execute_plan_named` on the program of `omega/examples/omega_hello_tensor.rs:21-45`, planned by `plan_named_with_config` outside the timer (`torch_jobs.rs:322`), against a `tch` add on prebuilt tensors (`torch_jobs.rs:334-336`). The matmul ids are `bench_contraction_shape` (`torch_jobs.rs:281`), planned outside the timer the same way (`torch_jobs.rs:291`). The cells below come from one timed run (2026-12-04, commit 22edf3026c4, Apple M1 Max 10 cores, macOS 15.8), and the correctness run's parity values are in Measured.

| id | what both arms time | proxima | torch | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `torch_jobs/tensor_math/{proxima,torch}/add_4` | elementwise add of two 4-element vectors (`torch_jobs.rs:330-336`) | 3.0030 µs | 564.50 ns | 5.32 (lower is better; proxima is slower) | 2026-12-04 | Apple M1 Max 10 cores, macOS 15.8 | 22edf3026c4 | 1 criterion run |
| `torch_jobs/tensor_math/{proxima,torch}/2x3_by_3x4` | matmul (`torch_jobs.rs:303-310`) | 5.8229 µs | 574.89 ns | 10.1 (lower is better; proxima is slower) | 2026-12-04 | Apple M1 Max 10 cores, macOS 15.8 | 22edf3026c4 | 1 criterion run |
| `torch_jobs/tensor_math/{proxima,torch}/64x64` | matmul (`torch_jobs.rs:303-310`) | 252.20 µs (range 192.26 to 337.58 µs, wide) | 1.6458 µs | 153 (lower is better; proxima is slower) | 2026-12-04 | Apple M1 Max 10 cores, macOS 15.8 | 22edf3026c4 | 1 criterion run |
| `torch_jobs/tensor_math/{proxima,torch}/256x256` | matmul (`torch_jobs.rs:303-310`) | 5.2465 ms | 35.616 µs | 147 (lower is better; proxima is slower) | 2026-12-04 | Apple M1 Max 10 cores, macOS 15.8 | 22edf3026c4 | 1 criterion run |

### Train a network

PyTorch: upstream docs, not verified here.

proxima: `differentiate` takes the forward program and the loss node and returns a backward program, built once; nothing is recorded per step. Gradients are looked up by the leaf's name.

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

Source: `fit_trains_the_same_mlp_training_loop_rs_trains_by_hand` (`proxima-autograd/tests/train_fit.rs:153-161`). Run: `cargo test -p proxima-autograd --test train_fit fit_trains_the_same_mlp_training_loop_rs_trains_by_hand` (package `proxima-autograd/Cargo.toml:2`; no `required-features`). `differentiate` is `proxima-autograd/src/adjoint.rs:214`; the loop helpers are `train_step` (`proxima-autograd/src/train.rs:69`) and `fit` (`:171`).

What proxima adds or lacks for this job:

- Adds: nothing is recorded while the forward runs; the backward program is built once (`docs/omega/03-train.md:24`).
- Adds: Adam is nine elementwise nodes over `(param, grad, m, v)`, with no optimizer trait (`proxima-autograd/src/optimizer.rs:1-8`).
- Lacks: an imperative `loss.backward(); opt.step()` pair on live values. You build the programs, then run them.

Microbench: `tools/torch-arm/benches/torch_jobs.rs`, group `torch_jobs/train_step` (`bench_train_step`, `torch_jobs.rs:646`). It times one training step (forward, backward, Adam update) through proxima's `train_step` (`torch_jobs.rs:720`) and through `tch`'s `step` (`torch_jobs.rs:737`), same 784-128-10 MLP, batch 32, f32, CPU, one thread, on real MNIST batches. The timed proxima call in the autograd lane's own bench is `train_step_lane.rs:620`. Parity runs first: 20 steps of loss on the same batches, compared at a relative tolerance of 1/1000 (`torch_jobs.rs:695-700`).

| id | what both arms time | proxima | torch | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `torch_jobs/train_step/{proxima,torch}/mlp_784-128-10_batch_32` | one step: forward, backward, Adam update of every parameter (`torch_jobs.rs:719-722`, `:736-738`) | 2.6803 ms | 341.65 µs (range 242.44 to 459.17 µs, wide) | 7.85 (lower is better; proxima is slower) | 2026-12-04 | Apple M1 Max 10 cores, macOS 15.8 | 22edf3026c4 | 1 criterion run |

Loss parity before timing, from the `--test` correctness run of 2026-12-04 at commit 47bdab6e012 (`smoke.log` lines 300-301): first step proxima 2.4001122, torch 2.400112; step 20 proxima 1.1441125, torch 1.1441122; max relative diff over the 20 steps 0.00000047683716 (tolerance 1/1000). The same run printed `parity add_4`, `2x3_by_3x4`, `64x64` and `256x256` at max relative diff 0 (lines 279, 284, 289, 294) and `parity` of every tensor of the three load files at 0 (lines 307, 312, 317-320).

### Load a saved model

PyTorch: upstream docs, not verified here.

proxima: the checkpoint is a GGUF or an ONNX file, not a pickle. `parse_complete` reads the sans-IO header and tensor directory, then `LoadedModel::load_with_serving` binds the weights under a `ServingConfig`.

```rust
let parsed = match parse_complete(file_bytes) {
    Ok(parsed) => parsed,
    Err(error) => {
        println!("GGUF PARSE FAILED: {error}");
        println!("GGUF PARSE FAILED (debug): {error:?}");
        return;
    }
};
```

Source: `parse_complete` (`examples/gguf_generate.rs:603-610`).

```rust
let load_config =
    supported_serving_config(gguf_path, requested_backend.gpu_layers(), &settings);
let mut model = match LoadedModel::load_with_serving(&parsed, file_bytes, &load_config) {
    Ok(model) => model,
    Err(error) => {
        println!("WEIGHT LOAD FAILED: {error}");
        println!("WEIGHT LOAD FAILED (debug): {error:?}");
        return;
    }
};
```

Source: `load_with_serving` (`examples/gguf_generate.rs:621-630`). Run: `cargo run -p proxima-lib --example gguf_generate -- <gguf-path> <prompt> <max-tokens> cpu` (package `./Cargo.toml:279`; no `required-features`, `./Cargo.toml:2036-2038`; arguments `examples/gguf_generate.rs:31-32`). It needs a GGUF file that is not in this repo.

What proxima adds or lacks for this job:

- Adds: ONNX in through `proxima_onnx::lower::lower_graph` (`proxima-onnx/src/lower.rs:310`).
- Lacks: any torch import. `proxima-mlir` promises one in its description strings but contains none (see the MLIR row above and `TODO.md:246`).

Microbench: `tools/torch-arm/benches/torch_jobs.rs`, group `torch_jobs/load_weights` (`bench_load_weights`, `torch_jobs.rs:813`). Disclosure: the example above loads a GGUF checkpoint through `load_with_serving`, and `tch` has no GGUF reader. So the bench times the weights-file step, not model binding: read the file, parse it, copy each tensor out, on one safetensors file written by `tch` (`write_weights`, `torch_jobs.rs:242`) and read by both arms. The proxima arm is `load_proxima` (`torch_jobs.rs:754`: `parse_complete` plus a copy of each payload), the torch arm is `Tensor::read_safetensors` (`torch_jobs.rs:808-810`), and a parity assert on every tensor runs first (`assert_load_parity`, `torch_jobs.rs:776`).

| id | what both arms time | proxima | torch | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `torch_jobs/load_weights/{proxima,torch}/24_elems` | one safetensors file of 24 elements, disk to tensors in memory (`torch_jobs.rs:805-811`) | 15.729 µs | 13.507 µs | 1.16 (lower is better; proxima is slower) | 2026-12-04 | Apple M1 Max 10 cores, macOS 15.8 | 22edf3026c4 | 1 criterion run |
| `torch_jobs/load_weights/{proxima,torch}/4Mi_elems` | one safetensors file of 4Mi elements (`torch_jobs.rs:77`) | 5.1057 ms | 4.6532 ms | 1.10 (lower is better; proxima is slower) | 2026-12-04 | Apple M1 Max 10 cores, macOS 15.8 | 22edf3026c4 | 1 criterion run |
| `torch_jobs/load_weights/{proxima,torch}/mlp_784-128-10_batch_32` | one safetensors file of the four MLP parameters (`torch_jobs.rs:826-831`) | 50.835 µs | 58.575 µs | 0.868 (lower is better; proxima is faster) | 2026-12-04 | Apple M1 Max 10 cores, macOS 15.8 | 22edf3026c4 | 1 criterion run |

## Measured

The Microbench tables above carry one criterion run of `torch_jobs`: 2026-12-04, commit 22edf3026c4, Apple M1 Max 10 cores, macOS 15.8, started while another session held the 1-minute load average at 23.62, so ranges wider than ±15% are marked `wide`. Every parity check in that run printed a max relative difference of 0, except the train-step loss at 4.77e-7. The sweep row below is one `train_step_lane` run on 2026-12-04 at the same commit, started at a 1-minute load average of 27.69. That bench has no PyTorch arm, so the row carries no ratio; the `torch_jobs/train_step` row above is the cross-engine comparison. The incumbent arm is `tools/torch-arm/benches/torch_jobs.rs`; the train-lane bench header points at it (`proxima-autograd/benches/train_step_lane.rs:6-7`). The proxima side runs `train_step` on the `proxima-tensor` CPU evaluator, not an omega GPU path. Workload: MLP 784-128-10, batch 32, Adam, real MNIST (`train_step_lane.rs:150-154`), 20 warm-up and 100 measured steps per sweep (`:157-158`).

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| parity: per-step loss against PyTorch on the same batches, 20 steps, max relative diff 0.00000047683716 (`--test` correctness run, no timing) | f32 | cpu | 1.1441125 at step 20 | 1.1441122 at step 20 | n/a | n/a | 2026-12-04 | Apple M1 Max 10 cores, macOS 15.8 | 47bdab6e012 | 1 |
| train step p50, baseline sweep `train_step`, `sweep_baseline` `proxima-autograd/benches/train_step_lane.rs:606` | f32 | cpu | 3.0025 ms (mean 3.0007 ms, p95 3.1956 ms, CoV 4.16%) | no arm in `train_step_lane`; torch's step is the `torch_jobs/train_step` row | n/a, one-engine sweep | lower | 2026-12-04 | Apple M1 Max 10 cores, macOS 15.8 | 22edf3026c4 | 1 sweep of 100 measured steps, started at 1-minute load average 27.69 |

The parity row's producer is `torch_jobs.rs:695-700` (20 steps, same ordered batches, relative tolerance 1/1000, asserted before any timing); its value is from a correctness run, `--test`, which times nothing. The bench's own convergence gate (loss must drop over the measured steps) and its arena-versus-baseline bit-identity assert (`assert_arena_bit_identical_to_baseline`, `train_step_lane.rs:724`, called at `:984`) are proxima-internal checks, not agreement with PyTorch. The bench also times a `scratch` arm and an `arena` arm (`sweep_scratch` `:640`, `sweep_arena` `:686`, `report_sweep` `:786`); they are variants of the proxima step with no PyTorch counterpart, so they have no row.

`omega/benches/train_step_llama.rs` (`omega/Cargo.toml:797-800`) is not a PyTorch arm: it is configured to llama.cpp's finetune defaults (`train_step_llama.rs:1-12`).

## Run it

Both arms are CPU-only on a host-local MNIST idx directory, with no GPU and no model checkpoint. The torch arm still runs under `scripts/guard-run.sh SECONDS --`, like every other timed run.

The PyTorch arm needs libtorch 2.15.0 (`tch` is pinned to `=0.27.0`, `tools/torch-arm/Cargo.toml:27`). The `download-libtorch` feature cannot serve this host, so fetch the archive yourself (`torch_jobs.rs:10-19`): `libtorch-macos-arm64-2.15.0.zip` from `download.pytorch.org` (`https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-2.15.0.zip`), sha256 `9fb883c4defb251733a068c6776bc9937e5a20543ed9d5d9c88a395c287a6b70`; unpacked, `lib/libtorch_cpu.dylib` has sha256 `a4ef88210d1fc82ffcd24f4c33d2bbdb78fd4082ebcaedbd22b7d925cf19ba01` (`torch_jobs.rs:16-19`).

```
cd <repo root>
LIBTORCH=<libtorch> PROXIMA_MNIST_DIR=<mnist dir> \
  scripts/guard-run.sh 1500 -- cargo bench --manifest-path tools/torch-arm/Cargo.toml --bench torch_jobs -- --save-baseline torch-jobs
cargo bench -p proxima-autograd --bench train_step_lane --features train-step-bench -- --save-baseline train-step-lane
```

- The rpath to libtorch comes from `LIBTORCH` at build time (`tools/torch-arm/build.rs:7`), so no `DYLD_LIBRARY_PATH` is needed: macOS strips it when `guard-run.sh` (a SIP-protected `sh`) launches the bench.
- Add `-- --test` to the first command to run every id once with no timing: a correctness run that prints the parity lines. The command is the bench's own header, `torch_jobs.rs:40-41`.

- `[[bench]] train_step_lane`, `required-features = ["train-step-bench"]`: `proxima-autograd/Cargo.toml:84-87`; the feature is defined at `:40`. The command is the bench's own header, `train_step_lane.rs:26`.
- The train-lane bench reads MNIST idx files from the directory `dataset_dir()` returns (`train_step_lane.rs:148-150`), the `PROXIMA_MNIST_DIR` environment variable (empty when unset), and clean-skips with a message when the files are absent (`:969-972`). The torch arm reads the same variable and panics when it is unset (`torch_jobs.rs:385-387`). A skipped run measured nothing and is not a run.
- Run it on a quiet host (`train_step_lane.rs:24`).
- The accuracy test of the same network, omega side only (no PyTorch run to set beside it): `cargo nextest run -p proxima-autograd -E 'test(real_mnist_mlp_trains_and_classifies_at_reference_accuracy)' --no-capture`, command from `docs/omega/03-train.md:84-85`, test at `proxima-autograd/tests/real_mnist_training.rs:327`.
- Metal parity tests for a training step are GPU runs: `scripts/guard-run.sh 300 -- cargo val -p proxima-omega --features metal -E 'test(a_training_step_runs_on_metal_at_cpu_parity)'` (command shape from `docs/omega/03-train.md:67-68`). They compare omega's Metal step with omega's CPU step, not with PyTorch.

## Gaps

| missing comparison | artifact that closes it |
|---|---|
| quiet-machine run | `torch_jobs` ran once at a 1-minute load average of 23.62 (Run it); a run on a quiet machine would narrow the two `wide` rows (64x64 matmul, train step). The `train_step_lane` sweep under Measured started at a load average of 27.69, so it needs the same quiet rerun |
| GGUF load | a `tch`-side reader for the GGUF file `load_with_serving` binds (`examples/gguf_generate.rs:621-630`), or the same weights exported to a format both sides read; `load_weights` times only the weights-file step on safetensors |
| allocation counts | an allocation count per arm for every id; no counter is wired into `torch_jobs.rs` |
| PyTorch row on the page-03 workload | the same harness run for four epochs over 8,000 training images, reporting first-epoch mean loss, last-epoch mean loss and test accuracy, the three numbers of `docs/omega/03-train.md:89-91` |
| omega GPU training vs PyTorch MPS or CUDA | no arm exists on either side |
| MLIR torch import | an importer in `proxima-mlir`; `TODO.md:246` names the first measurement (ops of a torch-mlir dump that map with no new op) |

## Where the designs differ

| aspect | omega / proxima | pytorch |
|---|---|---|
| gradient | graph transform over the forward program; `Differentiated` carries the map from a forward node to its gradient node, `adjoint.rs:137`, `gradient_of` at `:163` | recorded at run time, upstream docs, not verified here |
| parameters | an `Op::Input` re-bound by name each step; `State` is `Vec<(String, Vec<f32>)>`, `proxima-autograd/src/train.rs:49` | `nn.Parameter` objects, upstream docs, not verified here |
| optimizer state layout | `first_moment_layout`, `second_moment_layout`, `hyper_layout` are config values over `proxima-numeric` layouts, `docs/omega/03-train.md:30,58` | dtype follows the parameter, upstream docs, not verified here |
| optimizer config | `AdamConfig::from_file` loads TOML, `proxima-autograd/src/optimizer.rs:289`; only Adam has it, SGD, RMSprop and AdamW do not (`03-train.md:103`) | constructor arguments, upstream docs, not verified here |
| mixed precision | none: activations and gradients are float32, `numerics` is recorded and not read, `03-train.md:105` | `torch.autocast`, upstream docs, not verified here |
| data loading | `fit` takes every batch in memory, `proxima-autograd/src/train.rs:177`; no streaming loader, `03-train.md:104` | `DataLoader`, upstream docs, not verified here |
