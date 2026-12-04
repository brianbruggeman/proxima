# omega vs pytorch

Counterpart of PyTorch's tensor, autograd and optimizer stack: `proxima-tensor` (the op algebra, a program as data), `proxima-autograd` (reverse-mode adjoint transform, Adam as a graph) and `omega` (lowering to Metal, CUDA, WGSL, CPU). The proxima half of one head-to-head lane, a per-step train-step bench, is in the tree. The PyTorch half is not, so this page carries no number until a harness exists on both sides and both are run.

## Answer table

Incumbent: PyTorch. No PyTorch source or install exists in this tree, so every PyTorch cell is "upstream docs, not verified here".

| question | proxima / omega | pytorch |
|---|---|---|
| tensor type | none. A program is a `Vec<Op>`; "there is no `Tensor<B, D>` value type", `proxima-autograd/src/lib.rs:3`; `Op` enum at `proxima-tensor/src/op.rs:208`; omega has "no tensor object and no operators", `omega/README.md:35` | `torch.Tensor`, upstream docs, not verified here |
| autograd | `differentiate(program, loss)` returns a backward program, built once, nothing recorded per step, `proxima-autograd/src/adjoint.rs:214`; `docs/omega/03-train.md:24` | tape recorded while the forward runs, upstream docs, not verified here |
| optimizer | no trait; Adam is nine elementwise nodes over `(param, grad, m, v)`, `proxima-autograd/src/optimizer.rs:1-8`, built by `adam_step` at `:364` | `torch.optim.Optimizer` classes, upstream docs, not verified here |
| train loop | `train_step` `proxima-autograd/src/train.rs:69`, `fit` `:171`; omega adds a `TrainConfig` seam behind the default-off `train` feature, `omega/Cargo.toml:471` | `loss.backward(); opt.step()`, upstream docs, not verified here |
| backends | `Engine::{Cpu, Gpu}` `omega/src/backend.rs:152`; `GpuDriver::{Metal, Wgpu, Cuda, Hip}` `:236` (Cuda and Hip behind `cuda-driver`); emitters `omega/src/msl/`, `omega/src/wgsl.rs`, `omega/src/cuda.rs` | CUDA, ROCm, MPS, CPU, upstream docs, not verified here |
| backend selection | config edit (`RuntimeConfig` engine and driver), not a code change, `omega/README.md:10` | `.to(device)` on tensors, upstream docs, not verified here |
| model interchange in | ONNX: `proxima_onnx::lower::lower_graph` (`proxima-onnx/src/lower.rs:212`) to `proxima_tensor::Op`; GGUF type table `GgmlType`, `proxima-gguf/src/types.rs:111`. MLIR / torch import: none, see below | `torch.onnx.export`, `torch.load`, upstream docs, not verified here |
| MLIR | `proxima-mlir` is a stub: `src/lib.rs` is one line (`#![cfg_attr(not(feature = "std"), no_std)]`) and `torch` occurs in the crate only in two description strings, `proxima-mlir/Cargo.toml:3` and `proxima-mlir/README.md:3`, which promise Linalg export plus torch and StableHLO import. `TODO.md:285` says "none; card above" | `torch.export`, upstream docs, not verified here |

The `proxima-mlir` README and Cargo description promise a torch import path. The code does not contain one. The import card is `TODO.md:246`: count how many ops of a torch-mlir dump map to omega's op set with no new op. The only test file in the crate is `proxima-mlir/tests/mlir_tool.rs`, a pinned `mlir-opt` / `mlir-runner` harness (`mlir_tool.rs:1-2`), which exercises the tools, not an importer.

## Use it

Three jobs people use PyTorch for: do tensor math, train a network, and load a saved model. Each job shows omega's and proxima's code and what to know before swapping. No copy of PyTorch is on this machine (no python source, install or script in the tree imports it), so every PyTorch side reads "no copy of PyTorch on this machine; upstream docs, not verified here" and carries no code.

Omega and proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation is stripped and `// ...` marks lines left out, nothing else is changed. No cargo ran for this page's commands, so none of them was run here. The tree's one model server is `examples/openai_serve_gguf.rs`: GGUF only, one route, started through `serve_http` (`examples/openai_serve_gguf.rs:374`); the llama.cpp page's "Serve a model over HTTP" job shows it, so this page has no serving job of its own.

### Tensor math

PyTorch: no copy of PyTorch on this machine; upstream docs, not verified here.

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

Microbench: none in the tree yet. A bench must time one elementwise add of two 4-element f32 vectors through proxima's `execute_plan_named` (planning by `plan_named_with_config` stays outside the timer) and through a `tch` tensor add on CPU, same inputs. No bench or example times an elementwise add through `execute_plan_named`; the benches that call it, `omega/benches/q4_0_matvec.rs` and `omega/benches/attn_single_row.rs`, time a matvec and an attention row. `tools/torch-arm` does not exist.

### Train a network

PyTorch: no copy of PyTorch on this machine; upstream docs, not verified here.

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

Microbench: none in the tree yet. A bench must time one training step (forward, backward, Adam update) through proxima's `train_step` and through `tch` (`backward` and an Adam step), same 784-128-10 MLP, batch 32, f32, CPU, one thread. The proxima side exists: `train_step` is timed at `proxima-autograd/benches/train_step_lane.rs:619`. `tools/torch-arm` does not.

### Load a saved model

PyTorch: no copy of PyTorch on this machine; upstream docs, not verified here.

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

- Adds: ONNX in through `proxima_onnx::lower::lower_graph` (`proxima-onnx/src/lower.rs:212`).
- Lacks: any torch import. `proxima-mlir` promises one in its description strings but contains none (see the MLIR row above and `TODO.md:246`).

Microbench: none in the tree yet. A bench must time loading one saved network, from file open to weights bound, through proxima's `parse_complete` and `load_with_serving` and through `tch` (`VarStore::load` or `CModule::load`), same weights exported to each format. The proxima side is timed in `gguf_generate`: `load_started` at `examples/gguf_generate.rs:620`, read at `:631`. `tools/torch-arm` does not exist.

## Measured

Every cell below reads `rerun pending`: the rerun fills every cell, and no number from an earlier run is carried here. The one arm is the proxima side of the train-step lane; the bench header still names a Python harness (`proxima-autograd/benches/train_step_lane.rs:6-7`, `proxima-onnx/scripts/torch_reference/train_bench.py`); that path is not in the tree (the directory `proxima-onnx/scripts/` does not exist) and is not the arm to build, which is a `tch` binary, `tools/torch-arm`. The incumbent cell cannot be filled until Gaps' first item is closed. The proxima side runs `train_step` on the `proxima-tensor` CPU evaluator, not an omega GPU path. Workload: MLP 784-128-10, batch 32, Adam, real MNIST (`train_step_lane.rs:148-151`), 20 warm-up and 100 measured steps per sweep (`:154-155`).

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| parity: per-step loss against PyTorch on the same batches | f32 | cpu | rerun pending | rerun pending | rerun pending | n/a | rerun pending | rerun pending | rerun pending | rerun pending |
| train step p50, baseline sweep `train_step`, `sweep_baseline` `proxima-autograd/benches/train_step_lane.rs:603` | f32 | cpu | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |

The parity row has no producer on the PyTorch side yet. The bench's own convergence gate (loss must drop over the measured steps) and its arena-versus-baseline bit-identity assert (`assert_arena_bit_identical_to_baseline`, `train_step_lane.rs:721`, called at `:937`) are proxima-internal checks, not agreement with PyTorch. The bench also times a `scratch` arm and an `arena` arm (`sweep_scratch` `:637`, `sweep_arena` `:683`, `report_sweep` `:783`); they are variants of the proxima step with no PyTorch counterpart, so they have no row.

`omega/benches/train_step_llama.rs` (`omega/Cargo.toml:797-800`) is not a PyTorch arm: it is configured to llama.cpp's finetune defaults (`train_step_llama.rs:1-12`).

## Run it

One arm exists. It is CPU-only on a host-local MNIST idx directory, with no GPU and no model checkpoint, so it does not go through `scripts/guard-run.sh`.

```
cd <repo root>
cargo bench -p proxima-autograd --bench train_step_lane --features train-step-bench -- --save-baseline train-step-lane
```

- `[[bench]] train_step_lane`, `required-features = ["train-step-bench"]`: `proxima-autograd/Cargo.toml:84-87`; the feature is defined at `:40`. The command is the bench's own header, `train_step_lane.rs:26`.
- The bench reads MNIST idx files from the absolute path in `DATASET_DIR`, `train_step_lane.rs:147`, and clean-skips with a message when it is absent (`:926-929`). A skipped run measured nothing and is not a run.
- Run it on a quiet host (`train_step_lane.rs:24`).
- The accuracy test of the same network, omega side only (no PyTorch run to set beside it): `cargo nextest run -p proxima-autograd -E 'test(real_mnist_mlp_trains_and_classifies_at_reference_accuracy)' --no-capture`, command from `docs/omega/03-train.md:84-85`, test at `proxima-autograd/tests/real_mnist_training.rs:327`.
- Metal parity tests for a training step are GPU runs: `scripts/guard-run.sh 300 -- cargo val -p proxima-omega --features metal -E 'test(a_training_step_runs_on_metal_at_cpu_parity)'` (command shape from `docs/omega/03-train.md:67-68`). They compare omega's Metal step with omega's CPU step, not with PyTorch.

## Gaps

| missing comparison | artifact that closes it |
|---|---|
| PyTorch arm | `tools/torch-arm`, a Rust binary over the `tch` crate (libtorch) in its own workspace like `tools/ort-arm` (`tools/ort-arm/Cargo.toml:8-9`), running the same 784-128-10 MLP, batch 32, Adam, one thread, on the same idx files, printing per-step p50 and the per-step loss. The bench header names a Python path, `proxima-onnx/scripts/torch_reference/train_bench.py` (`proxima-autograd/benches/train_step_lane.rs:7`); the arm is not written in Python. Closes the Microbench of "Train a network" |
| tensor-math arm | the same `tools/torch-arm` timing one add of two 4-element f32 tensors, and a proxima bench timing `execute_plan_named` on the program of `omega/examples/omega_hello_tensor.rs:21-45`; closes the Microbench of "Tensor math" |
| checkpoint-load arm | `tools/torch-arm` timing `tch` load of the same weights that proxima loads through `load_with_serving` (`examples/gguf_generate.rs:621-630`), exported once to each format; closes the Microbench of "Load a saved model" |
| parity row | the arm above emitting the loss per step on the same ordered batches the bench uses, compared against the proxima arm's loss before any timing is read |
| PyTorch row on the page-03 workload | the same harness run for four epochs over 8,000 training images, reporting first-epoch mean loss, last-epoch mean loss and test accuracy, the three numbers of `docs/omega/03-train.md:89-91` |
| bench dataset path | `DATASET_DIR` (`train_step_lane.rs:147`) is an absolute path on one machine; it needs to come from the environment or config for a run elsewhere |
| omega GPU training vs PyTorch MPS or CUDA | no arm exists on either side |
| MLIR torch import | an importer in `proxima-mlir`; `TODO.md:246` names the first measurement (ops of a torch-mlir dump that map with no new op) |

## Where the designs differ

| aspect | omega / proxima | pytorch |
|---|---|---|
| gradient | graph transform over the forward program; `Differentiated` carries the map from a forward node to its gradient node, `adjoint.rs:137`, `gradient_of` at `:163` | recorded at run time, upstream docs, not verified here |
| parameters | an `Op::Input` re-bound by name each step; `State` is `Vec<(String, Vec<f32>)>`, `proxima-autograd/src/train.rs:49` | `nn.Parameter` objects, upstream docs, not verified here |
| optimizer state layout | `first_moment_layout`, `second_moment_layout`, `hyper_layout` are config values over `proxima-numeric` layouts, `docs/omega/03-train.md:30,58` | dtype follows the parameter, upstream docs, not verified here |
| optimizer config | `AdamConfig::from_file` loads TOML, `optimizer.rs:289`; only Adam has it, SGD, RMSprop and AdamW do not (`03-train.md:103`) | constructor arguments, upstream docs, not verified here |
| mixed precision | none: activations and gradients are float32, `numerics` is recorded and not read, `03-train.md:105` | `torch.autocast`, upstream docs, not verified here |
| data loading | `fit` takes every batch in memory, `proxima-autograd/src/train.rs:177`; no streaming loader, `03-train.md:104` | `DataLoader`, upstream docs, not verified here |
