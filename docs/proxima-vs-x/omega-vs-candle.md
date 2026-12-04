# omega vs candle

Counterpart of `candle-core` 0.9.1: a Rust tensor library with an eager `Tensor`, a `Device` enum (CPU, CUDA, Metal) and built-in GGUF and quantized-tensor support. Omega takes a program-as-data and lowers it per backend. Nothing in this tree runs candle, so this page compares surfaces only and carries no number.

## Answer table

Incumbent: `candle-core` 0.9.1, the cargo registry copy (version at `candle-core-0.9.1/Cargo.toml:15` in that copy). Paths in the right column are relative to that directory. The only other candle in this tree is `candle-core` 0.9.2, resolved in `scripts/burn_reference/Cargo.lock:734-735` through burn-import's default features (`scripts/burn_reference/Cargo.toml:22-27`, comment); that copy is not in the registry here.

| question | omega / proxima | candle-core 0.9.1 |
|---|---|---|
| tensor type | none. A program is a `Vec<Op>`, `Op` at `proxima-tensor/src/op.rs:208`; "no tensor object and no operators", `omega/README.md:35` | `Tensor(Arc<Tensor_>)`, cheap clone, `candle-core-0.9.1/src/tensor.rs:68`; `matmul` is a method, `:1246` |
| execution model | plan once, then execute: `plan_named_with_config` then `execute_plan_named` (`omega/README.md:6-7`) | eager; each op runs when called, with a recorded `Op` per tensor when tracked (`track_op`, `candle-core-0.9.1/src/tensor.rs:547`) |
| gradient | `differentiate` builds a backward program, `proxima-autograd/src/adjoint.rs:214` | `Tensor::backward` returns a `GradStore`, `candle-core-0.9.1/src/backprop.rs:164,729` |
| backends | `Engine::{Cpu, Gpu}` `omega/src/backend.rs:152`; `GpuDriver::{Metal, Wgpu, Cuda, Hip}` `:236`; MSL, WGSL, CUDA C emitters in `omega/src/msl/`, `omega/src/wgsl.rs`, `omega/src/cuda.rs` | `Device::{Cpu, Cuda, Metal}`, `candle-core-0.9.1/src/device.rs:16-20`; features `cuda`, `cudnn`, `metal`, `mkl`, `accelerate`, `candle-core-0.9.1/Cargo.toml:33-56` |
| selecting a backend | `RuntimeConfig` engine and driver fields, a config edit (`omega/README.md:10`) | a `Device` value passed at tensor creation (`load(filename, &Device)`, `candle-core-0.9.1/src/safetensors.rs:245`) |
| dtypes | `proxima_numeric::DType` over configurable float layouts, e.g. `BFLOAT16` is `Layout(FloatLayout::BF16)`, `proxima-numeric/src/dtype.rs:66` | closed enum `U8, U32, I64, BF16, F16, F32, F64`, `candle-core-0.9.1/src/dtype.rs:8-22` |
| quantized formats | GGUF type table `GgmlType`, `proxima-gguf/src/types.rs:111`; Metal renders "every codec including the e3m2 render" (`TODO.md:276`); CUDA and WGSL are narrower, bf8, bf4 and fp6 typed-rejected (`TODO.md:278`) | `GgmlDType`: F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2K to Q8K, `candle-core-0.9.1/src/quantized/mod.rs:134-149`; separate `QTensor` (`:35`) and `QStorage` (`:59`) |
| model loading | GGUF in and out, HF safetensors in and out, ONNX in (`TODO.md:267-274`); MLX affine quantized refused (`TODO.md:270`) | `quantized::gguf_file` `read`, `candle-core-0.9.1/src/quantized/gguf_file.rs:395`; `safetensors::load`, `candle-core-0.9.1/src/safetensors.rs:245`, and `save`, `:258`; also `npy.rs`, `pickle.rs` in `src/` |
| ONNX | `proxima_onnx::lower::lower_graph`, `proxima-onnx/src/lower.rs:204-205`; "48 ops" is `TODO.md:271`, a plan file, not re-counted here | not in `candle-core`; the `src/` listing has no onnx module. Upstream docs, not verified here, for sibling crates |
| training optimizer | Adam as a graph over `(param, grad, m, v)`, `proxima-autograd/src/optimizer.rs:1-8` | not in `candle-core` (optimizers live in `candle-nn`, not present in the local registry, upstream docs, not verified here) |

The omega cells that say "narrower" are from `TODO.md`, a plan file, not from a parity run: "no parity run on this box" for cuda and wgpu (`TODO.md:278`).

## Use it

Three jobs people use candle for: do tensor math, take a gradient, and load saved weights. Each job shows candle's code, then omega's, then what to know before swapping.

How to read the blocks. Omega and proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation is stripped and `// ...` marks lines left out, nothing else is changed. Candle blocks are copied from the registry copy `candle-core-0.9.1` (`candle-core-0.9.1/Cargo.toml:14-15`); no lockfile in this tree locks 0.9.1, only 0.9.2 in `scripts/burn_reference/Cargo.lock:734-735`. The crate-level doc example in `src/lib.rs` has its `//!` markers stripped. No cargo ran for this page's commands, so none of them was run here. The tree's one model server is `examples/openai_serve_gguf.rs`: GGUF only, one route, started through `serve_http` (`examples/openai_serve_gguf.rs:365-374`); the llama.cpp page's "Serve a model over HTTP" job shows it, so this page has no serving job of its own.

### Tensor math

candle: make tensors on a `Device`, call methods; each call runs at once and returns a `Result`.

```rust
use candle_core::{Tensor, DType, Device};
// ...
let a = Tensor::arange(0f32, 6f32, &Device::Cpu)?.reshape((2, 3))?;
let b = Tensor::arange(0f32, 12f32, &Device::Cpu)?.reshape((3, 4))?;
let c = a.matmul(&b)?;
```

Source: `Tensor` (`candle-core-0.9.1/src/lib.rs:4,8-10`).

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

Source: `input` (`omega/examples/omega_hello_tensor.rs:21-45`; `config` is loaded at `:19` from a two-line TOML, `engine = "cpu"` and `gpu_driver = "auto"`, `omega/examples/omega_hello_tensor.toml:1-2`). Run: `cargo run -p proxima-omega --example omega_hello_tensor` (package name `omega/Cargo.toml:2`; the example has no `[[example]]` entry or required feature, `omega/examples/omega_hello_tensor.rs:5`).

What omega adds or lacks for this job:

- Adds: the whole program is visible before anything runs, so planning sees all of it (`docs/omega/08-the-ir.md:99`); candle runs one op per call (`candle-core-0.9.1/src/tensor.rs:547`).
- Adds: the backend is a config edit. `engine` and `gpu_driver` are `RuntimeConfig` fields (`omega/README.md:10`); candle takes a `Device` at tensor creation.
- Lacks: candle's method syntax. Omega has "no tensor object and no operators" (`omega/README.md:35`), so `a.matmul(&b)` has no spelling; you build `Op` values.

### Gradient

candle: mark inputs as `Var`, build the expression, call `backward`, read the gradient out of the returned store.

```rust
let x = Var::new(&[3f32, 1., 4.], device)?;
let x = x.as_tensor();
let y = (((x * x)? + x * 5f64)? + 4f64)?;
let grads = y.backward()?;
let grad_x = grads.get(x).context("no grad for x")?;
```

Source: `simple_grad` (`candle-core-0.9.1/tests/grad_tests.rs:6-10`).

proxima: `differentiate` takes the program and the loss node and returns a new backward program, built once; nothing is recorded per step. Gradients are looked up by the name of the leaf.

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

Source: `fit_trains_the_same_mlp_training_loop_rs_trains_by_hand` (`proxima-autograd/tests/train_fit.rs:154-162`). Run: `cargo test -p proxima-autograd --test train_fit fit_trains_the_same_mlp_training_loop_rs_trains_by_hand` (package `proxima-autograd/Cargo.toml:2`; no `required-features` on that test). `differentiate` is `proxima-autograd/src/adjoint.rs:214`.

What proxima adds or lacks for this job:

- Adds: the backward pass is a program like the forward one, so it plans and lowers the same way (`docs/omega/03-train.md:24`).
- Adds: Adam is a graph over `(param, grad, m, v)`, not an optimizer object (`proxima-autograd/src/optimizer.rs:1-8`). Candle keeps optimizers in `candle-nn`, which is not in the local registry (upstream docs, not verified here).
- Lacks: an eager `backward()` on a value. `differentiate` needs the whole forward program and a loss node first.

### Load saved weights

candle: write or read a safetensors file into a map of tensors on a chosen `Device`.

```rust
let t = Tensor::arange(0f32, 24f32, &candle_core::Device::Cpu)?;
t.save_safetensors("t", &tmp_file)?;
// Load from file.
let st = candle_core::safetensors::load(&tmp_file, &candle_core::Device::Cpu)?;
```

Source: `safetensors` (`candle-core-0.9.1/tests/serialization_tests.rs:57-60`).

proxima: the checkpoint most people load is a GGUF. `parse_complete` reads the sans-IO header and tensor directory, then `LoadedModel::load_with_serving` binds the weights under a `ServingConfig`.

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

Source: `load_with_serving` (`examples/gguf_generate.rs:621-630`). Run: `cargo run -p proxima-lib --example gguf_generate -- <gguf-path> <prompt> <max-tokens> cpu` (package `./Cargo.toml:279`; the example has no `required-features`, `./Cargo.toml:2023-2025`; arguments `examples/gguf_generate.rs:31-32`). It needs a GGUF file that is not in this repo.

What proxima adds or lacks for this job:

- Adds: GGUF in and out, HF safetensors in and out, and ONNX in are listed in `TODO.md:267-274`, a plan file, not a parity run; the GGUF type table is `GgmlType` (`proxima-gguf/src/types.rs:111`). Candle reads GGUF through `quantized::gguf_file` (`candle-core-0.9.1/src/quantized/gguf_file.rs:395`).
- Lacks: a one-line safetensors round trip in the compiled examples cited here. The safetensors path in this tree is `proxima-safetensors`, which `proxima-autograd` takes as an optional dependency (`proxima-autograd/Cargo.toml:63`); no example of it is cited on this page.

## Measured

No head-to-head arm exists: a search of the tree (excluding `.wt/`, `.claude/` and `target/`) finds `candle` only in `scripts/burn_reference/Cargo.toml` and `Cargo.lock` (as a transitive build dependency), in prose docs, and in data fixtures, so no bench, example or harness runs candle and there is no table here. The rerun adds one when an arm exists (see Gaps).

## Run it

Nothing to run: `candle-core` is not a dependency of any workspace crate. It enters only through the excluded `scripts/burn_reference` crate as a transitive dependency of `burn-import`'s default `safetensors` feature (`scripts/burn_reference/Cargo.toml:22-23`), which that crate turns off (`:28`). When an arm exists, model and GPU runs go through `scripts/guard-run.sh <seconds> -- <command>`.

## Gaps

| missing comparison | artifact that closes it |
|---|---|
| candle on the page-03 MLP | a `candle-core` binary with a 784-128-10 MLP on the same idx files the autograd tests read, reporting first-epoch mean loss, last-epoch mean loss and test accuracy (the three numbers of `docs/omega/03-train.md:89-91`); a harness crate beside `scripts/burn_reference` with its own `[workspace]` |
| candle decode vs omega | a candle GGUF load of a checkpoint omega also runs, added as an arm of `proxima-model-interop/examples/kv_scoreboard.rs` (`required-features = ["std"]`, `proxima-model-interop/Cargo.toml:585-586`), the cross-engine decode harness; no candle arm is in it today; token ids matched before any timing |
| candle on Metal vs omega on Metal | the same two arms with `candle-core` built with its `metal` feature (`candle-core-0.9.1/Cargo.toml:48-52`) |
| quantized coverage | which of omega's codecs candle reads: candle's list is 14 `GgmlDType` variants (`candle-core-0.9.1/src/quantized/mod.rs:134-149`); the omega count is not read here |
| `candle-nn` optimizers | the crate is not in the local registry; fetching it is a network step, not done here |

## Where the designs differ

| aspect | omega / proxima | candle-core |
|---|---|---|
| unit of work | the whole program is visible before anything runs, so planning and fusion see it all (`docs/omega/08-the-ir.md:99`, section 6, "Lowering is a transform into an instruction set") | one op per call; the tape holds only what the tracked tensors reached (`candle-core-0.9.1/src/tensor.rs:547`) |
| dtype set | open: layouts are configured values (`TODO.md:286` describes the plan to make each an instance of one `FloatLayout` struct; spec only) | closed enum of seven, `candle-core-0.9.1/src/dtype.rs:8-22` |
| quantized weights | a codec carried by the bound tensor into the lowered kernel | a `QTensor` type apart from `Tensor`, `candle-core-0.9.1/src/quantized/mod.rs:35` |
| backend code | text emitters compiled by the vendor toolchain (MSL, WGSL, CUDA C, HIP) | kernel crates linked as dependencies, `candle-kernels` and `candle-metal-kernels`, `candle-core-0.9.1/Cargo.toml:40,50` (features) and `:140,144` (dependency tables) |
