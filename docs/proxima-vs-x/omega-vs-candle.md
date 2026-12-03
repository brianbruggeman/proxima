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
