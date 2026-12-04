# omega vs llvmlite

llvmlite is numba's Python package for building LLVM IR and JIT-compiling it
through LLVM. Omega has no LLVM in it. Its counterpart is a different layer:
`proxima-tensor`'s op program and bound-op descriptor, which `omega` renders as
MSL, CUDA C and WGSL text and hands to each vendor's runtime compiler. Nothing
here compares the two on speed. Every number on this page comes from a fresh
run at a recorded commit; none has landed, and no bench exists to produce one.

## Answer table

llvmlite cells are "upstream docs, not verified here": llvmlite has zero
mentions in this repo outside `docs/proxima-vs-x` (case-insensitive grep,
excluding `.wt/`, `.claude/` and `target/`), and no copy is available to this
repo's tooling.

| question | omega | llvmlite |
|---|---|---|
| what it is | emitter from a bound tensor op to kernel source text, `omega/src/lib.rs:14-17` | LLVM IR builder plus LLVM binding for Python, upstream docs, not verified here |
| IR level | `Vec<Op>` of 5 variants (`proxima-tensor/src/op.rs:208`), resolved to `Vec<BoundOp>` (`proxima-tensor/src/bind/types_layout_boundop.rs:246`) with 12 `BoundOpKind` variants, `:410`; `docs/omega/08-the-ir.md:1-12`. Tensor-level: matmul is a `Reduce` over an `Elementwise`, `proxima-tensor/src/lib.rs:44` | scalar SSA, LLVM IR, upstream docs, not verified here |
| descriptor name | no type named `Nest` exists in `omega/src`, `proxima-tensor/src` or `docs/omega` (searched); the descriptor is `BoundOp`. `omega/Cargo.toml:3` still says "Nest descriptor" | n/a |
| IR builder API | no builder object. `bind` builds `BoundOp`s from a program, then `msl::emit`, `emit_wgsl`, `emit_cuda` return a kernel struct: `omega/src/msl/emit_and_classify.rs:84`, `omega/src/wgsl.rs:183`, `omega/src/cuda.rs:230` | `llvmlite.ir` builder classes, upstream docs, not verified here |
| targets | CPU evaluator; Metal (MSL), WGSL via the `Wgpu` driver, CUDA and HIP behind `cuda-driver`, `omega/src/backend.rs:152-155,236-248` | every LLVM target the build includes, upstream docs, not verified here |
| host language | Rust | Python over a C++ shim, upstream docs, not verified here |
| JIT vs AOT | runtime source compile at first use of each kernel; no AOT artifact is shipped. Metal `newLibraryWithSource_options_error`, `omega/src/metal/pipeline_disk_cache.rs:404`; CUDA `compile_ptx_with_opts` (NVRTC), `omega/src/cuda_driver.rs:1174`; wgpu `create_shader_module`, `omega/src/wgpu_driver.rs:761` | MCJIT in-process, plus object emission, upstream docs, not verified here |
| compile caching | Metal: in-process `PipelineMap` (`omega/src/metal/metal_device.rs:35`, a private type alias) and an on-disk pipeline cache keyed by source, entry point, compile options, device and OS build (`omega/src/config.rs:51-54`, `pipeline_disk_cache.rs:1-22`), default on, 268,435,456 bytes cap (`omega/src/config.rs:56,63,139,141`). CUDA: on-disk PTX keyed by sha256 over the inputs that change NVRTC's output (`omega/src/cuda_kernel_cache.rs:11-14`). wgpu: in-process map only (`omega/src/wgpu_driver.rs:197-201`). Lowered-program cache above all three: `omega/src/lowered_cache.rs:1-8` | none built in, upstream docs, not verified here |
| dependency on LLVM | none. `omega/Cargo.toml` has no llvm, inkwell or cranelift dependency (grep of the file, 0 hits). `TODO.md:284` records the same | is LLVM, upstream docs, not verified here |
| numeric formats | `DType` is `Bool` or a `FloatLayout`, `proxima-numeric/src/dtype.rs:12`, `proxima-numeric/src/float_layout.rs:93`. Quantized block formats travel as `NumericFormat` beside the program, `docs/omega/08-the-ir.md:95`. Shared `render::load` and `render::store` spell decode and encode per `Dialect`, `omega/src/render/mod.rs:3-8` | LLVM scalar and vector types, upstream docs, not verified here |
| debug and inspect emitted code | the emitted text is a `String` field, `Kernel::source` (`omega/src/msl/kernel_types_identity.rs:203`), `WgslKernel::source` (`omega/src/wgsl.rs:129-130`), `CudaKernel::source` (`omega/src/cuda.rs:149`). The example `real_forward_packed_probe` prints emitted kernel bodies, `omega/examples/real_forward_packed_probe.rs:300-308`. No dump flag or env var found in `omega/src` | module text via `str(module)`, upstream docs, not verified here |

## Measured

None: there is no llvmlite arm, no Python or llvmlite install in the tree, and
no omega bench that isolates compile time.

## Run it

No bench or harness exists for compile time or for llvmlite. These omega
examples touch the emit and compile paths; none is a bench, none prints a
compile-time number, and their prerequisites are not verified here. From the
repo root:

```
cargo run -p proxima-omega --example real_forward_packed_probe --features alloc
scripts/guard-run.sh 300 -- cargo run -p proxima-omega --example cuda_smoke --features cuda-driver
scripts/guard-run.sh 300 -- cargo run -p proxima-omega --example wgpu_smoke --features wgpu-backend
```

Feature gates: `real_forward_packed_probe` `omega/Cargo.toml:678-679`
(`alloc`; it reads a real checkpoint and prints the emitted Q4_K kernel
bodies), `cuda_smoke` `omega/Cargo.toml:590-591` (needs a CUDA device; without one it reports
a typed error and exits successfully, `omega/examples/cuda_smoke.rs:1-4`),
`wgpu_smoke` `omega/Cargo.toml:598-599`. The package name `proxima-omega` is
`omega/Cargo.toml:2`. The Metal disk cache is controlled by
`OMEGA_PIPELINE_CACHE`, `OMEGA_PIPELINE_CACHE_DIR` and
`OMEGA_PIPELINE_CACHE_MAX_BYTES` (`omega/src/config.rs:1031-1033`).

## Gaps

| missing comparison | artifact that closes it |
|---|---|
| any llvmlite row | a Python environment with llvmlite on a recorded machine, building and JIT-compiling a fused multiply-add reduction over a 1024-element buffer, reporting `ir` build, `parse_assembly`, and `finalize_object` times with run count |
| omega compile time in isolation | a bench that calls `msl::emit` then `newLibraryWithSource` on one `BoundOp` with the Metal disk cache disabled, reading `PIPELINE_COMPILE_NANOS` (`omega/src/backend/stage_totals.rs:30,88-91`) |
| omega CUDA and wgpu compile time | CUDA records `nvrtc_micros` (`omega/src/cuda_driver.rs:961,1312`) and wgpu records the miss time in `pipeline_for` (`omega/src/wgpu_driver.rs:767-789`), both into the shared `PIPELINE_COMPILE_NANOS` counter; a harness that runs one cold compile per backend and prints the counter does not exist |
| emitted-code inspection | no dump switch exists; a flag or example that writes `Kernel::source` per op would give llvmlite's `str(module)` equivalent |
| incumbent version and docs | a llvmlite install or source checkout, so incumbent cells can name a version |

## Where the designs differ

| aspect | omega | llvmlite |
|---|---|---|
| what the program is | tensor ops over index spaces, with fusion decided at bind time, `docs/omega/08-the-ir.md:62-77` | scalar instructions and basic blocks, upstream docs, not verified here |
| who optimizes | the vendor compiler (Metal, NVRTC, wgpu) after omega emits text; omega only fuses and schedules | LLVM passes, upstream docs, not verified here |
| backend shape | a backend is a `Dialect` (token spelling) plus shared render steps: `omega/src/render/dialect.rs:37`, impls `omega/src/msl/dialect.rs:26`, `omega/src/backend/cuda/dialect.rs:122`, `omega/src/backend/wgpu/dialect.rs:130` | one IR, LLVM's target backends, upstream docs, not verified here |
| unfinished sharing | `ScalarOp` to text is written three times and elementwise and reduce bodies are per backend; WGSL declines fused forms. Debt map: `docs/omega/08-the-ir.md:115-126`; that doc once cited `BoundOpKind` at line 221 of `types_layout_boundop.rs`, which is now `proxima-tensor/src/bind/types_layout_boundop.rs:410` | n/a |
| an LLVM lane | not built. `TODO.md:284` says one would be "text out, vendor toolchain compiles", reaching CPU through `llc` | n/a |
| CPU execution | `proxima_tensor::cpu` runs the bound descriptor by nested loops; nothing is compiled, `omega/src/lib.rs:14-15` | JIT-compiled native code, upstream docs, not verified here |
