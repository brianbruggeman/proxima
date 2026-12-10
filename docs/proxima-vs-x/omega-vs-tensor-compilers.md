# omega vs tensor compilers

One page for six incumbents: TVM, Triton, IREE, XLA, tinygrad, MLIR. The repo
holds only research mentions of them, so each gets a row and none has a
measurement. The sharpest fact first: the MLIR bridge is not built. The crate
`proxima-mlir` has a one-line `src/lib.rs` (`proxima-mlir/src/lib.rs:1`, a
`no_std` attribute), and its description promises Linalg export and torch and
StableHLO import (`proxima-mlir/Cargo.toml:3`). Its spec is status `audited`
(`proxima-tensor/specs/mlir-interop/SPEC.md:3`), not built. Every number on
this page comes from a fresh run at a recorded commit; none has landed, and no
bench exists to produce one.

## Answer table

Incumbent cells are "upstream docs, not verified here": no TVM, Triton, IREE,
XLA, tinygrad or MLIR source is available to this repo's tooling, and a
case-insensitive grep for `tinygrad` over the tree (excluding `.wt/`,
`.claude/` and `target/`) finds 0 files outside `docs/proxima-vs-x`.

| question | omega | TVM / Triton / IREE / XLA / tinygrad / MLIR |
|---|---|---|
| IR level | one IR: `Vec<Op>`, 5 variants, `proxima-tensor/src/op.rs:208`; 17 scalar ops, `ScalarOp` at `op.rs:77`; resolved to `BoundOp`, `proxima-tensor/src/bind/types_layout_boundop.rs:246`, with 12 `BoundOpKind` variants, `:410`; `docs/omega/08-the-ir.md:1-12` | multi-level (graph, loop, hardware) in TVM, MLIR dialects, HLO in XLA; upstream docs, not verified here |
| positioning | "sits in the MLIR Linalg / Halide / TVM tradition: a generic expression (indexing maps + scalar body, parallel and reduction dims), with the schedule separate", `TODO.md:242` | n/a |
| scheduling and tiling | one pass picks each op's reduce schedule (serial or tree) after bind, on every backend, `omega/src/lowering.rs:184-192`; launch geometry shared by emitters, `omega/src/grid.rs:1-4`; fixed thresholds such as `TILED_GEMM_MIN_TOKENS`, `omega/src/sized.rs:16,101,110`. No schedule search | TVM schedule primitives, Triton block programs, upstream docs, not verified here |
| autotuning | none found: grep `autotun` over `omega/src`, `proxima-tensor/src` and `docs/omega` returns 0 files | TVM MetaSchedule, Triton autotune, upstream docs, not verified here |
| targets | CPU evaluator; Metal (MSL), WGSL via the `Wgpu` driver, CUDA and HIP behind `cuda-driver`, `omega/src/backend.rs:152-155,236-248`; Core ML writer, `omega/src/coreml/mod.rs` | LLVM targets, PTX, SPIR-V and more, upstream docs, not verified here |
| how kernels are produced | emit kernel source text per `BoundOp`: `msl::emit` `omega/src/msl/emit_and_classify.rs:84`, `emit_wgsl` `omega/src/wgsl.rs:183`, `emit_cuda` `omega/src/cuda.rs:230`; the vendor compiler builds it at first use: Metal `newLibraryWithSource_options_error` `omega/src/metal/pipeline_disk_cache.rs:404`, CUDA NVRTC `compile_ptx_with_opts` `omega/src/cuda_driver.rs:1174`. No AOT artifact | lowering through LLVM or vendor backends, upstream docs, not verified here |
| dependency footprint | no llvm, inkwell or cranelift in `omega/Cargo.toml` (grep, 0 hits); runtime deps are optional crates such as cudarc and pollster, `omega/Cargo.toml:476-477`. Spec R17 forbids MLIR, LLVM, IREE and StableHLO libraries in the core crates, `proxima-tensor/specs/mlir-interop/SPEC.md:52`; `TODO.md:247,284` | LLVM (TVM, Triton, MLIR, IREE), upstream docs, not verified here |
| model ingestion | ONNX lowers to `Op` with no new op form, `proxima-onnx/src/lower.rs:1-12,203`. MLIR import and export: unbuilt | each has its own frontends, upstream docs, not verified here |

## Per incumbent

| incumbent | what the repo says | counterpart in omega | evidence |
|---|---|---|---|
| TVM | listed as the Hexagon lane: `tvm.target.hexagon`, launcher over FastRPC, HVX via LLVM intrinsics | none. The algebra is placed "in the tradition" | `TODO.md:159`; `docs/research/npu-lanes-census-2026-10-08.md:22` |
| Triton | an input of `qualcomm/hexagon-mlir` ("Triton and torch-mlir front ends"); no Triton use in omega | none; omega emits CUDA C and MSL from `BoundOp`, not from block programs | `TODO.md:160`; census `:23` |
| IREE | named as an MLIR-consuming back end an export would unlock; not a dependency | none | `TODO.md:245`; spec R17 `proxima-tensor/specs/mlir-interop/SPEC.md:52` |
| XLA | one doc comment names an XLA HLO op as precedent for an op shape; StableHLO appears only as a planned import (R10) | none | `proxima-tensor/src/op.rs:241`; `proxima-tensor/specs/mlir-interop/SPEC.md` (R10) |
| tinygrad | 0 mentions in the tree | none | grep, 0 files |
| MLIR | position, two unbuilt directions (export Linalg text, import torch-mlir or StableHLO), and a non-goal of linking LLVM; hexagon-mlir and MLIR-AIE consume it | `proxima-mlir`: manifest, README and a one-line `lib.rs`; `tests/mlir_tool.rs` pins `mlir-opt` as an external tool | `TODO.md:238-247,285`; `proxima-mlir/README.md:3`; `proxima-mlir/tests/mlir_tool.rs:1` |

The MLIR spec's first measurement is the export census: how many ops of the
two real decode programs fall in each class `faithful`, `repack`, `none`
(`mlir-interop/TASKS.md:5`; export and import requirements R3-R11 in
`mlir-interop/SPEC.md`). No census command exists yet.

## Measured

None. No bench in the tree runs omega against any of the six, so there is no
arm to put in a fresh-run table.

## Run it

No bench or harness targets any of the six. The one executable related to
them is the pinned-tool test for the MLIR bridge, `mlir_tool_cases` in
`proxima-mlir/tests/mlir_tool.rs:7`; it checks that `mlir-opt` and
`mlir-runner` resolve to the pinned Homebrew LLVM version
(`mlir_tool.rs:1,32-38`; spec R2, `mlir-interop/SPEC.md:37`). It is a tool
check, not a measurement, and it is not run here.

## Gaps

| missing comparison | artifact that closes it |
|---|---|
| MLIR export | the export slices of `mlir-interop/TASKS.md`; the export census is the first number |
| MLIR import | the import requirements R7-R11 of `mlir-interop/SPEC.md`; the import census counts unmapped ops |
| TVM or Triton generated kernel vs omega kernel on one shape | an installed incumbent and a bench cell with the same shape and dtype; none exists |
| autotuning | a recorded search space for any omega lever; today the levers are env settings |
| XLA, tinygrad | XLA has one doc-comment mention (`op.rs:241`), tinygrad none; a card would start from an install |
| compile time | a cold-compile bench per backend; none exists (see `omega-vs-llvmlite.md` Gaps) |

## Where the designs differ

| aspect | omega | compilers |
|---|---|---|
| closedness of the op set | 5 `Op` variants and 17 `ScalarOp` bodies; an operator that does not compose is a `LowerError`, never a new op, `proxima-onnx/src/lower.rs:1-12` | open op sets with registries, upstream docs, not verified here |
| where code is generated | source text handed to the vendor compiler at first use; omega never compiles to machine code itself, `omega/src/lib.rs:14-17` | own backend or LLVM, upstream docs, not verified here |
| schedule | serial or tree per op, chosen from the op's shape, the numeric policy and the device limits, shared by every backend, `omega/src/lowering.rs:184-192` | searchable schedule space, upstream docs, not verified here |
| LLVM | an LLVM lane would be "the same shape as the MSL/WGSL/CUDA emitters (text out, vendor toolchain compiles)", `TODO.md:284` | LLVM is the core of TVM, Triton, MLIR and IREE |
