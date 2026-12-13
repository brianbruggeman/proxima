# omega vs Core ML

The incumbent is Apple's `coremltools` converter plus the Core ML runtime and `xcrun coremlcompiler`. The omega counterpart is the shared ONNX path plus the sans-IO crate `proxima-mil`: `proxima_onnx::lower::lower_graph` lowers an ONNX graph (`proxima-onnx/src/lower.rs:281`), the MIL writer writes a Core ML ML Program from that lowered program, and the `coreml-lane` edge compiles the package with `xcrun coremlcompiler` (`omega/src/coreml/compile.rs:121`, `omega/src/coreml/mod.rs:1`). It is a writer, not a runtime: prediction goes through Apple's framework in both cases. No live compile-and-compare test is in the tree; the operator-counting helper for a compiled `model.mil` is `operator_counts` (`omega/src/coreml/compile.rs:199`). No timing arm exists: the Core ML predict harness named by the specs is not in the tree.

## Answer table

Incumbent: `coremltools` and Core ML. No `coremltools` install, source or version is recorded in the tree, so every coremltools and Core ML runtime cell is "upstream docs, not verified here". The compiler is invoked by `omega/src/coreml/compile.rs` (tool name at `:10`).

| question | omega / proxima-mil | coremltools and Core ML |
|---|---|---|
| what it is | sans-IO writer for ML Programs: MIL protobuf encoder, weight blob writer, package assembler, `proxima-mil/src/lib.rs:1-9` | Python converter to `.mlpackage`, upstream docs, not verified here |
| input | a `Lowered` program from the shared ONNX path (`proxima-onnx/src/lower.rs:281` `lower_graph`); the MIL writer tests call `parse_complete` then `lower_graph` directly (`omega/tests/mil_writer.rs:72`, `omega/tests/mil_sink.rs:28`); the census maps each node to a MIL operator, `proxima-mil/src/census.rs` (302 lines); nodes with no MIL form are refused, `MilError::NoMilForm`, `proxima-mil/src/writer.rs:97` | torch, TensorFlow, ONNX frontends, upstream docs, not verified here |
| `no_std` | `#![no_std]`, `proxima-mil/src/lib.rs:10`; `alloc` and `std` features, `proxima-mil/Cargo.toml:13-14` | Python |
| compile and validate | `xcrun coremlcompiler` runs in the `coreml-lane` edge (`omega/src/coreml/compile.rs:121` `compile`, tool name at `omega/src/coreml/compile.rs:10`); the compiled directory is named by the package sha256 (`omega/src/coreml/compile.rs:122`) under the relative cache path `.cache/proxima/coreml-lane` (`omega/src/coreml/compile.rs:12`); the edge's scope is stated at `omega/src/coreml/mod.rs:1` | the same compiler is the oracle: the spec records operators it rejects by name, `proxima-tensor/specs/coreml-ane-lane/SPEC.md:77` |
| wiring | the caller hands a `Lowered` program to `proxima_mil::writer` directly; `omega/tests/mil_sink.rs:1` describes `emit_lowered` and `package_lowered` as the plain functions the writer exports | n/a |
| features | `coreml-lane = ["std", "dep:proxima-mil", "dep:sha2"]`, `omega/Cargo.toml:453`; the module it gates is at `omega/src/lib.rs:66` (`#[cfg(all(feature = "coreml-lane", target_os = "macos"))] pub mod coreml`) | n/a |
| compute unit placement | spec R6: `cpuOnly`, `cpuAndNeuralEngine`, `all`; an ANE arm whose plan places zero ops on the ANE is VOID, `proxima-tensor/specs/coreml-ane-lane/SPEC.md:44`. The Rust predict harness is not in the tree | `MLComputeUnits`, decided by Core ML at load, upstream docs, not verified here |
| operator coverage | `omega/tests/mil_census.rs` checks the scalar table against the compiler-verified probe fixture `omega/tests/fixtures/coreml-lane/mil_ops_probe.txt` and classifies every node of the real bge-small and mnist programs exactly once (`mil_census.rs:1-5`) | not verified here |
| allocation | encoding one node and writing one weight allocate nothing, and a package is exactly three buffers (model, weights, manifest), asserted by `proxima-mil/tests/mil_alloc.rs:1-6` under feature `alloc-count` (`proxima-mil/Cargo.toml:15`) | Python, not comparable |
| weights | fp16 interior (a node element type MIL's fp16 interior does not carry is refused, `proxima-mil/src/writer.rs:104`) | palettization nbits in {1,2,3,4,6,8}, quoted from coremltools docs by `docs/research/npu-lanes-census-2026-10-08.md:31` |

## Measured

Every cell below reads `rerun pending`: the rerun fills every cell, and no number from an earlier run is carried here. The Core ML arm would be `xcrun coremlcompiler` acting as validator: the omega package is compiled by the `coreml-lane` edge (`omega/src/coreml/compile.rs:121`), and the operators Core ML's compiled `model.mil` kept can be counted with `operator_counts` (`omega/src/coreml/compile.rs:199`) for comparison with the operators decoded from omega's emitted model by `protoc`, a decoder that shares no code with the writer. No such compile-and-compare test is live in the tree today; the writer's own tests are `omega/tests/mil_writer.rs` and `omega/tests/mil_sink.rs` (see Run it).

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| parity: emitted operator multiset vs operators kept by `coremlcompiler`, probe program (no live test in the tree today) | n/a (operator counts) | coremlcompiler | rerun pending | rerun pending | rerun pending | equal | rerun pending | rerun pending | rerun pending | rerun pending |

No timing row exists. The Core ML predict arm the specs name, a 1024x512 fp16 linear on `cpuAndNeuralEngine` (spec R8, `proxima-tensor/specs/coreml-ane-lane/SPEC.md:46`; slice 16, `proxima-tensor/specs/coreml-ane-lane/TASKS.md:31`), is the `floor` subcommand of `coreml_lane_bench`, which is not in the tree. No omega arm on that same op exists either: a search of `omega/examples`, `omega/benches`, `omega/tests` and `proxima-mil` for a 1024x512 linear finds only the Metal `scaled_e3m2` parity tests (`omega/tests/scaled_e3m2_parity.rs:389`), a different codec and a parity test, not a timed fp16 linear. Until both exist there is no like-for-like timing comparison.

## Run it

The MIL writer's own tests run the shared ONNX path by hand — `parse_complete`, then `lower_graph` (`omega/tests/mil_writer.rs:72`, `omega/tests/mil_sink.rs:28`) — with no feature gate beyond the test binaries themselves. They build the two-layer MLP from `proxima_onnx` message structs, so they need no checkpoint and no compiler.

```
cd <repo root>
scripts/guard-run.sh 900 -- cargo test -p proxima-omega --test mil_writer --test mil_sink
```

- `omega/tests/mil_writer.rs:1` states what it judges: `MilWriter` turns the lowered two-layer MLP into an `.mlpackage`, judged by `protoc` with the vendored Apple protos.
- `omega/tests/mil_sink.rs:1` states the plain-function surface: `emit_lowered` refuses what MIL has no form for, against the shapes the caller inferred once, and `package_lowered` is `MilWriter`'s own bytes.
- The census test (`omega/tests/mil_census.rs:1`) classifies every node of a lowered program exactly once and checks the scalar table against the compiler-verified probe fixture; it loads the real bge-small and mnist checkpoints through the shared path, so it goes through the guard.
- The `coreml-lane` edge is library code, not a test binary: it is gated at `omega/src/lib.rs:66` by `coreml-lane` on macOS, defined at `omega/Cargo.toml:453`, and its entry point is `compile` (`omega/src/coreml/compile.rs:121`), which runs `xcrun coremlcompiler` (tool name at `omega/src/coreml/compile.rs:10`). Verifying a package against that compiler needs a caller that drives `compile` and compares `operator_counts` (`omega/src/coreml/compile.rs:199`) with the emitted operators; no such live test is in the tree today.

Writer-only checks, for a reader who wants the writer alone:

```
cd <repo root>
scripts/guard-run.sh 900 -- cargo test -p proxima-omega --test mil_census
scripts/guard-run.sh 900 -- cargo test --release -p proxima-mil --features alloc-count --test mil_alloc
```

The allocation test is gated by `alloc-count` (`proxima-mil/tests/mil_alloc.rs:8`).

## Gaps

| missing comparison | artifact that closes it |
|---|---|
| predict latency through the writer path | `coreml_lane_bench` `floor`, slice 16 (`proxima-tensor/specs/coreml-ane-lane/TASKS.md:31`); no `coreml_lane_bench` source is in `omega/examples` |
| same-op omega arm | an omega arm on the same 1024x512 fp16 linear, run beside the Core ML one on the same machine; none exists |
| omega-written package vs coremltools package, same ONNX model | a coremltools install recorded with its version, and the recorder named by slice 13 (`proxima-tensor/specs/coreml-ane-lane/TASKS.md:28`); the `bge` subcommand of the same unbuilt bench compares them. Neither the install nor the recorder is in the tree |
| ANE placement proof | an `MLComputePlan` readout in the unbuilt harness (spec R6, `proxima-tensor/specs/coreml-ane-lane/SPEC.md:44`) |
| writer speed vs coremltools | `proxima-mil/benches/emit.rs`, 5 arms, slice 25 (`proxima-tensor/specs/coreml-ane-lane/TASKS.md:40`); the directory `proxima-mil/benches` does not exist |
| concurrent ANE and GPU | the `concurrent` subcommand, slice 21 (`proxima-tensor/specs/coreml-ane-lane/TASKS.md:36`) |

## Where the designs differ

| aspect | omega | coremltools |
|---|---|---|
| producer shape | `MilWriter` is a pipe (`omega/tests/mil_writer.rs:301`); the plain functions `emit_lowered` and `package_lowered` in `proxima_mil::writer` are the same writing half called directly (`omega/tests/mil_sink.rs:1`); compiling the package is the separate `coreml-lane` edge (`omega/src/coreml/compile.rs:121`) | one Python call |
| validation | the compiler's own diagnostics parsed into `UnknownOperator` and `MissingParam`, `omega/src/coreml/compile.rs:15` | converter-side checks, upstream docs, not verified here |
| refusal | a program with no MIL form is refused as `MilError::NoMilForm`, variant at `proxima-mil/src/writer.rs:97` | not verified here |
| generic-ness | R16: no model-specific branch; mnist and a gemma4 front go through the same writer, `proxima-tensor/specs/coreml-ane-lane/SPEC.md:54` | per-frontend converters |
| ANE role | an ANE arm is VOID unless the plan places ops there, `proxima-tensor/specs/coreml-ane-lane/SPEC.md:44` | Core ML decides placement at load |
