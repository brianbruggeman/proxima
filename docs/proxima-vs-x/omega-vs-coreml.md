# omega vs Core ML

The incumbent is Apple's `coremltools` converter plus the Core ML runtime and `xcrun coremlcompiler`. The omega counterpart is a door: ONNX in, a Core ML ML Program out, written by the sans-IO crate `proxima-mil`, compiled by `xcrun coremlcompiler` at the verify stage. It is a writer, not a runtime: prediction goes through Apple's framework in both cases. The one head-to-head arm in the tree is an output-agreement check, omega's emitted operators against the operators Core ML's own compiler keeps. No timing arm exists: the Core ML predict harness named by the specs is not in the tree.

## Answer table

Incumbent: `coremltools` and Core ML. No `coremltools` install, source or version is recorded in the tree, so every coremltools and Core ML runtime cell is "upstream docs, not verified here". The compiler is invoked by `omega/src/coreml/compile.rs` (tool name at `:10`).

| question | omega / proxima-mil | coremltools and Core ML |
|---|---|---|
| what it is | sans-IO writer for ML Programs: MIL protobuf encoder, weight blob writer, package assembler, `proxima-mil/src/lib.rs:1-9` | Python converter to `.mlpackage`, upstream docs, not verified here |
| input | omega `Lowered` program, from the ONNX door; the census maps each node to a MIL operator, `proxima-mil/src/census.rs` (302 lines); nodes with no MIL form are refused, `MilError::NoMilForm`, `proxima-mil/src/writer.rs:95` | torch, TensorFlow, ONNX frontends, upstream docs, not verified here |
| `no_std` | `#![no_std]`, `proxima-mil/src/lib.rs:10`; `alloc` and `std` features, `proxima-mil/Cargo.toml:13-14` | Python |
| compile and validate | `xcrun coremlcompiler` runs at the Verify stage; the compiled directory is named by the package sha256 (`omega/src/coreml/compile.rs:54-58`) under the relative cache path `.cache/proxima/coreml-lane` (`:12`); stages in `omega/src/coreml/mod.rs:1-11` | the same compiler is the oracle: the spec records operators it rejects by name, `proxima-tensor/specs/coreml-ane-lane/SPEC.md:77` |
| door wiring | `LaneError` joins `MilError` (emit, package) and `CompileError` (verify), `omega/src/coreml/sink.rs:7-14` | n/a |
| features | `mil-writer = ["door", "dep:proxima-mil"]`, `coreml-lane = ["mil-writer", "dep:sha2"]` (macOS), `omega/Cargo.toml:464-466` | n/a |
| compute unit placement | spec R6: `cpuOnly`, `cpuAndNeuralEngine`, `all`; an ANE arm whose plan places zero ops on the ANE is VOID, `proxima-tensor/specs/coreml-ane-lane/SPEC.md:44`. The Rust predict harness is not in the tree | `MLComputeUnits`, decided by Core ML at load, upstream docs, not verified here |
| operator coverage | `omega/tests/mil_census.rs` checks the scalar table against the compiler-verified probe fixture `omega/tests/fixtures/coreml-lane/mil_ops_probe.txt` and classifies every node of the real bge-small and mnist programs exactly once (`mil_census.rs:1-5`) | not verified here |
| allocation | encoding one node and writing one weight allocate nothing, and a package is exactly three buffers (model, weights, manifest), asserted by `proxima-mil/tests/mil_alloc.rs:1-6` under feature `alloc-count` (`proxima-mil/Cargo.toml:15`) | Python, not comparable |
| weights | fp16 interior (a node element type MIL's fp16 interior does not carry is refused, `proxima-mil/src/writer.rs:102-103`) | palettization nbits in {1,2,3,4,6,8}, quoted from coremltools docs by `docs/research/npu-lanes-census-2026-10-08.md:31` |

## Measured

Every cell below reads `rerun pending`: the rerun fills every cell, and no number from an earlier run is carried here. The Core ML arm is `xcrun coremlcompiler` acting as validator: omega's emitted package is compiled, and the operators Core ML's compiled `model.mil` kept are compared with the operators decoded from omega's emitted model by `protoc`, a decoder that shares no code with the writer (`omega/tests/mil_compile.rs:1-5`; the comparison is `mil_compile_probe_compiled_operator_multiset_equals_emitted_multiset`, `:157-166`).

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| parity: emitted operator multiset vs operators kept by `coremlcompiler`, probe program, `omega/tests/mil_compile.rs:157` | n/a (operator counts) | coremlcompiler | rerun pending | rerun pending | rerun pending | equal | rerun pending | rerun pending | rerun pending | rerun pending |

No timing row exists. The Core ML predict arm the specs name, a 1024x512 fp16 linear on `cpuAndNeuralEngine` (spec R8, `proxima-tensor/specs/coreml-ane-lane/SPEC.md:46`; slice 16, `proxima-tensor/specs/coreml-ane-lane/TASKS.md:31`), is the `floor` subcommand of `coreml_lane_bench`, which is not in the tree. No omega arm on that same op exists either: a search of `omega/examples`, `omega/benches`, `omega/tests` and `proxima-mil` for a 1024x512 linear finds only the Metal `scaled_e3m2` parity tests (`omega/tests/scaled_e3m2_parity.rs:389`), a different codec and a parity test, not a timed fp16 linear. Until both exist there is no like-for-like timing comparison.

## Run it

The arm is a compile-and-compare test, not a GPU run; it loads a model checkpoint, so it goes through the guard.

```
cd <repo root>
scripts/guard-run.sh 900 -- cargo test -p proxima-omega --features onnx-door,coreml-lane --test mil_compile
```

- Feature gate: `#![cfg(all(feature = "coreml-lane", feature = "onnx-door", target_os = "macos"))]`, `omega/tests/mil_compile.rs:7`; features defined at `omega/Cargo.toml:464-466`. `omega`'s default features already include `cpu` (`omega/Cargo.toml:21`).
- Needs macOS with `xcrun coremlcompiler` (`omega/src/coreml/compile.rs:220,238`), `protoc` (`omega/tests/mil_support/mod.rs:14,49`) on `PATH`, and the bge-small ONNX checkpoint in the Hugging Face hub cache (`omega/tests/support/bge.rs:10`).
- Omega-only checks with no Core ML side (writer census, allocation budget, state-machine walkthrough), for a reader who wants the writer alone:

```
cd <repo root>
scripts/guard-run.sh 900 -- cargo test -p proxima-omega --features onnx-door,mil-writer --test mil_census
scripts/guard-run.sh 900 -- cargo test --release -p proxima-mil --features alloc-count --test mil_alloc
scripts/guard-run.sh 900 -- cargo run -p proxima-omega --features onnx-door,mil-writer --example door_walkthrough -- mil
```

The census test is gated by `mil-writer` (`omega/tests/mil_census.rs:7`); the allocation test by `alloc-count` (`proxima-mil/tests/mil_alloc.rs:8`); the example is `[[example]] door_walkthrough`, `required-features = ["onnx-door", "mil-writer"]`, `omega/Cargo.toml:745-747`, command from `omega/examples/door_walkthrough.rs:11`.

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
| producer shape | a pipe stage over an FSM; emit, package and verify are separate stages, `omega/src/coreml/mod.rs:1-11` | one Python call |
| validation | the compiler's own diagnostics parsed into `UnknownOperator` and `MissingParam`, `omega/src/coreml/compile.rs:15-19` | converter-side checks, upstream docs, not verified here |
| refusal | a program with no MIL form is an `Emit` error `MilError::NoMilForm`, `omega/src/coreml/sink.rs:23-25`, variant at `proxima-mil/src/writer.rs:95` | not verified here |
| generic-ness | R16: no model-specific branch; mnist and a gemma4 front go through the same writer, `proxima-tensor/specs/coreml-ane-lane/SPEC.md:54` | per-frontend converters |
| ANE role | an ANE arm is VOID unless the plan places ops there, `proxima-tensor/specs/coreml-ane-lane/SPEC.md:44` | Core ML decides placement at load |
