# PROXIMAOMEGA-88: omega in 31,500 lines, one api, one path

Stage: Ask (revision 8, incorporating reviews 6 and 7: coordinator rulings R1-R12 applied; the SPEC is the epic's broad strokes, per-verb detail is in section 8). Base `86351f7bc`. Worktree `.wt/card/proximaomega-88`, branch `card/proximaomega-88`.
Method: no cargo, no builds, no model runs. Counts are `git ls-files`/`git grep`/`wc`/`awk` at the base; the command is printed with its output where a count drives a decision. Kept-line figures in section 5 are estimates, sized by the Size stage before any Cut card starts.

## 1. Goal

Owner, 2026-12-20, verbatim from `specs/omega-30k/PROXIMAOMEGA-88.card.md` (`goal:`):

```
"I need proxima's omega piece of the code (it's like 300k lines ...) to ~30k without losing any
features of the apis (though we can definitely reduce apis so they're consistent, salient,
succinct and grokable to a human). I basically want 10% of the code base with the same
functionality and better performance."
"I want a single api built out just like we did with the pipe on the async runtime side."
"omega should have a single path for all hardware targets that then gets optimized down and has
variants that are degenerate based on conflaguration choices due to hardware, model, etc."
"please use the workflows that are in ragd ... gather -> write -> judge ... minimize code output."
"we keep spinning out new wt's and we don't reuse."
```

One worktree (the card's); every child card lands to main before the next starts (`card.md` `worktree:`); every write is Gather, Write, Judge.

## 2. Scope and denominator

Denominator `git ls-files omega | xargs cat | wc -l` = **310,656** at `86351f7bc` (command and output in section 6, O1). Target **<= 31,500**. The plan keeps about 26,100 (section 5), headroom about 5,400.

Classes partition the 310,656 lines (first match wins, each under `git ls-files`):

| class | selector | files | lines |
|---|---|---|---|
| src test-named .rs | `omega/src/*.rs` matching `tests\|differential\|snapshot\|golden` | 58 | 38,900 |
| src msl+metal .rs | `omega/src/msl/*`, `omega/src/metal/*`, `metal_diagnostics.rs`, not test-named | 48 | 63,559 |
| src cuda+hip .rs | `omega/src/cuda*`, `backend/cuda/*`, `backend/hip/*`, not test-named | 36 | 26,447 |
| src wgpu .rs | `omega/src/wgsl*`, `wgpu*`, `backend/wgpu/*`, not test-named | 4 | 4,567 |
| src coreml+mlx .rs | `omega/src/coreml/*`, `mlx.rs` | 3 | 552 |
| src ffi .rs | `omega/src/ffi/*` | 3 | 844 |
| src shared .rs | the rest of `omega/src/*.rs` | 49 | 27,310 |
| src non-.rs | `omega/src` minus `*.rs` (golden dirs 7,367, `msl/` text 4,952, `.cu`) | n/a | 12,540 |
| tests .rs / non-.rs | `omega/tests/**.rs` / the rest (`.msl` 19,925, `.proto` 9,450) | 187 / 287 | 70,082 / 35,867 |
| examples, benches, build.rs | `omega/examples` (56 files), `omega/benches`, `omega/build.rs` | n/a | 25,220; 1,713; 969 |
| manifests, specs, README | `Cargo.toml` 840 + `omega-runtime.toml` 867; `specs` 288 + `README.md` 91 | n/a | 1,707; 379 |

Sum: 38,900 + 63,559 + 26,447 + 4,567 + 552 + 844 + 27,310 = 162,179 (src .rs); + 12,540 = 174,719 (src); + 70,082 + 35,867 + 25,220 + 1,713 + 969 + 1,707 + 379 = 310,656.

Consumers (must keep building, O6): `proxima-model-interop` (`Cargo.toml:319`), root `examples/` (`Cargo.toml:503`), `tools/proxima-cli` (`src/tensor_run.rs:8,10`), `tools/candle-arm` (`benches/candle_jobs.rs:22`), `tools/torch-arm` (`benches/torch_jobs.rs:53`), `tools/proxima-vm` (`src/bin/restore_to_inference_probe.rs:157`). Doc-only hits in `proxima-autograd`, `proxima-numeric`, `proxima-tensor` are not consumers.

Consumer surface: `sh specs/omega-30k/scan.sh` (git grep, grep -o, sed, sort, comm, awk; no Perl, no Python) writes `specs/omega-30k/paths-base.txt`: **729** data lines `scan<TAB>entry<TAB>row` = s1 qualified paths 227 + s2 brace-import leaves 80 + s3 methods called on imported types 97 + s4 public fields read 179 + s5 `Type::Ident` 146. Over `-- proxima-model-interop examples tools`; the rule list inside `scan.sh` has no catch-all and prints `UNMAPPED=<n>`. Receivers are not type-resolved without rustc, so s3-s5 over-report shared names and can miss a call through a value no import names; the compiled tip rewrite (O6) is the check that catches it. Output at base after this revision (`sh specs/omega-30k/scan.sh`): `UNMAPPED=0`, 729 lines. Rows by line: C1 65, C2 14, C3 23, C4 15, C5 12, C6 8, C7 15, C8 6, C9 22, C10 75, C11 29, C12 18, C13 31, C14 75, C15 48, C16 95, C17 35, C19 15, C22 1, C23 9, C24 46, `s2` prefixes 5, **NOT-OMEGA 67** = 729. NOT-OMEGA is every line whose name is not an omega item: 13 `Command::{Apply,Call,Daemon,Describe,Explain,Load,Model,Pipeline,Replay,Serve,Tensor,Verify,new}` (a consumer-local enum, `tools/proxima-cli/src/main.rs:46`, and `std::process::Command::new` at `examples/decode_performance_lab.rs:414`); the 7 variants of omega's own `device_owner::Command<Block>` (`omega/src/device_owner.rs:465-491`, matched at `proxima-model-interop/src/cuda_async.rs:203-215`) map to C14, which is why C14 is 75; 50 `Codec` lines (the `proxima_numeric` enum re-exported at `omega/src/lowering.rs:10`, rewritten by consumers to `proxima_numeric::codec::Codec`, section 4); `DispatchType::as_mtl` (a jsonl hit, `pub(super)` at `omega/src/metal/pipeline_buffers_upload.rs:173`) and the three `Engine::{Llama,LlamaInproc,Proxima}` of the consumer-local enum at `proxima-model-interop/examples/kv_scoreboard.rs:360`. C18, C20, C21 have no consumer line (C18 is read through C17; `git grep 'omega::train'` over the pathspec = 0; C21 is consumed by `omega/tests` only).

## 3. Capability table (N = 24)

Pattern: `proxima-model-interop/src/capability.rs` declares one table once (`GGML_CAPABILITY_TABLE` `:91`, `GgmlCell` `:72`, `CellStatus` `:63`); the driving test and the doc renderer (`:232`) read it, so they cannot drift. Omega copies the shape: `omega/src/capability.rs` holds `CAPABILITIES: &[Capability]` (name, consumers, backends: data). The driving test is **one** `#[test] fn cells()` that iterates the rows and, per row, the targets in `Config::targets()` (a data list of the leaves compiled in); a per-backend cell is a data row of that function, never a cfg-gated test function. Two deviations from the precedent (AGENTS.md "Non-negotiable": no `#[ignore]`, no deferral): no `Unimplemented` status (the precedent's ignored cell is `tests/capability_matrix.rs:241`); a leaf that lacks a fact returns `Error::Refused(shape)` and the cell asserts the refusal. Cells assert numbers against the CPU evaluator (`proxima_tensor::cpu`, `Executes::CPU`), not a recorded fixture. A row whose cells ran on zero backends on every host is red.

| # | capability | items today | consumer use | backends | spoken as |
|---|---|---|---|---|---|
| C1 | plan-run | `backend::{plan_named, plan_named_with_config(_submitted) :860/:878, plan_named_submitted :1727, plan_named_exact(_submitted) :2709/:2731, plan_named_with_placed_inputs(_laid_out), execute_plan(_named), execute_plan_named_with_placements(_overlapping), Engine :150, GpuDriver :234, Plan :778, PlanInputs :474, PlacedPlanOptions metal/configured.rs:34, Submission :425}`, `cpu_step::*` | `generate/mod.rs:114,170`; `tools/proxima-cli/src/tensor_run.rs:8` | CPU, Metal, CUDA, HIP, wgpu | `device.plan()` then `device.run()`; `Plan::executes()` replaces `is_cpu_plan`; `Device::open(&Config)` replaces `GpuDriver::{for_target,from_config,name,warm,admits_kv_cache}` |
| C2 | candidate-report | `CandidateMeasurement` (`backend.rs:794`, 14 pub fields) | `examples/ouro_loopcd_lab/engine.rs:67,85-108` | Metal, CUDA, wgpu | `Plan::report()`; `engine`/`driver` fields become `executes: Executes`, `leaf: &'static str` |
| C3 | dispatch-control | `metal::{DispatchType, execute_plan_with_placements_dispatch_timed (dispatch_timed_and_classify.rs:800), set_encoder_split_at, command_buffer_chunks}`, `set_math_mode`, `execute_plan_named_*_op_timed` (`backend.rs:3135-3225`) | `generate/decode.rs:492-496`; `generate/mod.rs:125` | Metal | `Request.dispatch_type`, `.command_buffer_chunks`, `.decode_shaped`; timed executors are `device.timing()` |
| C4 | placed-buffers | `allocate_placed_buffer(_over)` (`metal/execute_and_hazards.rs:1202,1229`), read/write/zero/move placed buffer, `PlacedBuffer :1189` | `generate/decode.rs:3061`; `generate/device_kv.rs:60,431` | Metal | `device.alloc()`, `.alloc_over()` (unsafe), `.read()`, `.write()`, `.zero()`, `.copy()` |
| C5 | carried-state | `carry_cuda_rows` (`backend.rs:3270`), `accept_cuda_rows :3311`, `park_cuda_carried :3330`, `drain_cuda_carried :3351` | `generate/cuda_resident_plans.rs:19,114-119` | CUDA | `device.carry()` over `Carry` |
| C6 | refit | `refit_symbols :2306`, `refit_cuda_symbols :2335`, `cuda_refit_counters :2353`, `Plan::prime_row_template`, `Plan::set_encoded_outputs` | `generate/mod.rs:127`; `residency_caches.rs:4552,6322,5917` | CPU, Metal, CUDA | `device.refit()` over `Refit::{Symbols(&[u64], NumericPolicy), Template, EncodedOutputs}`; `Plan::refit_counters()` |
| C7 | kv-padding | `plan_pads_kv :2431`, `probe_pads_kv :2467`, `config::KvPaddingPolicy :553`, `DenseMmaInputLayout :167` | `residency_caches.rs:4325,4616` | Metal, CUDA | `Request.dense_mma_input_layout`, `Config.kv_padding`, `device.pads_kv()` |
| C8 | expert-sources | `execute_plan_named_with_expert_sources :2076`, `clear_expert_source_cache :2533`, `register_expert_mapping :2525` | `generate/decode.rs:2398`; `expert_sidecar.rs:791` | Metal, CUDA | `expert_sources` is the fourth element of `device.run()` input (`backend.rs:2090-2095`); registration is `device.map()` |
| C9 | checkpoint-residency | `register/unregister_checkpoint_mapping`, `release_resident_names/ranges :2586`, `mark_resident :2177`, `mark_plan_time_constants_resident :2211`, `discard_checkpoint_mmap_range`, `metal::{page_size, weight_family}` | `examples/ouro_loopcd_lab/checkpoint.rs:361`; `generate/load_model.rs:777` | Metal, CUDA | `device.map()`, `device.release_names()` with names or byte ranges, `device.page_size()`, `device.weight_family()` |
| C10 | variant-selection | `AttentionVariant` and 8 axis enums (`msl/signature_tokens_prelude.rs:1444-1460`), `SelectionMode` (`config.rs:634`) | `examples/ouro_loopcd_lab.rs:61` | Metal (refused elsewhere, `backend.rs:441-465`) | `Request.attention_variant`, `Config.attention`, `Config.selection` |
| C11 | kernel-emit | `msl::{emit, emit_with_knobs, EmitKnobs :56, Kernel, Binding, GridSpec}`, `emit_cuda*` (8 pub fns; `lib.rs:158-163` re-exports 7 names), `emit_wgsl`, `device_row_store_dtype` | `proxima-model-interop/examples/plan_rows_diff.rs:12`; `generate/device_kv.rs:1983` | Metal, CUDA, HIP, wgpu | `device.render()`; `executes` fns are `device.facts()` |
| C12 | emit-diagnostics | `msl::layout_render::*`, `diagnose_tiled_gemm_block`, `TiledGemmRejection`, `Grid2DForm`, `metal::{pipeline_for, pack_uniforms_for}` | `diffusion/dit.rs:1028`; `kv_cache_format.rs:336-337` | Metal | Device verbs (`device.layout_load_msl()` ...), `Refused` off Metal |
| C13 | device-open-probe | `CudaDriver::new`, `CudaPlan`, `CudaDeviceSnapshot (cuda_driver.rs:384)`, `probe_bound_graph :2416`, `WgpuPlan`, `CudarcRuntime (:234)`, `hip::{shared::plan, runtime::HipPlan}` | `cuda_async.rs:194,482-483`; `proxima-model-interop/examples/bench_local.rs:132`, `cuda_activation_census.rs:20,114` | CUDA, HIP, wgpu | `Device::open(&Config)`, `device.facts()`, `device.snapshot()`, `Config::facts()` |
| C14 | device-owner | `device_owner::{Command, run_owner :275, DeviceHandle :783, PlanRegistry :80, PlanLease :32, RegisterRequest :452, Frame :306, StepReply :356, OwnerFlow :263, execute_registered_plan :211}`, `OwnerConfig`, `metal::{MetalContext :40, MetalContextGuard :203}` | `generate/serving_context.rs:13,445`; `cuda_async.rs:16-21,336,972,1048,1111` | Metal, CUDA | Omega retains the protocol, completions, handle and registry. The consumer supplies the handler (D7) |
| C15 | numeric-config | `RuntimeConfig (config.rs:23)`, `MathMode`, `sized::*`, `kernel_params`, `binding_policy` | `bind.rs:4007`; `op_profile_step.rs:49` | all | `Config` |
| C16 | timing | `OpGpuTiming`, `MetalStageTotals`, `time_empty_command_buffer_gpu_ns`, `flush_gpu_caches`, `SystemMemoryFacts`, `DispatchTimedOutcome` | `examples/ouro_loopcd_lab/performance.rs:759`; `proxima-model-interop/examples/dispatch_floor.rs:169` | Metal, CUDA | `device.timing()`, `.memory()`, `.time_empty()`, `.flush_caches()` |
| C17 | counters | 13 statics and 17 readers (`PIPELINE_MISSES`, `current_allocated_size`, `allocated_device_bytes :289`, `plan_arena_allocated_bytes :2237`, `cuda_kernel_identities :2408`, ...) | `examples/gguf_generate.rs:897`; `generate/row_repack_tests.rs:74` | Metal, CUDA | `device.counters() -> Counters`; per-plan `Plan::kernel_identities()` |
| C18 | kernel-cache | `cuda_kernel_cache::CacheKey`, `cuda_ptx_store`, `lowered_cache::through :71`, Metal `kernel_identity (identity.rs:666)` | via C17 | Metal, CUDA, wgpu | `lower_under (backend.rs:1785)` calls `through`; `LoweredKey` (`lowered_cache.rs:26-37`) keys on program, symbols, blocks, outputs, numeric policy, layout, fusion, activation storage, placed nodes and `facts: Executes`; leaf caches fold behind it, so a hit skips `render` as well as `lower` |
| C19 | errors | `BackendError :649`, `EmitError`, `MetalError`, `WgpuError`, `CudaDriverError`, `BlockContractError`, `DeviceOwnerError :329`, `PlanRegistryError` | `cuda_async.rs:58` | all | `Error`; `PlanRegistryError` stays (D3) |
| C20 | training-step | `train` module (855 lines) | none outside omega; `tests/training_step_parity.rs` | all | `Config.train`, `TrainingProgram` as a `Request` program |
| C21 | coreml-edge | `coreml::compile` (`coreml/mod.rs:1-4`) | `tests/mil_writer.rs` | macOS | one `render` leaf |
| C22 | mlx-edge | `mlx.rs:14-25`, `mlx_bridge.cc` | `generate/mod.rs:64-65` (unused import under `mlx-gdn`; searched `grep -rn 'mlx\b' proxima-model-interop/src/generate/`) | MLX | one `render` leaf |
| C23 | plan-introspection | `Plan::{arena_peak_bytes, arena_slot_bytes, arena_slot_count, arena_transient_buffer_id, bound_symbols, dispatch_type, math_mode, numeric_policy, kernel_grids}` | `residency_caches.rs:6232` | Metal | read-only methods of `Plan` |
| C24 | dispatch-replay | `CapturedDispatch` (`metal/arena_encode_dispatch_finish.rs:2082`, 17 pub fields), `with_kernel_variant`, `replay_output_elements`, `take_captured_dispatches` | `proxima-model-interop/examples/norm_variant_ab.rs:485-558`; `tests/granite_attention_variant_prefill.rs:326` | Metal | data type with its consumer-called methods; each run supplies RunIn.capture_step and Device::take_captured_dispatches drains the results |

Searched and not made a row: `tests/door_support/mod.rs` has no `omega::` consumer path (it becomes the cell driver); `encode_render.rs`, `cuda_encode.rs` are emission, inside C11. Cell counts by backend: CPU 5 (C1, C6, C15, C19, C20), Metal 20, CUDA 16, wgpu 8, HIP 3 (C1, C11, C13), coreml 1, mlx 1.

## 4. The one api

Precedent: `Pipe` is one trait, `type In`, `type Out`, `type Err`, `fn call(&self, In) -> impl Future` (`proxima-primitives/src/pipe/primitives.rs:91-102`); transform, source, sink are the same trait chosen by `In` and `Out` (`:32-37`); composition is one sugar trait (`pipe/ext.rs:45`, "One trait, not four" `:6`). Omega already depends on `proxima-primitives` (`omega/Cargo.toml:490`). The repo plan says it: "infer, bind and lower are transform pipes; ... cache is an `and_then` around lower and render; driver.run is a sink. Not yet proven by code." (`specs/proxnum-775-backend-last/TASKS.md:95`). The Size stage proves it by code.

Shape (R1): `Device` is the one entry value; each capability verb is a method returning an opaque `impl Pipe<In = X, Out = Y, Err = Error>` (RPITIT; no public type per verb).

```rust
impl Device {
  pub fn open(config: &Config) -> Result<Device, Error>;        // sync; device_facts (backend.rs:561) once
  pub fn facts(&self) -> &Executes;                             // proxima-tensor/src/bind/executes.rs:854
  pub fn lower<'a>(&'a self) -> impl Pipe<In = Request<'a>, Out = (Cow<'a, [Op]>, Lowered), Err = Error> + 'a;
  pub fn render<'a>(&'a self) -> impl Pipe<In = (Cow<'a, [Op]>, Lowered), Out = Vec<Rendered>, Err = Error> + 'a;
  pub fn plan<'a>(&'a self) -> impl Pipe<In = Request<'a>, Out = Plan, Err = Error> + 'a;     // lower().and_then(render())
  pub fn run<'a>(&'a self) -> impl Pipe<In = RunIn<'a>, Out = Evaluated, Err = Error> + 'a;
  pub fn timing<'a>(&'a self) -> impl Pipe<In = RunIn<'a>, Out = DispatchTimedOutcome, Err = Error> + 'a;
  // write, read, refit, alloc, alloc_over, zero, copy, carry, map, counters, snapshot, release_*, ...: same shape
}
```

Built from, the existing item each one replaces:

| item | built from (file:line) | what the existing item stops short of |
|---|---|---|
| `Device` | enum `Plan` (`backend.rs:778-789`), `GpuDriver (:234)`, `device_facts (:561)` | one discriminated enum, one `match` in `leaf/mod.rs`; consumers never match |
| `Config` | `RuntimeConfig (config.rs:23)`, `OwnerConfig (owner_config.rs:41)`, `EmitKnobs (msl/emit_knobs.rs:56)`, `kernel_cache_config.rs` | three configs and the `metal-*` flags (`Cargo.toml:15-459`) become one `Settings` struct (skill `conflag`) |
| `Request<'a>` | `PlanInputs (backend.rs:474)`, `PlacedPlanOptions (metal/configured.rs:34)`, `Submission (:425)` | three bundles for six planners; one struct (R11 below) |
| `RunIn<'a>` | `execute_plan_named_with_resident_names(plan, named, resident_names, expert_sources)` (`backend.rs:2090-2095`) | the argument tuple of `run` and `timing`; the seven `execute_*` wrappers (`:2060,2076,2090,3135,3165,3197,3225`) collapse into it. Include input and output placements with byte offsets, the optional continuation during GPU work and capture_step (metal/placements_execute_named.rs:2424-2491, residency_caches.rs:5756-5771, decode.rs:3422-3426) |
| `Lowered`, `Rendered`, `Launch` | `Lowered` alias `bind_plan.rs:498-499` (only its `proxima_lower_front` cfg goes); `msl::Kernel (msl/kernel_types_identity.rs:202)`, `CudaKernel (cuda.rs:149-170)`, `WgslKernel (wgsl.rs:127-140)`, grid specs | the union of the three kernel structs; a leaf fills the fields its dialect has |
| `Plan` | `backend::Plan (:778)`, `metal::Plan`, `CudaPlan`, `WgpuPlan`, `HipPlan` | one struct `{ lowered, rendered, report, state }` replaces the enum matched at 195 `GpuDriver::` hits |
| `Placed`, `Counters`, `Error`, `Carry`, `Map`, `Refit` | `PlacedBuffer (execute_and_hazards.rs:1189)`; C17 statics; the C19 error types; the C5, C8/C9, C6 verbs | neutral data and one error enum; selector enums only where a verb takes several argument shapes (D6) |

**Per-request settings are kept (R11).** `Device` holds only what the device fixes: the leaf, `Executes` facts, the device-wide `Config` defaults. `Request` carries what today's planners take per call: `numeric_policy` (`plan_named(.., numeric_policy)`, `backend.rs:1705-1712`), `exact`, `activation_storage` and the placed nodes (`lower_under(.., knobs: (NumericPolicy, bool), storage_and_placed)`, `:1786-1793`), `dense_mma_input_layout: Option<DenseMmaInputLayout>` and `wavefront_schedule: bool` (`metal/placements_execute_named.rs:2377-2385`), a configuration override (`config: Option<&RuntimeConfig>`, `:1787`), `has_output_placements` and `fuse_cached_attention` (`metal/configured.rs:38,40`; set per plan at `proxima-model-interop/src/generate/residency_caches.rs:5899-5900`, the first from `!output_placements.is_empty()`), the dialect choice HIP versus CUDA (`selects_hip(runtime)`, `proxima-model-interop/src/cuda_async.rs:370`, used `:481-486`; per request in `RegisterRequest.{numeric_policy, exact_activations, config}`, `device_owner.rs:452-461`), plus `program, symbols, blocks, outputs` and `dispatch_type, command_buffer_chunks, decode_shaped, attention_variant` from `Submission`. A `Request` field overrides the `Config` default for one plan and never moves to `Config`. The dialect field is a selector read only inside `omega/src/leaf/cuda`; nothing above the leaf branches on it.

**Leaves.** `Device::open(&Config)` picks the arm from `Config.target` and `Executes`; the one `match` lives in `omega/src/leaf/mod.rs`. Backend-specific free functions (today's Metal, CUDA text and probe functions) stay inside leaf modules and are reached only through `Device` verbs; a leaf not compiled in answers `Error::Refused(shape)`, never a silent fallback. Outside `omega/src/leaf`, `omega/src/ffi` and `omega/build.rs` the tip holds no feature `cfg` except the four tier gates (`std`, `instrument`, `train`, `alloc`) and `cfg(test)`. Report types take neutral names: `Snapshot` (was `CudaDeviceSnapshot`), `StageTotals` (was `MetalStageTotals`), `ResidencyGuard` (was `MetalContextGuard`/`Active`). The CPU leaf is `Executes::CPU` over the `proxima-tensor` evaluator (`backend.rs:116,2892`); omega adds no CPU kernels and moves none (O2).

**Module shape at the tip.** `pub mod` (7): `capability`, `config`, `device`, `error`, `plan`, `sized`, `train`. Private: `lower`, `identity`, `render`, `leaf`, `ffi` (no consumer path names `omega::ffi`; searched `git grep -n 'omega::ffi' -- . ':!omega'`, no hit). Re-exports (3 `pub use` lines in `lib.rs`): `config::Config`, `device::Device`, `plan::{Lowered, Plan, Rendered, Request, RunIn}`. Every other tip item (`Counters`, `Snapshot`, `Command`, `PlanRegistry`, the `Attention*` enums, `sized::*`) is reached by its module path.

**Public surface (R12).** Base, each command printed in section 6 (O4): **1,124** public items without `ffi`, **1,164** with it; 17 re-exports; 34 modules (the r2 judge's 1,302 counted a wider pattern and is not reproduced). The proposed inventory has **200 items** (63 types, 120 methods including 40 Device verbs, 10 free functions and 7 constants). It includes the four capability items and 17 owner items in S8. One release verb accepts names or ranges. Count all ten edits to use `proxima_numeric::codec::Codec` under O2. Within proxima-model-interop they are `examples/norm_variant_ab.rs:83,182,321,529,573,578,579,580`, `src/serving_settings.rs:1938` and `tests/gemma4_cuda_emit_reuse.rs:13`.

**Variants are degenerate cases of one path.** The 18 `metal-*` features, the 7 non-`metal-` variant features (`cached-attention-streaming`, `gated-delta-net-fusion`, `moe-stacked-experts`, `top-fraction-fusion`, `identity-copy-alias`, `twin-elementwise-fusion`, `kv-capacity-bucket`) and `EmitKnobs.packed_rows`, `packed_k_split`, `ReductionLiteral` (`msl/emit_knobs.rs:35,59,65`) become `Config` or `Executes` values whose default makes the path degenerate. The three other non-tier features have fixed fates: `alloc-count` (`Cargo.toml:250`; gates `omega/tests/{attn_single_row_alloc_count,named_placement_alloc_count,plan_pipeline_alloc_count}.rs`) folds into a cell assertion on the `Counters` allocation counters; `test-support` (`Cargo.toml:440`; 10 `cfg` lines in `omega/src/msl/`) becomes `cfg(test)`; `mlx-gdn` (`Cargo.toml:23`, passed through at `proxima-model-interop/Cargo.toml:154`) becomes the mlx leaf feature. These three account for 14 `cfg(feature = ...)` lines in `omega/*.rs`. No format is picked by name (AGENTS.md "Non-negotiable"); formats ride the bound operand slot (`proxima-tensor/src/bind/leaf_formats.rs:65`). No model is branched on (O4, pattern C).

## 5. What gets deleted

Base lines measured (section 2); kept lines are estimates, sized before Cut. Rows sum to the cut at the end.

| class | base | kept (est.) | cut | why it is not needed under the one path |
|---|---|---|---|---|
| src shared .rs | 27,310 | 7,500 | 19,810 | `plan_{cpu,gpu}_{named,configured}` (`backend.rs:1906,1953,1218,1314`) and their cfg twins collapse into `Lower` and `Request`; the `Plan` enum and 66 `GpuDriver::` hits in `backend.rs` go; 7 `pub fn execute_*` wrappers (`:2060,2076,2090,3135,3165,3197,3225`) become `device.run()`; infer and bind are already single-site (`tests/backend_last_counts.rs:4-7`) |
| src msl+metal .rs | 63,559 | 7,000 | 56,559 | `KERNEL_BODY_FILES = 16` become `render::*` over `Dialect`; Metal's own planning (`metal/device_buffers_arena_plan.rs`, `metal/refit_rows.rs:70`, `metal/wavefront_schedule.rs`) is the shared `Lower`; flags are `Config` fields |
| src cuda+hip .rs | 26,447 | 3,500 | 22,947 | `cuda.rs` (8,953) and `cuda_driver.rs` (8,615) repeat Metal's decisions; `cuda_admits (cuda_driver.rs:2615)` and by-name dtype checks become `Executes` rows; HIP is the CUDA dialect plus a wave width (`backend/cuda/dialect.rs:1-7`) |
| src wgpu .rs | 4,567 | 1,500 | 3,067 | `UnsupportedOpKind` by name (`wgsl.rs:244-248`) becomes `Refused(shape)`; reduce uses the shared fold |
| src coreml+mlx .rs | 552 | 450 | 102 | edges, kept as `render` leaves |
| src ffi .rs | 844 | 700 | 144 | duplicate symbol-table boilerplate in `ffi/cuda.rs`, `ffi/hip.rs` |
| src test-named .rs | 38,900 | 0 | 38,900 | snapshot tests of emitted text (`msl/tests.rs` 14,938, ...) replaced by cells asserting the property against the CPU evaluator |
| src non-.rs | 12,540 | 0 | 12,540 | golden trees per backend and stage; case lists become cell programs |
| tests .rs | 70,082 | 2,600 | 67,482 | 77 `*parity*` files (39,293 lines), one per backend per kernel family; the cell driver runs every row on every present backend; a ledger maps each deleted parity file to a row (Risk 3) |
| tests non-.rs | 35,867 | 100 | 35,767 | `.msl` snapshots (19,925) are generated text; the CoreML `.proto` set (9,450) goes: the C21 oracle is `xcrun coremlcompiler` (`coreml/mod.rs:1-4`, `coreml/compile.rs:10,82`), the value oracle is the CPU evaluator on the same `Lowered` |
| examples | 25,220 | 1,600 | 23,620 | 24 examples, one per row, about 65 lines; ladders and probes are `kv_scoreboard` rows or cell timings, listed in the Size ledger |
| benches | 1,713 | 600 | 1,113 | one bench feeding the scoreboard |
| build.rs | 969 | 150 | 819 | emits leaf `cfg`s only |
| Cargo.toml, omega-runtime.toml | 1,707 | 240 | 1,467 | 39 features (`Cargo.toml:15-459`) become tiers plus one per leaf; the runtime toml becomes `Config` defaults |
| specs, README | 379 | 180 | 199 | `specs/algebra-monomorphization.md` (288) shrinks to the one-path note |
| **total** | **310,656** | **26,120** | **284,536** | |

Sum: base 310,656 (section 2); kept 7,500 + 7,000 + 3,500 + 1,500 + 450 + 700 + 0 + 0 + 2,600 + 100 + 1,600 + 600 + 150 + 240 + 180 = 26,120; 310,656 - 26,120 = 284,536; headroom 5,380. Nothing is relocated: consumer rewrites outside `omega/` (729 scan lines, 113 files) are call-site edits netting `<= 0` against deletions in the same crates (O2); the gate script rows (`scripts/feature-target-gate.sh:96-111,127,148-150`, 20 `proxima-omega:` rows) are counted in O2 (D2).

## 6. Acceptance criteria

`specs/omega-30k/acceptance.sh` (written by the Cut tickets stage) prints one line per criterion, 6 lines, each `ok`. Run the Bash blocks from the epic worktree. Counts marked base refer to `86351f7bc`. Tip checks require their assigned slices. Exit rule for every `git grep` count: exit status 0 (matches) or 1 (none) means the count is valid, exit 2 or more is red; an empty `grep -v` (exit 1) is valid. `acceptance.sh` wraps each count in `{ cmd || [ $? -eq 1 ]; }` under `set -o pipefail`, so a clean tip prints `0` and passes while an error cannot print `0` as a pass. Every child commit carries `Epic: PROXIMAOMEGA-88`.

O1, lines under `omega/` (`<= 31500`), and O2, no relocation (`n >= 1` and `a-d <= 0`):
```sh
git ls-files omega | xargs cat | wc -l   # output at base: 310656
# O2, no relocation (`n >= 1` and `a-d <= 0`; `specs/omega-30k` is excluded because it holds this SPEC and its scripts, see PROXIMAOMEGA-88.card.md:28):
git diff --numstat 86351f7bc HEAD -- . ':!omega' ':!specs/omega-30k' | awk '{a+=$1; d+=$2; n+=1} END{print n+0, a-d}'   # output at base: 0 0   (n = 0 is red by design: the tip must hold at least one consumer edit)
```

O3, capabilities (not run: it needs cargo and the base has no capability test). The one `#[test] fn cells()` prints `capabilities=<CAPABILITIES.len()>` and a SUMMARY line `cells host=<name> cpu=A metal=B cuda=C wgpu=D coreml=E mlx=F hip-listed=H nodevice=G passed=P failed=0`. Every backend cell is a data row of that function (rows x `Config::targets()`), never a cfg-gated test function, so O4 holds with no backend name in `omega/tests`. `hip-listed` counts rows whose target is HIP: listed, not run (HIP has no host), never in `passed`.
```sh
git wt cargo val -p proxima-omega --profile gate --features std,cpu,leaf-metal,leaf-wgpu,leaf-coreml,leaf-mlx,instrument,train --test capability
PATH=$HOME/.cargo/bin cargo val -p proxima-omega --no-default-features --profile gate --features std,cpu,leaf-cuda,leaf-hip,leaf-wgpu,train --test capability
# expected Mac:        capabilities=24  cells host=mac cpu=5 metal=20 cuda=0 wgpu=8 coreml=1 mlx=1 hip-listed=0 nodevice=0 passed=35 failed=0
# expected versailles: capabilities=24  cells host=versailles cpu=5 metal=0 cuda=16 wgpu=8 coreml=0 mlx=0 hip-listed=3 nodevice=0 passed=29 failed=0
# versailles without a wgpu adapter: wgpu=0 nodevice=8 passed=21 (which one is unmeasured; specs/omega-30k/host-facts.txt records it first)
```
Any other line fails. C21 needs `xcrun coremlcompiler` only (`protoc --version` fails on this Mac: dyld).

O4, one api. Every count prints `0` at the tip. Pattern A (backend forms and branch types), pattern B (every feature name except the four tier gates, which covers the seven non-`metal-` variant features and `alloc-count`, `test-support`, `mlx-gdn`), pattern C (model branches; the pipe is written `[|]`, never an escaped pipe), plus the `proxima_*` cfg subset. `omega/build.rs` is excluded by name because it is the one cfg emitter (it alone matches pattern A at `omega/build.rs:25,42,245`):
```sh
set -eo pipefail
omega_grep() { git grep -hE "$1" -- 'omega/*.rs' ':!omega/src/leaf' ':!omega/src/ffi' ':!omega/build.rs' || [ $? -eq 1 ]; }
omega_grep 'feature = "(metal|cuda|wgpu|hip|coreml|mlx|cpu)|target_os|cfg\((all|any|not|target_|proxima_)|GpuDriver::|Driver::|Engine::|match engine|is_metal|Device::(Cpu|Metal|Cuda|Wgpu|Hip|Coreml|Mlx)|Backend::|Target::' | wc -l   # output at base: 3388
omega_grep 'feature[[:space:]]*=' | { grep -oE 'feature[[:space:]]*=[[:space:]]*"[a-zA-Z0-9_+-]+"' || [ $? -eq 1 ]; } | { grep -vE '"(std|instrument|train|alloc)"$' || [ $? -eq 1 ]; } | wc -l   # base 2451 tokens
omega_grep '(cfg!|cfg_attr)\(' | { grep -vxF '#![cfg_attr(not(feature = "std"), no_std)]' || [ $? -eq 1 ]; } | wc -l   # base 97, supplemental A check
{ git grep -niE '(==|!=|=>|starts_with|ends_with|contains|matches!|eq_ignore_ascii_case)[^;]*"[^"]*(gemma|granite|qwen|llama)|"[^"]*(gemma|granite|qwen|llama)[^"]*"\s*(=>|[|])' -- 'omega/*.rs' || [ $? -eq 1 ]; } | wc -l   # output at base: 2   (omega/examples/q8_0_flat_gate.rs:255 env switch between two NumericPolicy values; omega/tests/format_matrix.rs:45 display label; neither branches lowering on a model)
{ git grep -nE 'cfg\((not\()?proxima_' -- 'omega/*.rs' || [ $? -eq 1 ]; } | wc -l   # output at base: 43
```
Cells open leaves through `Config::targets()`, so `omega/tests` holds no backend name and no `Target::`.

O4 also checks the public API. S28 enumerates reachable public declarations from public modules and re-exports across supported builds. Deduplicate aliases of the same definition, qualify methods by receiver and compare (name, kind) with surface-tip.txt in both directions. Fail on missing, ambiguous or extra items, even below the cap. Test by adding an unlisted public function. Limit actual items to 200, root pub use statements to 3 and public modules to 8. These base greps and inventory totals alone cannot pass O4.
```sh
git grep -hE '^[[:space:]]*pub (const |async |unsafe )*(fn|struct|enum|trait|type|const|static)[[:space:]]' -- 'omega/src/*.rs' ':!omega/src/ffi' | wc -l   # output at base: 1124
git grep -hE '^[[:space:]]*pub (const |async |unsafe )*(fn|struct|enum|trait|type|const|static)[[:space:]]' -- 'omega/src/*.rs' | wc -l   # output at base: 1164 (with ffi)
git grep -hE '^pub use ' -- omega/src/lib.rs | wc -l   # output at base: 17
git grep -c '^pub mod ' -- omega/src/lib.rs   # output at base: omega/src/lib.rs:34
awk -F"|" '!/^#/{k[$2]++; n++} END{for(x in k) print x, k[x]; print "items", n}' specs/omega-30k/surface-tip.txt
# projected inventory: F 10, K 7, M 120, T 63, items 200
```

O5 compares timings at base and tip. Model runs belong to S2 and later performance checks. Run this Bash loop on both machines with HOST_ROLE set to mac or versailles and SCOREBOARD and PROXIMA pointing to the binaries under test. On Versailles S1 records llama-server, flint, granite and gemma4 as tab-separated keys and absolute paths in host-facts.txt.
```sh
set -euo pipefail
d=specs/omega-30k
sha=$(git rev-parse --short HEAD)
fact() { awk -F '\t' -v key="$1" '$1==key{print $2; n++} END{exit (n!=1)}' "$d/host-facts.txt"; }
case "$HOST_ROLE" in
  mac) backend=metal; llama=/opt/homebrew/bin/llama-server; commit=ba3c05f71 ;;
  versailles) backend=cuda; llama=$(fact llama-server); commit=f1ea2062 ;;
  *) exit 2 ;;
esac
test -x "$llama"
for model in flint=$HOME/models/llm/flint-gguf/flint-UD-Q4_K_XL.gguf \
  granite=$HOME/.ollama/models/blobs/sha256-cd60b3e8bb445d4c05e0b0b99b1bb41e8bb77211b161e783c71931168131df80 \
  gemma4=$HOME/.ollama/models/blobs/sha256-3646b4c147cd235a44d91df1546d3b7d8e29b547dbe4e1f80856419aa455e6fd; do
  name=${model%%=*}; blob=${model#*=}; want=$(awk -v n="$name" '$1==n{print $2}' specs/omega-30k/model-shas.txt)
  if [ "$HOST_ROLE" = versailles ]; then blob=$(fact "$name"); fi
  test -s "$blob" && test -n "$want" || exit 1
  test "$(shasum -a 256 "$blob" | cut -d' ' -f1)" = "$want"
  scripts/guard-run.sh 1800 -- "$SCOREBOARD" --out "$d/O5-$HOST_ROLE-$name-$sha" --model "$blob" \
    --llama "$llama" --llama-commit "$commit" --prox "new=$PROXIMA" --rounds 3 --prompts short,long \
    --long-prompt-file proxima-tokenizer/tests/fixtures/llama-pre-tokenize/texts_bench_prompts/bench_long.txt \
    --kvs F32,F16,BF16,Q4K --backend "$backend" --commit "$sha"
done
```
Read each directory's raw.tsv (kv_scoreboard.rs:212,3219). S2 writes TSV columns date, machine, sha, model, kv, prompt, status, prefill_ms, decode_ms_per_token with a commented header. For timed rows reduce three valid Proxima rounds by median separately for ttft_warm_run1_ms and decode_ms_per_token_run1. Require positive times and passing parity. Use dashes for absent timings. Each file must cover all 48 distinct combinations of mac/versailles, flint/granite/gemma4, F32/F16/BF16/Q4K and short/long exactly once. Measure statuses before code changes.

| Base / tip | timed | parity-fail | not-attempted |
|---|---|---|---|
| timed | both times <= base | fail | fail |
| parity-fail | gain | neutral | rerun |
| not-attempted | rerun | rerun | rerun |

Missing evidence blocks acceptance until remeasured. For a slowdown within 5% repeat once with alternating base and tip runs, then apply the same comparison. Serialize Mac model loads. HIP is listed only. Wgpu has capability coverage only.

```sh
specs/omega-30k/O5-compare.sh specs/omega-30k/O5-base.tsv specs/omega-30k/O5-tip.tsv
# expected O5 ok
```

O6, consumers build (not run: cargo):
```sh
scripts/feature-target-gate.sh 86351f7bc
git wt cargo check -p proxima-cli --all-targets
git wt cargo check -p proxima-vm --all-targets
git wt cargo check -p proxima --examples --features metal
git wt cargo check --manifest-path tools/candle-arm/Cargo.toml --benches
git wt cargo check --manifest-path tools/torch-arm/Cargo.toml --benches
# Regenerate paths-base.txt only at 86351f7bc. Run S28 tip rules separately into paths-tip.txt.
awk -F'\t' '!/^#/{c[$3]++; n++} END{for(k in c) print k, c[k]; print n}' specs/omega-30k/paths-base.txt   # output at base: UNMAPPED=0 and 729 lines; C1 65 C2 14 C3 23 C4 15 C5 12 C6 8 C7 15 C8 6 C9 22 C10 75 C11 29 C12 18 C13 31 C14 75 C15 48 C16 95 C17 35 C19 15 C22 1 C23 9 C24 46 s2 5 NOT-OMEGA 67
awk -f specs/omega-30k/check-rewrites.awk specs/omega-30k/paths-base.txt specs/omega-30k/surface-tip.txt specs/omega-30k/rewrite-table.tsv
# expected at the tip: 729 0   (not run: S28 writes rewrite-table.tsv; columns scan, entry, tip item or -, note)
grep -n '"proxima-omega:' scripts/feature-target-gate.sh | wc -l   # output at base: 20 (the 20 proxima-omega rows, scripts/feature-target-gate.sh:96-111,127,148-150)
```
Expected at the tip: gate rows all `ok`, zero `SELECTED-NOTHING`, row count equal to `--list` of the edited script; 5 `Finished` lines. Join on (scan, entry) from the frozen 729-key baseline. Require one rewrite per key, no extras, and a documented dash exactly for the 67 exclusions and five prefix records. Multiple keys may target one inventory item. Compile each rewrite and require zero unmapped tip entries. Distinct name counts may shrink.

## 7. Risks
1. **Performance regression, including a future per call on a synchronous device (O5).** Lifting tuned Metal bodies into `lower` and `render::*` can change a schedule, and every verb returns a future that decode loops `block_on` (`proxima-primitives/src/driver.rs:13`). Detected by the O5 `timed` rows against `O5-base.tsv` and the C1 and C16 cells' per-call timing. A `timed` row with `tip > base` after its re-measure blocks the commit (memory `feedback-no-commit-with-slower-formats`).
2. **A capability or consumer path disappears, or the owner's ordering changes (O3, O6).** `paths-base.txt` scans 3-5 match names, not receiver types, so they over-report and can miss indirect calls, and struct-literal writes of omega types are not scanned (D16). Detected by the rewrite table and tip compile (O6), the per-host cell counts (O3), and the C14 cell (D7).
3. **Deleted goldens, parity files and the proto set were the only oracle for some shapes (O3, O2).** 38,900 + 12,540 + 70,082 + 35,867 test lines go. Detected by the ledger mapping each of the 77 `*parity*` files and each deleted `*_golden` dir to a row, by the `coreml=1` cell, and by the O2 numstat.
4. **The 200-item tip surface drifts above the "single, grokable" spirit if the `Device` verb count (40) grows.** The bound `<= 200` is enforced by O4; the Size stage reports each added verb against its row.

## 8. Open design items

Review numbers refer to JSON findings in file order. Slice numbers follow TASKS.md. S4, S7 and S8 split D3 into errors, buffers and counters, and registry operations respectively.

| id | judge item | behaviour any answer must keep | slice |
|---|---|---|---|
| D1 | r5 #1, r6 #2, #4 | O4 commands run without table escaping; a git grep error is red and a clean tip (exit 1, count 0) is green; every acceptance command is in a fenced block (fixed in section 6; `acceptance.sh` implements the wrapper) | S28 |
| D2 | r5 #2, r6 #8 | all 20 `proxima-omega` gate rows (`scripts/feature-target-gate.sh:96-111,127,148-150`) have a tip form. The alloc-only emit feature `cuda` (`omega/Cargo.toml:215`, rows `:98`, `:149`) still builds no_std; the driver leaf is `leaf-cuda`, so there is no collision with `cuda-driver` (`Cargo.toml:222-224`). Leaf features are `leaf-metal`, `leaf-cuda`, `leaf-hip`, `leaf-wgpu`, `leaf-coreml`, `leaf-mlx`. Row forms: `:99 cuda,wgpu-backend` to `leaf-cuda,leaf-wgpu`; `:100` to `leaf-wgpu`; `:101 cuda-driver` to `leaf-cuda`; `:102 instrument,alloc-count,metal-attn-variants` to `instrument` (the zero-allocation checks ride the cell test, the attention variants are `Config` values); `:103 coreml-lane` to `leaf-coreml`; `:104`, `:106` to `instrument`; `:107`-`:111` to `leaf-metal`. Rows that become duplicates are deleted (O2 delta only negative) | S27 |
| D3 | r5 #3 | consumers keep `PlanRegistry::{begin_job, resolve_job_mut}` and `execute_registered_plan` (`device_owner.rs:126,148,211`, a synchronous `FnOnce(&mut Plan)`; `step` is built from them); `allocate_placed_buffer_over` stays an unsafe constructor, `device.alloc_over()`, body in `leaf/` (`proxima-model-interop/tests/arch_data_baseline.rs:2349`); `cuda_refit_counters` (`backend.rs:2353`, `[u64; 5]`) and `cuda_kernel_identities` (`:2408`, `Option<Vec<String>>`) stay per plan and typed, not folded into `Counters`; every `Error` variant a consumer matches or builds stays (`MetalError::Tensor`, `RouteCompactionMismatch`, `EmitError::CachedAttentionKvCodecNotSupported`, `CudaDriverError::UnsupportedGraph`, `PlanRegistryError::{Stale, ServiceClosed, OwnerStopped}`), and `PlanRegistryError` stays a type | S4, S7, S8 |
| D4 | r5 #4, r6 #5, #6 | each `register` honours its own policy, exactness, config override and HIP choice (R11). `SelectionMode::MinimumMeasuredWallTime` (`config.rs:637-638`, `backend.rs:910-916`) still measures every candidate leaf and returns the plan with the least measured wall time, filling CandidateMeasurement in ordered_candidates order. Record configured-driver rejection first. Measure one at a time without overlap. Require equal sample counts and keep the incumbent on ties (backend.rs:910-990) | S3 |
| D5 | r5 #5, r6 #8 | the 7 non-`metal-` variant features (45 lines mentioning these feature gates in `omega/*.rs`; consumer pass-through `proxima-model-interop/Cargo.toml:202,226,235,248,288`) become `Config` or `Executes` fields with a degenerate default, or are deleted with the capability test showing nothing is lost; `alloc-count`, `test-support`, `mlx-gdn` have the fates in section 4; O4 pattern B counts all of them | S3 |
| D6 | r5 #6 | where each backend-only function lives and how a build without it compiles with no cfg above `leaf/` (a `Refused` stub in `leaf/mod.rs`); capture uses RunIn.capture_step and take_captured_dispatches drains it. Compare both call sites before retaining Carry, Map, Refit or Counters. One release verb accepts names or ranges | S7 |
| D7 | r5 #7 | CUDA owner work stays on its dedicated single-thread pool (`cuda_async.rs:824`, `ProximaBackgroundPool::with_threads(1)`); after a failed step no queued step runs and both gates (`owner_job_gate`, `owner_byte_budget.gate`) and the command admission close (`cuda_async.rs:930-940`, `OwnerFlow::Drain`, `device_owner.rs:263`); the closed state is re-checked after taking the state lock; every command gets exactly one reply or `Stopped`, a retired lease is `Stale`; a C14 cell asserts no step runs after a failed step | S8 |
| D8 | r5 #8, r6 #3 | `scan.sh` keeps its base rules and gains tip rules; a committed `rewrite-table.tsv` holds one row per base line (729: scan, entry, tip item or `-`, note), so 729 applies to the table and not to a tip scan. The check is the check-rewrites.awk command at O6 (section 6), which prints `729 0`. Tip scan: `UNMAPPED=0` with every entry a `surface-tip.txt` item, and each rewrite compiles | S28 |
| D9 | r5 #9, r6 #3 | the O3 cells are data rows of one test function (section 3 and 6); `Config::targets` is in the surface count; no per-backend test names exist | S1 |
| D10 | r5 #10, r6 #1, #7 | `scan.sh` and `surface-tip.txt` agree: 7 `Command` variants map to C14 and `Command` is a tip item; `Codec` is consumer-rewritten to `proxima_numeric::codec::Codec` (NOT-OMEGA 67 = 13 consumer-local `Command::*`, 50 `Codec`, `DispatchType::as_mtl`, 3 `Engine::*`); the `pub mod` list (7), the re-exports (3) and the layout are named in section 4; the cites of r5 #10 are corrected in section 3 and `surface-tip.txt` | S1 |
| D11 | r4 consumer call site | the rewrite `store_f32` (`proxima-model-interop/src/generate/device_kv.rs:425-430`) type-checks with `block_on(device.write(buffer).call(..))`; the callers stay synchronous | S7 |
| D12 | r4 Metal-only types | `CapturedDispatch`, `StageTotals`, `Placed` compile in a cuda-only build with no cfg above `leaf/`; their one backend field is a private `Handle` enum inside `leaf/` | S7 |
| D13 | r3 O5 | the status of each BF16 and Q4K row at base is measured before any production code changes (O5) | S2 |
| D14 | r1 kernel cache | CUDA's `CacheKey` and wgpu's per-plan map fold behind `through` so a hit skips `render` | S5 |
| D15 | r1 CoreML proto | the C21 oracle is `xcrun coremlcompiler` plus the CPU evaluator; no field check only a proto decode could make is lost | S20 |
| D16 | r6 #5 | `scan.sh` gains a struct-literal scan (`has_output_placements`, `fuse_cached_attention` and every field a consumer writes into an omega struct, which s4 cannot see), tracked separately from the frozen five scans; each field found is a `Request` or `Config` field or a row here | S1 |
| D17 | r7 #7, #10, #11 | O4 checks per-token feature gates and the reachable API in both directions. | S28 |
| D18 | r7 #5 | O5 compares 48 distinct keys and both timings using the status matrix in section 6. | S2 |
