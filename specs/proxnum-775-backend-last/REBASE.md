# Rebase plan: card branch onto origin/main

Target: `origin/main` = local `main` = `a88f81a117e` (2026-11-28 19:28; 11 commits on top of the branch base `088ad49`, all from the flint-bicycle session). Branch: `card/proxnum-775-total-format-lowering` = `088ad49` + `6816a970082` (wgpu instance) + `2e56c6284e7` (llama.cpp oracles) + the backlog commit (card + inversion up to S3). Commits 1-2 touch none of main's files and replay clean; every conflict is in the backlog commit.

Rule: incumbent main wins on behaviour; the card's intent (one shared path, no per-format or per-backend fork, schedules chosen in `lower`) is applied on top; nothing main added is dropped, and every test main added still passes.

Source: IR-integrator classification of main's first 10 commits (2026-11-28), plus `a88f81a`.

## Per commit

| commit | intent | class | resolution |
|---|---|---|---|
| a35708b7545 | per-op profiling on full Metal graphs | re-apply | hunks disjoint from the card's `decode.rs` edits; compile-check `instrument,metal-output-placement` |
| fd439e6d3ac | pin two-token flint bicycle CPU result | clean | adds `flint_bicycle_cpu_matches_captured_ids` |
| 5079c31840c | grouped-gemm activation keeps source precision | re-apply | `expert_grouped_gemm.rs` hunks disjoint; re-apply `msl/tests.rs` `expert_grouped_decode_description` tests onto the card's `gathered(codec) -> BoundOp` / `emit_with_knobs(&bound, policy, knobs)` shape |
| aff86035ec5 | IQ3_S / IQ4_XS on CUDA via `render::level_element` | subsumed / conflict | drop main's `cuda.rs`, `cuda_driver.rs` hunks (the card renders every format through `render::element` / `run` / `read` and admits by `render::carried_format` over `NumericFormat::ALL`); keep the card's `msl/layout_render.rs`; re-apply the test `packed_levels_route_strided_experts_at_cpu_parity` onto the card's `cuda_parity.rs` |
| 77aa05454d2 | flint bicycle parity across backends + `scripts/check-flint-bicycle.sh` | clean | |
| b7a3b6f10c1 | packed-level shader preamble parenthesisation | dies | lives only in `packed_levels.rs`; the golden `omega/tests/fixtures/attn_split_decode/main_ds_preamble.msl` is already rewritten by the card, regenerate from the card's output |
| df61c55df38 | level constants in the target scalar | dies | the card already does it (`render/block.rs` `whole`, `inverse_power` through `dialect.literal`) |
| ed118d946b7 | flint parity uses serving formats | clean | |
| c157a93d4a2 | bind routed-contraction precision before scheduling (`Bound.operand_dtypes`, `routed_contraction_input`, `ContractionInput`, `NarrowActivation`) | port by intent | the card removed `PackedOperands` and `Bound.packed`: add `operand_dtypes` to `Bound`, drop the `packed` arguments ("slot is packed" = `op.operands()[slot].3.is_some()`), re-apply `DevicePlan.operand_dtypes` and the dtype reuse gate, the CUDA grouped gate, the MSL `grouped_gemm_formats_for` / `NarrowActivation` / `SignatureTypes`; port `tests/bound_contraction_precision.rs` to `LeafFormats`; repoint the IR doc citations |
| dd6aa3e047b | test both routed staging policies | re-apply | `run_with` gains a `policy` argument; disjoint from the card's `row_blocked_key` edit |
| a88f81a117e | pin the captured grouped staging policy | re-apply | touches `msl/index_narrowing_tests.rs`, `msl/tests.rs`; not yet classified |

## Decisions

- Delete main's `omega/src/render/packed_levels.rs`, its `mod` and `pub(crate) use level_element`, its CUDA caller and `push_packed_levels`, and revert its `msl/layout_render.rs` caller: `render::element` handles every level table (`Linear`, `Explicit` via `Dialect::table`, `SignedGrid` incl. `sign_table` / `unit_shift`, `SignedGrid64`, `DeltaGrid`) plus scale runs, mins and packed radix, a strict superset.
- `Dialect::table` stays, `Dialect::constant_storage` goes (only `packed_levels.rs` called it). CUDA qualifier: keep the card's `__device__ const`; do not switch to main's `static __device__ __constant__` without a measurement.
- Open: the card's remaining MSL level path (`level_block_element_msl`, `level_run_decode_msl`, `Codes` in `msl/layout_render.rs`, used by `signature_tokens_prelude.rs` and `kernel_types_identity.rs`) uses a two-argument accessor `render::element` does not produce; deleting `packed_levels.rs` is correct either way.
- Textually clean but wrong after a merge: `constant_storage` impls in the dialect files (trait method gone), `packed_levels.rs` (uses `LevelGeometry::Packed`, gone in the card), main's `push_packed_levels` call sites in `render_elementwise` / `render_reduce` / `render_scan`.

## Order inside the backlog commit

`render/dialect.rs`, `render/mod.rs`, `msl/dialect.rs`, `backend/cuda/dialect.rs`, delete `packed_levels.rs`; then `lowering.rs`, `bind_plan.rs` (c157 data model, next to `bind_lowered`); then `cuda_driver.rs`, `cuda.rs`; then `metal/prepare_uniforms_pack.rs`, `metal/execute_and_hazards.rs`, `msl/*`; then tests and docs.

## After resolution

- Invariant greps, all empty: `level_element`, `constant_storage`, `packed_levels`, `push_packed_levels`, `PackedOperands`, `\.packed\b`. `operand_dtypes` present on `Bound` and `DevicePlan`.
- Compile: `std`, `std,metal,metal-grouped-gemm`, `std,cuda-driver`, `std,wgpu-backend`, all-targets.
- Tests without a device: `msl::tests::expert_grouped_decode_description` (feature `metal-grouped-gemm`), `msl::layout_render_tests`, `tests/bound_contraction_precision.rs`, `cuda::tests` grouped-emit and `render_reduce`, `cuda_driver::tests::every_numeric_format_binds_with_its_bytes`.
- Device (record not-run where absent): Metal `tests/level_codec_tiled_gemm_parity.rs`, `tests/expert_grouped_gemm_stacked_parity.rs`; CUDA on versailles `tests/cuda_parity.rs`; flint bicycle per backend via `scripts/check-flint-bicycle.sh`.
- Then the full `scripts/feature-target-gate.sh`, fast-forward local main, push origin main.
