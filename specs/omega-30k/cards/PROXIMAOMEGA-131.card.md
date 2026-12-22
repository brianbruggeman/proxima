---
slotid: pending
crumb: ragd.tickets.proximaomega.131
id: PROXIMAOMEGA-131
kind: task
title: the probe and ladder programs under omega/examples are deleted ahead of the backend merges
goal: PROXIMAOMEGA-88 O1 (25,658 lines leave)
criteria: O1
requires: PROXIMAOMEGA-102, PROXIMAOMEGA-98 (same worktree and the same Cargo.toml example list; no dependency on S2-S23: these programs are not production code, so SPEC.md:272 D13 does not hold them, and none is the check of a later slice)
artifacts:
  - git rm these 38 files, 23,171 lines, in omega/examples/ (.rs): attention_tiled_gemm_probe attn_decode_split_probe attn_flash_peel_bench attn_fused_replay attn_node_gate attn_partial_fusion_chain attn_prefill_probe attn_unfused_reduce_replay cut_boundary_submit_floor device_streaming_ceiling expert_grouped_gemm_speed_probe horizontal_merge_ladder matvec_roofline_ladder membw_probe metal_upload_totals mm_kernel_ladder packed_expert_crossover prefill_gemm_int8_probe prefill_gemm_probe q4_0_tiled_gemm_run8_speed_probe q4k_bisect_probe q4k_matvec_probe q4k_multi_row_crossover q8_0_flat_gate real_forward_emit_probe reduction_literal_prefill_speed_probe reduction_literal_speed_probe resident_gemv_topk row_376_cached_attention_timed_cells staging_format_gemm_probe staging_switches_isolated_probe tiled_gemm_copyout_restage_ab tiled_gemm_direct_store_speed_probe tiled_gemm_ggml_incumbent_arms tiled_gemm_q4_0_speed_probe tiled_gemm_render_diff_check tiled_gemm_staging_mma_decomposition, and resident_gemv_topk.baseline.json
  - also omega/examples/record_scaled_e3m2_fixtures.rs (28 lines; it cannot compile: golden_support.rs:76 uses crate::fixture_format, which is cfg(test), lib.rs:136, already so at 86351f7bc), with golden_support::matvec_source and helpers only it uses
  - also the test at omega/src/cuda.rs:6341 and the 12 files under omega/tests/fixtures/int8_emit: card 98 removed what tied those files to the emitter, so the test checks frozen text; C11 ledger row
  - their example blocks leave omega/Cargo.toml; a dev-dependency only they used leaves by cargo remove
  - kept until card 112: run_plan, config_layers, omega_hello_tensor, cuda_smoke, wgpu_smoke, real_forward_packed_probe (docs read them, card 112), onnx_conformance_omega, packed_matvec_timing.rs (docs/proxima-vs-x/omega-vs-llama-cpp.md:240-257,448-501 gives its commands and holds 14 rows waiting on it), gpu_load_generator, q4k_matvec_nsg_probe (scripts/sealed-pass.sh:229-236 builds it), and every .toml
  - live cites are written as path@86351f7bc in the same commit, line for line: code comments in omega (omega/omega-runtime.toml:107,168,216 included) and proxima-tensor/src/cpu/{run_node,tests}.rs, docs/proxima-vs-x, docs/model-interop, proxima-tensor/docs/{discipline,rooflines}.md, proxima-tensor/specs/decode-prefill-parity/SPEC.md, proxima-tensor/specs/long-context/TASKS.md; docs/bench-campaigns and the root specs/ keep their text
  - one parity-ledger.tsv row per deleted file: C16 for timing programs, else the row the file exercises
ac:
  - (a) git ls-files omega/examples prints none of the 39 names, and omega/Cargo.toml names no example without a file.
  - (b) omega clippy over all targets with warnings denied exits 0 on default, cuda-driver, wgpu-backend and metal-attn-variants; doc_citations failed=0.
  - (w) R14: for each deleted path, git grep -nF <path> -- . ':!specs' ':!docs/bench-campaigns' | grep -vF '@86351f7bc' prints 0 lines; the worker lists the paths checked, 51.
  - (x) O1: git ls-files omega | xargs cat | wc -l is within 300 of the after-line count under Lines.
  - (y) O2 over the epic's own commits (TASKS.md:188) prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88.
acceptance_command: git ls-files omega/examples | wc -l
expected_count: exactly 16 (10 programs and 6 .toml files; 55 before)
existing ir: none touched
shared lowering: none
unknown: understood
why_right: card 112 already deletes these files last; moving them first changes only the order, and the text stays readable at 86351f7bc
epic: PROXIMAOMEGA-88
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (shared epic worktree)
stage: todo
status: open
area_expert: omega-ir-expert
postmortem_expert: postmortem
size: xsmall
risk: low
bound_minutes: 20
worker_tier: sonnet
base: the commit of cards 102 and 98; omega/ 276,694 lines
---
Split out of card 112 (S24) on 2026-12-22 so the lines leave now. Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 25,658 in 51 files, plus the Cargo.toml example blocks and the int8_emit test
- omega/ lines after this card: about 251,036, less the Cargo.toml blocks and the test
