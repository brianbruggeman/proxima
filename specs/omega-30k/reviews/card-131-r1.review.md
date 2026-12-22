# Card 131 review r1, 2026-12-22

Two independent readers (omega-ir-expert, judge) over the uncommitted tree on 2d73a4cea. Record sha 6d2ba451: each reader 0 0.
Code diff: the judge found 2 insufficient, the omega-ir-expert 3 (the same 2 and the ledger row). The coordinator made the fixes; neither reader re-read them.

| finding | fix |
|---|---|
| docs/omega/00-hello-tensor.md:255 cites omega/Cargo.toml:778 for proxima-autograd | :717 |
| omega/Cargo.toml:518 names a deleted program and says MTLBlitCommandEncoder is test-only; omega/src/metal calls blitCommandEncoder() in 4 places | comment names the three files that call it |
| parity-ledger.tsv puts attn_node_gate.rs at C11; it replays dumped kernels like the two C24 replay programs | C24 |
| omega/README.md:29 cites cuda.rs:6645 for emit_hip_at_wave (noted, not counted) | :8547 |

## Observed

- omega/ 276,694 -> 250,923 lines; 51 of 51 files deleted; 16 files left in omega/examples; 0 unpinned cites over 51 paths.
- omega lib passed=626 failed=0; backend_last_counts passed=5 failed=0; doc_citations passed=34 failed=0 (before the fixes above).
- clippy finished on default, cuda-driver, wgpu-backend, metal-attn-variants and no-default std,cuda. The logs do not record their flags.

## Gaps kept in view

- No host test checks CUDA int8 kernel text for undefined calls. The deleted test read frozen files, so it did not either.
- The int8 matvec device test names pq2_0 and q8_0, not q4_k, q5_0, q5_k or q6_k.
- metal::pack_uniforms_for has one caller left, proxima-model-interop/examples/attn_node_dump.rs:118, and no test.
- The CUDA device tests and the capability test were not run on this diff.
