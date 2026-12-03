# PROXNUM-840..844: grammar-constrained decoding

Owner, 2026-12-03, verbatim:

```
- grammar fsm core.  sans-io state x committed_token -> state emitting an allowed token maks per step gbnf/json/etc. lower to a single ir.
- mask seam in sampler path - an observed over logits row at the call sight for proxima model interop .  on device, o(1) lookup. zero alloc per step.
- advance on commit - fsm steps only when token is sampled/commiteted.
- speculative reject - cut the accepted run in AcceptRule::accepted_ruows.
- conflaguration/tests - constraints for proving virtual-clock determinism, replay, and a allama.cpp-gbnf oracle parity test(s).
```

## Problem

Today a proxima decode step samples from the model's whole logits row, so no output can be held to a GBNF or JSON-schema grammar, and the only suppression (`ignore_eos`) copies the vocabulary row per step on the host. Measure: the count of sampled tokens the grammar forbids over the oracle runs of AC-12 (today undefined, target 0 on every run) and the host allocations per constrained step (AC-6, AC-7, target 0).

## Refutation condition

The design is refuted if any of these is observed: a token id the grammar forbids is committed in a greedy constrained run; a constrained greedy run diverges from llama.cpp's grammar sampler on the pinned b11671 build on a trace with zero depth-cut edges; the device program op count or hash differs between two grammars with the same row count; a counting allocator reports one allocation in a constrained step; or a rejected drafted token leaves the FSM state advanced.

## Requirements

Each owner bullet maps to the R rows named here; each R maps to one AC in the next section.

| id | card | owner bullet | requirement |
|---|---|---|---|
| R1 | PROXNUM-840 | 1 | One grammar IR. GBNF and JSON schema lower into it; nothing downstream reads a surface syntax. The core is sans-IO: `(state, committed_token) -> state`, and each state names its allowed-token mask over the model's vocabulary. |
| R2.1 | PROXNUM-841 | 2 | The mask is applied on device, by an observer over the logits row of every program the decode loops evaluate (step, speculative verify, placed-kv), on every backend. |
| R2.2 | PROXNUM-841 | 2 | O(1) lookup: the mask is found by one row index, no search, and the device program has a fixed op count whatever the grammar. |
| R2.3 | PROXNUM-841 | 2 | Zero heap allocation per step, on the host step and on the device seam. |
| R2.4 | PROXNUM-841 | 2 | The mask is an op lowered through omega's shared path, never backend-specific kernel text. |
| R3 | PROXNUM-842 | 3 | Advance on commit: the FSM steps only when a token is committed (sampled and accepted), never on a proposed or drafted token. |
| R4 | PROXNUM-843 | 4 | Speculative reject: the accepted run counted by `AcceptRule::accepted_rows` cuts the grammar state back, so a rejected draft never leaves the FSM advanced. |
| R5.1 | PROXNUM-844 | 5 | The grammar is configured through conflaguration (`Settings` + builder house pattern), config and builder equal. |
| R5.2 | PROXNUM-844 | 5 | Virtual-clock determinism: same seed, same virtual clock, same tokens. |
| R5.3 | PROXNUM-844 | 5 | Replay: a recorded run replays bit-identically. |
| R5.4 | PROXNUM-844 | 5 | Parity with llama.cpp's GBNF sampler on the pinned b11671 build (greedy). |

## Acceptance criteria

Every command is run from the worktree after the quiet-box wait. A count other than the one stated, including 0, is red. Each stated count is the size of the case list in its cell.

| AC | discharges | slice | command | expected |
|---|---|---|---|---|
| AC-1 | R1 | 840.2 | `git wt cargo val -p proxima-tokenizer --test grammar_gbnf` and `git wt cargo check -p proxima-tokenizer --lib --no-default-features --features alloc` | 10 passed: 4 vendored grammars (json, arithmetic, list, chess) lower, plus 6 refusals (Syntax, UndefinedRule, LeftRecursion, RepetitionTooLarge, TokenTerminal, lazy/trigger); check exits 0 |
| AC-2 | R1 | 840.3 | `git wt cargo val -p proxima-tokenizer --test grammar_core --features gguf` | 10 passed: step on a hand-derived 5-token trace, forbidden-edge cause per `Forbidden` variant (4), EOG admitted in an accepting state and masked in a non-accepting one (2), NUL truncation, empty and UNUSED rejection; every case over a real GGUF vocabulary |
| AC-3 | R1 | 840.3 | `git wt cargo val -p proxima-tokenizer --test grammar_tables --features gguf` | 6 passed: S, C and R recorded for 4 grammars (1), Q1_0 `encode_blocks` round trip bit-identical (1), `TableBudget` refusal (1), `StateCap` refusal (1), `DeadEnd` refusal (1), depth-cut edges reported per edge (1) |
| AC-4 | R1 | 840.4 | `git wt cargo val -p proxima-tokenizer --test grammar_json_schema --features std` | 12 passed: 6 lowerings (object, array, enum, required keys, bounded nesting, string), 3 `Unsupported` (`allOf`, `minimum`/`maximum`, `prefixItems`, reconciled against llama `common/json-schema.cpp`), 3 conformance runs; each conformance run validates 50 generated outputs with the `jsonschema` crate, an oracle sharing no code with the lowering, and asserts 150 outputs validated |
| AC-5 | R2.1 | 841.0 | `git wt cargo val -p proxima-model-interop --test grammar_mask_programs --features std` | 6 passed: mask node is the logits root of the step program, `speculative_verify_program`, and the placed-kv program (3); the placement at `decode.rs:4579` and every `evaluated.get` read the masked node (2); host-fallback row equals the masked device row (1) |
| AC-6 | R2.1, R2.4 | 841.1 | `git wt cargo val -p proxima-model-interop --test grammar_mask_seam` with each of `--features std`, `std,metal`, `std,metal,metal-output-placement`, `std,cuda`, `std,vulkan` (the last two under `scripts/guard-run.sh`) and `git wt cargo val -p proxima-numeric --test doc_citations` | 4 passed per feature row (disallowed id reads the floor, allowed id reads its logit, no-grammar run leaves the program unchanged, masked token equals the CPU executor's); doc_citations nonzero |
| AC-7 | R2.2 | 841.4 | `git wt cargo val -p proxima-model-interop --test grammar_mask_o1 --features std` | 3 passed: equal op count and equal program hash across 2 grammars with the same row count, no re-plan when only the row id value changes |
| AC-8 | R2.3 | 840.3 | `git wt cargo val -p proxima-tokenizer --test grammar_step_allocs --features gguf` | 1 passed: 100,000 iterations of `row_of`/`step`/`cut` on json.gbnf over a real GGUF vocabulary, 0 allocations, iterations counted 100,000, more than 1 distinct state visited |
| AC-9 | R2.3 | 841.2, 841.3 | `git wt cargo val -p proxima-model-interop --test grammar_step_allocs --features std` and `git wt cargo val -p proxima-model-interop --test ignore_eos_paths --features std` | 1 passed (0 allocations over 64 constrained steps after the first); 3 passed (no eog id emitted under `ignore_eos` on the greedy, sampled and speculative-verify paths) |
| AC-10 | R3 | 842.1 | `git wt cargo val -p proxima-model-interop --test grammar_advance_on_commit --features std` | 4 passed: proposed token does not move state, forced-then-overridden token does not move state, forced forbidden token is an error and leaves state, committed token moves state |
| AC-11 | R4 | 843.0, 843.1, 843.2 | `git wt cargo val -p proxima-model-interop --test grammar_speculative_cut --features std` and `git wt cargo val -p proxima-core --lib --features config` | 6 passed: default `AcceptRule` reproduces today's accepted count on 2 fixed runs (843.0), `[rows]` index is `row_of_state[states_out[i]]` (843.1), a hand-derived `cut` 1 < `min_run` 2 case gives accepted 0 and the state unchanged, a cut 3 run gives accepted 2 and committed `states_out[2]`, and 1 refusal row; core lib count equals its count at the base commit recorded in the slice |
| AC-12 | R5.4 | 844.4 | `git wt cargo val -p llama-arm --test grammar_parity` under `scripts/guard-run.sh` | 5 passed: greedy token ids equal on 4 grammar-and-prompt pairs, each of at least 32 tokens with 0 depth-cut edges; llama.cpp's own constrained output fed through `step` has 0 rejected tokens, counted over the same runs |
| AC-13 | R5.1 | 844.1 | `git wt cargo val -p proxima-model-interop --lib --features std` | the base lib count plus 5 passed: builder == `from_env` == file parity fixture (1), missing format refused at validate (1), each `Limits` field round trips (3) |
| AC-14 | R5.2 | 844.2 | `git wt cargo val -p proxima-model-interop --test grammar_determinism --features std` | 2 passed: token ids of 48 tokens equal across 2 runs under the same seed and a virtual clock installed, and the clock-installed assertion |
| AC-15 | R5.3 | 844.3 | `git wt cargo val -p proxima-model-interop --test grammar_replay --features std` | 2 passed: 48 token-id rows recorded in the first run, 48 rows verified under `CassetteMode::Verify` in the second |

## Constraints (binding, from AGENTS.md and the owner's rules)

- Sans-IO (P11): the FSM core is synchronous, awaits nothing, and is not a `Pipe` (`Pipe::call` is async, `proxima-primitives/src/pipe/primitives.rs`); the pipe gate and the caller-capability gate apply to every type it mints, and no new type that only relocates a call.
- Backend chosen last: the mask is an IR op every backend lowers; no Metal-, CUDA- or WGSL-only mask code.
- Hot path: no heap allocation per step, no locks, no O(n^2); mask tables are built when the grammar is compiled, never per step.
- No fixed formats: the mask's storage format is carried by the bound tensor and comes from a required settings field with no default; tests take it from `Numerics::default()`.
- Tests: `#[proxima::test]`, real data (real GBNF grammars and JSON schemas, a real tokenizer vocabulary), no sleeps, and every count asserted nonzero; runner is `git wt cargo val`.
- The llama.cpp oracle is the pinned b11671 build at `~/.hermes/tools/llamacpp-metal-11671-darwin-arm64` (libllama sha256 `d54034a9...cabc`, `tools/llama-arm/src/lib.rs:37-38`).

## Out of scope

- Regex and choice-list surfaces (only GBNF and JSON schema lower in this card).
- A route to llama.cpp's C++ JSON-schema converter; JSON-schema correctness is proven by AC-4.
- Non-greedy sampler parity with llama.cpp (the finite floor `f32::MIN.next_up()` against llama's -inf); parity is greedy-only and AC-12 records the sampled gap.
- `speculative_accept_sampled` (no interop caller) and a masked target distribution for it.
- Lazy and trigger grammars, which refuse.
- An unscaled bit-packed 0/1 layout constant (owner's call).

## Context

- `proxima-model-interop/src/generate/decode.rs`, `greedy_device.rs`, `serving_settings.rs`: the sampler seams and the settings the config extends.
- `proxima-tokenizer/src/sample.rs`, `draft/mod.rs`, `config.rs`: the host sampler, the verify helpers, the second house-pattern config.
- `proxima-core/src/accept_rule.rs`, `serving_state.rs`: the accept rule and its consumer.
- `proxima-tensor/src/op.rs`, `map.rs`, `spec/primitives.rs`, `spec/attention_forward.rs`; `omega/src/render/elementwise.rs`, `omega/src/bind_plan.rs`, `omega/src/backend/wgpu/dialect.rs`; `docs/omega/08-the-ir.md`: the IR and shared lowering.
- `prime/src/os/core_shard.rs`, `proxima-recording/src/replay/fsm.rs`, `tools/llama-arm/`: virtual clock, replay, the oracle.

## Architecture

Survey 2026-12-03 at `124d5850584`; every line below was re-opened by the main loop. No grammar, GBNF, JSON-schema or token-mask code exists; the design frontier already names the shape: N1 "logits row -> logits row (grammar mask ...)" between the step and the sampler, and C11 "in: automaton state per row, vocab; out: token mask; state advance on commit" (`proxima-tensor/specs/pipeline-as-data/frontier.md:31,69`).

What exists today, and what each ticket builds on:

| seam | today | file:line |
|---|---|---|
| host sampling | `select_decoded_token(step, logits_row, token_history, repeat_window, token_override, sample_config, rng)` -> `sample_next_token` | `proxima-model-interop/src/generate/decode.rs:415-433`; `proxima-tokenizer/src/sample.rs:530` |
| host id suppression | `logits_without_suppressed` copies the whole row (`logits_row.to_vec()`) every step it suppresses anything: a per-step allocation R2.3 forbids; it is the only `ignore_eos` for the speculative verify loop, the sampled host path and the placed-kv loop | `proxima-model-interop/src/generate/decode.rs:440-453,5838,6305,7185` |
| device greedy | `with_greedy_argmax` appends `greedy_argmax` after the logits root; `suppress_ids` masks a fixed id set with one `Equal` op per id plus a `Select` to `f32::MIN.next_up()`. Compiled only under `cfg(all(feature = "metal-output-placement", target_os = "macos"))` (`generate/mod.rs:291-294`), built only for plain greedy and run only on non-speculative steps with no forced token (`decode.rs:3309-3317,4193-4198`) | `proxima-model-interop/src/generate/greedy_device.rs:33-45,59-101` |
| active logits root | `active_program` / `active_logits_root` are chosen at `decode.rs:4200-4207`; the placed buffer is bound to the unmasked root (`ssm_output_placements.push((active_logits_root, &held.logits, 0))`, `decode.rs:4579`) | `proxima-model-interop/src/generate/decode.rs:4200-4207,4579` |
| device read-back | `device_token` reads two scalars; the logits row is written to a caller-owned placed buffer, so a host sampler downstream sees the device's values | `greedy_device.rs:1-21,106-118` |
| speculative accept | `AcceptRule::accepted_rows(draft, choices, similarity) -> usize`, consumed by `ServingState::accept_rows(accepted, row_tokens, row_caches)`; no interop caller yet | `proxima-core/src/accept_rule.rs:21,49`; `proxima-core/src/serving_state.rs:181` |
| interop speculative | the verify loop counts acceptance with a hand-rolled select/compare/break and passes `accepted = emitted.len() - 1` to `state.accept_rows` (`decode.rs:5890`); the program is `speculative_verify_program` (`decode.rs:3191`). The tokenizer helpers `verify_greedy`, `speculative_accept_*` have no interop caller | `proxima-model-interop/src/generate/decode.rs:5821-5861,5890,3191` |
| determinism | caller-seeded `fastrand::Rng` threaded through every step | `proxima-tokenizer/src/sample.rs:41-54` |
| virtual clock | `launch_with_virtual_clock`, gated `cfg(any(test, feature = "runtime-prime-virtual-clock"))`; the feature is enabled only by the root crate's dev-dependency (`Cargo.toml:453`), and the decode loop reads the wall clock (`decode.rs` near 6299) | `prime/src/os/core_shard.rs:623-630` |
| replay | `CassetteMode {Strict, RecordMissing, Verify, Rerecord}`; `#[proxima::test]` cassette arg | `proxima-recording/src/replay/fsm.rs:119`; `proxima-macros/src/test_attr.rs:122,493` |
| config | `#[derive(Settings)]` house pattern: `AcceptRule` under `config`, `ServingSettings` (prefix `PROXIMA_SERVING`) beside `ignore_eos`, `TokenizerConfig` (prefix `TOKENIZER`) | `proxima-core/src/accept_rule.rs:9-20`; `proxima-model-interop/src/serving_settings.rs:188`; `proxima-tokenizer/src/config.rs:22` |
| llama oracle | `llama_sampler_init_grammar(vocab, grammar_str, grammar_root)` declared, not bound; the regen list stops at `llama_sampler_init_greedy`; the pin is `ba3c05f71` (`regen_bindings.rs:1`) | `tools/llama-arm/llama-headers/llama.h:1530`; `tools/llama-arm/src/bin/regen_bindings.rs:1,20-34` |

Decisions and the questions 840.1 settles (IR consult first):
- Placement: the core lives in `proxima-tokenizer` beside `sample` and `draft` (sans-IO, builds without std under `alloc`); it needs the vocabulary's token bytes to build masks. The device op is appended at the point where the active program and logits root are chosen, outside the `metal-output-placement` cfg.
- One seam, on device, every backend: the mask node is appended after the logits root of every program the decode loops evaluate (the step program, `speculative_verify_program` with a `[rows]` index input, the placed-kv program) at `decode.rs:4200-4207`, before the Metal-only greedy augmentation. The masked node replaces `active_logits_root` as the node the placement (`decode.rs:4579`) and every `evaluated.get` read, so `greedy_argmax` and every host sampler read masked values. `logits_without_suppressed` is deleted only after the three host sites read masked rows (841.2), and `suppress_ids` becomes the same op with a fixed mask only when its one-row table's format comes from the same required settings field as the grammar table.
- O(1) lookup: the host computes `row = row_of_state[state]` with one load; the step's mask is row `row` of an `[R, V]` table leaf gathered by that row id (a `[rows]` row-id vector for verify), then `Greater` against zero, then `Select` to the floor. No per-id op chain, no search.

### 840.1 decision (workflow `grammar-840-design`, run `wf_e006164e-862`, judged 2026-12-03 at `124d5850584`; main loop re-opened every citation below)

Option (a), a dense token-level automaton whose mask rows are indexed by state. Option (b), the XGrammar split, is rejected: its context-dependent patch needs a scatter `Reduce`, which every GPU emitter refuses (`EmitError::ScatterNotSupported` at `omega/src/msl/emit_and_classify.rs:2827`, `omega/src/wgsl.rs:409`, `omega/src/cuda.rs:1898`; declared `omega/src/error.rs:94`), and its mask is not a function of state.

- IR: one flat context-free rule array, the shape llama.cpp uses: `Element::{Char, CharNot, RangeUpper, Alt, Any, Ref(RuleId), AltBreak, End}` in `Rules { elements, rule_starts, root }`. `lower_gbnf(text, root) -> Result<Rules, GrammarRefusal>` builds without std under `alloc`; `lower_json_schema(schema) -> Result<Rules, GrammarRefusal>` sits behind a default-off std feature that enables `serde_json`, the same gate as `hf` (`proxima-tokenizer/Cargo.toml:29,50`), and lowers straight to `Rules`, never through GBNF text. An empty grammar means no constraint and nothing appended.
- Compile, once per (grammar, vocabulary), never per step: `compile(&Rules, &Vocab, &Limits) -> Result<CompiledGrammar, GrammarRefusal>` runs a subset construction over llama-style stack sets with tail calls elided (right recursion and repetition add no depth), interns each (stack set, partial UTF-8) at token boundaries to a dense `StateId`, compresses token behaviour into classes, and deduplicates identical mask rows. `Limits` is built from the settings of 844.1, which lands first.
- Runtime surface: inherent methods on `CompiledGrammar<Store: AsRef<[u32]>>`: `start`, `row_of(StateId) -> RowId` (the one load the device seam calls), `accepting`, `step(StateId, u32) -> Result<StateId, Forbidden>`, `cut`. No Pipe impl: the core is sans-IO (P11) and `Pipe::call` is async, while `step` awaits nothing. No `mask_row`, `MaskRow` or `allows`: no production caller needs them, because the device gathers rows from the table leaf. `Forbidden` carries a cause (`DeadEdge`, `OutOfVocab`, `EogNotAccepting`, `DepthCut`). The decode loop calls `step` where `token_history` grows, so state advances only on commit; a forced token the grammar forbids is an error and never moves state.
- Tables: host `class_of_token[V]`, `next[S*C]` (u32), `row_of_state[S]`, and R deduplicated mask rows (R <= S). The device leaf is an `Op::Input` `[R, V]` supplied as `QuantizedBlock::Packed { codec, bytes }` from `proxima_numeric::encode_blocks(format, values, out)`; the format comes from a required field of the 844.1 settings with no default, refused at validate when absent, and is never spelled in code. With the only 1-bit format today, Q1_0 (128 codes in 18 bytes under an f16 scale, value `(2*code - 1) * scale`, `proxima-numeric/src/format.rs:850-851`, `block_layout.rs:251,474-480`), a row is 36,864 B at V = 262,144 (derived, not measured); because it decodes to plus or minus scale and never zero, the device op is gather -> `Greater`(0) -> `Select`(floor, logits) (`proxima-tensor/src/op.rs:97-104`); without `Greater` every entry takes the same branch. Compile refuses past `max_table_bytes` with `TableBudget { budget, needed, states, classes, rows }`.
- O(1) and zero allocation: the host finds a mask row with one load (`row_of_state`) and advances with two dependent loads (`class_of_token`, `next`); no search, hash or Vec. The device program has a fixed op count whatever the grammar, its hash is the same for every grammar with the same row count, and a row-id value change re-plans nothing because the lowered cache keys on format and count, never on values. Proof is three tests: AC-8 (host counting allocator), AC-9 (0 allocations across 64 device-seam steps) and AC-7 (equal op count and program hash across two grammars with the same row count). Unproven until all three run.
- Refusals, each a typed `GrammarRefusal`, each a named sad-path case in the slice that raises it: GBNF slice (840.2) `Syntax`, `UndefinedRule`, `LeftRecursion`, `RepetitionTooLarge` (above 2000, llama's threshold), `TokenTerminal` (`<[id]>`, `<name>`), lazy and trigger grammars; JSON-schema slice (840.4) `Unsupported { keyword, path }` for keywords outside the lowered set (reconciled first against llama's `common/json-schema.cpp`, which lowers `allOf`, `minimum`/`maximum` and `prefixItems`); compile slice (840.3) `StateCap`, `TableBudget`, `DeadEnd`. Stack depth is cut at `max_stack_depth`, reported per edge; parity is claimed only on traces with zero depth-cut edges.
- Vocabulary rules for llama parity, owned by the compile slice: a token's bytes truncate at the first NUL; empty-piece and UNUSED-type tokens are rejected; the end-of-generation set is `Vocab::eog_token_ids` after `with_eog_inference`; an accepting state admits the eog ids and a non-accepting state masks them, a property of the mask rows.
- Speculative, truncate then count: `cut(start, draft, &mut states_out) -> usize` writes `s[i+1] = step(s[i], draft[i])` and repeats the last valid state past the first forbidden row, so every verify row carries a legal state; the verify program gathers with the `[rows]` index `row_of_state[states_out[i]]`. The accepted count is `rule.accepted_rows(&draft[..cut], &choices[..cut], similarity)`: truncate, then count. `min(accepted_rows, cut)` is wrong because `accepted_rows` returns 0 for a run shorter than `min_run` (`proxima-core/src/accept_rule.rs:61-62`). The committed state after the round is `states_out[accepted]`, a `Copy` value with no undo log. The verify loop adopts `AcceptRule::accepted_rows` first (843.0); the default rule reproduces today's count (`accept_rule.rs:3`).
- Config: no new settings struct. The per-request grammar source and surface go in `ServingSettings` beside `ignore_eos` (`serving_settings.rs:188`), together with the mask format (required, no default) and every `Limits` field (`max_states`, `max_table_bytes`, `max_stack_depth`); the compile call site is in the interop decode path, which already reads `ServingSettings`, so a peer type would only relocate it.
- existing ir: `Op::Elementwise` with an `IndexMap::Computed` operand (`embedding_lookup_as`, `proxima-tensor/src/spec/primitives.rs:760-791`; `IndexMap::Computed`, `proxima-tensor/src/map.rs:220`), then `ScalarOp::Greater` and `ScalarOp::Select` (`proxima-tensor/src/op.rs:97-104`), appended at the append site `decode.rs:4200-4207`, not at `greedy_device.rs:41-47`. `IndexMap::Computed` needs an integer dtype on its indices node (`map.rs:220-222`): the row-index leaf takes the dtype of the program's own `ids` leaf (`proxima-tensor/src/spec/attention_forward.rs:2278-2283`), read from the program at append time, never a new constant.
- shared lowering: `render::elementwise` (`omega/src/render/elementwise.rs:26`), the gather through `Dialect::gather_fetch` and the packed read through `render::read`; admission through `admit_formats` (`omega/src/bind_plan.rs:221`); the format reaches the kernel as the bound operand's fourth slot. A change to `render::elementwise` or a `Dialect` packed-operand method updates `docs/omega/08-the-ir.md` section 6 in the same slice (checklist `08-the-ir.md:136-142`).
- deletes bespoke: `suppress_ids`'s per-id Iota/Equal/Add chain (`greedy_device.rs:59-101`), which becomes the same op over a one-row table; `logits_without_suppressed`'s per-step `to_vec()` (`decode.rs:440-453`), after 841.0 puts the mask on every host site; the `DType::FLOAT32` spelled on the appended ops, replaced by the logits root's dtype. No debt-map row of `docs/omega/08-the-ir.md` section 6 is added or removed.

Open after 840.1, each owned by a named slice:
- S, C and R for json.gbnf, arithmetic, list and chess against a real 262,144-entry vocabulary are unmeasured; option (a) may refuse json.gbnf at a useful depth. 840.3 measures them before `max_states` and `max_table_bytes` defaults are fixed.
- The 1-bit format: Q1_0 needs the `Greater` step. The Q1_0 `encode_blocks` round trip must be asserted bit for bit (840.3, AC-3).
- WGSL's packed operand path applies a weight-transpose offset (`omega/src/backend/wgpu/dialect.rs:668-675`) that may mis-address a gathered row-major mask table; a gathered packed elementwise operand needs a test on WGSL (`vulkan`) and CUDA (841.1, AC-6).
- Whether `execute_plan_named` re-uploads an unchanged `[R, V]` table each step, and whether the Metal named executor allocates per call, are unverified; the device-seam zero-allocation claim depends on both (841.3).
- The finite floor `f32::MIN.next_up()` against llama's -inf for non-greedy samplers is not argued; parity is greedy-only and 844.4 records the sampled gap.

## Dependency order

840.2 (IR, GBNF) -> 844.1 (config, including the format) -> 840.3 (compile, step, tables) -> 840.4 (JSON schema) -> 841.0 (seam on every backend) -> 841.1, 841.4 -> 841.2 (after 844.1 and 841.0) -> 841.3 -> 842.1 -> 843.0 -> 843.1 -> 843.2 -> 844.2, 844.3. Oracle parity (844.4) needs R1 + R2 + R3, because every token after the first depends on the FSM advancing at commit.
