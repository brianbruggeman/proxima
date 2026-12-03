# PROXNUM-840..845: grammar-constrained decoding

Owner, 2026-12-03, verbatim:

```
- grammar fsm core.  sans-io state x committed_token -> state emitting an allowed token maks per step gbnf/json/etc. lower to a single ir.
- mask seam in sampler path - an observed over logits row at the call sight for proxima model interop .  on device, o(1) lookup. zero alloc per step.
- advance on commit - fsm steps only when token is sampled/commiteted.
- speculative reject - cut the accepted run in AcceptRule::accepted_ruows.
- conflaguration/tests - constraints for proving virtual-clock determinism, replay, and a allama.cpp-gbnf oracle parity test(s).
```

## Problem

Today a proxima decode step samples from the model's whole logits row, so no output can be held to a GBNF or JSON-schema grammar; the measure is the count of sampled tokens the grammar forbids, asserted 0 inside each of AC-12's passed tests, and undefined today.

## Refutation condition

The design is refuted if any of these is observed: a token id the grammar forbids is committed in a greedy constrained run; a constrained greedy run diverges from llama.cpp's grammar sampler on the pinned b11671 build on a trace with zero depth-cut edges; the device program op count or hash differs between two grammars with the same mask-table row count; a counting allocator reports one allocation in the sans-IO core (AC-8) or one more allocation over the constrained steps than over the same steps unconstrained (AC-9); a rejected drafted token leaves the FSM state advanced; or 840.3b reports `StateCap` or `TableBudget` for a grammar it measures, at the `max_stack_depth` reached by the pinned b11671 build's own constrained output on that grammar, made inside 840.3b, with zero depth-cut edges. The last refutes the 840.1 decision: work returns to design before any 841.* slice starts, so 840.3b gates 841.*.

## Owner decisions (defaults taken by the main loop 2026-12-03; the owner may overturn any)

- D1 zero allocation per step is absolute, as bullet 2 states. PROXNUM-841 proves the grammar adds none (AC-9) and the sans-IO core allocates none (AC-8); PROXNUM-845 removes the incumbent decode step's own per-step allocations so a constrained step allocates 0 (AC-16). Bullet 2's third clause is discharged by AC-8, AC-9 and AC-16 together, and by no subset.
- D2 speculative: truncate, then count (`proxima-core/src/accept_rule.rs:55-62`: the count, then the `min_run` short-circuit that rules out counting first), as the 840.1 decision states.
- D3 mask format: a settings parameter with no default; this body adds no number format.
- D4 body level: SPEC.md and TASKS.md state the tickets, requirements, acceptance commands with their counts, and dependencies. Enumerated test cases, line-level append sites and pseudo-code belong to each ticket's todo (`todo/<ticket>.md`), written and reviewed in that ticket's own cycle; detail already in this file that is below body level moves to `review/todo-seeds/<ticket>.md`, never deleted.

## Requirements

Each owner bullet maps to the R rows named here; each R maps to at least one AC in the next section.

| id | ticket | owner bullet | requirement |
|---|---|---|---|
| R1 | PROXNUM-840 | 1 | One grammar IR. GBNF and JSON schema lower into it; nothing downstream reads a surface syntax. The core is sans-IO: `(state, committed_token) -> state`, and each state names its allowed-token mask over the model's vocabulary. |
| R2.1 | PROXNUM-841 | 2 | The mask is applied on device, as the 840.1 mask chain of existing `Elementwise` ops (gather, `Greater`, `Select`) appended to the device program over the logits row of every logits root `active_logits_root` can take and of the placed-kv loop root, so the first generated token is masked as well as every later one. On Metal this is proven by AC-6b. Reading of owner bullet 2's "observed over logits row" (the owner may overturn it, as D1-D4): the seam is the logits-row -> logits-row node (`proxima-tensor/specs/pipeline-as-data/frontier.md:31`, N1) that replaces the logits root at interop's two append sites, which are the call site. |
| R2.2 | PROXNUM-841 | 2 | O(1) lookup: the mask is found by one row index, no search, and the device program has a fixed op count whatever the grammar (AC-5a). |
| R2.3 | PROXNUM-840, PROXNUM-841, PROXNUM-842, PROXNUM-845 | 2 | Zero heap allocation per step (D1): AC-8, AC-9 and AC-16. |
| R2.4 | PROXNUM-841 | 2 | The mask chain's (840.1 decision) floor value is derived from the logits root's float layout, never spelled. |
| R3 | PROXNUM-842 | 3 | Advance on commit: the FSM steps only when a token is committed (sampled and accepted), never on a proposed or drafted token. |
| R4 | PROXNUM-843 | 4 | Speculative reject: a drafted token the grammar forbids ends the run that `AcceptRule::accepted_rows` counts (truncate, then count, D2), and the FSM state after the round is the state at the accepted count, so a rejected draft never leaves it advanced. |
| R5.1 | PROXNUM-844 | 5 | The grammar is configured through conflaguration (`Settings` + builder house pattern), config and builder equal. |
| R5.2 | PROXNUM-844 | 5 | Virtual-clock determinism: constrained token ids are independent of the shard's virtual time (AC-14); the decode path's `Instant` reads are step timing only. |
| R5.3 | PROXNUM-844 | 5 | Replay: a recorded constrained run replays bit-identically. |
| R5.4 | PROXNUM-844 | 5 | Parity with llama.cpp's GBNF sampler on the pinned b11671 build (greedy). |

## Acceptance criteria

Every command is run from the worktree after the quiet-box wait. A count other than the one stated, including 0, is red. Case lists live in `review/todo-seeds/<ticket>.md`.

| AC | discharges | slice | command | expected |
|---|---|---|---|---|
| AC-1 | R1 | 840.2 | `git wt cargo val -p proxima-tokenizer --test grammar_gbnf` and the same command with `--no-default-features --features alloc` | 10 passed on each command |
| AC-2 | R1 | 840.3a | `git wt cargo val -p proxima-tokenizer --test grammar_core --features gguf` | 14 passed |
| AC-3 | none: refutation gate (Refutation condition) | 840.3b | `git wt cargo val -p proxima-tokenizer --test grammar_tables --features gguf` | 3 passed |
| AC-4 | R1 | 840.4 | `git wt cargo val -p proxima-tokenizer --test grammar_json_schema --features hf,gguf` | 12 passed, each conformance run checked against the `jsonschema` crate as the independent oracle |
| AC-5a | R2.1, R2.2 | 841.0a | `git wt cargo val -p proxima-model-interop --test grammar_mask_programs --features std` | 14 passed |
| AC-5b | R2.1 | 841.0b | `git wt cargo val -p proxima-model-interop --test grammar_mask_wiring --features std` | 3 passed |
| AC-6a | R2.1 | 841.1a | `git wt cargo val -p proxima-model-interop --test grammar_mask_seam --features std,metal`; and `git wt cargo val -p proxima-numeric --test doc_citations` | 4 passed; `doc_citations` 13 passed |
| AC-6b | R2.1 | 841.1b | `git wt cargo val -p proxima-model-interop --test grammar_mask_packed --features std,metal` | 6 passed |
| AC-6c | R2.4 (owner bullet 2) | 841.1a | `git wt cargo val -p proxima-numeric --test float_layout_floor` | 2 passed, over every scalar layout including non-binary32 ones, so a spelled floor fails |
| AC-8 | R2.3 | 840.3c | `git wt cargo val -p proxima-tokenizer --test grammar_step_allocs --features gguf` | 1 passed |
| AC-9 | R2.3 | 842.1 | `git wt cargo val -p proxima-model-interop --test grammar_step_allocs` with each of `--features std`, `--features std,metal` | 1 passed on each |
| AC-10 | R3 | 842.1 | `git wt cargo val -p proxima-model-interop --test grammar_advance_on_commit --features std` | 4 passed |
| AC-11a | R4 | 843.0 | `git wt cargo val -p proxima-model-interop --test accept_rows_default --features std` | 2 passed |
| AC-11b | R4 | 843.2 | `git wt cargo val -p proxima-model-interop --test grammar_speculative_cut --features std` | 4 passed |
| AC-12 | R5.4 | 844.4 | `scripts/guard-run.sh 1200 -- git wt cargo val -p llama-arm --test grammar_parity` | 5 passed |
| AC-13 | R5.1 | 844.1 | `git wt cargo val -p proxima-model-interop --test grammar_settings --features std` | 6 passed |
| AC-14 | R5.2 | 844.2 | `git wt cargo val -p proxima-model-interop --test grammar_determinism --features std` | 2 passed |
| AC-15 | R5.3 | 844.3 | `git wt cargo val -p proxima-model-interop --test grammar_replay --features std` | 2 passed |
| AC-16 | R2.3 | 845.1 | `git wt cargo val -p proxima-model-interop --test decode_step_allocs` with each of `--features std`, `--features std,metal` | 2 passed on each |

## Constraints (binding, from AGENTS.md and the owner's rules)

- Sans-IO (P11): the FSM core is synchronous, awaits nothing, and is not a `Pipe`: the step is a plain synchronous function over the compiled tables, the shape of `proxima-tokenizer/src/draft/ngram_simple.rs:8-12`, and a caller wraps it in a `Pipe` the way that module's doc shows. The mask is not a `Pipe` impl either: it is part of the one cached device program, appended once per (source program hash, mask-table row count) (840.1 decision), so a separate `Pipe` stage would add a per-step dispatch that R2.2's fixed op count rules out; the shape is kept as an IR node. Each type the design mints is gated in `review/todo-seeds/840.md` ("Gates per minted type"), and no new type only relocates a call.
- Backend chosen last: the mask chain (840.1 decision) is existing IR every backend lowers; no Metal-, CUDA- or WGSL-only mask code.
- Hot path: no heap allocation added per step, no locks, no O(n^2); mask tables are built when the grammar is compiled, never per step.
- No fixed formats: the mask's storage format is carried by the bound tensor and comes from a settings field required whenever a grammar source is set, with no default, and is never spelled in code. The floor value is derived from the logits root's `FloatLayout`, never `f32::MIN.next_up()`.
- Tests: `#[proxima::test]`, real data (real GBNF grammars and JSON schemas, a real tokenizer vocabulary), no sleeps, and every count asserted nonzero; runner is `git wt cargo val`.
- The llama.cpp oracle is the pinned b11671 build at `~/.hermes/tools/llamacpp-metal-11671-darwin-arm64`.

## Out of scope

- Regex and choice-list surfaces (only GBNF and JSON schema lower in this card).
- A route to llama.cpp's C++ JSON-schema converter; JSON-schema correctness is proven by AC-4.
- Non-greedy sampler parity with llama.cpp (the finite floor against llama's -inf); parity is greedy-only, and no check in this card records the sampled gap.
- `speculative_accept_sampled` (no interop caller) and a masked target distribution for it.
- Lazy and trigger grammars, which refuse.
- Converting `suppress_ids` or unconstrained `ignore_eos`: both stay as they are for unconstrained runs. A constrained run passes no suppressed ids to the greedy key, because `compile` already forbids the eog ids in every mask row under `ignore_eos`, so the constrained device program has one mask chain and no `f32::MIN.next_up()`.

## Context

The survey of today's seams, the tables, the refusals, the gates per minted type and the open questions are in `review/todo-seeds/840.md` and `841.md` (survey at `124d5850584`).

### 840.1 decision (workflow `grammar-840-design`, run `wf_e006164e-862`, judged 2026-12-03 at `124d5850584`)

Option (a), a dense token-level automaton whose mask rows are indexed by state, lowered from one flat rule IR in `proxima-tokenizer` (sans-IO, `alloc` tier) and applied as a fixed chain of `Elementwise` ops (gather, `Greater`, `Select`) after the logits root at the two append sites, once per (source program hash, mask-table row count), never per step. Option (b), the XGrammar split, is rejected: its mask is not a function of state and its patch needs a scatter `Reduce`, which every GPU emitter refuses.

- existing ir: `Op::Elementwise` with an `IndexMap::Computed` operand (`embedding_lookup_as`, `proxima-tensor/src/spec/primitives.rs:760-791`), then `ScalarOp::Greater` and `ScalarOp::Select` (`proxima-tensor/src/op.rs:97-104`), appended at the two append sites, not at `greedy_device.rs:41-47`.
- shared lowering: `render::elementwise` (`omega/src/render/elementwise.rs:27`), the gather through `Dialect::gather_fetch` (`omega/src/render/dialect.rs:123`) and the packed read through `render::read` (`omega/src/render/block.rs:1323`); admission through `admit_formats` (`omega/src/bind_plan.rs:222`); the format is the table leaf's own: the bound operand's fourth slot for a packed codec, the table Input's dtype for a scalar format (`docs/omega/08-the-ir.md:92-95`). Every dialect renders the chain through `render::elementwise`. Packed-table admission is the Msl probe (`reads_format`, `omega/src/bind_plan.rs:214-219`), so on CUDA and WGSL only a packed AC-6b run would prove the packed table; the missing shared piece is `review/outside.md` row 1.
- Floor: 841.1a derives `greedy_argmax`'s floor and ceiling from the logits root's `FloatLayout::max_normal` (`proxima-numeric/src/float_layout.rs:360`), and the mask floor from one new `FloatLayout` method.
- deletes bespoke: the two `scalar_constant(f32::MIN/f32::MAX)` calls at `proxima-tensor/src/spec/primitives.rs:987-988`, replaced by `scalar_constant_like` over the logits node in 841.1a; it adds and deletes no row of the `docs/omega/08-the-ir.md` section 6 debt map, because the mask renders through `render::elementwise` (`omega/src/render/elementwise.rs:27`) on every dialect.
- Refusals are variants of the existing `TokenizerError` (`proxima-tokenizer/src/error.rs:11`) and `InteropError`; `Forbidden` stays its own step-time type.

## Dependency order

DAG, each edge a dependency its successor reads, except 840.3b -> 841.1a, which is the refutation gate (Refutation condition):

- 840.2 (IR, GBNF) -> 840.3a (compile) -> {840.3b (measure), 840.3c (host allocation proof), 840.4}; 840.3b -> 844.1; {840.3a, 840.3b} -> 841.1a -> 841.1b.
- {840.3a, 841.1a} -> 841.0a; {841.0a, 841.1b, 844.1, 840.4} -> 841.0b.
- 841.0b -> 842.1.
- 843.0 has no predecessor in this card and may land first; {843.0, 841.0b, 842.1} -> 843.2.
- {841.0b, 842.1} -> {844.2, 844.3}; {841.0b, 842.1, 843.2} -> 845.1.
- {844.1, 841.0b, 842.1} -> 844.4.
- The order is the slice DAG, not the ticket list. PROXNUM-844 opens before 841.0b, at 844.1, and closes after 842.1, at 844.2-844.4.
