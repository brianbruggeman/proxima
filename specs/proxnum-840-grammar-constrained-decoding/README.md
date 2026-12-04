# PROXNUM-840..845: grammar-constrained decoding

Owner, 2026-12-03, verbatim:

```
- grammar fsm core.  sans-io state x committed_token -> state emitting an allowed token maks per step gbnf/json/etc. lower to a single ir.
- mask seam in sampler path - an observed over logits row at the call sight for proxima model interop .  on device, o(1) lookup. zero alloc per step.
- advance on commit - fsm steps only when token is sampled/commiteted.
- speculative reject - cut the accepted run in AcceptRule::accepted_ruows.
- conflaguration/tests - constraints for proving virtual-clock determinism, replay, and a allama.cpp-gbnf oracle parity test(s).
```

## Goals

- A decode step can be held to a GBNF or JSON-schema grammar: the count of committed tokens the grammar forbids is 0.
- One grammar IR; the mask is applied on device by existing shared lowering, found by one row index, no per-step allocation.
- Constrained output matches llama.cpp's grammar sampler (pinned b11671, greedy) and replays deterministically.

## 840.1 decision (done)

Option (a): a dense token-level automaton, one mask row per state, lowered from one flat rule IR in `proxima-tokenizer` (sans-IO, `alloc` tier). Rows are gathered by state id through the shared elementwise lowering (gather, `Greater`, `Select` after the logits root, once per program hash and row count). The mask format is a settings parameter, never spelled in code.

- existing ir: `Op::Elementwise` (`proxima-tensor/src/op.rs:227`) with `IndexMap::Computed` (`proxima-tensor/src/map.rs:164-167`), `ScalarOp::Greater`, `ScalarOp::Select` (`op.rs:77`).
- shared lowering: `render::elementwise` (`omega/src/render/elementwise.rs:27`), gather fetch via `Dialect::gather_fetch` (`omega/src/render/dialect.rs:123`); Msl, Cuda, Wgsl all spell it.
- Rejected: option (b), the XGrammar split (its mask is not a function of state and its patch needs a scatter `Reduce` every GPU emitter refuses).

## 840.1 re-decision, 2026-12-04 (owner may overturn)

840.3b refuted option (a) alone for grammars with unbounded nesting: json states go x4.00 per two depth levels (6286, 25166, 100686 at depths 8, 10, 12; `~/.cache/kvgate/p840-logs/3a/m-json.log`), and llama.cpp accepts any depth (840.md, gate verdict). Working decision, Candidate B, a segmented pushdown:

- The dense automaton is compiled only over the segments between recursive call sites. Recursive return frames live in a caller buffer sized once by `frames_for(max_new_tokens)`.
- The mask index is a pure function of `ViewId = (segment state, top-H window of recursive sites)`, with H the largest pop any vocabulary token makes. It is still one row index and the same single-row device gather as 840.1, with zero allocation per step, and the table no longer depends on depth.
- Parity limits, stated up front: a recursion-ambiguous grammar is refused by name; `FramesExhausted` when no token budget bounds the frames; lazy triggers are refused (as in 840.2).

Evidence that the row count stops growing with depth (MEASURED, arithmetic.gbnf over the flint vocabulary, `grammar_measure`, state cap 1048576):

| depth | states | classes | rows | log |
|---|---|---|---|---|
| 8 | 145 | 45 | 26 | `~/.cache/kvgate/p840-logs/design/refute-arith.log` |
| 12 | 649 | 53 | 42 | `.../design/refute-arith2.log` |
| 16 | 2665 | 56 | 48 | `.../design/refute-arith.log` |
| 20 | 10729 | 57 | 51 | `.../design/refute-arith2.log` |
| 24 | 42985 | 57 | 51 | `.../design/refute-arith.log` |
| 28 | 172009 | 57 | 51 | `.../design/refute-arith2.log` |

Rows hold at 51 from depth 20 to 28 while states grow 16x and classes hold at 57. The literal check the design asked for, rows at depths 48, 56 and 64, was replaced by this 20-to-28 plateau: option (a) cannot reach depth 48 (states grow x4 per four levels, so depth 32 needs about 690k states, DERIVED, and depth 40 about 2.75M, over the cap), and the run asked for died at depth 24 under its 29 minute limit. A plateau over 8 levels is evidence for B's prediction, not proof that rows stay flat at every depth.

Second check, json, MEASURED (`~/.cache/kvgate/p840-logs/design/refute-json14.log`, verbatim): `depth=14 states=402766 classes=393 rows=2046 table_bytes=673759120 elapsed=913.1s`. B was refuted if json rows(14) - rows(12) >= 452 (rows(12) = 1752, `m-json.log`). The increment is 2046 - 1752 = 294, under 452, so B survives. Rows per two levels at depths 6, 8, 10, 12, 14 are 448, 793, 1300, 1752, 2046: increments 345, 507, 452, 294, shrinking after depth 10, while states quadruple (100686 to 402766) and classes hold at 393. Command, for repeating it:
`git wt cargo run --release -p proxima-tokenizer --features gguf --example grammar_measure -- /Users/brianbruggeman/models/llm/flint-gguf/flint-UD-Q4_K_XL.gguf proxima-tokenizer/tests/fixtures/grammars/json.gbnf 1048576 14`
That is one grammar, one more point; json rows are still rising (2046) where arithmetic's are flat (51), so the plateau for json is not shown, only a falling increment. The dense table at depth 14 is already 673759120 bytes (642 MiB, past the `table_budget` default of 268435456), which is the case for B.

Option (a) stays for the bounded grammars (arithmetic needs depth 7, chess 5, list 3, 840.md). No 841 card starts until the owner accepts or overturns this.

## Owner-decision defaults (owner may overturn)

- D1: zero allocation per step is absolute; 840 proves the core, 842 the grammar adds none, 845 removes the incumbent step's own allocations.
- D2: speculative reject truncates, then counts (`proxima-core/src/accept_rule.rs:55-62`).
- D3: mask format is a settings parameter with no default; no number format is added here.

## Design gate

840.3b measures state, class and row counts for json, arithmetic, list and chess over a real GGUF vocabulary; if `StateCap` or `TableBudget` trips at the depth llama.cpp's own output needs, the 840.1 decision is refuted and no 841.* card starts. The bound is the oracle's behaviour, not a number: llama.cpp accepts any stack depth, so a cap (or a `max_depth`) derived from the measurement cannot be the gate's bound, because it is checked against the table it was taken from and cannot fail. A grammar whose automaton size grows with depth (json doubles per level) is refuted by that growth, whatever cap is chosen.

## Cards, in dependency order

- [840](cards/840.md) grammar FSM core and IR (no dependency)
- [843](cards/843.md) speculative reject, 843.0 part (no dependency; 843.2 needs 840, 841, 842)
- [841](cards/841.md) mask seam in the sampler path (needs 840)
- [842](cards/842.md) advance on commit (needs 841)
- [845](cards/845.md) zero-allocation decode step (needs 841, 842, 843)
- [844](cards/844.md) settings, determinism, replay, llama.cpp oracle (844.1 needs 840; the rest need 841, 842)

## Owned elsewhere

Each bullet names its lane; the lines live in `specs/proxnum-775-backend-last/TASKS.md`, "Left behind, now owned".

- omega/src/render/block.rs:1268-1276; omega/src/bind_plan.rs:212-217: `reads_format` probes only Msl, so WGSL or CUDA admission can pass a format the dialect refuses. Owner: TASKS LB-b3 (render formats lane).
- proxima-model-interop/src/generate/decode.rs:440-453: unconstrained `ignore_eos` copies the row per step in `logits_without_suppressed`. Owner: TASKS LB-c3 (interop format lane).
- docs/omega/08-the-ir.md:97,117: cites `bind_plan.rs:212,220` (file has :214,:222) and `elementwise.rs:26` (is :27); `doc_citations` does not hold them. Fixed in `card/p775-left-behind`: the `bind_plan.rs` cites already read :214,:222 and `elementwise.rs` is now :27.
- proxima-model-interop/src/generate/program_cache.rs:83,95; proxima-tensor/src/spec/primitives.rs:943-1007: placed logits buffer and `greedy_argmax` assume binary32. Owner: TASKS LB-c1 (interop format lane).
- proxima-model-interop/src/generate/greedy_device.rs:93: `suppress_ids` floor is `f32::MIN.next_up()`, hand-picked and binary32-only. Owner: TASKS LB-c2 (interop format lane).
- omega/src/wgpu_driver.rs:874-875 against :891: doc comment says "v1 has no gather" but the body calls `push_gather_uniforms`. Fixed in `card/p775-left-behind`: the comment now says the gather fields are appended.
- omega/src/door/stage.rs:17-98; omega/src/door/mod.rs:107-180: `DoorStage` hand-builds the chain `AndThen` (`proxima-primitives/src/pipe/primitives.rs:202-219`) already is. Owner: `card/p775-onnx-format` S5 (TASKS LB-f2).
- omega/src/door/reader.rs:30-71; omega/src/door/writer.rs:13-65: `Reader`, `Writer`, `NoSink` re-spell Pipe. Owner: `card/p775-onnx-format` S5 (TASKS LB-f2).
- omega/src/door/mod.rs:74-81; omega/src/door/stage.rs:192-203: inputs carried as f32 and every tensor wrapped `QuantizedBlock::Float32`, picking the format in code. Owner: `card/p775-onnx-format` F1-F4 then S5 (TASKS LB-f2).
- omega/src/onnx_door/config.rs:31-65,107-185: `DoorConfig` String fields and a spelled default `precision`. Owner: `card/p775-onnx-format` S5 (TASKS LB-f2).
- proxima-tokenizer/src/sized.rs:1-20: hand-typed constants, no build step or sizing TOML (principle 12); same in `proxima-gguf/src/sized.rs`. Owner: the tokenizer half is 840.3b in `card/p840-3a`; the gguf half is TASKS LB-e1.
