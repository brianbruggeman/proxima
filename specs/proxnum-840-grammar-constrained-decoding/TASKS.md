# PROXNUM-840..845 tasks: grammar-constrained decoding

Spec: `specs/proxnum-840-grammar-constrained-decoding/SPEC.md`. Each code slice takes 20 minutes or less (a larger slice is split into named parts), lands on its own (worktree -> local main -> origin main), and runs its validation command before it commits. Each code slice names the AC it discharges; the command and the expected count are in the SPEC.md acceptance table only (D5), and a count other than the stated one, including 0, is red. The design rows (840.0, 840.1) carry no command and discharge no AC. Real data: grammars vendored from llama.cpp's `grammars/` at the pinned b11671 commit `ba3c05f71`, real JSON schemas, and a real GGUF vocabulary through the tokenizer's `gguf` feature. Mechanics per slice are in `review/todo-seeds/<ticket>.md`.

Order: SPEC.md Dependency order. Slice ids are labels; that section is the order.

Done design records, not slices (no code, no AC): 840.0 survey (2026-12-03 at `124d5850584`); 840.1 design, option (a), a dense token-level automaton (SPEC.md "840.1 decision").

## PROXNUM-840 grammar FSM core (R1, R2.3a)
- [ ] 840.2 IR and GBNF lowering with refusals. Discharges AC-1.
- [ ] 840.3a compile the IR to the token-level automaton. Discharges AC-2.
- [ ] 840.3b measure state, token-class and mask-row counts for the four vendored grammars over a real GGUF vocabulary and set the `Limits` defaults from them; the design gate of SPEC.md's Refutation condition (3 passed), not an AC. Needs 840.3a; gates every 841.* slice.
- [ ] 840.3c host zero-allocation proof (R2.3a). Discharges AC-8.
- [ ] 840.4 JSON schema lowers to the same IR. Discharges AC-4.

## PROXNUM-841 mask seam in the sampler path (R2.1, R2.2, R2.4)
- [ ] 841.1a the device mask chain over a scalar table. Discharges AC-6a and AC-6c.
- [ ] 841.1b packed leaf encode and bind. Discharges AC-6b.
- [ ] 841.0a append the 840.1 mask chain at site 1 once per (source program hash, mask-table row count). Discharges AC-5a.
- [ ] 841.0b append site 2 and request wiring from settings to bind. Discharges AC-5b.

## PROXNUM-842 advance on commit (R3, R2.3b)
- [ ] 842.1 the decode loop steps the FSM from the committed token only, and binds the per-step row id `row_of(state)` as the row-index input at both sites. Discharges AC-10 and AC-9 (constrained against unconstrained allocation delta).

## PROXNUM-843 speculative reject (R4.1, R4.2)
- [ ] 843.0 the verify loop counts acceptance with `AcceptRule::accepted_rows`. Discharges AC-11a.
- [ ] 843.2 truncate, then count. Discharges AC-11b.

## PROXNUM-844 config and proof (R5)
- [ ] 844.1 grammar settings: `Limits`, `GrammarSource` and the mask format in `ServingSettings`. Discharges AC-13.
- [ ] 844.2 virtual-clock determinism. Discharges AC-14.
- [ ] 844.3 replay. Discharges AC-15.
- [ ] 844.4 llama.cpp GBNF oracle, greedy only, under `scripts/guard-run.sh`. Discharges AC-12.

## PROXNUM-845 zero-allocation decode step (R2.3c, D1)
- [ ] 845.1 remove the decode step's per-step heap allocations so a constrained step allocates 0 (D1, AC-16). Discharges AC-16.
