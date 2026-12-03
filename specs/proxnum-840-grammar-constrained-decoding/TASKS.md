# PROXNUM-840..845 tasks: grammar-constrained decoding

Spec: `specs/proxnum-840-grammar-constrained-decoding/SPEC.md`. Each code slice is one ticket of 20 minutes or less (a slice that is larger is split into named parts, each its own ticket), lands on its own (worktree -> local main -> origin main), and runs its validation command before it commits. Each code slice names the AC it discharges; the command and the expected count are in the SPEC.md acceptance table, and a count other than the stated one, including 0, is red. The design rows (840.0, 840.1) carry no command and discharge no AC. Real data: grammars vendored from llama.cpp's `grammars/` at the pinned b11671 commit `ba3c05f71`, real JSON schemas, and a real GGUF vocabulary through the tokenizer's `gguf` feature. Mechanics per slice are in `review/todo-seeds/<ticket>.md`.

Order: SPEC.md Dependency order.

## PROXNUM-840 grammar FSM core (R1)
- [x] 840.0 survey (2026-12-03 at `124d5850584`). Design slice, no code, discharges no AC.
- [x] 840.1 design: option (a), a dense token-level automaton (SPEC.md "840.1 decision"). Design slice, no code, discharges no AC.
- [ ] 840.2 IR and GBNF lowering with refusals. Discharges AC-1.
- [ ] 840.3a compile, `row_of`, `step`, `cut`, `rows`, `Limits`. Discharges AC-2.
- [ ] 840.3b measure S, C and R and set the `sized.rs` constants. Needs 840.3a. Discharges AC-3.
- [ ] 840.3c host zero-allocation proof (R2.3). Needs 840.3a. Discharges AC-8.
- [ ] 840.4 JSON schema lowers to the same IR. Needs 840.3a. Discharges AC-4.

## PROXNUM-841 mask seam in the sampler path (R2)
- [ ] 841.1a device op builder, `FloatLayout` floor method, `greedy_argmax` floor and ceiling derived from the logits layout, scalar table. Needs 840.3a, 840.3b. Discharges AC-6a.
- [ ] 841.1b packed leaf encode and bind. Needs 841.1a. Discharges AC-6b.
- [ ] 841.0a append the mask node at site 1 once per (source program hash, R). Needs 840.3a, 841.1a. Discharges AC-5a.
- [ ] 841.0b append site 2, request wiring from settings to bind, and the verify arms' `[rows]` binding from `cut`. Needs 841.0a, 841.1b, 844.1, 840.4. Discharges AC-5b.
- [ ] 841.3 allocation delta over 64 constrained steps against the same 64 unconstrained steps. Needs 842.1. Discharges AC-9.

## PROXNUM-842 advance on commit (R3)
- [ ] 842.1 the decode loop steps the FSM from the committed token only, and binds the per-step row id `row_of(state)` as the row-index input at both sites. Needs 841.0b. Discharges AC-10.

## PROXNUM-843 speculative reject (R4)
- [ ] 843.0 the verify loop counts acceptance with `AcceptRule::accepted_rows`. No predecessor in this card. Discharges AC-11a.
- [ ] 843.2 truncate, then count. Needs 843.0, 841.0b, 842.1. Discharges AC-11b.

## PROXNUM-844 config and proof (R5)
- [ ] 844.1 grammar settings: `Limits`, `GrammarSource` and the mask format in `ServingSettings`. Needs 840.3b. Discharges AC-13.
- [ ] 844.2 virtual-clock determinism. Needs 841.0b, 842.1. Discharges AC-14.
- [ ] 844.3 replay. Needs 841.0b, 842.1. Discharges AC-15.
- [ ] 844.4 llama.cpp GBNF oracle, greedy only, under `scripts/guard-run.sh`. Needs 844.1, 841.0b, 842.1. Discharges AC-12.

## PROXNUM-845 zero-allocation decode step (R2.3, D1)
- [ ] 845.1 remove the decode step's per-step heap allocations so a constrained step allocates 0 (D1, AC-16). Needs 841.0b, 842.1. Discharges AC-16.
