# body review ledger, PROXNUM-840..844 (SPEC.md, TASKS.md)

Round 1. Review count per unit: SPEC.md 1, TASKS.md 1. Object is a document: no code changed, so no cargo check; checks below are greps over the edited files.

## applied (defect-in-scope and claim-error)
- AC table missing (R discharged 0 of 5): added `## Acceptance criteria`, AC-1..AC-15, each naming its R, command and count. Owner bullets 1-5 covered by R1, R2.1-2.4, R3, R4, R5.1-5.4.
- TASKS validations bare, no counts or AC ids: every slice now names its AC and the count; 841.2 baseline replaced by an added-case count; 843.2 and 840.0/840.1 marked design/no-AC explicitly.
- Missing `## Problem`, `## Refutation condition`, `## Out of scope`, `## Context`: added, out of scope non-empty.
- 843.2 formula contradicting SPEC (3 rows, identical): rewritten truncate-then-count with a cut < min_run case (accept_rule.rs:61-62 re-read).
- O(1) unproven: added 841.4 and AC-7 (equal op count and hash across two grammars).
- Independent oracle for 840.4 and incumbent output through `step`: AC-4 (`jsonschema` crate, 150 outputs) and AC-12 (0 rejected).
- 844.2/844.3 counts: 48 tokens, 48 rows, clock-installed assertion; recorded boundary named (request -> token-id stream); virtual-clock dev-dependency prerequisite added.
- R1 parenthetical (regex, choice lists): deleted, moved to out of scope.
- R2 and R5 split into R2.1-2.4 and R5.1-5.4.
- 841.1 text: gather -> Greater(0) -> Select over `[R, V]`, row id not state id (SPEC:55, TASKS:14, TASKS:23 aligned).
- Seam on every backend: added 841.0 and AC-5; masked node replaces `active_logits_root` incl. placement at decode.rs:4579; host-fallback row equals device row; existing-ir line re-pointed to decode.rs:4200-4207.
- 841.1 validation rows: std, std,metal, std,metal,metal-output-placement, std,cuda, std,vulkan (Cargo.toml:173,191,266 re-read); doc_citations row added.
- 840.2/compile reorder: 840.2 = IR + GBNF + refusals, 840.3 = compile/step/tables, 840.4 = JSON schema; dependency order updated.
- 840.5 under-specified: folded into split 840.3 (a, b, c) with S/C/R, Q1_0 round trip, vocab rules, TableBudget.
- Host zero-alloc proof ownerless: 840.3c, AC-8.
- Refusals unowned: assigned per slice (840.2, 840.3, 840.4).
- 844.1: moved before compile; format required, no default; Limits fields and parity fixture listed; extends `ServingSettings` (no new struct).
- Constraint "Pipe first" vs "No Pipe impl": SPEC constraint now cites P11 sans-IO; decision cites P11.
- `mask_row`/`MaskRow`/`allows`: dropped, replaced by `row_of`.
- 843.0 added (verify loop adopts `accepted_rows`); interop speculative seam row re-pointed to decode.rs:5821-5861,3191.
- `speculative_accept_sampled` clause: deleted; sampled gap assigned to 844.4, parity greedy-only.
- JSON-schema oracle route and stale pin clause: removed.
- 842.2 EOG masking: moved into 840.3a.
- Dependency order: oracle parity needs R1+R2+R3; config before compile.
- 841.2 ordering and source of the one-row table format; ignore_eos tests on sampled and speculative paths (AC-9).
- Row-index dtype: from the program's `ids` leaf, read at append time.
- SPEC:42 citation 59-98 -> 59-101.
- WGSL packed-offset fix: doc update and doc_citations in 841.1.

## rejected
- "841.2 unnecessary, remove": wrong. `logits_without_suppressed` copies the row per step (`decode.rs:440-453`, `to_vec`), and it is the only ignore_eos on the host sites; a constrained step with `ignore_eos` therefore allocates per step, which owner bullet 2 ("zero alloc per step") forbids. 841.2 is kept, reordered after 841.0 and 844.1 per the other 841.2 rows.

## outside-diff
- `reads_format` Msl-only admission probe: recorded in review/outside.md.

## checks
- no cargo run: document-only change.
