# Card 102 review r1, 2026-12-22

Reviewer: omega-ir-expert (opus), read-only, on the uncommitted diff over e82ab86a7.
Code: NO, 10 insufficient (5 block), 1 unnecessary. Planning record: NO, 5 insufficient, 1 unnecessary, none block.
No kernel text, op, lowering, public item or non-test behaviour changed.

| finding | outcome |
|---|---|
| A1 lib.rs:138,140 narrowed cfg gives 11 clippy errors under cuda-driver and wgpu-backend | writer 2 |
| A2 tests/capability.rs:588 clippy error under cuda-driver, from c04a4896e5 | writer 2 |
| A3 criterion (c) limit assumed S3-S13 landed first | card 102 (c) re-sized to 2,993 |
| A4 criterion (x) line count, same cause | card 102 Lines re-sized to 279,144 |
| A5 criterion (w), 33 cites in 18 files | dated records exempted in card 102 (w) |
| A6 msl/tests.rs has no ledger row | writer 2 |
| A7 08-the-ir.md:134 says a deleted test pins a refusal | writer 2 |
| A8 invariants.jsonl:52 and DESIGN.md:109 cite old lines of msl/tests.rs | writer 2 |
| A9 three omega comments name removed things | writer 2 |
| A10 record_scaled_e3m2_fixtures.rs writes two fixtures no test reads | stays until card 112 (S24, examples) and card 111 (S23, fixtures) delete both sides |
| A-unnecessary capability.rs:1070 needless_update expect | kept: default clippy fails without it |
| B1, B2 card 91 doc and build-constant lists incomplete | card 91 corrected |
| B3 card 98 Lines not re-sized | card 98 set to 276,811 |
| B4 surface-tip.txt:131 cites a signature card 123 has yet to write | row lands in card 123's commit, with that signature |
| B5 card 102 contradicts itself on callers and deleted lines | card 102 (a), artifacts and Lines corrected |
| B-unnecessary card 91 drops 14 unread config fields with no criterion | criterion (b2) added; asked for by the owner's first message (reduce apis) |

## Checks that no longer exist after this card

The C10, C11, C12 and C18 cells each run one 8-element Add, so nothing now checks:
- Metal kernel text for attention, elementwise, reduce and leaf ops, or the cache-key matrix
- when a 32-bit index falls back to 64-bit
- GPU encode against the host codec
- the refusals ReduceScheduleNotLowered, AttentionSplitsExceedSimdWidth, AxisNotInOutputAxes and EmptyScan

The value parity files under omega/tests still run until card 109. Cards 94 and 97 (k), 103 and 104 (e) carry a guard:
the deleted tests are restored uncommitted from 86351f7bc and compared before and after each rewrite.
