---
slotid: pending
crumb: ragd.tickets.proximaomega.114
id: PROXIMAOMEGA-114
kind: task
title: cutover makes the old paths private, uses neutral names, and closes lib.rs at 3 re-exports and 7 modules
goal: PROXIMAOMEGA-88 O4 (pattern A 0, <= 3 root re-exports, <= 8 public modules)
criteria: O4, O2, O5
requires: PROXIMAOMEGA-113, PROXIMAOMEGA-117, PROXIMAOMEGA-118, PROXIMAOMEGA-120, PROXIMAOMEGA-121, PROXIMAOMEGA-122, PROXIMAOMEGA-123, PROXIMAOMEGA-124, PROXIMAOMEGA-130 (the llama readiness wait its O5 runs use on both hosts)
artifacts:
  - omega/src/lib.rs: 7 pub mod (capability, config, device, error, plan, sized, train) and 3 pub use (241 to 121 lines, pattern A 43 to 0)
  - neutral names Snapshot, StageTotals, ResidencyGuard (use lines only)
  - every non-surface pub fn/struct/enum/trait/type/const/static in omega/src (outside ffi) narrowed to pub(crate), so the acceptance.sh:65 pub-decls count is <= 200 (O4, SPEC.md:184)
  - specs/omega-30k/O5-tip.tsv (new): 48 rows from the final Mac and Versailles scoreboard loop of SPEC section 6, run with card 90's departures from SPEC.md:196, :199, :200, :210, :211 and :214 (PROXIMAOMEGA-90.card.md, its run-directory artifact and ac (c): sha set literally on both hosts to the short sha of the tip binaries under test, read once with git rev-parse --short HEAD on the Mac, the Mac llama is host-facts.txt mac-llama-server, the Versailles llama is host-facts llama-server with --llama-commit f1ea20621, run directories outside the repo, guard-run.sh 1700 inside timeout -k 30s 30m, Versailles PATH with /usr/bin/core_perl, a killed command's llama-server stopped before the next) and the per-model command split that PROXIMAOMEGA-90.land.md records; each run directory is reduced to the O5-base.tsv columns (prefill_ms, decode_ms_per_token) by specs/omega-30k/O5-reduce.sh (card 90); an interim copy written by this card; card 115 rewrites the final O5-tip.tsv after the last code-changing slice (acceptance.sh:70-72 reads it)
  - specs/omega-30k/O5-base.tsv (rewritten only for slowed keys): the row of each one-run base repeat at 86351f7bc replaces that key's row; the file keeps 48 rows (SPEC.md:225)
ac:
  - (a) git grep -hE '^pub use ' -- omega/src/lib.rs | wc -l prints 3 and git grep -c '^pub mod ' -- omega/src/lib.rs prints omega/src/lib.rs:7.
  - (b) O2: the (y) trailer sum prints n >= 1 and a-d <= 0; the land record also prints the owner's form (SPEC.md:157, acceptance.sh:25), which counts the 11 commits without the trailer (TASKS.md:188) unless the owner changes it.
  - (c) the five O6 cargo check lines of SPEC section 6 (proxima-cli, proxima-vm, proxima --examples --features metal, candle-arm benches, torch-arm benches) print 5 Finished in total.
  - (d) O5 final: Mac 24 and Versailles 24 re-measured into O5-tip.tsv with card 90's departures from SPEC.md:196, :199, :200, :210, :211 and :214 and its per-model command split (the O5-tip.tsv artifact above); sh specs/omega-30k/O5-compare.sh specs/omega-30k/O5-base.tsv specs/omega-30k/O5-tip.tsv prints O5 ok. Repeat rule (SPEC.md:225): for a slowdown within 5% of base the repeat is exactly one base run at 86351f7bc (the card 90 binaries, rebuilt from that sha if reaped) and one tip run, alternating, on the same host, one model load at a time under scripts/guard-run.sh (Mac model loads serialized); the O5-reduce.sh row of each repeat run replaces that key's row in O5-base.tsv and O5-tip.tsv, and each file keeps 48 rows, one per key; the first-run rows are logged in the card at land; acceptance.sh:70-72 then reads the replaced rows and O5-compare.sh is applied to them, and missing evidence blocks acceptance until remeasured.
  - (e) O4 pub-decls: the acceptance.sh:65 grep (git grep -hE '^[[:space:]]*pub (const |async |unsafe )*(fn|struct|enum|trait|type|const|static)[[:space:]]' -- 'omega/src/*.rs' ':!omega/src/ffi' | wc -l) prints <= 200 (base 1,124, SPEC.md:184); every item not in surface-tip.txt, including pub items inside private modules (leaf/, render, lower), is made pub(crate) by this card, so the count equals the 200 surface items.
  - (f) module shape (SPEC.md:118): 7 pub mod capability, config, device, error, plan, sized, train; 3 pub use config::Config, device::Device, plan::{Lowered, Plan, Rendered, Request, RunIn}; private modules lower, identity, render, leaf, ffi (git grep -nE "^pub mod (lower|identity|render|leaf|ffi)" -- omega/src/lib.rs exits 1). Every other tip item (Counters, Snapshot, Command, PlanRegistry, the Attention* enums, sized::*) is reached by its module path (SPEC.md:118). The acceptance.sh:46 pattern A grep over omega/*.rs prints 0 (the 43 lib.rs lines of 114:11 are the last; cards 117 and 121 cleared the rest).
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git grep -hE '^pub use ' -- omega/src/lib.rs | wc -l
expected_count: 1 line, exactly 3 (and the pub mod count line omega/src/lib.rs:7; and the ac (e) pub-decls grep prints a number <= 200)
existing ir: omega/src/lib.rs
shared lowering: none
unknown: understood
why_right: risk high because the call path through Device is final; the final O5 pass gates it
epic: PROXIMAOMEGA-88
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (shared epic worktree)
stage: todo
status: open
area_expert: omega-ir-expert
postmortem_expert: postmortem
size: xsmall
risk: high
bound_minutes: 20
worker_tier: sonnet
base: the sha of the previous card landed on main; its omega/ line count is written here before dispatch
---
Cards 117-121 must land before this card; 120 rewrites the consumer lines this card leaves at 0, 121 drives pattern C and cfg!/cfg_attr to 0. Slice S26 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 120 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 0 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
- omega/ lines after this slice: 31,066 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 0

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S26 cutover.** Owns the O4 pub-decls count (acceptance.sh:65, <= 200): every non-surface `pub` item becomes `pub(crate)`. Old public paths go private: 7 `pub mod` (`capability, config, device, error, plan, sized, train`), 3 `pub use` in `lib.rs` (241 to 121; pattern A -43, 0), neutral names `Snapshot`, `StageTotals`, `ResidencyGuard` (use lines only; consumer call sites were rewritten by the fold slices). Validate: O2 over the epic's own commits (TASKS.md:188), `git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}'`, expects `n >= 1` and `a-d <= 0`, with the owner's form (SPEC.md:157) printed beside it; the five O6 `cargo check` lines print 5 `Finished`.
