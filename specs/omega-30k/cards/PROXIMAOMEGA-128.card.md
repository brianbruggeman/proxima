---
slotid: pending
crumb: ragd.tickets.proximaomega.128
id: PROXIMAOMEGA-128
kind: task
title: train and sized are cut to the listed surface, training_api.rs is rewritten to match, and the 6 kept sized constants get a source that outlives build.rs
goal: PROXIMAOMEGA-88 O4 (reachable API matches surface-tip.txt, code-to-list direction for pub mod train and pub mod sized)
criteria: O4
requires: PROXIMAOMEGA-89, PROXIMAOMEGA-91, PROXIMAOMEGA-110, PROXIMAOMEGA-118
artifacts:
  - omega/src/train.rs:75-519: 25 pub declarations (TrainConfigBuilder and its 6 methods, TrainError, TrainConfig::{from_env,from_file,from_file_then_env,builder}, TrainingProgram::plan, TrainingStep::{step,state,state_value}, adam_first_moment_name, adam_second_moment_name, STEP_INPUT, LLAMA_FINETUNE_CONFIG, the AdamConfig and AdamwConfig re-export) cut to the 5 listed at surface-tip.txt:33,54-56,166 (as card 118 leaves them); each other item becomes pub(crate) or private, or is deleted with its only caller
  - omega/src/sized.rs: the 79 pub consts that build.rs generates (sized.rs:106 include!; build.rs:239-259, 446-920) plus SIMD_WIDTH (sized.rs:125) cut to the 6 listed at surface-tip.txt:167-172 (DENSE_TILED_MIN_TOKENS, KV_WINDOW_COMPACTION_GRANULE_ROWS, LOAD_TIME_FIT_ARENA_ALLOWANCE_BYTES, LOAD_TIME_FIT_ARENA_BYTES_PER_PREFILL_ROW, LOAD_TIME_FIT_OS_HEADROOM_BYTES, TILED_GEMM_MIN_TOKENS); the other 73 become pub(crate) or are deleted
  - the 6 kept constants get their values as plain literals in sized.rs (no include!, no generator), or as Config defaults when the value differs by target; specs/omega-30k/sized-consts.tsv (new): 6 rows (name, value per target at base from omega-runtime.toml, new source, consumer file:line)
  - omega/tests/training_api.rs (671 lines, kept by card 110) rewritten to call only listed items; the 11 unlisted calls go through TrainingProgram, TrainingStep and Config.train (card 118) or are dropped with the cell id that covers them
  - scripts/omega-train-gate.sh:78-82: the Metal-test comment and Darwin branch go; expected_api is the test count the rewrite leaves, recorded here at land (lines only removed or changed, O2 <= 0)
  - specs/omega-30k/surface-tip.txt: unchanged unless a listed item is renamed by card 118, and the total stays 200
ac:
  - (a) the reachable public items of omega::train and omega::sized (cargo doc is not run here; the worker lists pub fn, pub const, pub struct, pub enum and pub use lines of omega/src/train.rs and omega/src/sized.rs with git grep -nE '^[[:space:]]*pub ' ) are exactly the 11 rows of surface-tip.txt that name a train or sized item, selected by row and name and not by the fourth field (which holds a file name only for 9 of them): awk -F'|' '!/^#/ && ($3 == "C20" || $1 ~ /^sized::/) {print $1}' surface-tip.txt, which yields TrainConfig (surface-tip.txt:33, fourth field "unchanged value type", defined at omega/src/train.rs:168), TrainSchedule, TrainingProgram, TrainingStep, build_optimizer_step (surface-tip.txt:166, fourth field "free fn ...", defined at omega/src/train.rs:519) and the 6 sized:: constants (:167-172); the sized rows are compared by the name after "sized::" and the train rows by name, no more and no fewer; the diff of the two lists is empty and is written to specs/omega-30k/train-sized-surface.txt.
  - (b) git grep -nE 'include!\(.*omega_sized' -- omega exits 1; sized-consts.tsv has 6 rows and none with an empty source column; a grep for each of the 6 names in omega/src and the consumers finds the same file:line as the tsv.
  - (c) awk -F'|' '!/^#/{n++} END{print n+0}' specs/omega-30k/surface-tip.txt prints 200.
  - (d) the capability line and the training_api tests pass as in card 110 (checked by that card's acceptance command, rerun here after the rewrite); O5 sizing values unchanged: each of the 6 constants equals its base value on the host, shown in sized-consts.tsv.
  - (e) SPEC.md:160 "never a cfg-gated test function, so O4 holds with no backend name in `omega/tests`" and D9 (SPEC.md:268) "no per-backend test names exist": after the rewrite (1) git grep -nE "fn [a-z0-9_]*(metal|cuda|wgpu|hip)" -- omega/tests exits 1 (base hits :193, :405); (2) the O4 pattern A of acceptance.sh:46 (the same alternation, run with git grep -nE on omega/tests/training_api.rs) prints exactly one line, the feature header `#![cfg(all(feature = "train", feature = "cpu"))]` (:11), which card 121 ac (c) cuts to the tier gates (base hits :3, :11, :192, :403). Route: metal_config (:192-207) and the cfg-gated Metal test (:403-443) are deleted, not moved: the file's own doc says its Metal arm checks "the same contract `training_step_parity.rs` proves at the plan/execute level" (:5-6), and card 89's c20_training_step cell runs that program on the metal label against the CPU evaluator, so the coverage stays in cells() with no new row, cell or call into capability.rs (the capability line stays as (d) requires); the module doc (:1-6) then names no Engine variant and no Metal arm; scripts/omega-train-gate.sh loses its Darwin branch (:78-82) and expected_api equals grep -c '#\[test\]' omega/tests/training_api.rs, and bash scripts/omega-train-gate.sh passes its [3/6] step on the Mac.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git grep -nE 'include!\(.*omega_sized' -- omega; [ $? -eq 1 ] && [ "$(awk 'END{print NR}' specs/omega-30k/sized-consts.tsv)" -eq 6 ] && [ ! -s specs/omega-30k/train-sized-surface.txt ] && echo ok
expected_count: exactly ok (the surface diff file exists and is empty)
existing ir: omega/src/train.rs:75-519, omega/src/sized.rs:106,125, omega/build.rs:239-259,446-920, omega/tests/training_api.rs
shared lowering: none touched
unknown: understood
why_right: risk medium; without it card 115 cuts build.rs to 150 lines and the 6 listed sized constants lose their source, and train and sized keep 20 and 74 unlisted pub items that O4 counts as reachable and unlisted
epic: PROXIMAOMEGA-88
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (shared epic worktree)
stage: todo
status: open
area_expert: omega-ir-expert
postmortem_expert: postmortem
size: medium
risk: med
bound_minutes: 20
worker_tier: sonnet
base: the sha of the previous card landed on main; its omega/ line count is written here before dispatch
---
Added by the PROXIMAOMEGA-88 triage pass 4 (replaces the dropped scripts-and-workflows card 128, whose edits moved into cards 110, 113, 115 and 117; ids stay sequential 89-128; not a TASKS.md slice). Trailer on every commit: Epic: PROXIMAOMEGA-88. Source revision: SPEC.md rev 8 (blob 7d2fec9d1152ff10452119fc75faa87a979a92b8), which governs and is frozen (ruling R13); this card cites no decision absent from it.

**Gap closed.** O4 code-to-list direction for the two public modules no fold card rewrites, train (C20) and sized (C15). Card 118 folds TrainConfig only; card 115 deletes build.rs without naming a source for the 6 kept constants; card 123 checks only list-to-code. Rows: C15, C20. Perf: none (constants keep their values).

## Lines
- removed: 0 (the slice's own count replaces it; measured at land)
- added: 0 (estimate)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
