---
slotid: pending
crumb: ragd.tickets.proximaomega.123
id: PROXIMAOMEGA-123
kind: task
title: surface-tip.txt is kept equal to the surface the fold cards leave public, OwnerConfig included
goal: PROXIMAOMEGA-88 O4 (reachable API matches surface-tip.txt)
criteria: O4
requires: PROXIMAOMEGA-89
artifacts:
  - surface-tip.txt:31 OwnerConfig and :131 OwnerConfig::layered: kept as public items (O4, PROXIMAOMEGA-88.card.md:30) whose tip path is omega::config::OwnerConfig, under the tip `pub mod config` (SPEC.md:118: 3 root `pub use` lines, every other item by module path); card 91 creates that path when it moves the struct into config.rs as Config's owner section (SPEC.md:107) and repoints the consumers, and cards 114 and 124 keep it; this card makes owner_config.rs's public surface equal those two rows now (surface-tip.txt at its 200 cap, card 114 (e)): OwnerConfigLayerBuilder (:112-166) is deleted, layered becomes `layered(self, Option<&Path>) -> conflaguration::Result<Self>` (self, then file fields, then env; dropped: env under file and a file without env, no caller outside owner_config.rs's tests), the bon start fn and builder type (owner_config.rs:39-40, OwnerConfig::builder, paths-base.txt:718) become pub(crate), and fields are set by struct literal with `..OwnerConfig::default()`; row :31 becomes `OwnerConfig|T|C14|omega::config::OwnerConfig (card 91 moves it from owner_config.rs); pub fields with Default, Settings and Validate, set by struct literal` and :131 `OwnerConfig::layered|M|C14|layered(self, Option<&Path>): self, then file fields, then env (owner_config.rs:98, config.rs after card 91)`, the file total held at 200
  - the one consumer builder call, proxima-model-interop/tests/omega_async_cuda_device.rs:229-232 `OwnerConfig::builder()...build()`, becomes `OwnerConfig { queue_depth: 1, owned_host_bytes: 4, ..OwnerConfig::default() }` (5 lines); the four `use omega::owner_config::OwnerConfig;` lines (cuda_async.rs:21, :1128, owner_failure_tests.rs:6, omega_async_cuda_device.rs:9) keep their path until card 91 moves the struct
  - owner_config.rs (224 lines at base, about 201 after this card) is deleted by card 91 only after this card names the target path
ac:
  - (a) awk -F'|' '!/^#/{n++} END{print n+0}' specs/omega-30k/surface-tip.txt prints 200 after the edit.
  - (b) owner_config.rs's public surface is rows :31 and :131: the acceptance.sh:65 declaration pattern over omega/src/owner_config.rs prints omega/src/owner_config.rs:2 (OwnerConfig, layered; 9 at base); git grep -nE 'pub fn layered\((mut )?self, path: Option<&Path>\)' -- omega/src/owner_config.rs prints 1 line; the bon attribute carries start_fn(vis = "pub(crate)") and builder_type(vis = "pub(crate)"); git grep -n OwnerConfigLayerBuilder -- omega/src exits 1 (5 lines at base); git grep -n 'OwnerConfig::builder' -- proxima-model-interop examples tools exits 1 (1 line at base) (the whole-file two-way check is card 116's, since rows such as Device::* resolve only after later cards).
  - (c) cards 91 and 120 name the same target path for OwnerConfig and OwnerConfig::layered; capability lines unchanged (Versailles with `,instrument` until card 95, TASKS.md:50).
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: git grep -n 'OwnerConfig::builder' -- proxima-model-interop examples tools; [ $? -eq 1 ] && { git grep -q OwnerConfigLayerBuilder -- omega/src; [ $? -eq 1 ]; } && git grep -qE 'pub fn layered\((mut )?self, path: Option<&Path>\)' -- omega/src/owner_config.rs && git grep -q 'start_fn(vis = "pub(crate)")' -- omega/src/owner_config.rs && git grep -q 'builder_type(vis = "pub(crate)")' -- omega/src/owner_config.rs && [ "$(git grep -cE '^[[:space:]]*pub (const |async |unsafe )*(fn|struct|enum|trait|type|const|static)[[:space:]]' -- omega/src/owner_config.rs)" = omega/src/owner_config.rs:2 ] && [ "$(awk -F'|' '!/^#/{n++} END{print n+0}' specs/omega-30k/surface-tip.txt)" -eq 200 ] && [ "$(sed -n 31p specs/omega-30k/surface-tip.txt)" = 'OwnerConfig|T|C14|omega::config::OwnerConfig (card 91 moves it from owner_config.rs); pub fields with Default, Settings and Validate, set by struct literal' ] && [ "$(sed -n 131p specs/omega-30k/surface-tip.txt)" = 'OwnerConfig::layered|M|C14|layered(self, Option<&Path>): self, then file fields, then env (owner_config.rs:98, config.rs after card 91)' ] && echo ok
expected_count: exactly ok
existing ir: omega/src/lib.rs:90-236 root re-exports; omega/src/device_owner.rs:451-461 RegisterRequest
shared lowering: none touched
unknown: understood
why_right: risk medium; card 91 deletes owner_config.rs and nothing owned the matching surface-tip.txt edit, so card 116's two-way check would fail with nobody owning the fix
epic: PROXIMAOMEGA-88
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (shared epic worktree)
stage: todo
status: open
area_expert: omega-ir-expert
postmortem_expert: postmortem
size: xsmall
risk: med
bound_minutes: 20
worker_tier: sonnet
base: the sha of the previous card landed on main; its omega/ line count is written here before dispatch
---
Added by the PROXIMAOMEGA-88 triage pass 2 (ids continue sequentially after 121; not a TASKS.md slice). Trailer on every commit: Epic: PROXIMAOMEGA-88.

**Gap closed.** O4 ownership of surface-tip.txt sync. Cards 89 and 96 only verify the file; this card is the sole editor besides card 118 (TrainConfig). Rows: C14, C15. Perf: none.
