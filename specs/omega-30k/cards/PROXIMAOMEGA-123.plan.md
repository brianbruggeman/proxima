# PROXIMAOMEGA-123 plan

Written 2026-12-21 from gather A and B (~/.cache/proxima-onnx/proximaomega-91/gather/gather-a.md, gather-b.md, HEAD 42a633bac), the coordinator's checks, and plan judges r1-r3 with mapping passes 77-79 (reviews/card-123-plan-r1..r3.judge.json, triage-p77..p79.json; all findings folded in below). Code starts only after card 90 lands (one green series per card, landed before the next; no Mac build while card 90's Mac runs go).

## Decision

OwnerConfig and OwnerConfig::layered stay public, and their tip path is `omega::config::OwnerConfig`. The owner requirement that keeps them is O4, "the reachable API must match surface-tip.txt" (PROXIMAOMEGA-88.card.md:30), applied to surface-tip.txt:31 and :131. The path follows SPEC.md:118. The tip has exactly 3 root `pub use` lines, and every other tip item is reached by its module path under one of the 7 tip `pub mod`s, `config` among them. SPEC.md:182 and O4 cap root re-exports at 3, and card 114 closes lib.rs at those 3 (114:17, :22), so a root `omega::OwnerConfig` would be removed two cards later. Card 91 creates the path: it moves the struct into config.rs as Config's owner section (SPEC.md:107). Card 124's consumer check subtracts `omega::config::` lines (124:17 (c)).

Card 91 owns the move itself because card 91 rewrites config.rs. The move covers the struct into config.rs, deleting owner_config.rs and lib.rs:166-167, and repointing the four `use omega::owner_config::OwnerConfig;` lines plus the three in-crate references (device_owner.rs:27, cuda_driver.rs:7410, the sized.rs:198 comment). Doing it here would also reflow config.rs: AGENTS.md:95 requires `rustfmt` over every changed file. HEAD config.rs is not rustfmt-clean (6 `Diff in` hunks, 1,120 lines reflowed to 1,139, judge r3), and the reflow moves its 77 doc citations (docs/omega, docs/proxima-vs-x; the doc_citations row of the land gate, scripts/feature-target-gate.sh:123). lib.rs (9 hunks) and cuda_driver.rs (2 hunks) have the same problem. Card 91 then rewrites config.rs and repoints the same citations a second time. So this card touches only files whose reflow moves no citation: owner_config.rs (rustfmt-clean) and tests/omega_async_cuda_device.rs (1 import moves; no doc cites it).

This card makes OwnerConfig's public surface equal its two rows now, so cards 91, 114 and 116 meet a consistent surface. surface-tip.txt is at its 200-item cap (SPEC.md:182, acceptance.sh items <= 200 and pub-decls <= 200). Card 114 (e) makes every pub item without a row pub(crate), so the declaration count equals the 200 rows (114:21). Two builders hang off OwnerConfig today with no row:

- The bon builder: `OwnerConfig::builder`, owner_config.rs:39-40, paths-base.txt:718.
- `OwnerConfigLayerBuilder`, with `from_path`, `from_env`, `with_queue_depth`, `with_plan_capacity`, `with_owned_host_bytes` and `build` (owner_config.rs:112-166). `layered` returns it (:98).

Under card 114 the layer builder would become pub(crate) while `layered` stays pub. `private_interfaces` rejects that under the workspace's `warnings = "deny"` (Cargo.toml:86-87, omega/Cargo.toml:556-557), and the layer builder's seven declarations cannot stay pub within the cap. So:

- the fields stay pub, so a caller sets any of them with a struct literal and `..OwnerConfig::default()` (what `builder()` and the `with_*` setters did);
- `layered` becomes `pub fn layered(mut self, path: Option<&Path>) -> conflaguration::Result<Self>`. It starts from `self`, then applies the fields the file at `path` names (`OwnerConfigPartial`, :105-110, kept private), then the set `OMEGA_DEVICE_OWNER_*` vars. That is what `from_path` and `from_env` did, with `self` as the base. Code that should win sets its fields after the call (`OwnerConfig { queue_depth: 8, ..OwnerConfig::default().layered(Some(path))? }`); code the operator may override goes into `self`. Several files chain (`.layered(Some(a))?.layered(Some(b))?`). Two forms the layer builder allowed are dropped. One is env under file. The other is a file without env: `layered` always applies set env vars last. Neither has a caller outside owner_config.rs's own tests (:206, :218; `git grep -nE '\.from_path\(|layered\('` over omega/src, proxima-model-interop, examples and tools finds no other OwnerConfig caller);
- the bon start fn and builder type become `pub(crate)` (`start_fn(vis = "pub(crate)")` and `builder_type(vis = "pub(crate)")` inside the existing `#[builder(...)]`, which bon 3.9.3 (Cargo.lock) accepts, judge r2). That way the in-crate users keep compiling without a change: `Default` (:58-62), the tests and cuda_driver.rs:7483-7489. Card 91 drops bon when the struct moves to config.rs under `std` (bon is a cuda-driver dependency, omega/Cargo.toml:229, :495).

## Facts

- `omega/src/owner_config.rs` (224 lines, rustfmt-clean: `rustfmt --edition 2024 --config skip_children=true --check` prints no `Diff in`). `:16` `use bon::Builder;`, `:39-40` the bon derive and `#[builder(derive(Clone, Debug))]`, `:58-62` `Default` through `OwnerConfig::builder().build()`, `:95-103` `layered`, `:105-110` `OwnerConfigPartial`, `:112-166` the layer builder, tests `:168-224` (`:193` bon builder, `:206`, `:218` layered).
- The acceptance.sh:65 declaration pattern finds 9 lines in owner_config.rs today: OwnerConfig, layered, OwnerConfigLayerBuilder and its 6 methods. The bon derive generates its builder, so no source line matches.
- Outside omega, the only `OwnerConfig::builder` call is proxima-model-interop/tests/omega_async_cuda_device.rs:229-232. `rustfmt --check` of that file shows one hunk: `use proxima_numeric::{DType, NumericPolicy};` moves from :14 into the sorted block at :11. No doc in docs/omega or docs/proxima-vs-x cites owner_config.rs or that test file.
- `specs/omega-30k/surface-tip.txt:31` `OwnerConfig|T|C14|unchanged value type`, `:131` `OwnerConfig::layered|M|C14|owner_config.rs`; 200 rows.
- paths-base.txt keys this card and card 91 rewrite (card 116's rewrite table carries them, 116:11, :22): `:718 s5 OwnerConfig::builder` to a struct literal with `..OwnerConfig::default()` (this card); `:380 s3 OwnerConfig::layered` to `layered(self, path)` (this card); `:208 s1 owner_config::OwnerConfig` to `config::OwnerConfig` (card 91).
- The consumer struct literal adds (OwnerConfig, queue_depth) and (OwnerConfig, owned_host_bytes) to the D16 struct-literal scan. Card 119 maps whatever that scan reports (119:15 (a): rows count equals the scan's lines). Card 91 keeps the three pub fields when it moves the struct.
- O2 running total today: the (y) command prints `11 -11`.

## Steps

1. `omega/src/owner_config.rs`:
   - `#[builder(derive(Clone, Debug))]` (:40) gains `start_fn(vis = "pub(crate)")` and `builder_type(vis = "pub(crate)")`.
   - `layered` becomes the `(mut self, Option<&Path>) -> conflaguration::Result<Self>` form of the Decision. Its body is the old `from_path` merge over `self` (when `path` is `Some`) followed by the old `from_env` merge.
   - `OwnerConfigLayerBuilder` and its impl (:112-166) are deleted.
   - The module doc's builder sentence (:9-12) describes `layered` and struct-literal setting instead.
   - Tests: `:206` calls `OwnerConfig::default().layered(None)`, and `:218` builds `OwnerConfig { queue_depth: 0, ..OwnerConfig::default() }`. One new test lays a temp TOML file (tempfile, a dev-dependency, omega/Cargo.toml:787) and one env var over a base, through `temp_env::with_vars`. It expects file over base, env over file, and base where neither sets the field.
   - Expected net about -23 lines (judge r4's scratch rewrite under rustfmt is 201 lines: rustfmt splits the widened `#[builder(...)]` over 5 lines and the new test is about 25).
2. `proxima-model-interop/tests/omega_async_cuda_device.rs:229-232` becomes `let bounded = OwnerConfig { queue_depth: 1, owned_host_bytes: 4, ..OwnerConfig::default() };` as rustfmt lays it out (5 lines). rustfmt over the file also moves the one import line (fact above). The `use omega::owner_config::OwnerConfig;` line (:9) stays for card 91.
3. `surface-tip.txt:31` becomes `OwnerConfig|T|C14|omega::config::OwnerConfig (card 91 moves it from owner_config.rs); pub fields with Default, Settings and Validate, set by struct literal`, and `:131` becomes `OwnerConfig::layered|M|C14|layered(self, Option<&Path>): self, then file fields, then env (owner_config.rs:98, config.rs after card 91)`. The total stays 200.
4. Card text, corrected at planning (2026-12-21) so the review sees the record the code will meet:
   - card 123 :11-:13, :16 and :21 state the above;
   - card 91 (:11) owns the move: the struct into config.rs at `omega::config::OwnerConfig` with its pub fields and `layered` unchanged, owner_config.rs and lib.rs:166-167 deleted, the four `use omega::owner_config::OwnerConfig;` lines (proxima-model-interop/src/cuda_async.rs:21, :1128, src/cuda_async/owner_failure_tests.rs:6, tests/omega_async_cuda_device.rs:9) repointed, the in-crate `use crate::owner_config::OwnerConfig;` lines (device_owner.rs:27, cuda_driver.rs:7410) and the sized.rs:198 comment naming `crate::config::OwnerConfig`, the bon derive dropped (`Default` from the `default_*` fns, cuda_driver.rs:7483-7489 `recording_config` as a struct literal, `cargo remove -p proxima-omega bon`), and the doc citations its reflow moves repointed;
   - card 91 ac (s) (:28) checks that move: the `owner_config::` grep over omega/src and the consumers (the 4 consumer lines, device_owner.rs:27, cuda_driver.rs:7410, sized.rs:198), `mod owner_config` in lib.rs, `bon` in omega/src and omega/Cargo.toml and `OwnerConfig::builder` in omega/src each exit 1 (7, 1, 3 and 3 lines at base), config.rs holds `pub struct OwnerConfig`, and the land gate's doc_citations row passes;
   - card 120 (:11) says card 91 repoints its four `omega::owner_config` lines;
   - TASKS.md:163, card 123's section 7 row, states this scope and acceptance (owner_config.rs pub-decl count 2, no `OwnerConfig::builder` consumer line, surface-tip.txt count 200).

## Checks at land (each with its count)

- (a) `awk -F'|' '!/^#/{n++} END{print n+0}' specs/omega-30k/surface-tip.txt` prints 200; `sed -n 31p` and `sed -n 131p` of it print exactly the two rows of step 3.
- (b) Each of these holds:
  - The acceptance.sh:65 declaration pattern over owner_config.rs, `git grep -cE '^[[:space:]]*pub (const |async |unsafe )*(fn|struct|enum|trait|type|const|static)[[:space:]]' -- omega/src/owner_config.rs`, prints `omega/src/owner_config.rs:2` (9 today).
  - `git grep -nE 'pub fn layered\((mut )?self, path: Option<&Path>\)' -- omega/src/owner_config.rs` prints 1 line.
  - `git grep -c 'start_fn(vis = "pub(crate)")' -- omega/src/owner_config.rs` and the same for `builder_type(vis = "pub(crate)")` each print `omega/src/owner_config.rs:1`.
  - `git grep -n OwnerConfigLayerBuilder -- omega/src` exits 1 (5 lines today).
  - `git grep -n 'OwnerConfig::builder' -- proxima-model-interop examples tools` exits 1 (1 line today).
- (c) `git grep -c 'omega::config::OwnerConfig' -- specs/omega-30k/cards/PROXIMAOMEGA-91.card.md specs/omega-30k/cards/PROXIMAOMEGA-120.card.md` prints one line per file, each count at least 1. Capability lines are unchanged:
  - Card 89's Mac command (PROXIMAOMEGA-89.card.md:27) prints EXIT=0, and `grep -cxF 'capabilities=24  cells host=mac cpu=5 metal=20 cuda=0 wgpu=8 coreml=1 mlx=1 hip-listed=0 nodevice=0 passed=35 failed=0' specs/omega-30k/cells-mac.txt` prints 1 (89:28).
  - Card 89's Versailles command (89:19, with `,instrument` until card 95) prints EXIT=0, and cells-versailles.txt holds its line with passed=29 failed=0 (or the no-adapter form 89:19 names).
- Tests. owner_config.rs compiles only under cuda-driver (lib.rs:166-167), so its tests run on Versailles. Run each command from the exported tree:
  - `PATH=$HOME/.cargo/bin:$PATH cargo val -p proxima-omega --features cuda-driver --profile gate --lib -E 'test(owner_config::)' --output plain` prints `SUMMARY  passed=4 failed=0`.
  - `PATH=$HOME/.cargo/bin:$PATH cargo val -p proxima-model-interop --features std,cuda --profile gate --test omega_async_cuda_device --output plain` prints `SUMMARY  passed=N failed=0` with N >= 1, the rewritten `cuda_device_over_budget_refuses_before_upload_or_launch` among them.
- Build: the land gate `scripts/feature-target-gate.sh <origin>` builds omega's feature rows (cuda-driver compiles owner_config.rs, device_owner.rs and cuda_driver.rs against it) and proxima-model-interop with `std,cuda`. It prints `ok (N checks run)` with N > 0 and no FAIL row, its doc_citations row included. `rustfmt --edition 2024 --config skip_children=true --check` over the two changed .rs files reports no `Diff in` line after the writer formats them (AGENTS.md:95).
- (x) `git ls-files omega | xargs cat | wc -l` prints the card base minus about 23 (owner_config.rs only). The exact count is written into the card at land.
- (y) `git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}'` prints a-d <= 0. This card outside omega is the consumer's 4 lines becoming 5 plus the moved import (5 removed, 6 added), so -11 becomes -10.
- (z) `git log --format=%B <card base>..HEAD | grep -c '^Epic: PROXIMAOMEGA-88$'` equals `git rev-list --count <card base>..HEAD`.
- The acceptance command (card :21) prints exactly `ok`.
