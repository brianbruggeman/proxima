---
slotid: pending
crumb: ragd.tickets.proximaomega.96
id: PROXIMAOMEGA-96
kind: task
title: the device owner stays as the registry composition and the surface lands at exactly 200 items
goal: PROXIMAOMEGA-88 O4 (public surface <= 200 items)
criteria: O4, O3
requires: PROXIMAOMEGA-92, PROXIMAOMEGA-95
artifacts:
  - surface-tip.txt: verify-only; the 17 C14 items are present at :182-198 and Device::release_names (names or byte ranges) at :76, file total 200 (63 T, 120 M, 10 F, 7 K: awk -F"|" "!/^#/{k[$2]++} END{for(x in k) print x, k[x]}" surface-tip.txt), including the four capability items Capability, Outcome, CAPABILITIES, cells at :199-202; no row is appended or removed
  - device_owner.rs:868 DeviceHandle::release_ranges (pub, base) is folded into the one release_names path and deleted
  - device_owner.rs:126,148,211 PlanRegistry::{begin_job, resolve_job_mut} and execute_registered_plan stay (D3c)
  - 167 lines deleted from the 1,083-line owner code: the test module device_owner.rs:922-1083 (162, moved into the C14 cell) and release_ranges :868-871 plus a blank line; 916 remain
  - README Revision 8 disposition 1 (reviews/README.md:7): the seven Command:: variants Register, Step, Retire, Snapshot, ReleaseNames, ReleaseRanges, Shutdown map to C14 (scan.sh:75, paths-base.txt:672-680)
ac:
  - (a) git grep -c "pub async fn release_ranges" -- omega/src/device_owner.rs exits 1 with no output (base: device_owner.rs:868) and wc -l < omega/src/device_owner.rs prints at most 920 (1,083 - 167 = 916); the acceptance_command prints ok.
  - (a2) awk -F"|" "!/^#/{n++} END{print n+0}" specs/omega-30k/surface-tip.txt still prints 200 (verify, unchanged by this card).
  - (b) git grep -nE release_resident_ranges -- proxima-model-interop examples tools exits 1 with no output (the base-name consumers at generate/mod.rs:116, load_model.rs:1230 and cuda_async.rs:905 are rewritten by card 95, rew 147).
  - (c) the C14 cell asserts no step runs after a failed step; capability lines unchanged on both hosts. (c2) C14 (SPEC.md:69): the C14 cell runs on Metal and CUDA.
  - (d) O5: Versailles core12 re-measured (CUDA owner loop).
  - (e) C14 mapping (reviews/README.md:7, :44): sh specs/omega-30k/scan.sh "$TMPDIR/paths-s1.txt" 2>&1 >/dev/null | tail -1 prints UNMAPPED=0, the tally prints C14 75 and C11 29 (card 89:20; reviews/README.md:7), and grep -cE "Command::(Register|Step|Retire|Snapshot|ReleaseNames|ReleaseRanges|Shutdown)[[:space:]]C14$" "$TMPDIR/paths-s1.txt" prints 7 (base paths-base.txt:672-680). (e2) reviews/README.md:44: Command::new stays excluded: grep -cE "Command::new[[:space:]]NOT-OMEGA$" specs/omega-30k/paths-base.txt prints 1 (paths-base.txt:670) and the tip scan keeps it NOT-OMEGA. (e3) D10 (SPEC.md:269): Command is a tip item: grep -c "^Command|T|C14|" specs/omega-30k/surface-tip.txt prints 1 (surface-tip.txt:181) and git grep -cE "pub enum Command" -- omega/src/device_owner.rs prints at least 1.
  - (f) C14 device-owner (SPEC.md:69): Omega retains the protocol, completions, DeviceHandle and PlanRegistry; the consumer supplies the handler (D7): git grep -cE "completions|DeviceHandle|PlanRegistry" -- omega/src/device_owner.rs prints at least 3 and the handler stays a consumer closure (cuda_async.rs:336). README R7 item "S8 retains the owner API" (reviews/README.md:14): the 17 C14 items and the owner API stay at surface-tip.txt:182-198.
  - (g) D7 (SPEC.md:266): the CUDA owner stays on `ProximaBackgroundPool::with_threads(1)` (cuda_async.rs:824) and after a failed step `owner_job_gate` and `owner_byte_budget.gate` plus command admission close (cuda_async.rs:930-940); the C14 cell asserts it. (g2) D7 (SPEC.md:266): the C14 cell asserts every command gets exactly one reply or Stopped, and a retired lease is Stale.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: [ "$(git grep -c 'pub async fn release_ranges' -- omega/src/device_owner.rs | wc -l)" -eq 0 ] && [ "$(wc -l < omega/src/device_owner.rs)" -le 920 ] && echo ok
expected_count: 1 line, exactly ok
existing ir: cuda_async.rs:206,334,824,930-940,936; device_owner.rs:126,148,211
shared lowering: none
unknown: understood
why_right: risk high because it is the CUDA serving loop; the 17 items stay in omega as C14 data because moving them to the consumer is a relocation O2 forbids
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
Slice S8 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 167 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 0 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
- omega/ lines after this slice: 292,338 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 3,156 outside the capability.rs pair (card 121 removes its gates)

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S8 owner.** `device_owner` stays the C14 composition. Owns: D7 (alone) and D3c (registry job api `PlanRegistry::{begin_job, resolve_job_mut}`, `execute_registered_plan`, `device_owner.rs:126,148,211`), and r7 #4. r7 #4 decision recorded: these 17 items stay in omega as C14 data (moving them to the consumer is a relocation O2 forbids) and are listed in `surface-tip.txt`: `DeviceHandle`, `DeviceHandle::{key,new,register,release_names,retire,shutdown,snapshot,step}` (9), `Completion`, `Completion::{new,wait}` (3), `run_owner`, `OwnerFlow` (enum variants are not items, `device_owner.rs:263`), `PlanJobLease`, `CompletionSender`, `CompletionSender::complete` (`cuda_async.rs:206,936`). `Completion::new` stays (`cuda_async.rs:334` builds it). Removal that brings the surface to the bound: fold the base `DeviceHandle::release_ranges` (`device_owner.rs:868`) into the one `release_names` (`surface-tip.txt:76`); shown consumer-free by `git grep -nw release_ranges -- proxima-model-interop examples tools` printing 0 lines at base. Count: `surface-tip.txt` already holds 200 (17 C14 items at :182-198); this card verifies it and changes no row. D7 behaviour to keep: CUDA owner work stays on the dedicated 1-thread pool (`cuda_async.rs:824`); after a failed step no queued step runs and both gates plus admission close (`cuda_async.rs:930-940`, `OwnerFlow::Drain`); closed state re-checked under the state lock; each command gets exactly one reply or `Stopped`, a retired lease is `Stale`. Deleted 167 of 1,083: the `#[cfg(test)]` test module `device_owner.rs:922-1083` (162, moves into the C14 cell) and `release_ranges` `:868-871` (4) plus one blank line; the file has one cfg line, no cfg twins; 916 lines remain. Rows: C14 (cell asserts no step runs after a failed step). Validate: capability lines; the acceptance_command expects exactly `ok`. Perf hot path (CUDA serving loop).
