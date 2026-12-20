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
  - surface-tip.txt: verify-only; the 17 C14 items are present at :182-198 and Device::release_names (names or byte ranges) at :76, file total 200; no row is appended or removed
  - device_owner.rs:868 DeviceHandle::release_ranges (pub, base) is folded into the one release_names path and deleted
  - device_owner.rs:126,148,211 PlanRegistry::{begin_job, resolve_job_mut} and execute_registered_plan stay (D3c)
  - 167 lines deleted from the 1,083-line owner code: the test module device_owner.rs:922-1083 (162, moved into the C14 cell) and release_ranges :868-871 plus a blank line; 916 remain
ac:
  - (a) git grep -c "pub async fn release_ranges" -- omega/src/device_owner.rs exits 1 with no output (base: device_owner.rs:868) and wc -l < omega/src/device_owner.rs prints at most 920 (1,083 - 167 = 916); the acceptance_command prints ok.
  - (a2) awk -F"|" "!/^#/{n++} END{print n+0}" specs/omega-30k/surface-tip.txt still prints 200 (verify, unchanged by this card).
  - (b) git grep -nE release_resident_ranges -- proxima-model-interop examples tools exits 1 with no output (the base-name consumers at generate/mod.rs:118, load_model.rs:1230 and cuda_async.rs:905 are rewritten by card 95, rew 147).
  - (c) the C14 cell asserts no step runs after a failed step; capability lines unchanged on both hosts.
  - (d) O5: Versailles core12 re-measured (CUDA owner loop).
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the after-line count under Lines, written into the card at land.
  - (y) O2: git diff --numstat 86351f7bc HEAD -- . ':!omega' ':!specs/omega-30k' | awk '{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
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
- omega/ lines after this slice: 292,338 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 3,156

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S8 owner.** `device_owner` stays the C14 composition. Owns: D7 (alone) and D3c (registry job api `PlanRegistry::{begin_job, resolve_job_mut}`, `execute_registered_plan`, `device_owner.rs:126,148,211`), and r7 #4. r7 #4 decision recorded: these 17 items stay in omega as C14 data (moving them to the consumer is a relocation O2 forbids) and are listed in `surface-tip.txt`: `DeviceHandle`, `DeviceHandle::{key,new,register,release_names,retire,shutdown,snapshot,step}` (9), `Completion`, `Completion::{new,wait}` (3), `run_owner`, `OwnerFlow` (enum variants are not items, `device_owner.rs:263`), `PlanJobLease`, `CompletionSender`, `CompletionSender::complete` (`cuda_async.rs:206,936`). `Completion::new` stays (`cuda_async.rs:334` builds it). Removal that brings the surface to the bound: fold the base `DeviceHandle::release_ranges` (`device_owner.rs:868`) into the one `release_names` (`surface-tip.txt:76`); shown consumer-free by `git grep -nw release_ranges -- proxima-model-interop examples tools` printing 0 lines at base. Count: `surface-tip.txt` already holds 200 (17 C14 items at :182-198); this card verifies it and changes no row. D7 behaviour to keep: CUDA owner work stays on the dedicated 1-thread pool (`cuda_async.rs:824`); after a failed step no queued step runs and both gates plus admission close (`cuda_async.rs:930-940`, `OwnerFlow::Drain`); closed state re-checked under the state lock; each command gets exactly one reply or `Stopped`, a retired lease is `Stale`. Deleted 167 of 1,083: the `#[cfg(test)]` test module `device_owner.rs:922-1083` (162, moves into the C14 cell) and `release_ranges` `:868-871` (4) plus one blank line; the file has one cfg line, no cfg twins; 916 lines remain. Rows: C14 (cell asserts no step runs after a failed step). Validate: capability lines; the acceptance_command expects exactly `ok`. Perf hot path (CUDA serving loop).
