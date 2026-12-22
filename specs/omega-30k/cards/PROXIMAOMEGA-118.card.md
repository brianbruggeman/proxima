---
slotid: pending
crumb: ragd.tickets.proximaomega.118
id: PROXIMAOMEGA-118
kind: task
title: training-step (C20) folds into Config.train and a TrainingProgram Request program
goal: PROXIMAOMEGA-88 O3 row C20 (SPEC.md:75)
criteria: O3, O4
requires: PROXIMAOMEGA-92
artifacts:
  - omega/src/train (855 lines) spoken as Config.train and TrainingProgram as a Request program
  - omega/src/capability.rs C20 row with cells; omega/tests/capability.rs
  - specs/omega-30k/surface-tip.txt TrainConfig line updated; parity-ledger.tsv row for training_step_parity.rs
ac:
  - (a) capability row C20 (one of the 5 CPU cells C1, C6, C15, C19, C20, SPEC.md:81) has its cell that runs one training step through Device with Request carrying TrainingProgram and Config.train, asserted against the CPU evaluator, C20 cell on all backends (CPU, Metal, CUDA, wgpu).
  - (b) omega/tests/training_step_parity.rs is deleted only after parity-ledger.tsv maps it to the C20 cell (card 109 then finds it already gone).
  - (c) TrainConfig is folded into Config.train; surface-tip.txt no longer lists TrainConfig as unchanged.
  - (d) the C20 CUDA cell of ac (a) runs on Versailles: card 89's Versailles command (TASKS.md:50, `,instrument` added until card 95, PATH=$HOME/.cargo/bin:/opt/cuda/bin:$PATH as PROXIMAOMEGA-89.plan.md:59 sets it, OMEGA_CELLS_OUT=specs/omega-30k/cells-versailles.txt) exits 0 and cells-versailles.txt holds card 89's Versailles line (cuda=16 passed=29, or the nodevice=8 passed=21 line acceptance.sh:42 allows when host-facts.txt records no wgpu adapter); cells-mac.txt reads `row C20 cells=3`, and cells-versailles.txt reads `row C20 cells=3` (cells=2 under the nodevice=8 line, since a NoDevice cell is not counted in its row, omega/tests/capability.rs add_passed).
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0 (consumer rewrites replace lines one for one).
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: OMEGA_CELLS_OUT=specs/omega-30k/cells-mac.txt git wt cargo val -p proxima-omega --profile gate --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --test capability --output plain > specs/omega-30k/val-mac.log 2>&1; echo EXIT=$?
expected_count: EXIT=0, val-mac.log holds `SUMMARY  passed=1 failed=0`, and cells-mac.txt holds the card 89 capability line unchanged, cpu=5 passed=35 (C20 is already one of the 5 CPU cells, acceptance.sh:40; the C20 cell is an existing cpu cell, not a new one); with ac (d)'s Versailles run in place, no row has zero cells on both hosts: `cat specs/omega-30k/cells-mac.txt specs/omega-30k/cells-versailles.txt | awk '/^row C/{split($3,v,"="); s[$2]+=v[2]} END{z=0; for(r in s) if(s[r]==0) z++; print z}'` prints 0 (89:23; PROXIMAOMEGA-89.plan.md:55)
existing ir: omega/src/train; card 91 Config fold (card 91:11 leaves TrainConfig out); card 92 Request/RunIn (leaves TrainingProgram out)
shared lowering: none touched; plan-time and call-site only
unknown: understood
why_right: risk medium; C20's only driver today is tests/training_step_parity.rs, which card 109 deletes, so without this card a capability would vanish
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
Added by the PROXIMAOMEGA-88 triage pass (card id continues the sequence after 116; not a TASKS.md slice number). Cut from SPEC.md rev 8 on disk (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8); SPEC rev 8 governs and is frozen (ruling R13), see TASKS.md Provenance. Trailer on every commit: Epic: PROXIMAOMEGA-88.

**Gap closed.** SPEC.md:75 maps C20 to Config.train and TrainingProgram as a Request program. No card owned the row except card 89's oracle cell. This card adds TrainingProgram to Request, folds TrainConfig into Config.train, and gives C20 a cell before card 109 deletes the parity file. Row: C20. Perf: none (training is not on the O5 decode path).
