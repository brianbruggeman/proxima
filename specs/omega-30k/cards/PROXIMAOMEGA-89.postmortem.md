# PROXIMAOMEGA-89 postmortem

Written 2026-12-20 at land, before the fast-forward; the land numbers are in PROXIMAOMEGA-89.land.md.

## What the land found that execution did not

| found at | defect | cause | fix |
|---|---|---|---|
| gate-2.log | 12 proxima-omega `check --all-targets` rows failed: `ConstantLiteral` used unconditionally, imported only under train or cuda-driver | writer 13's brief listed the feature-set builds and left out the default `check --all-targets` that 89.plan.md verification 2 (b) carries | writer 16 deleted the cfg line; gate-3.log `ok (65 checks run)` |
| scan, (y) | the scan read 728 keys (89 ac (c) wants 729) and the change outside omega/ netted +62 lines (89 ac (y) wants <= 0) | fix writers edited proxima-onnx tests and the proxima-model-interop import inside card 89's tree without checking 89's own scope rows | both split to PROXIMAOMEGA-129, which lands after 89; the import change was reverted from the tree and saved as a patch |
| guard probe | `numeric-format-guard: omega/tests/capability.rs scalar-name +1 -0`, the scalar-named `read_placed_buffer_f32_into` | the plan runs the guard after each writer's commit (89.plan.md:44), but card commits wait on the review cycle, so no writer output was committed and the guard never ran | writer 17 reads through `read_placed_buffer` with the format codec |
| un-ignoring | epilogue_fuse_alloc's tripwire read hits=0 | since 4fb740150 the binder fuses epilogues at bind time, so the runtime hit counter it asserted on can no longer fire; the #[ignore] hid that | the tripwire counts bound epilogues (7 of 7); in card 129 |
| (x) | omega/ above plan by the amount PROXIMAOMEGA-89.land.md:7 records | the capability test (PROXIMAOMEGA-89.land.md:8) runs about 1,100 lines over its 600 planned: 24 rows of cells written one function per row | card 90 re-sizes from the measured count; card 121 removes the pair's pattern A gate lines (121:16) |

## The pattern

Every check card 89 carried ran only at land, because the checks lived in the plan and the briefs were written per fix. A brief that is narrower than the plan lets a writer pass its own checks and still break the card's.

## Enforcement

- Each writer brief carries the plan's full verification list for the files it edits: the default-feature build, the card's scope rows ((c) and (y) here), and a guard probe. Saved as a feedback memory for this epic's later cards.
- GPU runs: AGENTS.md "Long runs" puts every GPU or model run through `scripts/guard-run.sh <seconds> -- <command>`, which kills the whole process group on timeout. Writers 13 and 17 ran the Mac Metal cells with a plain `timeout ... git wt cargo val`; later briefs wrap the cell run in guard-run.sh.
- The scratch worktree is a check only: its commit is thrown away and the card's commits are made with `git commit --only <paths>` in the epic tree, as AGENTS.md "Committing in this repo" requires.
- Guard probe: until a script exists, the coordinator runs numeric-format-guard over each writer's output as one commit in a throwaway worktree under .wt/scratch/ before accepting it. A `guard-probe.sh` that writers run themselves was refused by the moves-GAP guard on 2026-12-20, since it moves no omega/ line count; it waits for a card that does.
