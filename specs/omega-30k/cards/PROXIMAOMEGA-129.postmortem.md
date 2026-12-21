# PROXIMAOMEGA-129 postmortem

Written 2026-12-21 at land, before the fast-forward; the land numbers are in PROXIMAOMEGA-129.land.md.

## What review and land found that the writers did not

| found at | defect | cause | fix |
|---|---|---|---|
| judge r1 | epilogue_fuse_alloc.rs called `std::env::var`, `proxima_onnx::...` and `proxima_tensor::cpu::...` by full path in function bodies (AGENTS.md:112) | writer 1's brief carried the file's behaviour, size and token limits but not the AGENTS.md import rule for lines it rewrote | writer 2 (opencode-2) moved every path to a top-level import |
| judge r1 | the rewritten module doc cited `cpu.rs:946`, a file that no longer exists | the brief kept the old doc's cite without asking the writer to check it | the cite reads `proxima-tensor/src/cpu/arena.rs:2690` |
| judge r1, r2 | ac (e) used the O2 form diffing from 86351f7bc, which after main moved also counted 11 commits from another session (`27 1499` at 756a0726c) | O2 was written when the epic owned every commit after the base; nothing re-checked it when main took commits without the trailer | ac (e) sums the epic's own trailer commits; judge r2 found the rule written at TASKS.md:188 but not carried to the 39 (y) rows of cards 90-128, the S26 validate or cards 114 and 116 until rounds 2 and 3 |
| judge r3 | the 39-row grep printed 40 | card 129's ac (i) quotes the search string, so the card matches itself | the grep leaves card 129 out by pathspec |
| judge r3 | brief step 4 `git show $base:scripts/...` printed `bad substitution` and 0 | opencode runs commands under `zsh -c`, where `$base:s` is the `:s` modifier | `"${base}:scripts/..."`; checked under zsh |
| runner 3 | the runner stopped at the first command on a correct tree | the brief listed "the card branch's HEAD, 756a0726c... and 0", which reads as one expected sha | the line numbers the three expected values and names the HEAD sha |

## The pattern

A rule changed in one record (TASKS.md:188) was not carried to every card that runs the check, because the edit was made where the reviewer pointed rather than where the old form lived. Each round then found the next card still holding it.

## Enforcement

- A record change that replaces a check's form starts with `git grep -l -F '<old form>' -- specs/omega-30k` and edits every hit in the same round, listing each on the card's record-edit line (129:17 does this for O2).
- Briefs for opencode runners: before dispatch, `grep -n -o -E '\$[A-Za-z_]+:[A-Za-z]' <brief>` exits 1 (zsh modifiers); expected outputs are listed one per line with the sha they name.
- A writer that rewrites lines carries the AGENTS.md source rules (imports at top, cites that land) as checks in its brief, with a grep for each.
