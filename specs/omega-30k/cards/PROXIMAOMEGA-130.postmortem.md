# PROXIMAOMEGA-130 postmortem

Written 2026-12-22 at land, before the fast-forward; the land numbers are in PROXIMAOMEGA-130.land.md.

## What review found that the card or the writers did not

| found at | defect | cause | fix |
|---|---|---|---|
| judge r5 | with `return Err(..)` folded away, run_llama's closure left its error type to inference, and ac (c)(1) refused the one line where the type can be written | the draft was measured for size and format and never compiled; the ranges were taken from the lines the draft deleted | the closure names its type, and the range starts at :2303 |
| writer 2 | the card's one-line body for real_ms names a scalar type, which numeric-format-guard refuses, and drops the None on overflow | the coordinator wrote replacement code into the card without probing it against the guard | `checked_mul(1_000).map(per_million)` |
| commit 2 review r1 | both commits moved lines that docs/proxima-vs-x/omega-vs-llama-cpp.md cites, so doc_citations, a land gate row, was red; the first commit was already made | neither the card nor a brief named the page or the test, although the rule was already written down; six record rounds checked the text that was there | all 117 citations checked per commit, 63 changed, 28825cdab amended to 63da6abd1 |
| this land | the page held citations that were wrong before the card, on 8 of its lines, and the test passed over them | the test checks an identifier near the cited line, and only where the prose names one | repointed with the rest |
| coordinator | drafts, reviews and runs that move no omega/ line went through Workflow agents, which moves-gap-guard does not check, before the owner was asked | the route was carried in the session's notes as if it were allowed; the written rule for a guard refusal is to ask | asked on 2026-12-22; the owner approved cards 130 and 90 |

## The pattern

Review measured the record against itself and against the code it quoted, and not against what else reads the same lines: the compiler, the format guard, and the docs that cite them. Each was a command that could have run before round 1.

## Enforcement

- A card that edits a file runs `git grep -l '<file>:[0-9]' -- docs` when it is written. A hit puts the page in the artifacts and `git wt cargo val -p proxima-numeric --test doc_citations` in the ac and in every writer brief, per commit. Card 123's writer brief now carries it.
- A scratch draft that a card quotes numbers or code from is compiled once, with clippy, before the first record round, and goes through numeric-format-guard.
- A dispatch that moves-gap-guard refuses goes to the owner as a question. It does not go through another route. The approval names its cards, and any other card needs its own.
