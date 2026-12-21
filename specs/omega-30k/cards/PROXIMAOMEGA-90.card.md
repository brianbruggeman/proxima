---
slotid: pending
crumb: ragd.tickets.proximaomega.90
id: PROXIMAOMEGA-90
kind: task
title: the 48 base performance rows are measured at the base sha before any code moves
goal: PROXIMAOMEGA-88 O5 (every row at the tip is no slower than its base row)
criteria: O5
requires: PROXIMAOMEGA-89, PROXIMAOMEGA-129 (TASKS.md section 8: card 129 lands between 89 and 90)
artifacts:
  - specs/omega-30k/O5-base.tsv (new): 48 rows, columns date, machine, sha, model, kv, prompt, status, prefill_ms, decode_ms_per_token (medians of three valid Proxima rounds of ttft_warm_run1_ms and decode_ms_per_token_run1, kv_scoreboard.rs:212; dash for absent; smaller is faster, as O5-compare.sh:20 assumes)
  - specs/omega-30k/O5-reduce.sh (new, sh and awk): reads one run directory's raw.tsv and writes the 9 O5-base.tsv columns, machine set to $HOST_ROLE (mac or versailles), medians of ttft_warm_run1_ms and decode_ms_per_token_run1; cards 114 and 115 rerun this reducer for O5-tip.tsv
  - specs/omega-30k/O5-compare.sh: the 3x3 base/tip status table (parity-fail to not-attempted, not-attempted to anything)
  - loops use --model "$blob" (kv_scoreboard.rs:1702,1879,2542) and --out as a directory (kv_scoreboard.rs:188,3219)
ac:
  - (a) awk -F'\t' '!/^#/{k[$2 FS $4 FS $5 FS $6]++; n++} END{print n+0, length(k)}' specs/omega-30k/O5-base.tsv prints 48 48.
  - (b) awk -F'\t' '!/^#/{n++; if($5=="F16"||$5=="F32") a++; else b++} END{print a+0, b+0, n+0}' specs/omega-30k/O5-base.tsv prints 24 24 48; the status column ($7) of the 24 BF16 and Q4K rows is measured here, never inferred from the kv format.
  - (d) sh specs/omega-30k/O5-compare.sh specs/omega-30k/O5-base.tsv specs/omega-30k/O5-base.tsv prints exactly O5 ok (completeness: 9 columns, hosts mac or versailles only, positive times on timed rows, statuses timed or parity-fail; O5-compare.sh:11,16,17).
  - (c) Mac model loads run one at a time under scripts/guard-run.sh; the Versailles llama path comes from host-facts.txt.
  - (g) D18 (SPEC.md:277): O5 compares 48 distinct keys and both timings using the status matrix in section 6; O5-compare.sh fails a duplicate or missing key among the 48 distinct mac/versailles, flint/granite/gemma4, F32/F16/BF16/Q4K and short/long combinations.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the after-line count under Lines, written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: awk -F'\t' '!/^#/{k[$2 FS $4 FS $5 FS $6]++; n++} END{print n+0, length(k)}' specs/omega-30k/O5-base.tsv; sh specs/omega-30k/O5-compare.sh specs/omega-30k/O5-base.tsv specs/omega-30k/O5-base.tsv
expected_count: 2 lines: `48 48`, then `O5 ok`
existing ir: kv_scoreboard bench driver (kv_scoreboard.rs:188,212,3219)
shared lowering: none; no code change
unknown: partial (BF16 and Q4K base statuses are measured here, not known)
why_right: risk low; long wall time and Versailles needs a session with host access, but it changes no code and every later hot-path card compares against these rows
epic: PROXIMAOMEGA-88
worktree: /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 (shared epic worktree)
stage: todo
status: open
area_expert: omega-ir-expert
postmortem_expert: postmortem
size: small
risk: low
bound_minutes: 20
worker_tier: sonnet
base: the sha of the previous card landed on main; its omega/ line count is written here before dispatch
---
Slice S2 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 0 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 0 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
- omega/ lines after this slice: 311,556 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 3,388 outside the capability.rs pair (card 121 removes its gates)

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S2 O5 base.** Owns D13, D18 and r7 #5. D18 exists only in SPEC rev 8, which governs (R13) (blob 7d2fec9d1152ff10452119fc75faa87a979a92b8); rev 7 section 8 ended at D16, so this card text is the source for D18. After S1 records the host paths, use the base binaries at 86351f7bc on both hosts. Follow SPEC §6 for the scoreboard invocation, parity checks, timing units and median reducer. Write O5-base.tsv with the 48 measured keys. Reuse O5-compare.sh with the base file as both inputs to check completeness before production changes. Compare each subsequent full run to that baseline. Do not infer parity from the KV format.
