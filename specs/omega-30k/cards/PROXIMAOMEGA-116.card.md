---
slotid: pending
crumb: ragd.tickets.proximaomega.116
id: PROXIMAOMEGA-116
kind: task
title: acceptance.sh, the tip scan and the rewrite table close the epic
goal: PROXIMAOMEGA-88 O1 to O6 (the acceptance check itself)
criteria: O1, O2, O3, O4, O5, O6
requires: PROXIMAOMEGA-115, PROXIMAOMEGA-125, PROXIMAOMEGA-126, PROXIMAOMEGA-127, PROXIMAOMEGA-128
artifacts:
  - specs/omega-30k/acceptance.sh final form, specs/omega-30k/rewrite-table.tsv (729 keys), the tip scan paths-tip.txt
  - check-rewrites.awk join on (scan, entry): 729 distinct keys once, zero extra, - exactly on the 67 NOT-OMEGA keys and 5 s2 prefix keys; a two-to-one merge test passes and a missing-key test fails (r7 #6)
  - specs/omega-30k/surface-diff.txt (new, empty at land) and the scan.sh tip rules writing paths-tip.txt with UNMAPPED=0 (D8)
  - O4 reachable-public-item check against surface-tip.txt both ways (r7 #7); pattern B counts tokens and pattern A adds cfg!( and cfg_attr( (r7 #11); S2 48 48 awk re-run in acceptance.sh (r7 #10)
ac:
  - (a) sh specs/omega-30k/acceptance.sh prints exactly 7 lines, the six criterion lines O1 to O6 (acceptance.sh:23, :28, :36, :60, :69, :88) and the R14 line (acceptance.sh:98), each ok, and exits 0 (it exits 1 when any line is open; O6 also requires one `feature-target-gate: ok (` line in O6-gate.txt, zero `... FAIL` rows, and in O6-gate-all.txt zero FAILED and one exit=0, acceptance.sh:71-88; the R14 line requires nextest-dead=0 alloc-files=0 c17-cell>=1 unresolved-repo-cites=0, acceptance.sh:90-98).
  - (b) the five O4 counts (A, B, cfg-macro, C, proxima_cfg; base 3,388 / 2,451 / 97 / 2 / 43) are all 0 (acceptance.sh:59 requires $a$b$c$m$p = 00000, counts at :38-53) and O1 <= 31500.
  - (c) the logs acceptance.sh reads exist, each written by an earlier card: O5-base.tsv (card 90), O5-tip.tsv (card 115, final run; card 114 writes an interim copy), O3-mac.txt, O3-versailles.txt, O6-checks.txt (card 115), O6-gate.txt (card 115 writes it first; card 125 regenerates it from the repaired gate, so its FAIL rows and verdict line are the final ones), O6-gate-all.txt (card 125); this card writes only rewrite-table.tsv and paths-tip.txt.
  - (d) O4 two-way surface check (SPEC.md:182, D17): the card writes specs/omega-30k/surface-diff.txt, the diff of reachable public items (name and kind, from the tip build) against surface-tip.txt in both directions; acceptance.sh O4 reads it and requires surface-diff-lines=0 (acceptance.sh:58-60), and it is open when the file is absent. Negative test (SPEC.md:182): adding an unlisted `pub fn` to omega/src makes surface-diff.txt non-empty and the O4 line print open; removing it restores ok (both runs recorded in the card at land).
  - (e) O6 tip scan (D8, SPEC.md:246, :267): scan.sh tip rules map every tip entry to a surface-tip.txt item and write paths-tip.txt; it holds exactly one `UNMAPPED=0` line and no `UNMAPPED=<n>` with n >= 1, and acceptance.sh O6 reads both (tip-unmapped0=1 tip-unmapped-bad=0). Negative test: an entry with no surface-tip.txt item prints UNMAPPED=1 and O6 prints open.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the after-line count under Lines, written into the card at land.
  - (y) O2: git diff --numstat 86351f7bc HEAD -- . ':!omega' ':!specs/omega-30k' | awk '{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
acceptance_command: sh specs/omega-30k/acceptance.sh; echo EXIT=$?
expected_count: exactly 7 lines, O1 to O6 and `R14 ok ...`, each ok, then EXIT=0 (acceptance.sh is executable and exits 1 whenever any line is open; at base it prints 7 open lines and exits 1, measured by running it at base)
existing ir: specs/omega-30k/check-rewrites.awk, scan.sh
shared lowering: none
unknown: understood
why_right: risk medium; owns no omega/ lines, and every O4 count is already 0 before it because cards 117 (metal-*), 120 (consumer paths) and 121 (pattern C, cfg!/cfg_attr) own the rest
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
Slice S28 (card id = 88 + slice number) of specs/omega-30k/TASKS.md, cut from SPEC.md rev 8 (git blob 7d2fec9d1152ff10452119fc75faa87a979a92b8, the on-disk text TASKS.md was cut from). Trailer on every commit: Epic: PROXIMAOMEGA-88.

## Lines
- removed: 0 (measured at base 86351f7bc unless TASKS marks it derived)
- added: 0 (estimate; the slice's own count replaces it)
- consumer call sites rewritten outside omega/ (one for one, O2 net <= 0): 0
- omega/ lines after this slice: 28,581 (a measured value more than 300 above this re-sizes the next card); O4 pattern A after: 0

## Slice text from TASKS.md (rows kept, owned items, behaviour to keep)

**S28 acceptance.** Acceptance.sh O4 reads an empty surface-diff.txt (reachable vs surface-tip.txt both ways, card 116 ac (d)) and O6 reads UNMAPPED=0 from paths-tip.txt (card 116 ac (e)); scan.sh gains the tip rules in this card. Owns D1, D8, D17 and r7 #6, #7, #10, #11. D17 exists only in SPEC rev 8, which governs (R13) (blob 7d2fec9d1152ff10452119fc75faa87a979a92b8); rev 7 section 8 ended at D16, so this card text is the source for D17. O6 in acceptance.sh also requires specs/omega-30k/O6-gate-all.txt (card 125) to hold zero FAILED rows and the line exit=0. Implement the six-line acceptance.sh and the independent tip scan. Generate rewrite-table.tsv and run check-rewrites.awk against the frozen 729 keys. Test a many-to-one merge, a missing key and a duplicate. Compare reachable declarations with the inventory in both directions under O4, including a test for an unlisted function. Run all five counts in SPEC §6 (base 3,388 / 2,451 / 97 / 2 / 43). S26 removes the two incidental model matches and resolves remaining cfg! and cfg_attr hits except the no_std attribute. Require zero for every count at the tip. Reuse S2's O5 comparator. The acceptance command prints exactly seven ok results (O1 to O6 and R14) only when all checks pass.
