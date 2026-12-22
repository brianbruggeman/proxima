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
  - specs/omega-30k/surface-diff.txt (new, empty at land) and the scan.sh tip rules writing paths-tip.txt with UNMAPPED=0 (D8) base-mode sh scan.sh keeps its base rules: it still prints UNMAPPED=0 and 729 non-comment lines at 86351f7bc.
  - O4 reachable-public-item check against surface-tip.txt both ways (r7 #7); pattern B counts tokens and pattern A adds cfg!( and cfg_attr( (r7 #11); S2 48 48 awk re-run in acceptance.sh (r7 #10)
ac:
  - (a) sh specs/omega-30k/acceptance.sh prints exactly 6 lines, the criterion lines O1 to O6 (acceptance.sh:23, :28, :44, :68, :77, :96), each ok, and exits 0 (it exits 1 when any line is open; O6 also requires one `feature-target-gate: ok (` line in O6-gate.txt, zero `... FAIL` rows, and in O6-gate-all.txt zero FAILED and one exit=0, acceptance.sh:79-96; O6 also requires the consumer references nextest-dead=0 and unresolved-repo-cites=0, acceptance.sh:30-36 and :95; O3 also requires alloc-files=0 and c17-cell>=1, acceptance.sh:30-36 and :43). O2 waits on the owner: acceptance.sh:25 diffs from 86351f7bc, so it also counts the 11 commits without the trailer (TASKS.md:188, net +1,499 at 756a0726c) and stays open unless the owner changes SPEC.md:157 and acceptance.sh:25 or the epic nets -1,499 or less outside omega/; the land record prints the (y) trailer sum beside it.
  - (b) the five O4 counts (A, B, cfg-macro, C, proxima_cfg; base 3,388 / 2,451 / 97 / 2 / 43) are all 0 (acceptance.sh:67 requires $a$b$c$m$p = 00000, counts at :46-61) and O1 <= 31500.
  - (c) the logs acceptance.sh reads exist, each written by an earlier card: O5-base.tsv (card 90), O5-tip.tsv (card 115, final run; card 114 writes an interim copy), O3-mac.txt, O3-versailles.txt, O6-checks.txt (card 115), O6-gate.txt (card 115 writes it first; card 125 regenerates it from the repaired gate, so its FAIL rows and verdict line are the final ones), O6-gate-all.txt (card 125); this card writes only rewrite-table.tsv and paths-tip.txt.
  - (d) O4 two-way surface check (SPEC.md:182, D17), in the owner's words: "S28 enumerates reachable public declarations from public modules and re-exports across supported builds. Deduplicate aliases of the same definition, qualify methods by receiver and compare (name, kind) with surface-tip.txt in both directions. Fail on missing, ambiguous or extra items, even below the cap." The card writes specs/omega-30k/surface-diff.txt. Enumerate across supported builds: the Mac O3 build (SPEC.md:162, no alloc) and the Versailles build (SPEC.md:163, no instrument) and the tip build, so an item under #[cfg(feature = "alloc")] or #[cfg(feature = "instrument")] appears in at least one build. Deduplicate aliases of the same definition, qualify each method by its receiver type, compare (name, kind) both directions; a missing, ambiguous (one name and kind resolving to two definitions) or extra item is a diff line. acceptance.sh O4 reads the file and requires surface-diff-lines=0 (acceptance.sh:66-68), and it is open when the file is absent. Negative tests (SPEC.md:182, reviews/README.md:59 "Compare actual tip declarations against the inventory with the same scope for both"): adding an unlisted `pub fn` to omega/src, once plain and once under #[cfg(feature = "alloc")] and once under #[cfg(feature = "instrument")], makes surface-diff.txt non-empty and the O4 line print open; removing it restores ok (all runs recorded in the card at land). Config::targets (surface-tip.txt:180) resolves to a pub item: git grep -c "pub fn targets" -- omega/src/config.rs prints at least 1.
  - (e) O6 tip scan (D8, SPEC.md:246, :267): scan.sh tip rules map every tip entry to a surface-tip.txt item and write paths-tip.txt; it holds exactly one `UNMAPPED=0` line and no `UNMAPPED=<n>` with n >= 1, and acceptance.sh O6 reads both (tip-unmapped0=1 tip-unmapped-bad=0). Negative test: an entry with no surface-tip.txt item prints UNMAPPED=1 and O6 prints open.
  - (g) D1 (SPEC.md:260): O4 commands run without table escaping (the pattern C pipe is written [|]), every acceptance command is in a fenced block of SPEC section 6, and a git grep error is red. A clean tip (git grep exit 1, count 0) prints ok. reviews/README.md:53: test pattern B separately with mixed gates: a probe line #[cfg(all(test, feature = "std", feature = "cached-attention-streaming"))] (the omega/src/lib.rs:142 shape at base) must count the cached-attention-streaming token, and a pattern B run that drops it alongside std is red.
  - (h) D8 (SPEC.md:267): awk -f specs/omega-30k/check-rewrites.awk specs/omega-30k/paths-base.txt specs/omega-30k/surface-tip.txt specs/omega-30k/rewrite-table.tsv prints 729 0.
  - (i) O1 (PROXIMAOMEGA-88.card.md:27): git ls-files omega | xargs cat | wc -l prints at most 31500.
  - (x) O1 running total: git ls-files omega | xargs cat | wc -l is within 300 of the base line count less removed plus added under Lines (the running totals in TASKS.md assume slice order; cards 98, 102 and 131 land first), written into the card at land.
  - (y) O2 over the epic's own commits (TASKS.md:188): git log --numstat --format= --grep='^Epic: PROXIMAOMEGA-88$' 86351f7bc..HEAD -- . ':!omega' ':!specs/omega-30k' | awk 'NF>=3{a+=$1; d+=$2; n+=1} END{print n+0, a-d}' prints a-d <= 0.
  - (z) every commit carries the trailer Epic: PROXIMAOMEGA-88; one green commit series, landed to main before the next card starts.
  - (f) SPEC.md:116 in the owner's words: "Outside `omega/src/leaf`, `omega/src/ffi` and `omega/build.rs` the tip holds no feature `cfg` except the four tier gates (`std`, `instrument`, `train`, `alloc`) and `cfg(test)`"; the five O4 counts in (b) run with the exclusions `:!omega/src/leaf`, `:!omega/src/ffi`, `:!omega/build.rs` (acceptance.sh:46-52).
acceptance_command: sh specs/omega-30k/acceptance.sh; echo EXIT=$?
expected_count: exactly 6 lines, O1 to O6, each ok, then EXIT=0 (acceptance.sh is executable and exits 1 whenever any line is open; at base it prints 6 open lines and exits 1, measured by running it at base; O2 is ok only after the owner's decision or the -1,499 net named in ac (a))
existing ir: specs/omega-30k/check-rewrites.awk, scan.sh
shared lowering: none
unknown: understood
why_right: risk medium; owns no omega/ lines, and every O4 count is already 0 before it because cards 114 (lib.rs pattern A, 114:11), 115 (pattern B), 117 (metal-*), 120 (consumer paths) and 121 (pattern C, cfg!/cfg_attr, and the backend gates in omega/tests and omega/src/capability.rs, its ac (c)) own the rest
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

**S28 acceptance.** Acceptance.sh O4 reads an empty surface-diff.txt (reachable vs surface-tip.txt both ways, card 116 ac (d)) and O6 reads UNMAPPED=0 from paths-tip.txt (card 116 ac (e)); scan.sh gains the tip rules in this card. Owns D1, D8, D17 and r7 #6, #7, #10, #11. D17 exists only in SPEC rev 8, which governs (R13) (blob 7d2fec9d1152ff10452119fc75faa87a979a92b8); rev 7 section 8 ended at D16, so this card text is the source for D17. O6 in acceptance.sh also requires specs/omega-30k/O6-gate-all.txt (card 125) to hold zero FAILED rows and the line exit=0. Implement the six-line acceptance.sh and the independent tip scan. Generate rewrite-table.tsv and run check-rewrites.awk against the frozen 729 keys. Test a many-to-one merge, a missing key and a duplicate. Compare reachable declarations with the inventory in both directions under O4, including a test for an unlisted function. Run all five counts in SPEC §6 (base 3,388 / 2,451 / 97 / 2 / 43). S26 removes the two incidental model matches and resolves remaining cfg! and cfg_attr hits except the no_std attribute. Require zero for every count at the tip. Reuse S2's O5 comparator. The acceptance command prints exactly six ok results (O1 to O6; the R14 measures fold into O3 and O6) only when all checks pass.
