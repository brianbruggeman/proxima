Findings are in review-file order: `<file>#<index>` is the zero-based position in each judge JSON's `findings` array. I changed only TASKS.md, the cards and acceptance.sh, all under `specs/omega-30k/`. I did not touch SPEC.md, the epic card, or `reviews/`, and I added no cards.

Two of my own Bash calls were blocked. One was a `cargo val … | grep` string inside a sed command. The other was a stray gate-script invocation I should not have included; the sed rule in that call was not applied until I re-ran it. I re-ran both a different way and neither left a partial edit.

**tasks-r2.judge.json**
- tasks-r2#0 fixed: the two golden-case files (345 lines) moved from S10 to S18. See TASKS.md:15,22,89 (the S10, S18 and S18-text rows), cards/PROXIMAOMEGA-98.card.md:11,48 and cards/PROXIMAOMEGA-106.card.md:11,50. Every `after` figure from S10 on was recomputed.
- tasks-r2#1 fixed: S14 now deletes `omega/examples/record_attn_goldens.rs` (83 lines) and S24 drops it (25,137, 55 examples). See TASKS.md:74,91 and cards/PROXIMAOMEGA-102.card.md:11.
- tasks-r2#2 fixed: S22 deletes `backend_last_counts.rs` (464 lines) and retains 1,236. See TASKS.md:89 and cards/PROXIMAOMEGA-110.card.md:6,11,23, and the new `(b0)` check.
- tasks-r2#3 fixed:
  - S7's verb list already read `release_names` (cards/PROXIMAOMEGA-95.card.md:11).
  - S7 now rewrites the two `release_resident_ranges` consumer lines (rew 146).
  - S8 depends on S7, and its check greps the base name. See TASKS.md:19,20,62 and cards/PROXIMAOMEGA-96.card.md:9,18.
- tasks-r2#4 fixed in text, not re-measured: the `rew` column is now defined as lines naming a deleted or moved item (TASKS.md:7), but I did not re-run the count for S3, S4, S7, S9 and S17. TASKS.md:7 flags those five figures as derived from the old `omega::<mod>::` count, and their cards re-measure them.
- tasks-r2#5 fixed: size is defined on hand-written lines (`added + rew`), and the column is recomputed with no slice reaching large. See TASKS.md:5,13-40 and every card's `size:` line. Because R14 forbids new cards, I did not split any slice. S2 and S28 keep their labels.
- tasks-r2#6 resolved-already: cards/PROXIMAOMEGA-89.card.md:20 and TASKS.md:48 already grep `729$`. I ran the command once and it printed `NOT-OMEGA 67`, `C11 29`, `729`, exit 0.
- tasks-r2#7 fixed: TASKS.md:7 now says S1 and S8 verify the support files rather than re-apply their edits, and records each file's blob hash. I could not pin to a commit sha because I may not commit.
- tasks-r2#8 fixed: TASKS.md:105 and cards/PROXIMAOMEGA-108.card.md:15,49 now require an absolute path built from `CARGO_MANIFEST_DIR`.
- tasks-r2#9 fixed, all four parts:
  - The `.cu` file moves to `leaf/cuda/` in S18 (TASKS.md:89, card 106).
  - S13's base count is 28.
  - `omega/src/op_timing.rs` is named in S7.
  - S27's row count is exact (20 at base, 14 after) and its 1,467/819/199 split is marked derived (TASKS.md:101).

**cut-r2.judge.json**
- cut-r2#0 fixed: `cells()` now writes the capability line, identity lines and an `identities=<n>` line to the file named by `OMEGA_CELLS_OUT`, and asserts the host line itself. Every `--nocapture` command in the cards became `--output plain > log 2>&1; echo EXIT=$?`, and the identity diffs no longer pipe cargo. See cards 89, 94, 95, 98-100, 103-105, 107, 110, 115 and 118. cargo-val's help lists only `--ignored`, `--include-ignored` and `--test-threads` after `--`.
- cut-r2#1 fixed:
  - acceptance.sh:71-82 now requires the gate verdict line, zero `FAIL` rows, and zero `FAILED` rows plus `exit=0` in `O6-gate-all.txt`.
  - Cards 109 and 110 gain a `(b0)` check that removes deleted files from the fixture block at `scripts/feature-target-gate.sh:462-465`.
  - Card 115 `(i)` removes the `metal-grouped-gemm` feature name from that block.
- cut-r2#2 fixed: card 115 `(h)` re-runs O5 after the last code-changing card and requires `O5 ok` plus the identity diff. Cards 114 and 116 are re-pointed accordingly.
- cut-r2#3 fixed: card 96 now bounds the file at `<= 920` (1,083 - 167 = 916). The file has one cfg line, so the "283 cfg-twin lines" claim was wrong. The S8 `deleted` figure is 167, and every later `after` total shifted by 116 (final 28,581, headroom 2,919).
- cut-r2#4 fixed: card 90 adds `O5-reduce.sh` and a base-against-base `O5-compare.sh` check that must print `O5 ok`. I did not run that check because `O5-base.tsv` does not exist yet.
- cut-r2#5 fixed: card 89 names the separate `scan.sh --struct-literals specs/omega-30k/struct-literals-base.txt` mode and an `(e)` check. Check (c) stays at 729.
- cut-r2#6 fixed: card 89 gives the sorted `identities-base.txt` command and a separate `identities-count.txt`. Card 103 reads the count from that file.
- cut-r2#7 fixed: card 115 now builds `O6-checks.txt` as one truncating `{ …; } > file` block.
- cut-r2#8 fixed:
  - acceptance.sh is now executable and exits 1 when any line is open. I ran `sh acceptance.sh` and it printed 6 open lines, exit 1, and built nothing.
  - Card 116's command is `sh specs/omega-30k/acceptance.sh; echo EXIT=$?` and its expected count adds `EXIT=0`.
- cut-r2#9 fixed: the acceptance.sh cites are corrected in cards 114, 115, 116 and TASKS.md:101 (`:61-63`, `:30-31`, `:79`, `:70`, `:58`). They shifted by one line after my edit.
- cut-r2#10 fixed: no card or TASKS.md line calls rev 7 frozen. I replaced those lines with "rev 8 governs and is frozen (ruling R13)" in TASKS.md:155,164,170 and cards 90, 116-121 and 125-128. A final grep for the old wording returns 0.

Not done: no cargo, tests or model runs. Every changed figure comes from the on-disk files and the arithmetic. The table running totals do re-add to 28,581 through S28.
