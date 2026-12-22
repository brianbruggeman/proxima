Card PROXIMAOMEGA-130 (epic PROXIMAOMEGA-88), writer 2: the O2 offset, the card's second commit. Budget: 20 minutes.

Work only in /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88. First command: `cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current && git log -1 --format=%s` must print that path, `card/proximaomega-88` and the card's first commit subject (the readiness wait); otherwise stop and say so. Weld `cd <that path> &&` onto every command. Do not commit, stash, reset or checkout. No Perl, no Python, no `sed -i`: edit source with your editor tool only (AGENTS.md). Run `vm_stat` before the first cargo command; one cargo command at a time.

Card: specs/omega-30k/cards/PROXIMAOMEGA-130.card.md (read it whole; the artifact "the O2 offset, a second commit" and ac (c), (d) are this brief). Edit only proxima-model-interop/examples/kv_scoreboard.rs. Line numbers below are the card base's (86351f7bc and HEAD 2d27e7edf hold the same file); read the file as it stands after the first commit and find each by its text.

Remove at least 26 net lines with no change to any row, record, TSV byte, exit code or CLI flag:
- Kv::proxima_env (base :324-343): one match yielding the (key, value) pair, then one `vec!` of the two env pairs. Both callers pass each pair to Command::env, so pair order is not observable.
- tsv_line's twelve `checks[N].clone()` items (base :1574-1585): split the array around them and chain `checks` between the halves, keeping every field in its column.
- input_id (base :2898-2901): delete it; the json! at base :2937 writes `row.input` directly.
- real_ms (base :3532-3535): body `Some(Duration::from_micros(times.wall_us).as_secs_f64() * 1e3)`; keep its signature (a test passes it to `and_then`).
- kv_attribution_command (base :3869-3875): fold it into its one caller, kv_attribution (base :3887-3889).
Nothing else changes. Changed lines within 100 columns; where `rustfmt --check` flags a changed line, format that range only with `rustfmt +nightly --edition 2024 --unstable-features --config skip_children=true --file-lines '[{"file":"proxima-model-interop/examples/kv_scoreboard.rs","range":[A,B]}]' proxima-model-interop/examples/kv_scoreboard.rs` and undo it if it reflows a line you did not change. Never format the whole file.

## Checks (wrap each cargo command in `timeout -k 30s 15m`, logs under /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-130/writer-2/)
1. `git wt cargo clippy -p proxima-model-interop --features std --examples -- -D warnings > <log> 2>&1; echo EXIT=$?` = EXIT=0.
2. `git wt cargo val -p proxima-model-interop --features std --profile gate --example kv_scoreboard --output plain -- --test-threads 1 > <log> 2>&1; echo EXIT=$?` = EXIT=0 with `failed=0` and the same passed count as after the first commit (147).
3. `git wt cargo val -p proxima-model-interop --features std --profile gate --example kv_scoreboard -E 'test(tsv_line) or test(raw_records) or test(one_record_per_repeat) or test(process_times)' --output plain > <log> 2>&1; echo EXIT=$?` = EXIT=0, `failed=0`, passed > 0 (report N).
4. `git diff -U0 HEAD -- proxima-model-interop/examples/kv_scoreboard.rs | grep '^@@'`: every old range is one of the five sites above. Card ac (c)(2) over both commits, in /Users/brianbruggeman/repos/proximaomega-130-work/writer-2 (the write fence allows ~/repos only): `git show HEAD~1:proxima-model-interop/examples/kv_scoreboard.rs > base.rs` (the card base, before the first commit), `cp <wt>/proxima-model-interop/examples/kv_scoreboard.rs tip.rs`, `cp base.rs base.fmt.rs`, `cp tip.rs tip.fmt.rs`, `rustfmt --edition 2024 --config skip_children=true base.fmt.rs tip.fmt.rs`, then `git diff --no-index -U0 base.rs tip.rs | grep '^+' | grep -v '^+++' > added.txt`, the same for the fmt pair into added.fmt.txt, and `cmp added.txt added.fmt.txt; echo EXIT=$?` = EXIT=0 with both files the same N > 0 lines (report N).
5. `git diff --numstat -- proxima-model-interop/examples/kv_scoreboard.rs` prints a deletion count at least 26 above the addition count.

Report: each check's command, EXIT and printed line; the full `git diff -- proxima-model-interop/examples/kv_scoreboard.rs`. A red check you cannot fix is reported with its first 20 error lines, not worked around.
