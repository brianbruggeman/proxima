# PROXIMAOMEGA-89 writer 3, clippy round (epic PROXIMAOMEGA-88)
Read /Users/brianbruggeman/.claude/projects/-Users-brianbruggeman-repos-slot-0/kv-epic/tickets/OPENCODE-RULES.md first and follow it. Budget: 12 minutes. No commits. No Perl, no Python, no sed -i or awk on source files; use your edit tool. No comments. No allow(...) attributes.
Worktree (start every shell command with it): cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current
Tripwire: toplevel must be /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 and branch card/proximaomega-88; otherwise stop and say so. Never write in /Users/brianbruggeman/repos/mine/proxima itself or any sibling .wt/card/*.
Log dir: /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-3/. Write report-clippy.md there and print it as your final message. No /tmp.
Several specs/omega-30k files are dirty from other steps; leave them. You may edit only omega/src/capability.rs.
## Task
Writer 3 created omega/src/capability.rs; its `cargo check --lib` was green. Plan verification 2(a) runs clippy pedantic with -D warnings, so run it on the library now.
1. sysctl -n vm.loadavg (first number <= 30, else wait 60 s, up to 15 min).
2. timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-3/target cargo clippy -j 4 -p proxima-omega --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --lib -- -D warnings > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-3/clippy-lib.log 2>&1; echo EXIT=$?
3. If EXIT is not 0 and a diagnostic names omega/src/capability.rs, fix exactly those in capability.rs (for example `#[must_use]` on a pure pub fn), run `rustfmt +nightly --edition 2024 omega/src/capability.rs`, and rerun step 2 once. If a diagnostic names any other file, change nothing for it and report it verbatim.
## End check
- the EXIT line of the last clippy run, and `grep -c '^error' /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-3/clippy-lib.log`
- `rustfmt +nightly --edition 2024 --check omega/src/capability.rs` exit 0, no output
- `grep -cE '^pub (struct|enum|const|static|fn|mod|use|type) ' omega/src/capability.rs` expect 4
- `git diff --stat -- omega/src/lib.rs` shows 2 insertions only
