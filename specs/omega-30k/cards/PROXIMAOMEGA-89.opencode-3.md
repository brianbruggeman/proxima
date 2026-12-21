# PROXIMAOMEGA-89 writer 3 of 5 (epic PROXIMAOMEGA-88)
Read /Users/brianbruggeman/.claude/projects/-Users-brianbruggeman-repos-slot-0/kv-epic/tickets/OPENCODE-RULES.md first and follow it. Budget: 9 minutes. No commits (the orchestrator commits). No Perl, no Python, no sed -i or awk on source files; use your edit tool. No comments except a rare lowercase why. No variable names of 2 characters or fewer. Functions 5-20 lines. No unwrap outside tests; no panic!, todo! or unimplemented! in library code.
Worktree (work only here, start every shell command with it): cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current
Tripwire: toplevel must be /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 and branch card/proximaomega-88; otherwise stop and say so. Never write in /Users/brianbruggeman/repos/mine/proxima itself or any sibling .wt/card/*.
Log dir: /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-3/ (mkdir -p it). Write your report to report.md there and print it as your final message (rules: checks with EXIT/N, anything not done). No /tmp.
Run git status --porcelain before your first edit and again before you report; touch only the files named below. Design: specs/omega-30k/cards/PROXIMAOMEGA-89.plan.md (read its Design section).
## Task
Create omega/src/capability.rs and append the registration to omega/src/lib.rs. Touch nothing else (Cargo.toml and the test file belong to writer 4).
lib.rs: append at the END of the file (after the last line, `pub mod cpu_step;` at lib.rs:241) exactly `#[cfg(feature = "std")]` and `pub mod capability;`. Appending keeps every line number cited by docs (omega-vs-mlx.md:13,39 cite lib.rs:118-119) unmoved. Do NOT run rustfmt on lib.rs; format only capability.rs: rustfmt +nightly --edition 2024 omega/src/capability.rs
Precedent to mirror: proxima-model-interop/src/capability.rs:63 (status enum), :72 (cell struct), :91 (const table). Exactly four pub items (specs/omega-30k/surface-tip.txt:199-202):
  pub struct Capability { pub id: &'static str, pub name: &'static str, pub targets: &'static [&'static str], pub consumers: &'static [&'static str] }
  pub enum Outcome { Passed, NoDevice, Refused(crate::render::Refusal) }   (Refusal: omega/src/render/refusal.rs:6; derive Debug, Clone, Copy, PartialEq, Eq)
  pub const CAPABILITIES: &[Capability]   (24 rows C1..C24; id "C1"..; name = SPEC.md:56-79 column 2; targets = labels of column 5 drawn from "cpu","metal","cuda","hip","wgpu","coreml","mlx": "all" = cpu,metal,cuda,wgpu; C21 coreml; C22 mlx; HIP only on C1, C11, C13 added to their lists; consumers = the file:line cites of column 4, with C10 examples/ouro_loopcd_lab.rs:61 and C17 examples/gguf_generate.rs:897)
  pub fn cells() -> Vec<(&'static str, &'static str, bool)>
cells() is a pure iterator: no env read, no IO, no panic!, no assert!. For each row in table order and each label in that row's targets that is compiled into this build, push (row id, label, listed_only). Compiled-in labels: cpu when feature "cpu"; metal when all(feature "metal", target_os "macos"); coreml when that plus feature "coreml-lane"; mlx when that plus feature "mlx-gdn"; wgpu when feature "wgpu-backend"; cuda and hip when feature "cuda-driver". listed_only is true exactly for "hip" (hip is listed, never run). Helper fns of 5-20 lines; the label test is one private fn `compiled_in(label: &str) -> bool`. Build no clone of the table. The test (writer 4) owns all running, hashing, file IO and asserts. Name no numeric format.
Check that every row's targets list is non-empty by writing the table so (no empty slice literal); the test asserts it too.
## End check
rustfmt +nightly --edition 2024 --check omega/src/capability.rs   expect exit 0, no output
grep -cE '^pub (struct|enum|const|static|fn|mod|use|type) ' omega/src/capability.rs   expect 4
grep -c '^        id: "C' omega/src/capability.rs   expect 24
git diff -U0 omega/src/lib.rs | grep -c '^+[^+]'   expect 2 (and `git diff --stat omega/src/lib.rs` shows only insertions)
## Compile check (the one cargo run allowed; rules: one cargo at a time, -j 4)
sysctl -n vm.loadavg   (first number must be <= 30, else wait 60 s, up to 15 min, then stop and report)
timeout -k 30s 20m env PROXIMA_MLX_PREFIX=/opt/homebrew/opt/mlx CARGO_TARGET_DIR=/Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-3/target cargo check -j 4 -p proxima-omega --features std,cpu,metal,wgpu-backend,coreml-lane,mlx-gdn,instrument,train --lib > /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-3/check.log 2>&1; echo EXIT=$?
Expect EXIT=0. On a red check fix only your own files and rerun once; if still red, report the first error lines verbatim.
