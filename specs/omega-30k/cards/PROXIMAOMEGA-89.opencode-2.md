# PROXIMAOMEGA-89 writer 2 of 5 (epic PROXIMAOMEGA-88)
Read /Users/brianbruggeman/.claude/projects/-Users-brianbruggeman-repos-slot-0/kv-epic/tickets/OPENCODE-RULES.md first and follow it. Budget: 9 minutes. No commits (the orchestrator commits). No Perl, no Python, no sed -i or awk on source files; use your edit tool. No comments except a rare lowercase why. No variable names of 2 characters or fewer. Functions 5-20 lines. No unwrap outside tests; no panic!, todo! or unimplemented! in library code.
Worktree (work only here, start every shell command with it): cd /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 && git rev-parse --show-toplevel && git branch --show-current
Tripwire: toplevel must be /Users/brianbruggeman/repos/mine/proxima/.wt/card/proximaomega-88 and branch card/proximaomega-88; otherwise stop and say so. Never write in /Users/brianbruggeman/repos/mine/proxima itself or any sibling .wt/card/*.
Log dir: /Users/brianbruggeman/.cache/proxima-onnx/proximaomega-89/writer-2/ (mkdir -p it). Write your report to report.md there and print it as your final message (rules: checks with EXIT/N, anything not done). No /tmp.
Run git status --porcelain before your first edit and again before you report; touch only the files named below. Design: specs/omega-30k/cards/PROXIMAOMEGA-89.plan.md (read its Design section).
No cargo in this run.
## Task
Create only specs/omega-30k/parity-ledger.tsv. Two header lines starting `#` (columns: path, C-row), then exactly 86 data rows `path<TAB>C<n>`: every file from `git ls-files omega/tests | grep parity` (77, path as git prints it) and each of the 9 directories omega/src/{cuda,msl,wgsl}_{elementwise,leaf,reduce}_golden. Each row names one C-row C1..C24 from specs/omega-30k/SPEC.md:56-79 (read the table). Open each file's head (first 30 lines) and its omega:: imports; pick the row whose capability it exercises. Rule of thumb: *_golden dirs and block/codec/tiled-gemm/q*k render parities -> C11; driver files -> C1, or C5/C13 by content; wgpu_parity, metal_parity, backend_parity -> C1; plan_refit_parity -> C6; training_step_parity -> C20; cached_attention_* and attn_* -> C11 unless plan introspection (C23) or kv padding (C7); mlx/coreml files -> C22/C21; moe_*/expert_* -> C8 or C11 by content. No empty column, no row outside C1..C24. Touch no other file.
## End check (build-free)
grep -vc '^#' specs/omega-30k/parity-ledger.tsv   expect 86
awk -F'\t' '!/^#/ && ($2=="" || $2 !~ /^C([1-9]|1[0-9]|2[0-4])$/)' specs/omega-30k/parity-ledger.tsv | wc -l   expect 0
count of data-row paths failing `test -e` from the worktree   expect 0
Print the four numbers and `grep -v '^#' specs/omega-30k/parity-ledger.tsv | cut -f2 | sort | uniq -c`.
comm -3 <(awk -F'\t' '!/^#/{print $1}' specs/omega-30k/parity-ledger.tsv | sort) <({ git ls-files omega/tests | grep parity; find omega -type d -name '*_golden'; } | sort) | wc -l   expect 0 (the rows are exactly the 86 measured paths)
