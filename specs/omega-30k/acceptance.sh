#!/bin/sh
# PROXIMAOMEGA-88 acceptance: one line per criterion, "O<k> ok <measured>" or "O<k> open <measured> want <target>".
# Never builds. Criteria that need a build or a model run (O3, O5, O6 builds) read the logs the cards recorded.
# git grep exit 1 (no match) is a valid zero; exit 2 or more aborts.
cd "$(git rev-parse --show-toplevel)" || exit 2
d=specs/omega-30k
openn=0
base=86351f7bc

omega_grep() {
  out=$(git grep -hE "$1" -- 'omega/*.rs' ':!omega/src/leaf' ':!omega/src/ffi' ':!omega/build.rs')
  rc=$?
  if [ "$rc" -gt 1 ]; then echo "git grep failed rc=$rc" >&2; exit 2; fi
  printf '%s\n' "$out"
}
count() { awk 'NF{n++} END{print n+0}'; }
report() { # name measured want_ok(0/1) target
  if [ "$3" -eq 1 ]; then echo "$1 ok $2"; else echo "$1 open $2 want $4"; openn=$((openn + 1)); fi
}

o1=$(git ls-files omega | xargs cat | wc -l | tr -d ' ')
if [ "$o1" -le 31500 ]; then ok=1; else ok=0; fi
report O1 "$o1" $ok "<= 31500"

o2=$(git diff --numstat "$base" HEAD -- . ':!omega' ':!specs/omega-30k' | awk '{a+=$1; d+=$2; n+=1} END{print n+0, a-d}')
n2=${o2% *}; net2=${o2#* }
if [ "$n2" -ge 1 ] && [ "$net2" -le 0 ]; then ok=1; else ok=0; fi
report O2 "n=$n2 added-minus-deleted=$net2" $ok "n >= 1 and added-minus-deleted <= 0"

mac=$(grep -hF 'capabilities=24  cells host=mac ' "$d/O3-mac.txt" 2>/dev/null | tail -1)
ver=$(grep -hF 'capabilities=24  cells host=versailles ' "$d/O3-versailles.txt" 2>/dev/null | tail -1)
macwant='capabilities=24  cells host=mac cpu=5 metal=20 cuda=0 wgpu=8 coreml=1 mlx=1 hip-listed=0 nodevice=0 passed=35 failed=0'
verwant='capabilities=24  cells host=versailles cpu=5 metal=0 cuda=16 wgpu=8 coreml=0 mlx=0 hip-listed=3 nodevice=0 passed=29 failed=0'
veralt='capabilities=24  cells host=versailles cpu=5 metal=0 cuda=16 wgpu=0 coreml=0 mlx=0 hip-listed=3 nodevice=8 passed=21 failed=0'
if [ "$mac" = "$macwant" ] && { [ "$ver" = "$verwant" ] || [ "$ver" = "$veralt" ]; }; then ok=1; else ok=0; fi
report O3 "mac=[${mac:-none}] versailles=[${ver:-none}]" $ok "mac passed=35 failed=0 and versailles passed=29 failed=0 (O3-mac.txt, O3-versailles.txt)"

araw=$(git grep -hE 'feature = "(metal|cuda|wgpu|hip|coreml|mlx|cpu)|target_os|cfg\((all|any|not|target_|proxima_)|GpuDriver::|Driver::|Engine::|match engine|is_metal|Device::(Cpu|Metal|Cuda|Wgpu|Hip|Coreml|Mlx)|Backend::|Target::' -- 'omega/*.rs' ':!omega/src/leaf' ':!omega/src/ffi' ':!omega/build.rs'); rc=$?
if [ "$rc" -gt 1 ]; then echo "git grep failed rc=$rc" >&2; exit 2; fi
a=$(printf '%s\n' "$araw" | count)
braw=$(git grep -hE 'feature[[:space:]]*=' -- 'omega/*.rs' ':!omega/src/leaf' ':!omega/src/ffi' ':!omega/build.rs'); rc=$?
if [ "$rc" -gt 1 ]; then echo "git grep failed rc=$rc" >&2; exit 2; fi
btok=$(printf '%s\n' "$braw" | grep -oE 'feature[[:space:]]*=[[:space:]]*"[a-zA-Z0-9_+-]+"' || true)
b=$(printf '%s\n' "$btok" | { grep -vE '"(std|instrument|train|alloc)"$' || true; } | count)
craw=$(git grep -hE '(cfg!|cfg_attr)\(' -- 'omega/*.rs' ':!omega/src/leaf' ':!omega/src/ffi' ':!omega/build.rs'); rc=$?
if [ "$rc" -gt 1 ]; then echo "git grep failed rc=$rc" >&2; exit 2; fi
c=$(printf '%s\n' "$craw" | { grep -vxF '#![cfg_attr(not(feature = "std"), no_std)]' || true; } | count)
mraw=$(git grep -niE '(==|!=|=>|starts_with|ends_with|contains|matches!|eq_ignore_ascii_case)[^;]*"[^"]*(gemma|granite|qwen|llama)|"[^"]*(gemma|granite|qwen|llama)[^"]*"\s*(=>|[|])' -- 'omega/*.rs'); rc=$?
if [ "$rc" -gt 1 ]; then echo "git grep failed rc=$rc" >&2; exit 2; fi
m=$(printf '%s\n' "$mraw" | count)
praw=$(git grep -nE 'cfg\((not\()?proxima_' -- 'omega/*.rs'); rc=$?
if [ "$rc" -gt 1 ]; then echo "git grep failed rc=$rc" >&2; exit 2; fi
p=$(printf '%s\n' "$praw" | count)
items=$(awk -F'|' '!/^#/{n++} END{print n+0}' "$d/surface-tip.txt")
uses=$(git grep -hE '^pub use ' -- omega/src/lib.rs | count)
mods=$(git grep -hE '^pub mod ' -- omega/src/lib.rs | count)
decl=$(git grep -hE '^[[:space:]]*pub (const |async |unsafe )*(fn|struct|enum|trait|type|const|static)[[:space:]]' -- 'omega/src/*.rs' ':!omega/src/ffi' | count)
if [ -f "$d/surface-diff.txt" ]; then sdiff=$(wc -l < "$d/surface-diff.txt" | tr -d " "); else sdiff=none; fi
if [ "$a$b$c$m$p" = 00000 ] && [ "$sdiff" = 0 ] && [ "$items" -le 200 ] && [ "$uses" -le 3 ] && [ "$mods" -le 8 ] && [ "$decl" -le 200 ]; then ok=1; else ok=0; fi
report O4 "A=$a B=$b cfg-macro=$c C=$m proxima_cfg=$p surface-items=$items pub-use=$uses pub-mod=$mods pub-decls=$decl surface-diff-lines=$sdiff" $ok "surface-diff-lines=0 A=0 B=0 cfg-macro=0 C=0 proxima_cfg=0 surface-items<=200 pub-use<=3 pub-mod<=8 pub-decls<=200"

if [ -f "$d/O5-base.tsv" ] && [ -f "$d/O5-tip.tsv" ]; then
  r5=$(sh "$d/O5-compare.sh" "$d/O5-base.tsv" "$d/O5-tip.tsv" 2>&1 | tail -1)
  keys=$(awk -F'\t' '!/^#/{k[$2 FS $4 FS $5 FS $6]++; n++} END{print n+0, length(k)}' "$d/O5-tip.tsv")
else
  r5=none; keys="no O5-tip.tsv"
fi
if [ "$r5" = "O5 ok" ] && [ "$keys" = "48 48" ]; then ok=1; else ok=0; fi
report O5 "compare=[$r5] tip-keys=[$keys]" $ok "compare=[O5 ok] tip-keys=[48 48]"

rows=$(grep -c '"proxima-omega:' scripts/feature-target-gate.sh)
rc=$?
if [ "$rc" -gt 1 ]; then echo "grep failed rc=$rc" >&2; exit 2; fi
gate=$(grep -E '^== proxima-omega ' "$d/O6-gate.txt" 2>/dev/null | grep -v 'fixture tests' | grep -cE ' \.\.\. ok( |$)')
nothing=$(grep -c SELECTED-NOTHING "$d/O6-gate.txt" 2>/dev/null)
verdict=$(grep -c '^feature-target-gate: ok (' "$d/O6-gate.txt" 2>/dev/null)
rowfail=$(grep -cE '^== .* \.\.\. FAIL' "$d/O6-gate.txt" 2>/dev/null)
allfail=$(grep -c FAILED "$d/O6-gate-all.txt" 2>/dev/null)
allexit=$(grep -c '^exit=0$' "$d/O6-gate-all.txt" 2>/dev/null)
fin=$(grep -c 'Finished' "$d/O6-checks.txt" 2>/dev/null)
if [ -f "$d/rewrite-table.tsv" ]; then
  rw=$(awk -f "$d/check-rewrites.awk" "$d/paths-base.txt" "$d/surface-tip.txt" "$d/rewrite-table.tsv" 2>&1 | tail -1)
else
  rw="no rewrite-table.tsv"
fi
if [ -f "$d/paths-tip.txt" ]; then tipun=$(grep -c "^UNMAPPED=0$" "$d/paths-tip.txt"); tipbad=$(grep -cE "^UNMAPPED=[1-9]" "$d/paths-tip.txt"); else tipun=0; tipbad=none; fi
if [ "$rows" -eq 14 ] && [ "${gate:-0}" -eq 14 ] && [ "${nothing:-1}" -eq 0 ] && [ "${verdict:-0}" -eq 1 ] && [ "${rowfail:-1}" -eq 0 ] && [ "${allfail:-1}" -eq 0 ] && [ "${allexit:-0}" -eq 1 ] && [ "${fin:-0}" -eq 5 ] && [ "$rw" = "729 0" ] && [ "$tipun" -eq 1 ] && [ "$tipbad" = 0 ]; then ok=1; else ok=0; fi
report O6 "gate-rows=$rows gate-ok=${gate:-0} selected-nothing=${nothing:-none} gate-verdict-ok=${verdict:-0} row-fail=${rowfail:-none} gate-all-failed=${allfail:-none} gate-all-exit0=${allexit:-0} cargo-check-finished=${fin:-0} rewrites=[$rw] tip-unmapped0=$tipun tip-unmapped-bad=$tipbad" $ok "gate-rows=14 gate-ok=14 selected-nothing=0 gate-verdict-ok=1 row-fail=0 gate-all-failed=0 gate-all-exit0=1 cargo-check-finished=5 rewrites=[729 0] tip-unmapped0=1 tip-unmapped-bad=0 (paths-tip.txt, O6-gate.txt, O6-gate-all.txt, O6-checks.txt)"

nxt=$(git grep -nE 'packed_row_multi_row_index32_ab|selection_fold_parity|onnx_door_bge|onnx_door_generic' -- .config/nextest.toml | wc -l | tr -d ' ')
alloc=$(git ls-files omega/tests | grep -c alloc_count)
cell=$(git grep -c 'c17_alloc_counts' -- omega/tests | awk -F: '{n+=$2} END{print n+0}')
bad=0
for cite in $(git grep -hoE 'omega/(src|tests|examples|benches)/[A-Za-z0-9_./-]+(@86351f7bc)?' -- . ':!omega' ':!specs/omega-30k' | sed 's/[.,;:)]*$//' | grep -v '@86351f7bc$' | sort -u); do
  git cat-file -e "HEAD:$cite" 2>/dev/null || bad=$((bad + 1))
done
if [ "$nxt" -eq 0 ] && [ "$alloc" -eq 0 ] && [ "$cell" -ge 1 ] && [ "$bad" -eq 0 ]; then ok=1; else ok=0; fi
report R14 "nextest-dead=$nxt alloc-files=$alloc c17-cell=$cell unresolved-repo-cites=$bad" $ok "nextest-dead=0 alloc-files=0 c17-cell>=1 unresolved-repo-cites=0"

[ "$openn" -eq 0 ] || exit 1
