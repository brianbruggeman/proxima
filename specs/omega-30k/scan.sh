#!/bin/sh
# regenerates specs/omega-30k/paths-base.txt: the consumer surface of omega, five scans, each line mapped to one capability row.
# a path no row claims prints as UNMAPPED; the count goes to stderr as UNMAPPED=<n> and the plan is sound only at 0.
# tools: git grep, grep, sed, sort, comm, awk. no perl, no python.
set -eu
top=$(git rev-parse --show-toplevel)
cd "$top"
mode=default
out=specs/omega-30k/paths-base.txt
if [ "${1:-}" = "--struct-literals" ]; then
  mode=struct
  out=$2
else
  out=${1:-specs/omega-30k/paths-base.txt}
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
scope='proxima-model-interop examples tools'

# s1: qualified paths (comment lines dropped, prefix stripped)
git grep -hE '(^|[^A-Za-z0-9_])(omega|proxima_omega)::' -- $scope | grep -vE '^[[:space:]]*//' |
  grep -oE '(omega|proxima_omega)::[A-Za-z0-9_:]+' | sed -E 's/^(proxima_)?omega:://' | sort -u > "$work/s1"

# s2: brace imports expanded, multi-line and nested groups
git grep -lE 'use (omega|proxima_omega)::' -- $scope > "$work/s2files"
xargs awk '
function expand(pre, body, file,    depth, cur, idx, ch, items, count, item, open, inner) {
  depth = 0; cur = ""; count = 0
  for (idx = 1; idx <= length(body); idx++) {
    ch = substr(body, idx, 1)
    if (ch == "{") depth++
    if (ch == "}") depth--
    if (ch == "," && depth == 0) { items[++count] = cur; cur = ""; continue }
    cur = cur ch
  }
  items[++count] = cur
  for (idx = 1; idx <= count; idx++) {
    item = items[idx]; gsub(/^[ \t]+|[ \t]+$/, "", item)
    if (item == "") continue
    open = index(item, "{")
    if (open > 0) {
      inner = substr(item, open + 1); sub(/\}[ \t]*$/, "", inner)
      expand(pre substr(item, 1, open - 1), inner, file)
    } else { sub(/[ \t]+as[ \t]+[A-Za-z0-9_]+$/, "", item); print file "\t" pre item }
  }
}
function scan(text, file,    rest, prefix, start, depth, pos, ch) {
  rest = text
  while (match(rest, /use[ ]+(proxima_)?omega::[A-Za-z0-9_:]*\{/)) {
    prefix = substr(rest, RSTART, RLENGTH)
    sub(/^use[ ]+(proxima_)?omega::/, "", prefix); sub(/\{$/, "", prefix)
    start = RSTART + RLENGTH; depth = 1; pos = start
    while (pos <= length(rest) && depth > 0) {
      ch = substr(rest, pos, 1)
      if (ch == "{") depth++
      if (ch == "}") depth--
      pos++
    }
    expand(prefix, substr(rest, start, pos - start - 1), file)
    rest = substr(rest, pos)
  }
}
FNR == 1 { if (text != "") scan(text, prev); text = ""; prev = FILENAME }
{ line = $0; sub(/\/\/.*/, "", line); text = text " " line }
END { if (text != "") scan(text, prev) }
' < "$work/s2files" | sort -u > "$work/s2raw"
awk -F'\t' '{ print $2 }' "$work/s2raw" | sort -u > "$work/s2"

# types: the first capitalised segment of every s1 and s2 entry (a later one is a variant), plus CandidateMeasurement (read as a method-chain result, never imported)
cat "$work/s1" "$work/s2" | awk -F'::' '{ for (idx = 1; idx <= NF; idx++) if ($idx ~ /^[A-Z]/) { print $idx; break } }' | sort -u > "$work/types.1"
{ cat "$work/types.1"; echo CandidateMeasurement; } | sort -u > "$work/types"

map_entries() {
cat > "$work/rules" <<'RULES'
C14	^Command::(Register|Step|Retire|Snapshot|ReleaseNames|ReleaseRanges|Shutdown)$
NOT-OMEGA	^Command::(Apply|Call|Daemon|Describe|Explain|Load|Model|Pipeline|Replay|Serve|Tensor|Verify|new)$
NOT-OMEGA	^(msl::)?Codec(::|$)
NOT-OMEGA	^DispatchType::as_mtl$
C24	^CapturedDispatch
C6	^Plan::(prime_row_template|set_encoded_outputs)$
C23	^Plan::(arena_peak_bytes|arena_slot_bytes|arena_slot_count|arena_transient_buffer_id|bound_symbols|dispatch_type|math_mode|numeric_policy|kernel_grids)$
C17	^MetalContext::transient_handles$
C16	^(MetalStageTotals|OpGpuTiming)\.
C2	^CandidateMeasurement\.
C15	^(RuntimeConfig|OwnerConfig)\.
C10	^(AttentionVariant|AttentionDispatchManifest)\.
C14	^(RegisterRequest|ResidentRef|Frame)\.
C11	^(GridSpec|CudaKernel|Target)\.
C1	^(Submission|PlacedPlanOptions)\.
C7	^DenseMmaInputLayout\.
C13	^(CudaDeviceSnapshot|Cuda)\.
C7	^(DenseMmaInputLayout|KvPaddingPolicy)
C13	^CudarcRuntime
C12	^Plan::(pipeline_resources|threadgroup_count|dynamic_threadgroup|buffer_binding|with_|replay|poison|without_prepass|prepass_only|transient|recorded_barriers|with_pipeline)
C17	^Plan::(arena_allocated_bytes|memory_info|kernel_keys|bound_buffer|allocated_bytes)
s2	::$
C11	^cached_attention_key_codec_for$
C17	resident_cache_bytes
C14	device_owner|OwnerConfig|owner_config|MetalContext|Registry|PlanLease|RegisterRequest|run_owner|DeviceHandle|OwnerFlow|StepOutcome|StepReply|ResidentRef|DeviceKey|Frame|Completion|Command
C19	Error|BackendError
C3	DispatchTimedOutcome|DispatchType|dispatch_timed|set_encoder_split|command_buffer_chunks|set_math_mode|op_timed|placements_execute_named|arena_encode_dispatch_finish|execute_plan_named_with_placements_dispatch
C4	placed_buffer|PlacedBuffer|move_placed|zero_placed
C5	carry|carried|park_cuda|drain_cuda|accept_cuda
C6	refit
C7	pads_kv|KvPaddingPolicy|DenseMmaInputLayout|kv_padding
C8	expert_source|expert_mapping|clear_expert
C9	checkpoint|release_resident|mark_resident|mark_plan_time|no_copy_alignment|page_size|warm_resident|weight_family|resident_identity|release_names|release_caller
C10	Attention|SelectionMode|attention_variant|renders_fused_cached_attention|EmitError::CachedAttention
C12	Grid2DForm|TiledGemmRejection|diagnose_tiled|layout_render|cached_attention_(row_tiled|kv_codecs)|pack_uniforms_for|pipeline_for|prepare_uniforms|pipeline_buffers_upload|prepare|encode_op|KindFilter
C13	::executes$|^executes$|CudaDriver|CudaPlan|CudaDeviceSnapshot|probe_|hip::|gpu_runtime|cuda::target|Target|GpuDriver::(for_target|from_config)|device_snapshot|WgpuPlan|plan_wgpu
C15	RuntimeConfig|MathMode|sized::|binding_policy|config::$|kernel_params
C16	OpGpuTiming|StageTotals|stage_totals|time_empty|captured|set_capture|flush_gpu|system_memory|memory_info|time_gpu|op_timed
C17	BLOCK_|UPLOADS|REUSES|MISSES|ALLOCATIONS|_cache_len|cache_lengths|current_allocated|allocated_bytes|mapping_buffer|mapping_offset|MAPPING_OFFSET|MISALIGNED|disk_cache_counts|kernel_identities|resident_buffer_count|key_audit|plan_arena|shape_footprint|block_copied|PLAN_HANDOFF|bound_buffer_bytes|kernel_keys|pipeline_identity
C18	cuda_kernel_cache|ptx_store|kernel_cache
C11	Codec|Binding|GridSpec|CudaKernel|emit|EmitDevice|device_row_store_dtype|msl::
C22	mlx
C21	coreml
C20	train
C2	candidate|CandidateMeasurement
C1	^(backend|execute|execute_plan|execute_plan_named|execute_plan_with_placements|execute_plan_named_with_placements_overlapping|lower|metal|plan|Plan|plan_named|plan_named_with_placed_inputs|plan_named_with_placed_inputs_laid_out)$
C1	^backend::(Engine|Engine::Gpu|execute_plan_named|GpuDriver|GpuDriver::Metal|is_cpu_plan|Plan|Plan::Cuda|Plan::Metal|plan_named|plan_named_exact|plan_named_exact_submitted|plan_named_submitted|plan_named_with_config|plan_named_with_config_submitted|PlanInputs|Submission|Submission::default)$
C1	^cpu_step::cpu_step_(binder|plan)$
C1	^metal::(PlacedPlanOptions|Plan|plan_named_with_config_and_placed_inputs)$
C1	^backend::self$
C1	^Engine::(Cpu|Gpu)$
C1	^GpuDriver::(Cuda|Metal)$
C1	^Plan::(Cuda|Metal)$
C1	^Submission::default$
C17	^GpuDriver::allocated_device_bytes$
C17	^Plan::rejoin_transient$
C6	^Plan::row_template_verdict$
NOT-OMEGA	^Engine::(Llama|LlamaInproc|Proxima)$
C1	^Engine::(from_env|name)$
C1	^GpuDriver::(admits_kv_cache|name|warm)$
RULES
awk -F'\t' '
FILENAME == ARGV[1] { count++; row[count] = $1; pattern[count] = $2; next }
{
  claimed = "UNMAPPED"
  for (idx = 1; idx <= count; idx++) if ($2 ~ pattern[idx]) { claimed = row[idx]; break }
  if (claimed == "UNMAPPED") { unmapped++; print $2 > "/dev/stderr" }
  print $1 "\t" $2 "\t" claimed
}
END { print "UNMAPPED=" unmapped + 0 > "/dev/stderr" }
' "$work/rules" -
}

struct_literals() {
  struct_out=$1
  alts=$(awk '$0 ~ /^[A-Z0-9_]+$/ { next } NF { printf "%s%s", sep, $0; sep = "|" }' "$work/types")
  git grep -lE "(^|[^A-Za-z0-9_])($alts)[[:space:]]*[{]" -- $scope > "$work/litfiles" || :
  xargs awk -v typesfile="$work/types" -v importsfile="$work/s2raw" -v altregex="$alts" '
  function repeated(ch, count,    out, idx) {
    out = ""
    for (idx = 0; idx < count; idx++) out = out ch
    return out
  }
  function spaces(count) {
    if (count <= 0) return ""
    return sprintf("%*s", count, "")
  }
  function skip_before(prefix,    s) {
    s = prefix
    sub(/[ \t]+$/, "", s)
    if (s ~ /->$/) return 1
    if (s ~ /(^|[^A-Za-z0-9_])(fn|impl|struct|enum|trait|for)$/) return 1
    return 0
  }
  function blank_line(s,    n, i, j, k, h, c, out, rest, p, nxt, total, closed) {
    n = length(s); i = 1; out = ""
    while (i <= n) {
      if (in_raw >= 0) {
        rest = substr(s, i); total = 0
        while (1) {
          p = index(rest, "\"")
          if (p == 0) { total += length(rest); break }
          if (substr(rest, p + 1, in_raw) == raw_hashes) { total += p + in_raw; in_raw = -1; break }
          total += p; rest = substr(rest, p + 1)
        }
        out = out spaces(total); i += total
      } else if (in_string) {
        j = i; closed = 0
        while (j <= n) {
          c = substr(s, j, 1)
          if (c == "\\") { j += 2; continue }
          if (c == "\"") { closed = 1; break }
          j++
        }
        if (closed) { out = out spaces(j - i + 1); i = j + 1; in_string = 0 }
        else { out = out spaces(n - i + 1); i = n + 1 }
      } else if (in_comment > 0) {
        j = i
        while (j <= n) {
          if (substr(s, j, 2) == "/*") { in_comment++; j += 2; continue }
          if (substr(s, j, 2) == "*/") { in_comment--; j += 2; if (in_comment == 0) break; continue }
          j++
        }
        if (in_comment == 0) { out = out spaces(j - i); i = j }
        else { out = out spaces(n - i + 1); i = n + 1 }
      } else {
        rest = substr(s, i)
        if (!match(rest, "[\"" sq "/r]")) { out = out rest; break }
        p = RSTART; c = substr(rest, p, 1)
        if (p > 1) { out = out substr(rest, 1, p - 1); i += p - 1 }
        if (c == "\"") { out = out " "; i++; in_string = 1 }
        else if (c == sq) {
          if (substr(s, i + 1, 1) == "\\") {
            j = i + 3
            while (j <= n && substr(s, j, 1) != sq) j++
            if (j <= n) { out = out spaces(j - i + 1); i = j + 1 }
            else { out = out sq; i++ }
          } else if (i + 2 <= n && substr(s, i + 2, 1) == sq) {
            out = out spaces(3); i += 3
          } else { out = out sq; i++ }
        } else if (c == "/") {
          nxt = substr(s, i + 1, 1)
          if (nxt == "/") { out = out spaces(n - i + 1); break }
          else if (nxt == "*") { out = out spaces(2); i += 2; in_comment = 1 }
          else { out = out "/"; i++ }
        } else if (c == "r") {
          k = i + 1; h = 0
          while (k <= n && substr(s, k, 1) == "#") { h++; k++ }
          if (k <= n && substr(s, k, 1) == "\"") {
            out = out spaces(k - i + 1); i = k + 1; in_raw = h; raw_hashes = repeated("#", h)
          } else { out = out "r"; i++ }
        } else { out = out c; i++ }
      }
    }
    return out
  }
  function emit_field(typ, item,    s, name, rest, colon) {
    s = item
    sub(/^[ \t\r\n]+/, "", s); sub(/[ \t\r\n]+$/, "", s)
    while (substr(s, 1, 1) == "#") {
      colon = index(s, "]")
      if (colon == 0) return
      s = substr(s, colon + 1)
      sub(/^[ \t\r\n]+/, "", s)
    }
    if (s == "" || substr(s, 1, 2) == "..") return
    if (!match(s, /^[A-Za-z_][A-Za-z0-9_]*/)) return
    name = substr(s, 1, RLENGTH)
    rest = substr(s, RLENGTH + 1)
    colon = index(rest, ":")
    if (rest ~ /^[ \t\r\n]*$/) {
      print typ "\t" typ "." name
    } else if (colon > 0 && substr(rest, colon + 1, 1) != ":" && substr(rest, 1, colon - 1) ~ /^[ \t\r\n]*$/) {
      print typ "\t" typ "." name
    }
  }
  function parse_literal(start_line, brace_col, typ, file,    L, pos, s, n, ch, brace, paren, bracket, item) {
    L = start_line; pos = brace_col + 1
    brace = 0; paren = 0; bracket = 0; item = ""
    while (L <= nlines) {
      s = bl[L]; n = length(s)
      while (pos <= n) {
        ch = substr(s, pos, 1)
        if (ch == "{") brace++
        else if (ch == "}") {
          if (brace == 0 && paren == 0 && bracket == 0) {
            emit_field(typ, item)
            return
          }
          if (brace > 0) brace--
        } else if (ch == "(") paren++
        else if (ch == ")") { if (paren > 0) paren-- }
        else if (ch == "[") bracket++
        else if (ch == "]") { if (bracket > 0) bracket-- }
        if (brace == 0 && paren == 0 && bracket == 0 && ch == ",") {
          emit_field(typ, item)
          item = ""
        } else {
          item = item ch
        }
        pos++
      }
      item = item " "
      L++; pos = 1
    }
  }
  function scan_line(L, file, s,    base, rest, pos, rlen, mlen, prev, k, segstart, last, n, b, mtext, name, adv) {
    n = length(s)
    base = 0; rest = s
    while (rest != "" && match(rest, /(omega|proxima_omega)::/)) {
      pos = base + RSTART; rlen = RLENGTH
      prev = (pos > 1) ? substr(s, pos - 1, 1) : ""
      if (prev !~ /[A-Za-z0-9_]/) {
        k = pos + rlen; last = ""
        while (k <= n) {
          if (substr(s, k, 1) !~ /[A-Za-z0-9_]/) break
          segstart = k
          while (k <= n && substr(s, k, 1) ~ /[A-Za-z0-9_]/) k++
          last = substr(s, segstart, k - segstart)
          if (substr(s, k, 2) == "::" && substr(s, k + 2, 1) ~ /[A-Za-z0-9_]/) { k += 2; continue }
          break
        }
        if ((last in valid) && !skip_before(substr(s, 1, pos - 1))) {
          b = k
          while (b <= n && substr(s, b, 1) ~ /[ \t]/) b++
          if (substr(s, b, 1) == "{") parse_literal(L, b, last, file)
        }
      }
      base = pos + rlen - 1
      rest = substr(s, pos + rlen)
    }
    base = 0; rest = s
    while (rest != "" && match(rest, "(" altregex ")[ \t]*[{]")) {
      pos = base + RSTART; mlen = RLENGTH
      prev = (pos > 1) ? substr(s, pos - 1, 1) : ""
      if (prev !~ /[A-Za-z0-9_:]/) {
        mtext = substr(rest, RSTART, RLENGTH)
        if (match(mtext, /[ \t{]/)) name = substr(mtext, 1, RSTART - 1)
        else name = mtext
        if (((file SUBSEP name) in imported) && !skip_before(substr(s, 1, pos - 1))) {
          b = pos + mlen - 1
          parse_literal(L, b, name, file)
        }
      }
      adv = pos + mlen
      base = adv - 1
      rest = substr(s, adv)
    }
  }
  function flush_file(    idx) {
    for (idx = 1; idx <= nlines; idx++) scan_line(idx, curfile, bl[idx])
  }
  BEGIN {
    sq = sprintf("%c", 39)
    while ((getline ln < typesfile) > 0) {
      if (ln == "" || ln ~ /^[A-Z0-9_]+$/) continue
      valid[ln] = 1
    }
    close(typesfile)
    while ((getline ln < importsfile) > 0) {
      p = index(ln, "\t"); if (p == 0) continue
      f = substr(ln, 1, p - 1); e = substr(ln, p + 1)
      sub(/^.*::/, "", e)
      imported[f SUBSEP e] = 1
    }
    close(importsfile)
    curfile = ""; nlines = 0
    in_raw = -1; in_string = 0; in_comment = 0
  }
  FNR == 1 {
    if (curfile != "") flush_file()
    curfile = FILENAME; nlines = 0
    in_raw = -1; in_string = 0; in_comment = 0
  }
  { bl[++nlines] = blank_line($0) }
  END { if (curfile != "") flush_file() }
  ' < "$work/litfiles" > "$work/literals"
  map_entries < "$work/literals" | awk -F'\t' 'BEGIN { OFS = "\t" } { field = substr($2, length($1) + 2); print $1, field, $3 }' | sort -u > "$work/struct-mapped"
  {
    printf '# PROXIMAOMEGA-89 struct literals: columns struct, field, row (C1..C24). regenerate: specs/omega-30k/scan.sh --struct-literals <out>\n'
    printf '# openers: expression position only; string literal contents blanked; qualified omega paths or bare types imported from omega by the file\n'
    cat "$work/struct-mapped"
  } > "$struct_out"
}

if [ "$mode" = "struct" ]; then
  struct_literals "$out"
  exit 0
fi

# names a consumer calls or reads
git grep -hoE '(\.|::)[a-z_][a-z_0-9]*\(' -- $scope | sed -E 's/^(\.|::)//; s/\($//' | sort -u > "$work/called"
git grep -hoE '\.[a-z_][a-z_0-9]*' -- $scope | sed -E 's/^\.//' | sort -u > "$work/dotted"

# s3: pub methods in impl blocks of those types, kept when a consumer calls the name
git ls-files 'omega/src/*.rs' > "$work/sources"
xargs awk '
FILENAME == ARGV[1] { types[$0] = 1; next }
FILENAME == ARGV[2] { called[$0] = 1; next }
FNR == 1 { cur = ""; depth = 0 }
{
  line = $0
  if (cur == "" && line ~ /^[ \t]*impl/) {
    rest = line; sub(/^[ \t]*impl(<[^>]*>)?[ ]+/, "", rest)
    if (rest ~ /^[A-Za-z0-9_:]+[ ]+for[ ]+/) sub(/^[A-Za-z0-9_:]+[ ]+for[ ]+/, "", rest)
    if (match(rest, /^[A-Z][A-Za-z0-9_]*/) && (substr(rest, 1, RLENGTH) in types)) { cur = substr(rest, 1, RLENGTH); depth = 0 }
  }
  if (cur != "") {
    if (line ~ /^[ \t]+pub (const )?(async )?fn [a-z_0-9]+/) {
      name = line; sub(/^[ \t]+pub (const )?(async )?fn /, "", name); sub(/[^a-z_0-9].*$/, "", name)
      key = cur "::" name
      if ((name in called) && !(key in seen)) { seen[key] = 1; print key }
    }
    opens = gsub(/\{/, "{", line); closes = gsub(/\}/, "}", line)
    depth += opens - closes
    if (depth <= 0 && closes > 0) cur = ""
  }
}
' "$work/types" "$work/called" < "$work/sources" | sort -u > "$work/s3"

# s4: pub fields of those types, kept when a consumer reads .field
xargs awk '
FILENAME == ARGV[1] { types[$0] = 1; next }
FILENAME == ARGV[2] { dotted[$0] = 1; next }
FNR == 1 { cur = "" }
{
  if ($0 ~ /^[ \t]*pub struct [A-Z][A-Za-z0-9_]*.*\{[ ]*$/) {
    name = $0; sub(/^[ \t]*pub struct /, "", name); sub(/[^A-Za-z0-9_].*$/, "", name)
    cur = (name in types) ? name : ""; next
  }
  if (cur != "") {
    if ($0 ~ /^[ \t]*\}/) { cur = ""; next }
    if ($0 ~ /^[ \t]+pub [a-z_0-9]+:/) {
      field = $0; sub(/^[ \t]+pub /, "", field); sub(/:.*$/, "", field)
      key = cur "." field
      if ((field in dotted) && !(key in seen)) { seen[key] = 1; print key }
    }
  }
}
' "$work/types" "$work/dotted" < "$work/sources" | sort -u > "$work/s4"

# s5: Type::Ident for every imported type, covering enum variants and fn paths written without parentheses; entries s3 already holds are dropped
alternation=$(paste -sd'|' "$work/types")
pattern="(^|[^A-Za-z0-9_])($alternation)::[A-Za-z_][A-Za-z0-9_]*"
git grep -hE "$pattern" -- $scope | grep -vE '^[[:space:]]*//' | grep -oE "$pattern" | sed -E 's/^[^A-Za-z]+//' | sort -u > "$work/s5.all"
comm -23 "$work/s5.all" "$work/s3" > "$work/s5"

# mapping: first matching rule wins; there is no catch-all, an unclaimed entry is UNMAPPED
{
  sed 's/^/s1\t/' "$work/s1"
  sed 's/^/s2\t/' "$work/s2"
  sed 's/^/s3\t/' "$work/s3"
  sed 's/^/s4\t/' "$work/s4"
  sed 's/^/s5\t/' "$work/s5"
} | map_entries > "$work/mapped"
{
  printf '# PROXIMAOMEGA-88 consumer surface. columns: scan, entry, row (C1..C24; a row of s2 is a brace-import prefix whose leaves are the s2 lines). regenerate: specs/omega-30k/scan.sh\n'
  printf '# s1: git grep -hE '"'"'(^|[^A-Za-z0-9_])(omega|proxima_omega)::'"'"' -- proxima-model-interop examples tools | grep -vE '"'"'^[[:space:]]*//'"'"' | grep -oE '"'"'(omega|proxima_omega)::[A-Za-z0-9_:]+'"'"' | sed -E '"'"'s/^(proxima_)?omega:://'"'"' | sort -u\n'
  printf '# s2: use omega::..{..} groups expanded by the awk expand() in scan.sh (multi-line, nested)\n'
  printf '# s3: pub methods in impl blocks of every imported omega type (omega/src/*.rs), kept when a consumer calls the name\n'
  printf '# s4: pub fields of every imported omega type, plus CandidateMeasurement, kept when a consumer reads .field\n'
  printf '# s5: Type::Ident over the imported type list (variants and fn paths without parentheses; comment lines dropped; entries s3 holds are dropped)\n'
  cat "$work/mapped"
} > "$out"
