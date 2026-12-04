#!/usr/bin/env bash
# produces a per-workload absolute-perf coverage map for proxima across every
# bench category. comparison vs alternative implementations lives in
# bench-vs-{hyper,pingora,rayon,ggml}. runtime variance lives in bench-proxima-runtimes.
#
# usage: scripts/bench-proxima.sh
#
# outputs: benches/RESULTS_bench-proxima_<platform>.md

# SC2129 is a style note on the per-section header printfs, which interleave with
# the run_bench rows that also append to RESULTS, so they cannot share one redirect.
# shellcheck disable=SC2129
set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=./_bench-common.sh
source "${script_dir}/_bench-common.sh"

# every bench is built with the required-features of its own [[bench]] entry,
# in the package that declares it. the old shared umbrella list named `http`,
# which is not a feature of proxima-lib, and omitted http1/http2/http-hyper,
# which h2_dispatch, h1_streaming and network_throughput require.
ROOT_PKG="proxima-lib"          # [[bench]] entries in Cargo.toml (root)
PROTOCOLS_PKG="proxima-protocols" # [[bench]] entries in proxima-protocols/Cargo.toml

crate_dir="$(cd "$script_dir/.." && pwd)"
cd "$crate_dir"

PLATFORM="$(detect_platform)"

RESULTS="benches/RESULTS_bench-proxima_${PLATFORM}.md"
CRITERION_DIR="${CARGO_TARGET_DIR:-target}/criterion"
LOGS_DIR="/tmp/bench-proxima-logs"
mkdir -p "$LOGS_DIR"

printf 'bench-proxima: platform=%s\n' "$PLATFORM"
printf 'output:   %s\n' "$RESULTS"

# extract_stats <estimates_json_path>
# prints: "<formatted_time> <cov_pct>" or "pending n/a" if file absent
extract_stats() {
  local json_path="$1"
  local mean_ns cov formatted
  mean_ns="$(extract_mean_ns "$json_path")"
  cov="$(extract_cov "$json_path")"
  formatted="$(format_time_ns "$mean_ns")"
  printf '%s %s\n' "$formatted" "$cov"
}

# run one bench and append its result rows to RESULTS
# usage: run_bench <category> <package> <bench_name> <features> [filter]
#   package   the -p the [[bench]] entry lives in: proxima-lib (root Cargo.toml)
#             or proxima-protocols (proxima-protocols/Cargo.toml)
#   features  comma list = that entry's required-features (plus any optional
#             arms the bench cfg-gates on); "" when the entry requires none
run_bench() {
  local category="$1"
  local package="$2"
  local bench_name="$3"
  local features="$4"
  local filter="${5:-}"
  local baseline="bench-proxima-${bench_name}"
  local stamp="${LOGS_DIR}/${bench_name}.stamp"

  printf -- '--- %s / %s (%s, features: %s)%s ---\n' \
    "$category" "$bench_name" "$package" "${features:-none}" "${filter:+ (filter: $filter)}"

  # proxima-protocols keeps its default `alloc` tier (its protocol features such
  # as dns/redis/hpack only add link-alloc, and the codecs the benches drive
  # use Vec); proxima-lib is built from --no-default-features plus the entry's list
  local default_flags=(--no-default-features)
  if [[ "$package" == "$PROTOCOLS_PKG" ]]; then
    default_flags=()
  fi

  : > "$stamp"
  run_bench_logged "$bench_name" "${LOGS_DIR}/${bench_name}.log" \
    cargo bench -p "$package" ${default_flags[@]+"${default_flags[@]}"} ${features:+--features "$features"} \
    --bench "$bench_name" -- ${filter:+"$filter"} --save-baseline "$baseline"

  # criterion writes: <target>/criterion/<group>/<arm>/<baseline>/estimates.json;
  # only files newer than the stamp, from this bench's own baseline, count
  local found=0 estimates_json arm_dir label formatted cov
  while IFS= read -r -d '' estimates_json; do
    arm_dir="$(dirname "$(dirname "$estimates_json")")"
    label="${arm_dir#"${CRITERION_DIR}"/}"
    read -r formatted cov < <(extract_stats "$estimates_json")
    printf '| %s | mean | %s | pending | %s | %s |\n' \
      "$label" "$formatted" "$cov" "$bench_name" >> "$RESULTS"
    found=$((found + 1))
  done < <(find "$CRITERION_DIR" -path "*/${baseline}/estimates.json" -newer "$stamp" -print0 2>/dev/null)

  if [[ $found -eq 0 ]]; then
    printf '| %s | mean | NO RESULT (see %s) | pending | n/a | %s |\n' \
      "$bench_name" "${LOGS_DIR}/${bench_name}.log" "$bench_name" >> "$RESULTS"
  fi
}

# ── initialise results file ──────────────────────────────────────────────────

cat > "$RESULTS" << HEADER
# proxima bench results — ${PLATFORM}

Absolute proxima performance across every workload category using the
each bench's own required-features. No comparison axis — see bench-vs-{hyper,pingora,rayon}
for competitive numbers. Protocol benches are \`-p ${PROTOCOLS_PKG}\`, the rest \`-p ${ROOT_PKG}\`;
the per-bench feature list is the run_bench call in this script.

$(provenance_block)

---

HEADER

# ── HTTP wire ────────────────────────────────────────────────────────────────

printf '## HTTP wire\n\n' >> "$RESULTS"
printf '| workload | metric | %s | linux | unit | bench file |\n' "$PLATFORM" >> "$RESULTS"
printf '|----------|--------|-----|-------|------|------------|\n' >> "$RESULTS"

# Cargo.toml: h1_dispatch declares no required-features but uses proxima::h1,
# which lib.rs gates on http1 / http1-native / http-prime-deps
run_bench "http-wire" "$ROOT_PKG" h1_dispatch "http1"
run_bench "http-wire" "$ROOT_PKG" h2_dispatch "http2,tls"
run_bench "http-wire" "$ROOT_PKG" h3_dispatch "http3,http3-quinn-compat"
run_bench "http-wire" "$ROOT_PKG" h2_native_vs_h2_crate "http2,tokio"
run_bench "http-wire" "$ROOT_PKG" h2_native_vs_h2_crate_e2e "http2,tokio,http1"
run_bench "http-wire" "$ROOT_PKG" h2_native_vs_h2_crate_alloc "http2,tokio,http-hyper"

# streaming benches: p50 / p99 / p999 columns
printf '\n### HTTP streaming (p50 / p99 / p999)\n\n' >> "$RESULTS"
printf '| workload | p50 (%s) | p99 (%s) | p999 (%s) | p50 linux | p99 linux | p999 linux | unit | bench file |\n' \
  "$PLATFORM" "$PLATFORM" "$PLATFORM" >> "$RESULTS"
printf '|----------|----------|----------|-----------|-----------|-----------|------------|------|------------|\n' >> "$RESULTS"

run_bench "http-wire/streaming" "$ROOT_PKG" h1_streaming "http-hyper"
run_bench "http-wire/streaming" "$ROOT_PKG" h2_streaming "http2,tls"
run_bench "http-wire/streaming" "$ROOT_PKG" h2_streaming_responses "http2,runtime-tokio,http-hyper"
run_bench "http-wire/streaming" "$ROOT_PKG" h2_tail_scaling "http2,runtime-tokio,http-hyper"
run_bench "http-wire/streaming" "$ROOT_PKG" h3_streaming "http3,http3-quinn-compat"
run_bench "http-wire/streaming" "$ROOT_PKG" h2_native_vs_h2_crate_tail "http2,tokio,http1"
run_bench "http-wire/streaming" "$ROOT_PKG" h3_streaming_responses "http3,runtime-tokio,http3-quinn-compat"
run_bench "http-wire/streaming" "$ROOT_PKG" h3_tail_scaling "http3,runtime-tokio,http3-quinn-compat"
run_bench "http-wire/streaming" "$ROOT_PKG" h3_tail_multi_conn "http3,runtime-tokio,http3-quinn-compat"

# ── sans-IO parsers ──────────────────────────────────────────────────────────

printf '\n## sans-IO parsers\n\n' >> "$RESULTS"
printf '| workload | metric | %s | linux | unit | bench file |\n' "$PLATFORM" >> "$RESULTS"
printf '|----------|--------|-----|-------|------|------------|\n' >> "$RESULTS"

# proxima-protocols/Cargo.toml: hpack_integer:476 hpack_huffman:481
# hpack_static_table:486 hpack_block:491 bench_websocket_frame:466 bench_dns:392
# bench_protobuf_wire:456
run_bench "sans-io" "$PROTOCOLS_PKG" hpack_block "hpack-alloc"
run_bench "sans-io" "$PROTOCOLS_PKG" hpack_huffman "hpack"
run_bench "sans-io" "$PROTOCOLS_PKG" hpack_integer "hpack"
run_bench "sans-io" "$PROTOCOLS_PKG" hpack_static_table "hpack"
run_bench "sans-io" "$ROOT_PKG" h2_native_frame "http2,tokio"
run_bench "sans-io" "$PROTOCOLS_PKG" bench_websocket_frame "websocket_frame"
run_bench "sans-io" "$PROTOCOLS_PKG" bench_dns "dns"
run_bench "sans-io" "$PROTOCOLS_PKG" bench_protobuf_wire "protobuf_wire"
run_bench "sans-io" "$ROOT_PKG" proxy_protocol_parse ""
run_bench "sans-io" "$ROOT_PKG" simd_json_decode ""

# ── state protocols ──────────────────────────────────────────────────────────

printf '\n## state protocols\n\n' >> "$RESULTS"
printf '| workload | metric | %s | linux | unit | bench file |\n' "$PLATFORM" >> "$RESULTS"
printf '|----------|--------|-----|-------|------|------------|\n' >> "$RESULTS"

# proxima-protocols/Cargo.toml: bench_redis:565 bench_memcached:426 bench_mqtt:411
# bench_amqp:416 bench_kafka:421 bench_grpc_framing:446
run_bench "state-protocols" "$PROTOCOLS_PKG" bench_redis "redis"
run_bench "state-protocols" "$PROTOCOLS_PKG" bench_memcached "memcached"
run_bench "state-protocols" "$PROTOCOLS_PKG" bench_mqtt "mqtt"
run_bench "state-protocols" "$PROTOCOLS_PKG" bench_amqp "amqp"
run_bench "state-protocols" "$PROTOCOLS_PKG" bench_kafka "kafka"
run_bench "state-protocols" "$PROTOCOLS_PKG" bench_grpc_framing "grpc_framing"
run_bench "state-protocols" "$ROOT_PKG" bench_ws_upstream "websocket-upstream,tokio"
run_bench "state-protocols" "$ROOT_PKG" bench_h3_upstream "h3-upstream"

# ── scheduling ───────────────────────────────────────────────────────────────

printf '\n## scheduling\n\n' >> "$RESULTS"
printf '| workload | metric | %s | linux | unit | bench file |\n' "$PLATFORM" >> "$RESULTS"
printf '|----------|--------|-----|-------|------|------------|\n' >> "$RESULTS"

SCHED_FEATURES="runtime-tokio,runtime-prime-executor,runtime-prime-inbox-alloc,runtime-prime-reactor,runtime-prime-bgpool"
run_bench "scheduling" "$ROOT_PKG" bench_spawn_burst "$SCHED_FEATURES"
run_bench "scheduling" "$ROOT_PKG" bench_open_loop_driver "runtime-tokio"
run_bench "scheduling" "$ROOT_PKG" bench_fairness_imbalanced "${SCHED_FEATURES},http2,tcp,http1"
run_bench "scheduling" "$ROOT_PKG" bench_timer "runtime-prime-timer,runtime-tokio"
run_bench "scheduling" "$ROOT_PKG" bench_reactor "runtime-prime-reactor,runtime-tokio"
run_bench "scheduling" "$ROOT_PKG" bench_local_executor "runtime-prime-executor,runtime-prime-inbox-alloc,runtime-tokio"
run_bench "scheduling" "$ROOT_PKG" bench_h2_spawn_blocking "${SCHED_FEATURES},http2,tcp,http1"

# ── channels ─────────────────────────────────────────────────────────────────

printf '\n## channels\n\n' >> "$RESULTS"
printf '| workload | metric | %s | linux | unit | bench file |\n' "$PLATFORM" >> "$RESULTS"
printf '|----------|--------|-----|-------|------|------------|\n' >> "$RESULTS"

# bench_inbox has multiple arms — filter to proxima arm only
run_bench "channels" "$ROOT_PKG" bench_inbox "runtime-prime-inbox-alloc,runtime-tokio" "proxima"

# ── bgpool ────────────────────────────────────────────────────────────────────

printf '\n## bgpool\n\n' >> "$RESULTS"
printf '| workload | metric | %s | linux | unit | bench file |\n' "$PLATFORM" >> "$RESULTS"
printf '|----------|--------|-----|-------|------|------------|\n' >> "$RESULTS"

# bench_background_pool has multiple arms — filter to proxima arm only
# required-features plus the bgpool-par / bgpool-async arms the bench cfg-gates on
run_bench "bgpool" "$ROOT_PKG" bench_background_pool \
  "runtime-prime-bgpool-rayon,rayon,runtime-tokio,runtime-prime-bgpool-par,runtime-prime-bgpool-async" "proxima"

# ── pipeline ────────────────────────────────────────────────────────────────

printf '\n## pipeline\n\n' >> "$RESULTS"
printf '| workload | metric | %s | linux | unit | bench file |\n' "$PLATFORM" >> "$RESULTS"
printf '|----------|--------|-----|-------|------|------------|\n' >> "$RESULTS"

for bench in tee_backpressure tee_sink_primitives substrate_dispatch \
             hot_apply_build swap_under_load; do
  run_bench "pipeline" "$ROOT_PKG" "$bench" "tokio"
done

# ── end-to-end ────────────────────────────────────────────────────────────────

printf '\n## end-to-end\n\n' >> "$RESULTS"
printf '| workload | metric | %s | linux | unit | bench file |\n' "$PLATFORM" >> "$RESULTS"
printf '|----------|--------|-----|-------|------|------------|\n' >> "$RESULTS"

run_bench "e2e" "$ROOT_PKG" request_path "tokio"
run_bench "e2e" "$ROOT_PKG" network_throughput "http1,tcp,http-hyper"
run_bench "e2e" "$ROOT_PKG" per_core_vs_arcswap ""
run_bench "e2e" "$ROOT_PKG" perf_audit "tokio"

# ── done ──────────────────────────────────────────────────────────────────────

printf '\n---\nRun completed: %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" >> "$RESULTS"
printf 'bench-proxima complete. results: %s\n' "$RESULTS"

report_bench_failures
