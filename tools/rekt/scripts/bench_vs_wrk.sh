#!/usr/bin/env bash
# rekt vs wrk vs hey, all against the same fixed target (examples/bench_target).
# rekt drives THREADS one-core prime runtimes, each with CONNECTIONS keep-alive
# clients; wrk uses -tTHREADS -c(THREADS*CONNECTIONS). measures completed
# requests/sec — load-generator efficiency, not the server.
#
# NOTE the localhost target caps near ~150k req/s (loopback + a userspace
# server); above that both tools are server-bound. for per-core generator
# efficiency read the THREADS=1 row.
#
#   scripts/bench_vs_wrk.sh [connections_per_thread] [duration_secs] [threads] [port]
#
# env: TRIALS=3  every tool runs TRIALS times; the reported rps is the median
# across all trials (with CoV), never the last trial. the results file,
# benches/RESULTS_vs_wrk_<platform>.md, starts with the provenance block from
# scripts/_bench-common.sh (date, machine, load at start, commit + dirty
# marker, rustc). needs jq and curl; wrk and hey are optional arms.
set -euo pipefail

CONNECTIONS="${1:-25}"
DURATION="${2:-5}"
THREADS="${3:-1}"
PORT="${4:-8080}"
TRIALS="${TRIALS:-3}"
URL="http://127.0.0.1:${PORT}/"
TOTAL_CONNS=$((CONNECTIONS * THREADS))

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=../../../scripts/_bench-common.sh
source "${ROOT}/../../scripts/_bench-common.sh"
# captured before any build so the load average is the box at start, not ours
PROVENANCE="$(provenance_block)"
command -v jq >/dev/null || { echo "jq not found"; exit 1; }
PLATFORM="$(uname -s | tr '[:upper:]' '[:lower:]')-$(uname -m)"
RESULTS="${ROOT}/benches/RESULTS_vs_wrk_${PLATFORM}.md"
WORK_DIR="$(mktemp -d)"
SERVER_PID=""
trap '[[ -n "${SERVER_PID}" ]] && kill "${SERVER_PID}" 2>/dev/null || true; rm -rf "${WORK_DIR}"' EXIT

# proxima-rekt is a workspace member, so its target dir is the workspace's, not tools/rekt/target
TARGET_DIR="${CARGO_TARGET_DIR:-$(cd "${ROOT}" && cargo metadata --format-version 1 --no-deps | jq -r .target_directory)}"
SERVER_BIN="${TARGET_DIR}/release/examples/bench_target"
REKT_BIN="${TARGET_DIR}/release/examples/rekt_load"

echo "building (release)..."
(cd "${ROOT}" && cargo build --release -p proxima-rekt --example bench_target >/dev/null)
(cd "${ROOT}" && cargo build --release -p proxima-rekt --features scheduler --example rekt_load >/dev/null)

# port-squat guard: a stale listener silently benches the wrong server
if lsof -nP -iTCP:"${PORT}" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "port ${PORT} already has a listener; refusing to bench" >&2
  exit 1
fi

echo "starting target on ${URL} ..."
"${SERVER_BIN}" "127.0.0.1:${PORT}" >"${WORK_DIR}/bench_target.log" 2>&1 &
SERVER_PID=$!
sleep 1

# warm up the target / connections
curl -s -o /dev/null "${URL}" || { echo "target not responding"; exit 1; }

# median_and_cov <values...>: "median cov%" across all values
median_and_cov() {
  printf '%s\n' "$@" | sort -n | awk '
    { values[NR] = $1; sum += $1 }
    END {
      median = (NR % 2) ? values[(NR + 1) / 2] : (values[NR / 2] + values[NR / 2 + 1]) / 2
      mean = sum / NR
      for (i = 1; i <= NR; i++) varsum += (values[i] - mean) ^ 2
      cov = (mean > 0 && NR > 1) ? sqrt(varsum / (NR - 1)) / mean * 100 : 0
      printf "%.0f %.1f\n", median, cov
    }'
}

# run_arm <label> <rps-extractor-field-sep> <command...>: runs TRIALS times,
# appends "label | median | cov | trials" to the results table. a trial with no
# parsable rps is a hard failure, not a zero.
run_arm() {
  local label="$1" sep="$2"
  shift 2
  local rps_list=() trial out rps
  for trial in $(seq 1 "${TRIALS}"); do
    out="${WORK_DIR}/${label// /_}-${trial}.log"
    "$@" > "${out}" 2>&1 || { echo "${label}: trial ${trial} failed, see output below" >&2; cat "${out}" >&2; exit 1; }
    rps="$(awk -F"${sep}" '/Requests\/sec/ { gsub(/[ \t]/, "", $NF); print $NF; exit }' "${out}")"
    [[ -n "${rps}" ]] || { echo "${label}: no Requests/sec in trial ${trial}" >&2; cat "${out}" >&2; exit 1; }
    rps_list+=("${rps}")
    grep -E 'Socket errors' "${out}" | sed 's/^/  /' || true
  done
  local median cov
  read -r median cov < <(median_and_cov "${rps_list[@]}")
  echo "${label}: ${median} rps (cov ${cov}%) over ${TRIALS} trial(s): ${rps_list[*]}"
  printf '| %s | %s | %s | %s |\n' "${label}" "${median}" "${cov}" "${rps_list[*]}" >> "${WORK_DIR}/rows.md"
}

echo
echo "${THREADS} thread(s) x ${CONNECTIONS} conns = ${TOTAL_CONNS} connections, ${DURATION}s x ${TRIALS} trial(s)"

run_arm "rekt" ": " "${REKT_BIN}" "${URL}" "${CONNECTIONS}" "${DURATION}" "${THREADS}"

if command -v wrk >/dev/null 2>&1; then
  run_arm "wrk -t${THREADS} -c${TOTAL_CONNS}" ":" wrk -t"${THREADS}" -c"${TOTAL_CONNS}" -d"${DURATION}s" "${URL}"
fi

if command -v hey >/dev/null 2>&1; then
  run_arm "hey -c${TOTAL_CONNS}" ":" hey -c "${TOTAL_CONNS}" -z "${DURATION}s" "${URL}"
fi

{
  echo "# rekt vs wrk vs hey against bench_target (${PLATFORM})"
  echo
  echo "${PROVENANCE}"
  echo "- load: ${THREADS} thread(s) x ${CONNECTIONS} conns = ${TOTAL_CONNS} connections, ${DURATION}s, ${TRIALS} trial(s); rps is the median across all trials"
  echo "- target: examples/bench_target (fixed 2-byte keep-alive response), loopback"
  echo
  echo "| tool | rps (median) | cov% | per-trial rps |"
  echo "|---|---|---|---|"
  cat "${WORK_DIR}/rows.md"
} > "${RESULTS}"

echo
echo "results written to ${RESULTS}"
