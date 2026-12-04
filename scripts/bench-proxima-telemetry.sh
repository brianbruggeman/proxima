#!/usr/bin/env bash
# head-to-head bench map for proxima-telemetry against its named incumbents:
# tracing-subscriber EnvFilter (bench_emit_vs_tracing), the OTLP wire encode
# (bench_trace_native_vs_otlp), and the OpenTelemetry SDK
# (bench_telemetry_vs_otel_sdk, bench_overflow_vs_otel,
# bench_concurrent_emit_vs_otel). every [[bench]] below is declared in
# proxima-telemetry/Cargo.toml and is run with that entry's required-features:
#   bench_emit_vs_tracing             emit
#   bench_trace_native_vs_otlp        otlp-http
#   bench_telemetry_vs_otel_sdk       (none)
#   bench_overflow_vs_otel            lossless-backpressure (without it
#                                     OverflowPolicy::Block degrades to Drop,
#                                     recorder/mod.rs, so the bench would report
#                                     a lossless arm that silently drops)
#   bench_concurrent_emit_vs_otel     (none)
# default features (std) stay on: the Recorder every arm drives needs std.
#
# usage: scripts/bench-proxima-telemetry.sh
#
# outputs: benches/RESULTS_bench-proxima-telemetry_<platform>.md, starting with
# the provenance block (date, machine, load at start, commit, rustc)

set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=./_bench-common.sh
source "${script_dir}/_bench-common.sh"

crate_dir="$(cd "$script_dir/.." && pwd)"
cd "$crate_dir"

PLATFORM="$(detect_platform)"

RESULTS="benches/RESULTS_bench-proxima-telemetry_${PLATFORM}.md"
CRITERION_DIR="${CARGO_TARGET_DIR:-target}/criterion"
LOGS_DIR="/tmp/bench-proxima-telemetry-logs"
mkdir -p "$LOGS_DIR"

printf 'bench-proxima-telemetry: platform=%s\n' "$PLATFORM"
printf 'output: %s\n' "$RESULTS"

# extract_stats <estimates_json_path>
extract_stats() {
    local json_path="$1"
    local mean_ns cov formatted
    mean_ns="$(extract_mean_ns "$json_path")"
    cov="$(extract_cov "$json_path")"
    formatted="$(format_time_ns "$mean_ns")"
    printf '%s %s\n' "$formatted" "$cov"
}

TRIALS="${TRIALS:-3}"

# run_component <tag> <bench_name> <kind> <features>
#   tag         short label used in output
#   bench_name  [[bench]] name in proxima-telemetry/Cargo.toml
#   kind        criterion: rows come from the saved baseline's estimates.json
#               report:    custom main() that prints a report; run TRIALS times
#                          and every trial's report is kept verbatim (the script
#                          computes no statistic across them)
#   features    comma list = that [[bench]] entry's required-features, "" for none
#
# a bench file that is missing, or a cargo failure, is recorded in
# BENCH_FAILURES (the script exits 1 at the end); it is never a quiet PENDING row.
run_component() {
    local tag="$1" bench_name="$2" kind="$3" features="$4"
    local bench_file="proxima-telemetry/benches/${bench_name}.rs"

    printf -- '--- %s / %s (features: %s) ---\n' "$tag" "$bench_name" "${features:-none}"

    if [[ ! -f "$bench_file" ]]; then
        printf 'bench FAILED: %s: %s does not exist\n' "$bench_name" "$bench_file" >&2
        BENCH_FAILURES+=("$bench_name")
        printf '| %s | MISSING | n/a | %s | %s |\n' "$tag" "$bench_name" "${features:-none}" >> "$RESULTS"
        return
    fi

    if [[ "$kind" == "report" ]]; then
        run_report_component "$tag" "$bench_name" "$features"
    else
        run_criterion_component "$tag" "$bench_name" "$features"
    fi
}

run_criterion_component() {
    local tag="$1" bench_name="$2" features="$3"
    local baseline="bench-proxima-telemetry-${tag}"
    local stamp="${LOGS_DIR}/${bench_name}.stamp"
    : > "$stamp"

    run_bench_logged "$bench_name" "${LOGS_DIR}/${bench_name}.log" \
        cargo bench -p proxima-telemetry ${features:+--features "$features"} --bench "$bench_name" \
        -- --save-baseline "$baseline"

    local found=0 estimates_json arm_dir label formatted cov
    while IFS= read -r -d '' estimates_json; do
        arm_dir="$(dirname "$(dirname "$estimates_json")")"
        label="${arm_dir#"${CRITERION_DIR}"/}"
        read -r formatted cov < <(extract_stats "$estimates_json")
        printf '| %s | %s | %s | %s | %s |\n' \
            "$label" "$formatted" "$cov" "$bench_name" "${features:-none}" >> "$RESULTS"
        found=$((found + 1))
    done < <(find "$CRITERION_DIR" -path "*/${baseline}/estimates.json" -newer "$stamp" -print0 2>/dev/null)

    if [[ $found -eq 0 ]]; then
        printf 'bench FAILED: %s produced no fresh %s estimates under %s\n' \
            "$bench_name" "$baseline" "$CRITERION_DIR" >&2
        BENCH_FAILURES+=("$bench_name")
        printf '| %s | NO RESULT | n/a | %s | %s |\n' "$tag" "$bench_name" "${features:-none}" >> "$RESULTS"
    fi
}

run_report_component() {
    local tag="$1" bench_name="$2" features="$3"
    local trial log
    for trial in $(seq 1 "$TRIALS"); do
        log="${LOGS_DIR}/${bench_name}.trial${trial}.log"
        run_bench_logged "$bench_name" "$log" \
            cargo bench -p proxima-telemetry ${features:+--features "$features"} --bench "$bench_name"
        {
            printf '### %s, trial %s of %s (features: %s)\n\n```\n' "$tag" "$trial" "$TRIALS" "${features:-none}"
            grep -v -E '^\s*(Compiling|Finished|Running|Blocking|Fresh|Downloaded)\b' "$log"
            printf '```\n\n'
        } >> "$REPORTS"
    done
    printf '| %s | report (%s trials, see below) | n/a | %s | %s |\n' \
        "$tag" "$TRIALS" "$bench_name" "${features:-none}" >> "$RESULTS"
}

# ── initialise results file ──────────────────────────────────────────────────

cat > "$RESULTS" << HEADER
# proxima-telemetry bench results — ${PLATFORM}

Head-to-head benches for proxima-telemetry against its named incumbents
(tracing-subscriber EnvFilter, OTLP encode, OpenTelemetry SDK). Each bench runs
with the required-features of its [[bench]] entry in proxima-telemetry/Cargo.toml.
Criterion arms report the mean of one criterion run with its CoV; report-style
benches print their own tables, kept verbatim for every trial below.

$(provenance_block)

---

HEADER

# ── head-to-head benches ─────────────────────────────────────────────────────

{
    printf '## head-to-head\n\n'
    printf '| arm | mean (%s) | CoV | bench file | features |\n' "$PLATFORM"
    printf '|-----|-----|-----|------------|----------|\n'
} >> "$RESULTS"

REPORTS="${LOGS_DIR}/reports.md"
: > "$REPORTS"

# tag, [[bench]] name, kind, required-features (proxima-telemetry/Cargo.toml)
run_component "emit-vs-tracing"        "bench_emit_vs_tracing"          criterion "emit"
run_component "trace-native-vs-otlp"   "bench_trace_native_vs_otlp"     criterion "otlp-http"
run_component "telemetry-vs-otel-sdk"  "bench_telemetry_vs_otel_sdk"    criterion ""
run_component "overflow-vs-otel"       "bench_overflow_vs_otel"         report    "lossless-backpressure"
run_component "concurrent-emit-vs-otel" "bench_concurrent_emit_vs_otel" report    ""

{
    printf '\n## reports\n\n'
    cat "$REPORTS"
} >> "$RESULTS"

# ── done ──────────────────────────────────────────────────────────────────────

printf '\n---\nRun completed: %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" >> "$RESULTS"
printf 'bench-proxima-telemetry complete. results: %s\n' "$RESULTS"

report_bench_failures
