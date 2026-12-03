#!/usr/bin/env bash
# shared helpers for all bench-*.sh orchestrators.
# source this file; do not execute it directly.

# returns m1 or linux
detect_platform() {
    case "$(uname)" in
        Darwin) printf 'm1' ;;
        Linux)  printf 'linux' ;;
        *)      printf 'unknown' ;;
    esac
}

# find_estimates <criterion_dir> <group> <arm>
# tries new/ layout first, falls back to flat layout
find_estimates() {
    local criterion_dir="$1"
    local group="$2"
    local arm="$3"
    local new_path="${criterion_dir}/${group}/${arm}/new/estimates.json"
    local flat_path="${criterion_dir}/${group}/${arm}/estimates.json"
    if [[ -f "$new_path" ]]; then
        printf '%s' "$new_path"
    elif [[ -f "$flat_path" ]]; then
        printf '%s' "$flat_path"
    else
        printf ''
    fi
}

# extract_mean_ns <estimates_file>
# prints the mean point_estimate in nanoseconds, or "pending"
extract_mean_ns() {
    local estimates_file="$1"
    if [[ -z "$estimates_file" || ! -f "$estimates_file" ]]; then
        printf 'pending'
        return
    fi
    local mean
    mean="$(jq -r '
        if .slope.point_estimate then .slope.point_estimate
        else .mean.point_estimate
        end' "$estimates_file" 2>/dev/null || printf '')"
    if [[ -z "$mean" || "$mean" == "null" || "$mean" == "0" ]]; then
        printf 'pending'
        return
    fi
    awk -v m="$mean" 'BEGIN { printf "%d", m }'
}

# extract_cov <estimates_file>
# prints CoV = std_dev / mean * 100, 1 decimal place, or "n/a"
extract_cov() {
    local estimates_file="$1"
    if [[ -z "$estimates_file" || ! -f "$estimates_file" ]]; then
        printf 'n/a'
        return
    fi
    local mean std_dev
    mean="$(jq -r '.mean.point_estimate' "$estimates_file" 2>/dev/null || printf '')"
    std_dev="$(jq -r '.std_dev.point_estimate' "$estimates_file" 2>/dev/null || printf '')"
    if [[ -z "$mean" || "$mean" == "null" || "$mean" == "0" || -z "$std_dev" || "$std_dev" == "null" ]]; then
        printf 'n/a'
        return
    fi
    awk -v m="$mean" -v s="$std_dev" 'BEGIN { printf "%.1f%%", s / m * 100 }'
}

# format_time_ns <ns_integer_or_pending_or_n/a>
# normalises nanoseconds to a human-readable string
format_time_ns() {
    local ns="$1"
    case "$ns" in
        pending|n/a|'') printf '%s' "$ns"; return ;;
    esac
    awk -v ns="$ns" 'BEGIN {
        if (ns >= 1000000000) {
            printf "%.2f s", ns / 1000000000
        } else if (ns >= 1000000) {
            printf "%.2f ms", ns / 1000000
        } else if (ns >= 1000) {
            printf "%.2f µs", ns / 1000
        } else {
            printf "%d ns", ns
        }
    }'
}

# parse_hdr_line <log_file> <arm_label> <percentile>
# percentile: p50 p90 p99 p999 max
# arm_label is matched as a substring of the line
# supports formats:
#   [hdr] LABEL  p50=VALUE  ...
#   LABEL  rps=... mean=... p50=VALUE ...
#   LABEL count=... mean=... p50=VALUE ...
parse_hdr_line() {
    local log_file="$1"
    local arm_label="$2"
    local percentile="$3"
    if [[ ! -f "$log_file" ]]; then
        printf 'pending'
        return
    fi
    local value
    value="$(grep -F "$arm_label" "$log_file" | grep "${percentile}=" | tail -1 | \
        sed -n "s/.*${percentile}=\([^ ]*\).*/\1/p")"
    if [[ -z "$value" ]]; then
        printf 'pending'
    else
        printf '%s' "$value"
    fi
}

# parse_hdr_summary <log_file> <arm_label> <key>
# reads KEY=VALUE[ UNIT] from the arm's summary line, skipping the
# `arm=... phase=...` lines that a phased run prints after it
parse_hdr_summary() {
    local log_file="$1"
    local arm_label="$2"
    local key="$3"
    if [[ ! -f "$log_file" ]]; then
        printf 'pending'
        return
    fi
    local value
    value="$(grep -F "$arm_label" "$log_file" | grep -v 'phase=' | grep " ${key}=" | tail -1 | \
        sed -nE "s/.* ${key}=([0-9.]+( ?[^ =0-9][^ =]*)?).*/\1/p")"
    if [[ -z "$value" ]]; then
        printf 'pending'
    else
        printf '%s' "$value"
    fi
}

# parse_hdr_phased(log_file, arm_label, phase, percentile)
# matches lines like: arm=<arm_label> phase=<phase> p50=Xns ...
# returns the raw value field (e.g. "412ns") or "pending"
# a criterion-looped bench prints one block per batch; the last block wins
parse_hdr_phased() {
    local log_file="$1"
    local arm="$2"
    local phase="$3"
    local pct="$4"
    if [[ ! -f "$log_file" ]]; then
        printf 'pending'
        return
    fi
    local value
    value="$(grep "arm=${arm}" "$log_file" 2>/dev/null \
        | grep "phase=${phase}" \
        | sed -nE "s/.*${pct}=([^ ]+).*/\1/p" \
        | tail -1)"
    if [[ -z "$value" ]]; then
        printf 'pending'
    else
        printf '%s' "$value"
    fi
}

# median_of <v1> <v2> <v3> <v4> <v5> ...
# numeric values only; prints the middle value after sorting
median_of() {
    local sorted
    sorted="$(printf '%s\n' "$@" | sort -n)"
    local count
    count="$(printf '%s\n' "$@" | wc -l | tr -d ' ')"
    local mid
    mid=$(( (count + 1) / 2 ))
    printf '%s\n' "$sorted" | sed -n "${mid}p"
}

# run_bench_logged <bench_name> <log_file> -- <cargo bench argv...>
# runs the command, tees its output to log_file, and records the command's
# own exit code (not tee's) in BENCH_FAILURES on failure. Callers used to
# swallow this with a blanket `|| true` on the whole pipe, which reported a
# missing feature or a compile error the same as a clean run.
declare -a BENCH_FAILURES=()
run_bench_logged() {
    local bench_name="$1"
    local log_file="$2"
    shift 2
    if ! "$@" 2>&1 | tee "$log_file"; then
        local status="${PIPESTATUS[0]}"
        printf 'bench FAILED: %s (exit %s) -- see %s\n' "$bench_name" "$status" "$log_file" >&2
        BENCH_FAILURES+=("$bench_name")
    fi
}

# report_bench_failures -- call once at the end of a script; exits 1 if any
# run_bench_logged call above recorded a failure.
report_bench_failures() {
    if [[ ${#BENCH_FAILURES[@]} -gt 0 ]]; then
        printf '\n== bench failures: %s ==\n' "${BENCH_FAILURES[*]}" >&2
        exit 1
    fi
}

# provenance_block
# prints a markdown list that every results file carries near its top:
# UTC date, machine, load average at start, commit, rustc. no hostname, user
# name or absolute paths: the results files are committed to a public repo.
provenance_block() {
    local date_utc cpu cores os load commit dirty rustc_ver root
    date_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    case "$(uname)" in
        Darwin)
            cpu="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
            cores="$(sysctl -n hw.ncpu 2>/dev/null || true)"
            os="macOS $(sw_vers -productVersion 2>/dev/null || true) (Darwin $(uname -r))"
            load="$(sysctl -n vm.loadavg 2>/dev/null | tr -d '{}' | awk '{ print $1, $2, $3 }')"
            ;;
        Linux)
            cpu="$(awk -F': *' '/^model name/ { print $2; exit }' /proc/cpuinfo 2>/dev/null || true)"
            cores="$(nproc 2>/dev/null || true)"
            os="Linux $(uname -r)"
            load="$(awk '{ print $1, $2, $3 }' /proc/loadavg 2>/dev/null || true)"
            ;;
        *)
            cpu=""; cores=""; os="$(uname -sr)"; load=""
            ;;
    esac
    root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    commit="$(git -C "$root" rev-parse --short=11 HEAD 2>/dev/null || true)"
    dirty=""
    if [[ -n "$commit" ]] && ! git -C "$root" diff --quiet HEAD 2>/dev/null; then
        dirty=" (+dirty: tracked files modified)"
    fi
    rustc_ver="$(rustc --version 2>/dev/null || true)"
    printf -- '- date: %s\n' "$date_utc"
    printf -- '- machine: %s, %s cores, %s\n' "${cpu:-unknown cpu}" "${cores:-unknown}" "${os:-unknown os}"
    printf -- '- load average at start (1/5/15 min): %s\n' "${load:-unknown}"
    printf -- '- commit: %s%s\n' "${commit:-unknown}" "$dirty"
    printf -- '- rustc: %s\n' "${rustc_ver:-unknown}"
    printf '\n'
}
