#!/usr/bin/env bash
# whisper_reference: the committed incumbent arm for the speech lane.
#
# Mirrors scripts/llama_reference: a pinned external checkout, no assumed
# default, real data only, and it prints what actually ran. The flags are the
# spec's reference command (greedy, temperature 0, language en, no timestamps,
# no fallback), not a second benchmark configuration.
#
# usage: ./run.sh
# env:
#   WHISPER_CPP_CHECKOUT  required, path to a built whisper.cpp checkout
#   WHISPER_CLI           default $WHISPER_CPP_CHECKOUT/build/bin/whisper-cli
#   MODEL_PATH            required, path to a ggml whisper model
#   AUDIO                 default $WHISPER_CPP_CHECKOUT/samples/jfk.wav
#   WHISPER_REF_OUT       required, output directory
#   TRIALS                default 3; mel/encode/decode are the median across trials
#
# writes $WHISPER_REF_OUT/results.md, which starts with the provenance block
# (date, machine, load at start, commit, rustc) and carries the same summary
# lines it prints. needs jq.

set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=../_bench-common.sh
source "${script_dir}/../_bench-common.sh"

trials="${TRIALS:-3}"
checkout="${WHISPER_CPP_CHECKOUT:-}"
cli="${WHISPER_CLI:-$checkout/build/bin/whisper-cli}"
model="${MODEL_PATH:-}"
audio="${AUDIO:-$checkout/samples/jfk.wav}"
out="${WHISPER_REF_OUT:-}"

for name in WHISPER_CPP_CHECKOUT MODEL_PATH WHISPER_REF_OUT; do
  if [[ -z "${!name:-}" ]]; then
    printf 'RED: %s is unset; set it to a path on this machine\n' "$name" >&2
    exit 1
  fi
done

for file in "$cli" "$model" "$audio"; do
  if [[ ! -f "$file" ]]; then
    printf 'RED: %s not found\n' "$file" >&2
    exit 1
  fi
done

if [[ ! -f "$checkout/CMakeCache.txt" && ! -f "$checkout/build/CMakeCache.txt" ]]; then
  printf 'RED: %s is not a built whisper.cpp checkout\n' "$checkout" >&2
  exit 1
fi

if ! command -v jq >/dev/null 2>&1; then
  printf 'RED: jq not found (needed to read the whisper-cli json transcript)\n' >&2
  exit 1
fi
if ! [[ "$trials" =~ ^[1-9][0-9]*$ ]]; then
  printf 'RED: TRIALS=%s is not a positive integer\n' "$trials" >&2
  exit 1
fi

# median of the numeric arguments (mean of the two middle values when even)
median_of_values() {
  printf '%s\n' "$@" | sort -n | awk '
    { values[NR] = $1 }
    END { print (NR % 2) ? values[(NR + 1) / 2] : (values[NR / 2] + values[NR / 2 + 1]) / 2 }'
}

# one ms figure from a whisper_print_timings line; RED when the line is absent
timing_ms() {
  local label="$1" file="$2" value
  value="$(awk -F'= ' -v label="$label" '$0 ~ label { print $2 }' "$file" | awk 'NR == 1 { print $1 }')"
  if [[ -z "$value" ]]; then
    printf 'RED: no "%s" line in %s\n' "$label" "$file" >&2
    exit 1
  fi
  printf '%s' "$value"
}

mkdir -p "$out"
mel_list=() encode_list=() decode_list=()
text="" metal=0
for trial in $(seq 1 "$trials"); do
  log="$out/ref-${trial}.log"
  set +e
  "$cli" -m "$model" -f "$audio" -l en -nt -bo 1 -bs 1 -tp 0 -tpi 0 -nf \
    -ojf -of "$out/ref-${trial}" >"$log" 2>&1
  status=$?
  set -e
  if [[ $status -ne 0 ]]; then
    printf 'RED: whisper-cli exited %d; log %s\n' "$status" "$log" >&2
    exit 1
  fi
  if grep -q 'MTL : EMBED_LIBRARY = 1' "$log"; then
    metal=1
  fi
  mel_list+=("$(timing_ms 'mel time' "$log")")
  encode_list+=("$(timing_ms 'encode time' "$log")")
  decode_list+=("$(timing_ms 'decode time' "$log")")
  trial_text="$(jq -r '.transcription[0].text' "$out/ref-${trial}.json")"
  if [[ "$trial" -eq 1 ]]; then
    text="$trial_text"
  elif [[ "$trial_text" != "$text" ]]; then
    printf 'RED: trial %d transcript differs from trial 1 (greedy decode must be deterministic)\n' "$trial" >&2
    exit 1
  fi
done

results="$out/results.md"
whisper_commit="$(git -C "$checkout" rev-parse --short=11 HEAD 2>/dev/null || printf 'unknown')"
{
  printf '# whisper.cpp reference run\n\n'
  provenance_block
  printf -- '- whisper.cpp commit: %s\n' "$whisper_commit"
  printf -- '- trials: %s (timings below are the median across all trials)\n\n' "$trials"
  printf 'checkout=%s\n' "$(basename "$checkout")"
  printf 'model=%s\n' "$(basename "$model")"
  printf 'audio=%s\n' "$(basename "$audio")"
  printf 'metal=%s\n' "$metal"
  printf 'transcript=%s\n' "$text"
  printf 'mel_ms=%s\n' "$(median_of_values "${mel_list[@]}")"
  printf 'encode_ms=%s\n' "$(median_of_values "${encode_list[@]}")"
  printf 'decode_ms=%s\n' "$(median_of_values "${decode_list[@]}")"
  printf 'mel_ms_trials=%s\n' "${mel_list[*]}"
  printf 'encode_ms_trials=%s\n' "${encode_list[*]}"
  printf 'decode_ms_trials=%s\n' "${decode_list[*]}"
  printf 'logs=%s/ref-<trial>.log\n' "$(basename "$out")"
} | tee "$results"
printf 'results=%s\n' "$results"
