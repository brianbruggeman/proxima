#!/usr/bin/env bash
# times one completion request, request sent to last token, through two servers
# on the same GGUF, prompt text, token budget and device:
#   proxima: examples/openai_serve_gguf.rs, POST /v1/chat/completions
#   llama:   llama-server, POST /completion (raw string prompt, no chat template)
# openai_serve_gguf renders messages as "role: content\n" plus "assistant: "
# (no chat template), so llama-server gets that same rendered string.
# the client is examples/http_timing_client.rs, proxima's own Client.
#
# usage: scripts/bench-serve-vs-llama.sh <model.gguf> <llama-server> [tokens] [runs]
# env:   BUILD_PROFILE (release|dev, default release), PORT_PROXIMA, PORT_LLAMA,
#        PROMPT (default: a short question), GUARD_SECS (per process, default 900),
#        CARGO_TARGET_DIR, SCRATCH_DIR (logs and bodies, default a mktemp dir)

set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=./_bench-common.sh
source "${script_dir}/_bench-common.sh"
cd "$script_dir/.."

model="${1:?usage: $0 <model.gguf> <llama-server> [tokens] [runs]}"
llama_server="${2:?usage: $0 <model.gguf> <llama-server> [tokens] [runs]}"
tokens="${3:-64}"
runs="${4:-10}"
profile="${BUILD_PROFILE:-release}"
port_proxima="${PORT_PROXIMA:-18081}"
port_llama="${PORT_LLAMA:-18082}"
prompt="${PROMPT:-Explain in two sentences why the sky is blue.}"
guard_secs="${GUARD_SECS:-900}"
scratch="${SCRATCH_DIR:-$(mktemp -d)}"
mkdir -p "$scratch"

profile_dir="$profile"
[[ "$profile" == "dev" ]] && profile_dir="debug"
target_root="${CARGO_TARGET_DIR:-target}"
examples_dir="${target_root}/${profile_dir}/examples"
guard="${script_dir}/guard-run.sh"

server_guard_pid=""

stop_server() {
    if [[ -n "$server_guard_pid" ]]; then
        local child
        child="$(pgrep -P "$server_guard_pid" -f "$1" | head -n 1 || true)"
        [[ -n "$child" ]] && kill -TERM -- "-$(ps -o pgid= -p "$child" | tr -d ' ')" 2>/dev/null || true
        wait "$server_guard_pid" 2>/dev/null || true
        server_guard_pid=""
    fi
}
trap 'stop_server "$model"' EXIT

wait_for() {
    local log="$1" check="$2" waited=0
    until eval "$check"; do
        sleep 1
        waited=$((waited + 1))
        if (( waited > 300 )); then
            printf 'server never became ready, see %s\n' "$log" >&2
            return 1
        fi
    done
}

write_bodies() {
    jq -n --arg prompt "$prompt" \
        '{model: "granite", messages: [{role: "user", content: $prompt}]}' > "$scratch/proxima-body.json"
    jq -n --arg prompt "$(printf 'user: %s\nassistant: ' "$prompt")" --argjson tokens "$tokens" \
        '{prompt: $prompt, n_predict: $tokens, temperature: 0, top_k: 1, seed: 1, cache_prompt: false, ignore_eos: true}' \
        > "$scratch/llama-body.json"
}

run_client() {
    local base="$1" path="$2" body="$3"
    "$guard" "$guard_secs" -- "$examples_dir/http_timing_client" "$base" "$path" "$body" "$runs"
}

arm_proxima() {
    printf '## proxima openai_serve_gguf\n\n```\n'
    PROXIMA_IGNORE_EOS=1 "$guard" "$guard_secs" -- "$examples_dir/openai_serve_gguf" \
        "$model" "127.0.0.1:${port_proxima}" "$tokens" > "$scratch/proxima-server.log" 2>&1 &
    server_guard_pid=$!
    wait_for "$scratch/proxima-server.log" "grep -q '^LISTENING' '$scratch/proxima-server.log'"
    run_client "http://127.0.0.1:${port_proxima}" /v1/chat/completions "$scratch/proxima-body.json"
    stop_server "openai_serve_gguf"
    printf '```\n\n'
}

arm_llama() {
    printf '## llama-server\n\n```\n'
    "$guard" "$guard_secs" -- "$llama_server" -m "$model" -ngl all -np 1 -c 4096 \
        --host 127.0.0.1 --port "$port_llama" > "$scratch/llama-server.log" 2>&1 &
    server_guard_pid=$!
    wait_for "$scratch/llama-server.log" "curl -sf http://127.0.0.1:${port_llama}/health >/dev/null"
    run_client "http://127.0.0.1:${port_llama}" /completion "$scratch/llama-body.json"
    stop_server "llama-server"
    printf '```\n\n'
}

cargo build --profile "$profile" -p proxima-lib \
    --example openai_serve_gguf --example http_timing_client \
    --features "http1-native,macros,runtime-prime-executor,runtime-prime-inbox-alloc,runtime-prime-reactor,runtime-prime-bgpool"

printf '# serve a model over http: proxima vs llama-server\n\n'
provenance_block
printf -- '- model: %s (sha256 %s)\n' "$(basename "$model")" "$(shasum -a 256 "$model" | cut -d' ' -f1)"
printf -- '- token budget: %s, timed runs: %s, one warm-up request each, device: all layers offloaded (-ngl all / GPU_LAYERS_ALL)\n' "$tokens" "$runs"
printf -- '- llama-server: %s\n\n' "$("$llama_server" --version 2>&1 | grep -m1 -i version || true)"

write_bodies
arm_proxima
arm_llama
