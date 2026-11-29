#!/bin/sh
# Run one real-checkpoint cell on its host. Set PROXIMA_FLINT_GGUF to the
# original Flint UD-Q4_K_XL GGUF and use a machine with room to load it.
set -eu

usage() {
    printf '%s\n' 'usage: scripts/check-flint-bicycle.sh {cpu|metal|cuda} {aarch64|amd64}' >&2
    exit 2
}

machine_arch() {
    case "$1" in
        aarch64|arm64) printf '%s\n' aarch64 ;;
        amd64|x86_64) printf '%s\n' amd64 ;;
        *) return 1 ;;
    esac
}

[ "$#" -eq 2 ] || usage
backend=$1
case "$2" in aarch64|amd64) expected_arch=$2 ;; *) usage ;; esac
host_os=$(uname -s)
host_arch=$(machine_arch "$(uname -m)") || usage
target=$(rustc -vV | awk '/^host:/ { print $2 }')
rustc_arch=$(machine_arch "${target%%-*}") || usage

if [ "$host_arch" != "$expected_arch" ] || [ "$rustc_arch" != "$expected_arch" ]; then
    printf 'requested %s, host is %s and rustc targets %s\n' "$expected_arch" "$host_arch" "$target" >&2
    exit 2
fi
case "$host_os:$target" in
    Darwin:*-apple-darwin|Linux:*-linux-*) ;;
    *)
        printf 'host is %s but rustc targets %s\n' "$host_os" "$target" >&2
        exit 2
        ;;
esac
if [ "$host_os" = Darwin ] && [ "$(sysctl -in sysctl.proc_translated 2>/dev/null || :)" = 1 ]; then
    printf '%s\n' 'this check requires a native process. Rosetta is active.' >&2
    exit 2
fi

case "$backend:$host_os" in
    cpu:Darwin|cpu:Linux) features=std ;;
    metal:Darwin) features=std,metal ;;
    cuda:Linux) features=std,cuda ;;
    cpu:*|metal:*|cuda:*)
        printf '%s is outside the native Flint test matrix on %s\n' "$backend" "$host_os" >&2
        exit 2
        ;;
    *) usage ;;
esac

root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
test_name="generate::flint_greedy_parity_tests::flint_bicycle_${backend}_matches_captured_ids"
printf 'Flint bicycle parity on %s, %s (%s)\n' "$backend" "$host_os" "$expected_arch"
exec scripts/guard-run.sh 900 -- nice -n 15 cargo val --release --locked --offline \
    -p proxima-model-interop --lib --target "$target" --no-default-features \
    --features "$features" --output plain --no-tests fail --exact "$test_name"
