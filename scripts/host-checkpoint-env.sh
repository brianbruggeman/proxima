# source this: exports every `NAME = "value"` line from the [env] table of each .cargo/config.toml
# above the current directory, skipping names already set. `cargo val` runs test binaries itself and
# does not apply cargo's [env] (cargo nextest does), so the checkpoint variables from
# docs/model-interop/discipline.md reach the real-checkpoint tests only through the process environment.
host_checkpoint_env() {
    local dir="$PWD" file line name value in_env
    while [ "$dir" != / ]; do
        file="$dir/.cargo/config.toml"
        if [ -f "$file" ]; then
            in_env=0
            while IFS= read -r line; do
                case "$line" in
                    '[env]') in_env=1 ;;
                    '['*) in_env=0 ;;
                    *' = "'*)
                        [ "$in_env" = 1 ] || continue
                        name="${line%% = *}"
                        value="${line#*= \"}"
                        value="${value%\"}"
                        [ -n "$(printenv "$name")" ] || export "$name=$value"
                        ;;
                esac
            done < "$file"
        fi
        dir="$(dirname "$dir")"
    done
}
host_checkpoint_env
