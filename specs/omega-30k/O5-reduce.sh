#!/bin/sh
set -eu

if [ "$#" -lt 1 ]; then
    echo "usage: $0 <run-dir>..." >&2
    exit 2
fi

if stat -c %Y / >/dev/null 2>&1; then
    mtime_of() { stat -c %Y "$1"; }
elif stat -f %m / >/dev/null 2>&1; then
    mtime_of() { stat -f %m "$1"; }
else
    echo "error: stat cannot report modification time" >&2
    exit 2
fi

if date -d @0 +%Y-%m-%d >/dev/null 2>&1; then
    date_of() { date -d "@$1" +%Y-%m-%d; }
elif date -r 0 +%Y-%m-%d >/dev/null 2>&1; then
    date_of() { date -r "$1" +%Y-%m-%d; }
else
    echo "error: date cannot format a modification time" >&2
    exit 2
fi

manifest_dir=$(mktemp -d) || { echo "error: mktemp failed" >&2; exit 2; }
trap 'rm -rf "$manifest_dir"' 0 1 2 15
manifest_file="$manifest_dir/manifest"
: > "$manifest_file"

for rundir in "$@"; do
    if [ ! -d "$rundir" ]; then
        echo "error: not a directory: $rundir" >&2
        exit 2
    fi
    if [ ! -f "$rundir/scoreboard.md" ]; then
        continue
    fi
    rawname=$(basename "$rundir")
    rest=${rawname#O5-}
    if [ "$rest" = "$rawname" ]; then
        echo "error: invalid run directory name: $rundir" >&2
        exit 2
    fi
    IFS='-' read -r field_host field_model field_sha field_kvs field_fifth field_sixth field_rest <<EOF
$rest
EOF
    if [ -z "$field_host" ] || [ -z "$field_model" ] || [ -z "$field_sha" ] ||
        [ -z "$field_kvs" ] || [ -n "$field_rest" ]; then
        echo "error: invalid run directory name: $rundir" >&2
        exit 2
    fi
    prompt_name=""
    if [ -n "$field_sixth" ]; then
        case "$field_fifth" in
            short|long) prompt_name=$field_fifth ;;
            *) echo "error: invalid run directory name: $rundir" >&2; exit 2 ;;
        esac
        case "$field_sixth" in
            r[0-9]|r[0-9][0-9]|r[0-9][0-9][0-9]) ;;
            *) echo "error: invalid run directory name: $rundir" >&2; exit 2 ;;
        esac
    elif [ -n "$field_fifth" ]; then
        case "$field_fifth" in
            short|long) prompt_name=$field_fifth ;;
            r[0-9]|r[0-9][0-9]|r[0-9][0-9][0-9]) ;;
            *) echo "error: invalid run directory name: $rundir" >&2; exit 2 ;;
        esac
    fi
    raw_file="$rundir/raw.tsv"
    if [ ! -f "$raw_file" ]; then
        echo "error: missing raw.tsv: $raw_file" >&2
        exit 2
    fi
    if ! mtime=$(mtime_of "$raw_file"); then
        echo "error: cannot stat $raw_file" >&2
        exit 2
    fi
    case "$mtime" in
        ''|*[!0-9]*) echo "error: invalid modification time for $raw_file" >&2; exit 2 ;;
    esac
    if ! mdate=$(date_of "$mtime"); then
        echo "error: cannot format modification date for $raw_file" >&2
        exit 2
    fi
    if [ -z "$prompt_name" ]; then
        prompt_field="-"
    else
        prompt_field=$prompt_name
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$mtime" "$mdate" "$rundir" "$raw_file" "$field_host" "$field_model" \
        "$field_sha" "$field_kvs" "$prompt_field" >> "$manifest_file"
done

awk -F '\t' '
BEGIN {
    dir_count = 0
    fatal = 0
    kv_seen_count = 0
    key_order_count = 0
    undecided_count = 0
    required_cols = "round engine prompt kv ttft_warm_run1_ms exit_code I10 valid decode_ms_per_token_run1 quiet_gate note I1 I2 I3 I4 I5 I6 I7 I8 I9 I10 I11 I12"
}

function fail(message) {
    print "error: " message > "/dev/stderr"
    fatal = 1
}

function positive(value) {
    return value ~ /^[0-9]+([.][0-9]+)?$/ && value + 0 > 0
}

function median3(val1, val2, val3, vals, swap) {
    vals[1] = val1
    vals[2] = val2
    vals[3] = val3
    if (vals[1] + 0 > vals[2] + 0) { swap = vals[1]; vals[1] = vals[2]; vals[2] = swap }
    if (vals[2] + 0 > vals[3] + 0) { swap = vals[2]; vals[2] = vals[3]; vals[3] = swap }
    if (vals[1] + 0 > vals[2] + 0) { swap = vals[1]; vals[1] = vals[2]; vals[2] = swap }
    return vals[2]
}

function parse_kvs(dirid, rest, token, count, seen_key) {
    rest = dir_kvs[dirid]
    count = 0
    while (rest != "") {
        if (substr(rest, 1, 4) == "BF16") {
            token = "BF16"
            rest = substr(rest, 5)
        } else if (substr(rest, 1, 3) == "Q4K") {
            token = "Q4K"
            rest = substr(rest, 4)
        } else if (substr(rest, 1, 3) == "F32") {
            token = "F32"
            rest = substr(rest, 4)
        } else if (substr(rest, 1, 3) == "F16") {
            token = "F16"
            rest = substr(rest, 4)
        } else {
            fail("invalid kvs in directory " dir_path[dirid])
            return
        }
        seen_key = dirid SUBSEP token
        if (seen_key in kv_seen) {
            fail("duplicate kv in directory " dir_path[dirid])
            return
        }
        kv_seen[seen_key] = 1
        count++
        dir_kv_list[dirid, count] = token
    }
    if (count == 0) {
        fail("invalid kvs in directory " dir_path[dirid])
        return
    }
    dir_kv_count[dirid] = count
}

function parse_raw(dirid, rawfile, line, header_line, fields, field_count, header_count, idx, colkey, round_val, engine_val, prompt_val, kv_val, ttft_val, decode_val, exit_val, i10_val, valid_val, note_val, rowkey, required_count, required_name, note_col) {
    rawfile = dir_raw[dirid]
    for (colkey in col) delete col[colkey]
    if ((getline header_line < rawfile) <= 0) {
        fail("cannot read " rawfile)
        return
    }
    header_count = split(header_line, fields, "\t")
    for (idx = 1; idx <= header_count; idx++) col[fields[idx]] = idx
    required_count = split(required_cols, req_list, " ")
    for (idx = 1; idx <= required_count; idx++) {
        required_name = req_list[idx]
        if (!(required_name in col)) {
            fail("missing column " required_name " in " rawfile)
            return
        }
    }
    note_col = col["note"]
    while ((getline line < rawfile) > 0) {
        if (line == "") continue
        field_count = split(line, fields, "\t")
        engine_val = fields[col["engine"]]
        if (engine_val != "proxima" && engine_val != "llama") continue
        round_val = fields[col["round"]]
        prompt_val = fields[col["prompt"]]
        kv_val = fields[col["kv"]]
        ttft_val = fields[col["ttft_warm_run1_ms"]]
        decode_val = fields[col["decode_ms_per_token_run1"]]
        exit_val = fields[col["exit_code"]]
        i10_val = fields[col["I10"]]
        valid_val = fields[col["valid"]]
        note_val = fields[note_col]
        if (note_col == header_count) {
            for (idx = note_col + 1; idx <= field_count; idx++) note_val = note_val "\t" fields[idx]
        }
        rowkey = dirid SUBSEP prompt_val SUBSEP kv_val SUBSEP engine_val SUBSEP round_val
        row_seen[rowkey] = 1
        row_ttft[rowkey] = ttft_val
        row_decode[rowkey] = decode_val
        row_exit[rowkey] = exit_val
        row_i10[rowkey] = i10_val
        row_valid[rowkey] = valid_val
        row_note[rowkey] = note_val
    }
    close(rawfile)
}

function evaluate_dir(key, dirid, prompt_val, kv_val, round_idx, missing_any, all_timed, pkey, lkey, timed, ttft_vals, decode_vals) {
    missing_any = 0
    all_timed = 1
    for (round_idx = 1; round_idx <= 3; round_idx++) {
        pkey = dirid SUBSEP prompt_val SUBSEP kv_val SUBSEP "proxima" SUBSEP round_idx
        lkey = dirid SUBSEP prompt_val SUBSEP kv_val SUBSEP "llama" SUBSEP round_idx
        if (!(pkey in row_seen)) {
            missing_any = 1
            break
        }
        if (kv_val != "Q4K" && !(lkey in row_seen)) missing_any = 1
        if (row_note[pkey] ~ /^not run:/) missing_any = 1
        if ((lkey in row_seen) && row_note[lkey] == "not run: quiet gate refused") missing_any = 1
        if (row_i10[pkey] != "ok") missing_any = 1
        if (row_valid[pkey] == "valid" && (!positive(row_ttft[pkey]) || !positive(row_decode[pkey]))) missing_any = 1
        if (missing_any) break
        ttft_vals[round_idx] = row_ttft[pkey]
        decode_vals[round_idx] = row_decode[pkey]
        timed = row_valid[pkey] == "valid" &&
            row_exit[pkey] ~ /^[0-9]+$/ && row_exit[pkey] + 0 == 0 &&
            positive(row_ttft[pkey]) && positive(row_decode[pkey])
        if (!timed) all_timed = 0
    }
    if (missing_any) return
    if (key_state[key] == "timed" || key_state[key] == "parity-fail") return
    if (key_state[key] == "none") {
        if (all_timed) {
            key_state[key] = "timed"
            key_prefill[key] = median3(ttft_vals[1], ttft_vals[2], ttft_vals[3])
            key_decode[key] = median3(decode_vals[1], decode_vals[2], decode_vals[3])
            key_date[key] = dir_date[dirid]
            key_sha[key] = dir_sha[dirid]
        } else {
            key_state[key] = "awaiting"
        }
    } else if (key_state[key] == "awaiting") {
        if (all_timed) {
            key_state[key] = "timed"
            key_prefill[key] = median3(ttft_vals[1], ttft_vals[2], ttft_vals[3])
            key_decode[key] = median3(decode_vals[1], decode_vals[2], decode_vals[3])
            key_date[key] = dir_date[dirid]
            key_sha[key] = dir_sha[dirid]
        } else {
            key_state[key] = "parity-fail"
            key_prefill[key] = "-"
            key_decode[key] = "-"
            key_date[key] = dir_date[dirid]
            key_sha[key] = dir_sha[dirid]
        }
    }
}

function compare_keys(key_a, key_b) {
    if (key_machine[key_a] != key_machine[key_b]) return key_machine[key_a] < key_machine[key_b] ? -1 : 1
    if (key_model[key_a] != key_model[key_b]) return key_model[key_a] < key_model[key_b] ? -1 : 1
    if (key_kv[key_a] != key_kv[key_b]) return key_kv[key_a] < key_kv[key_b] ? -1 : 1
    if (key_prompt[key_a] != key_prompt[key_b]) return key_prompt[key_a] < key_prompt[key_b] ? -1 : 1
    return 0
}

{
    if (fatal) next
    if ($0 == "") next
    if (NF != 9) {
        fail("malformed manifest line")
        next
    }
    dir_count++
    order[dir_count] = dir_count
    dir_mtime[dir_count] = $1 + 0
    dir_date[dir_count] = $2
    dir_path[dir_count] = $3
    dir_raw[dir_count] = $4
    dir_machine[dir_count] = $5
    dir_model[dir_count] = $6
    dir_sha[dir_count] = $7
    dir_kvs[dir_count] = $8
    dir_prompt[dir_count] = ($9 == "-" ? "" : $9)
    parse_kvs(dir_count)
    if (!fatal) parse_raw(dir_count)
}

END {
    if (fatal) exit 2
    for (idx = 2; idx <= dir_count; idx++) {
        moving = order[idx]
        pos = idx - 1
        while (pos >= 1 && (dir_mtime[order[pos]] + 0 > dir_mtime[moving] + 0 ||
            (dir_mtime[order[pos]] + 0 == dir_mtime[moving] + 0 && order[pos] > moving))) {
            order[pos + 1] = order[pos]
            pos--
        }
        order[pos + 1] = moving
    }
    for (dir_idx = 1; dir_idx <= dir_count; dir_idx++) {
        dirid = order[dir_idx]
        if (dir_prompt[dirid] == "") {
            prompt_count = 2
            prompt_list[1] = "short"
            prompt_list[2] = "long"
        } else {
            prompt_count = 1
            prompt_list[1] = dir_prompt[dirid]
        }
        for (prompt_idx = 1; prompt_idx <= prompt_count; prompt_idx++) {
            prompt_val = prompt_list[prompt_idx]
            for (kv_idx = 1; kv_idx <= dir_kv_count[dirid]; kv_idx++) {
                kv_val = dir_kv_list[dirid, kv_idx]
                key = dir_machine[dirid] SUBSEP dir_model[dirid] SUBSEP kv_val SUBSEP prompt_val
                if (!(key in key_state)) {
                    key_state[key] = "none"
                    key_machine[key] = dir_machine[dirid]
                    key_model[key] = dir_model[dirid]
                    key_kv[key] = kv_val
                    key_prompt[key] = prompt_val
                    key_order_count++
                    key_order[key_order_count] = key
                }
                evaluate_dir(key, dirid, prompt_val, kv_val)
            }
        }
    }
    for (idx = 2; idx <= key_order_count; idx++) {
        moving = key_order[idx]
        pos = idx - 1
        while (pos >= 1 && compare_keys(key_order[pos], moving) > 0) {
            key_order[pos + 1] = key_order[pos]
            pos--
        }
        key_order[pos + 1] = moving
    }
    print "# date\tmachine\tsha\tmodel\tkv\tprompt\tstatus\tprefill_ms\tdecode_ms_per_token"
    for (idx = 1; idx <= key_order_count; idx++) {
        key = key_order[idx]
        if (key_state[key] == "timed" || key_state[key] == "parity-fail") {
            print key_date[key] "\t" key_machine[key] "\t" key_sha[key] "\t" key_model[key] "\t" key_kv[key] "\t" key_prompt[key] "\t" key_state[key] "\t" key_prefill[key] "\t" key_decode[key]
        } else {
            if (key_state[key] == "awaiting") reason = "awaiting-confirm"
            else reason = "no-complete-directory"
            print "undecided " key_machine[key] " " key_model[key] " " key_kv[key] " " key_prompt[key] " " reason > "/dev/stderr"
            undecided_count++
        }
    }
    if (undecided_count > 0) exit 3
    exit 0
}
' "$manifest_file"
