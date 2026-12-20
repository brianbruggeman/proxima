#!/bin/sh
# Input is one reduced row per cell, with an optional commented header.
set -eu
[ "$#" -eq 2 ] || { echo "usage: $0 base.tsv tip.tsv" >&2; exit 2; }
awk -F '\t' '
function fail(reason) { print FILENAME, FNR, reason, key > "/dev/stderr"; bad=1 }
function positive(v) { return v ~ /^[0-9]+([.][0-9]+)?$/ && v+0 > 0 }
/^#/ { next }
{
    key=$2 FS $4 FS $5 FS $6
    if (NF!=9 || !$1 || !$3 || $2!~/^(mac|versailles)$/ || $4!~/^(flint|granite|gemma4)$/ ||
        $5!~/^(F32|F16|BF16|Q4K)$/ || $6!~/^(short|long)$/) fail("invalid row")
    if (++seen[side,key]!=1) fail("duplicate")
    count[side]++
    if ($7=="timed") {
        if (!positive($8) || !positive($9)) fail("missing timing")
    } else if ($7!="parity-fail") fail("incomplete or invalid status")
    if (side==1) { status[key]=$7; prefill[key]=$8; decode[key]=$9 }
    else if (!(key in status)) fail("unknown key")
    else if (status[key]=="timed" && ($7!="timed" || $8+0>prefill[key]+0 || $9+0>decode[key]+0))
        fail("lost parity or slower")
}
END {
    if (count[1]!=48 || count[2]!=48) fail("expected 48 rows per file")
    if (bad) exit 1
    print "O5 ok"
}' side=1 "$1" side=2 "$2"
