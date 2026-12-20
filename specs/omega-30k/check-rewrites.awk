# Inputs in order: paths-base.txt, surface-tip.txt, rewrite-table.tsv
BEGIN { FS="\t" }
/^#/ { next }
FILENAME==ARGV[1] {
    key=$1 SUBSEP $2
    if (NF!=3 || key in base || $3=="UNMAPPED") bad++
    base[key]=$3
    n++
    next
}
FILENAME==ARGV[2] {
    split($0, item, /[|]/)
    known[item[1]]=1
    next
}
{
    key=$1 SUBSEP $2
    if (NF!=4 || !(key in base) || seen[key]++) { bad++; next }
    if (base[key]=="NOT-OMEGA" || base[key]=="s2") {
        if ($3!="-" || $4!~/[^[:space:]]/) bad++
    } else if (!($3 in known)) bad++
}
END {
    for (key in base) if (!(key in seen)) bad++
    print n+0, bad+0
    exit (n!=729 || bad!=0)
}
