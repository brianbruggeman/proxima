#!/bin/sh
# Run a command in its own process group and kill the group on timeout.
#
# Usage: scripts/guard-run.sh SECONDS -- COMMAND [ARG...]
#
# The command is started by perl's setpgrp so it is a process-group leader; the
# watchdog kills -PGID, not just the parent. A killed shell or tool timeout can
# no longer leave a child holding the Metal lane.
set -eu

if [ "$#" -lt 3 ] || [ "$2" != "--" ]; then
    echo "usage: $0 SECONDS -- COMMAND [ARG...]" >&2
    exit 64
fi

seconds="$1"
shift 2

# exec only returns on failure, so report it and exit 127 instead of a clean 0
perl -e 'setpgrp(0, 0); exec @ARGV; print STDERR "guard-run: cannot start $ARGV[0]: $!\n"; exit 127' "$@" &
pid=$!

# its own process group + /dev/null stdio: killing it cannot leave a sleep behind or hold a $() pipe open
perl -e 'setpgrp(0, 0); exec @ARGV' sh -c 'sleep "$1"; kill -TERM -"$2" 2>/dev/null || true; sleep 5; kill -KILL -"$2" 2>/dev/null || true' sh "$seconds" "$pid" >/dev/null 2>&1 &
watchdog=$!

set +e
wait "$pid"
status=$?
set -e

kill -TERM -"$watchdog" 2>/dev/null || true
wait "$watchdog" 2>/dev/null || true
exit "$status"
