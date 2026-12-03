#!/usr/bin/env bash
# Laptop-side sync with Turing. Code flows laptop -> cluster; results flow cluster -> laptop.
#   search/bcp/sync.sh push           mirror this repo to ~/mas_slms/src on Turing (deletes stale files there)
#   search/bcp/sync.sh pull [SUBDIR]  copy ~/mas_slms/results[/SUBDIR] to ./results/turing/ (everything; not in git)
#   search/bcp/sync.sh summaries      copy only the summary files (search/bcp/summaries.filter) to ./results/summaries/,
#                                     the part of the results kept in git: no question or answer text
# Never edit files under ~/mas_slms/src on the cluster: the next push overwrites them.
set -euo pipefail
REMOTE=${TURING_REMOTE:-mukund.hebbar@turing.iiit.ac.in}
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)

case "${1:-}" in
  push)
    ssh "$REMOTE" 'mkdir -p ~/mas_slms/src ~/mas_slms/logs'
    rsync -az --delete --exclude-from="$ROOT/search/bcp/rsync.exclude" "$ROOT/" "$REMOTE:mas_slms/src/"
    ;;
  pull)
    sub=${2:-}
    mkdir -p "$ROOT/results/turing/$sub"
    rsync -az "$REMOTE:mas_slms/results/$sub/" "$ROOT/results/turing/$sub/"
    ;;
  summaries)
    mkdir -p "$ROOT/results/summaries"
    rsync -azm --delete --filter="merge $ROOT/search/bcp/summaries.filter" "$REMOTE:mas_slms/results/" "$ROOT/results/summaries/"
    ;;
  *) echo "usage: $0 push | pull [SUBDIR] | summaries" >&2; exit 2 ;;
esac
