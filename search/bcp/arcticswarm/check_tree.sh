#!/usr/bin/env bash
# Refuse to run ArcticSwarm unless $AS_REPO is AS_COMMIT plus exactly the patches in arcticswarm/patches/
# (applied in name order): same HEAD, no untracked files in their package, and `git diff` equal to the patches.
set -euo pipefail
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../env.sh"
[[ $(git -C "$AS_REPO" rev-parse HEAD) == "$AS_COMMIT" ]] || { echo "$AS_REPO is not at $AS_COMMIT" >&2; exit 1; }
[[ -z $(git -C "$AS_REPO" ls-files --others --exclude-standard -- arcticswarm conf) ]] \
  || { echo "$AS_REPO has untracked files in arcticswarm/ or conf/" >&2; exit 1; }
cmp -s <(git -C "$AS_REPO" diff) <(cat "$BCP_HOME"/arcticswarm/patches/*.patch) \
  || { echo "$AS_REPO differs from $AS_COMMIT by more or less than arcticswarm/patches/*.patch" >&2; exit 1; }
echo "ArcticSwarm tree ok: ${AS_COMMIT:0:7} + $(ls "$BCP_HOME"/arcticswarm/patches/*.patch | xargs -n1 basename | paste -sd, -)"
