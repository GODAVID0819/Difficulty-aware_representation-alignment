#!/usr/bin/env bash
# Install no packages and change no existing checkout. Run once before packaging.
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
commit=67f714503e3892f993844aab088ffc5791c92613
if [[ ! -e "$project/repa-original" ]]; then
  git clone https://github.com/sihyun-yu/REPA.git "$project/repa-original"
  git -C "$project/repa-original" checkout --detach "$commit"
fi
test "$(git -C "$project/repa-original" rev-parse HEAD)" = "$commit"
test -z "$(git -C "$project/repa-original" status --porcelain)"
echo "Original REPA pinned at $commit"
