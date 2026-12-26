#!/usr/bin/env bash
# Builds the PS5 title in Docker: ps5/toolchain/run.sh [pin-header]
# The title lands in build/title/<TITLE_ID>; set TEST_TITLE_ID to install under a test ID.
# The first run builds the toolchain (hours); later runs only rebuild the app.
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/../.." && pwd)"
docker build -q -t veyra-ps5build "$root/ps5/toolchain" >/dev/null
mkdir -p "$root/build"
pin=()
if [[ -n "${1:-}" ]]; then pin=(-v "$(realpath "$1"):/pin.h:ro"); fi
docker run --rm -e TEST_TITLE_ID="${TEST_TITLE_ID:-}" -v veyra-ps5build:/work -v "$root:/repo:ro" \
    -v "$root/build:/out" "${pin[@]}" veyra-ps5build bash /repo/ps5/toolchain/build.sh 2>&1 |
    tee "$root/build/ps5-build.log"
