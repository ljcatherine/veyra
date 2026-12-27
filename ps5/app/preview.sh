#!/usr/bin/env bash
# Renders the app's screens on a computer, off-screen through Mesa (surfaceless
# EGL), to PNG files: the same drawing code as the console, with sample data.
#
#   ps5/app/preview.sh            build/app-preview/*.png
#
# Needs clang++, the EGL and GL development files, and the interface kit that
# ps5/toolchain/build.sh fetches (VEYRA_UI_KIT names another copy).
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
work="${VEYRA_WORK:-$HOME/veyra-ps5build/work}"
kit="${VEYRA_UI_KIT:-$work/app/third_party/ps5-homebrew-ui}"
llama="${VEYRA_LLAMA:-$work/app/third_party/llama.cpp}"
out="$root/build/app-preview"
obj="$out/obj"
mkdir -p "$obj"
cxx=${HOST_CXX:-clang++}
cc=${HOST_CC:-clang}

# The kit's own code that the app uses (no shell, designs or demo), the kit's
# host platform functions, and the app's screens.
mapfile -t sources < <(find "$kit/src/gfx" "$kit/src/ui" "$kit/src/core" "$kit/src/audio" "$kit/src/third_party" \
    -type f \( -name '*.cpp' -o -name '*.c' \) | sort)
sources+=("$kit/host/platform_host.cpp" "$root/ps5/app/screen/"*.cpp "$root/ps5/app/"{stats,market,writer}.cpp
    "$root/ps5/app/preview_main.cpp")

compile() {
    local src=$1 o
    o="$obj/$(echo "${src##"$root/"}" | tr '/' '_').o"
    # Any app header newer than the object rebuilds it: a struct changed in
    # one header and not rebuilt everywhere crashes the preview.
    if [ ! -f "$o" ] || [ "$src" -nt "$o" ] || [ -n "$(find "$root/ps5/app" -name '*.hpp' -newer "$o" -print -quit)" ]; then
        if [[ $src == *.c ]]; then
            $cc -std=c11 -O2 -w -I"$kit/src" -c "$src" -o "$o"
        else
            $cxx -std=c++20 -O2 -Wall -Wextra -ffunction-sections -DGL_GLEXT_PROTOTYPES=1 -I"$kit/src" -I"$kit/host" -I"$kit/third_party" \
                -I"$root/ps5/app" -I"$root/engine/src" -isystem "$llama/vendor" -c "$src" -o "$o"
        fi
    fi
    echo "$o"
}
export -f compile
export root kit llama obj cxx cc
mapfile -t objects < <(printf '%s\n' "${sources[@]}" | xargs -P "$(nproc)" -I{} bash -c 'compile "$@"' _ {})
# Of the market and the writer only the names of things are used here, so what they need is not linked.
$cxx "${objects[@]}" -Wl,--gc-sections ${LDFLAGS:-} -lEGL -lGL -lm -pthread -o "$out/veyra_preview"
"$out/veyra_preview" "$kit/assets" "$out"
