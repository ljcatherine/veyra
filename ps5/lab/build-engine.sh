#!/usr/bin/env bash
# Builds the engine from Quarkstar's pinned source and this folder's changes:
#   build.sh shaders   SPIR-V kernels
#   build.sh host      build/quarkstar/veyra-engine-host, the CPU reference for Linux,
#                      test-port, test-table and test-experts, which check
#                      reading a file, and veyra-engine-host pack, which makes the
#                      experts a console reads from its drive
#   build.sh ps5       PS5 objects, and the assets the title ships
#   build.sh title     all of it, linked into the lab title
# Needs the toolchain tools/ps5-build/local.sh makes. Q36_GIT takes a local
# clone instead of the network.
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
commit=994b292
here="$(cd -- "$(dirname -- "$0")" && pwd)"
root="$(cd -- "$here/../.." && pwd)"
W=${NEXUS_WORK:-$HOME/nexus-ps5build/work}
env=$W/mamba/envs/ps5
vk=$W/src/PS5_Vulkan
out=$root/build/quarkstar
src=$out/src
jobs=$(nproc)
export PATH=$W/shim:$env/bin:/usr/bin:/bin

prepare() {
    local want
    want="$commit $(sha256sum "$here/ps5.patch" | cut -d' ' -f1)"
    [[ $(cat "$out/source" 2>/dev/null) != "$want" ]] || return 0
    mkdir -p "$out"
    [[ -d $src/.git ]] || git clone -q "${Q36_GIT:-https://github.com/Ninnix/q36}" "$src"
    git -C "$src" cat-file -e "$commit^{commit}" 2>/dev/null || git -C "$src" fetch -q origin
    # Only files the patch changed are put back, so kernels already built stay.
    git -C "$src" checkout -q --force "$commit"
    git -C "$src" apply --whitespace=nowarn "$here/ps5.patch"
    echo "$want" > "$out/source"
}

shaders() {
    # Upstream puts a slower or a different kernel in place of one that does not
    # compile, and says nothing. Here the build must stop.
    sed -E 's/ \|\| (cp vulkan|\$\(GLSLC\)).*//' "$src/Makefile" > "$out/shaders.mk"
    printf '.DELETE_ON_ERROR:\nnx-shaders: $(VULKAN_SHADERS)\n' >> "$out/shaders.mk"
    make -C "$src" -f "$out/shaders.mk" -j"$jobs" GLSLC=glslc veyra-shaders > "$out/shaders.log" 2>&1 || { tail -20 "$out/shaders.log" >&2; exit 1; }
    echo "kernels: $(find "$src/vulkan" -name '*.spv' | wc -l)"
}

common=(-O3 -fno-finite-math-only -D_GNU_SOURCE -DVY_ENGINE -include "$here/vy_port.h" -I"$src" -I"$here")
engine_sources=(q36 q36_ssd q36_image q36_distributed q36_prompt_prefix)

host() {
    mkdir -p "$out/host"
    # Quarkstar's own flags: with gnu99 GCC fuses multiply-adds, which changes the logits.
    common+=(-std=c99)
    local f o=() n=()
    for f in "${engine_sources[@]}" q36_bench; do
        /usr/bin/gcc "${common[@]}" -march=native -DQ36_NO_GPU -Dmain=vy_q36_bench_main -c "$src/$f.c" -o "$out/host/$f.o" &
        o+=("$out/host/$f.o")
    done
    /usr/bin/gcc "${common[@]}" -march=native -DQ36_NO_GPU -DVY_HOST_MAIN -Wall -Wextra -c "$here/vy_engine.c" -o "$out/host/vy_engine.o"
    for f in vy_port vy_table vy_experts vy_experts_pack; do
        /usr/bin/gcc -O2 -std=gnu11 -D_GNU_SOURCE -Wall -Wextra -c "$here/$f.c" -o "$out/host/$f.o"
        n+=("$out/host/$f.o")
    done
    for f in $(jobs -p); do wait "$f"; done
    /usr/bin/gcc "${o[@]}" "$out/host/vy_engine.o" "${n[@]}" -lm -pthread -o "$out/veyra-engine-host"
    for f in port table experts; do
        /usr/bin/gcc -O2 -std=gnu11 -D_GNU_SOURCE -Wall -Wextra "$here/test_$f.c" "${n[@]}" -lm -pthread -o "$out/test-$f"
    done
    echo "host: $out/veyra-engine-host"
}

ps5() {
    export PS5_PAYLOAD_SDK=$vk/.deps/native/ps5-payload-sdk
    mkdir -p "$out/ps5" "$out/assets/vulkan" "$out/assets/licenses"
    local f
    cc() { sh "$vk/tooling/prospero-clang18" -march=znver2 -ffunction-sections -fdata-sections -I"$vk/.deps/native/radv-release/include" "$@"; }
    local vulkan=(-std=gnu99 -ffast-math -fno-finite-math-only -include "$root/engine/lab/vy_vk.h")
    for f in "${engine_sources[@]}" q36_vulkan q36_bench; do
        cc "${common[@]}" "${vulkan[@]}" -Dmain=vy_q36_bench_main -w -c "$src/$f.c" -o "$out/ps5/$f.o" &
    done
    cc "${common[@]}" "${vulkan[@]}" -Wall -Wextra -Wno-unreachable-code-generic-assoc -c "$here/vy_engine.c" -o "$out/ps5/vy_engine.o"
    for f in vy_port vy_table vy_experts; do cc -O2 -std=gnu11 -Wall -Wextra -c "$here/$f.c" -o "$out/ps5/$f.o"; done
    for f in $(jobs -p); do wait "$f"; done
    find "$out/assets/vulkan" -name '*.spv' -delete
    cp "$src"/vulkan/*.spv "$out/assets/vulkan/"
    cp "$src/tests/long_context_story_prompt.txt" "$out/assets/prompt.txt"
    cp "$src/LICENSE" "$out/assets/licenses/quarkstar.txt"
    echo "ps5: $(find "$out/ps5" -name '*.o' | wc -l) objects, assets $(du -sh "$out/assets" | cut -f1)"
}

title() {
    ENGINE_OBJECTS="$(find "$out/ps5" -name '*.o' | sort | tr '\n' ' ')" ENGINE_ASSETS=$out/assets bash "$root/engine/lab/build-title.sh"
}

prepare
case ${1:-title} in
    shaders) shaders ;;
    host) host ;;
    ps5) shaders; ps5 ;;
    title) shaders; ps5; title ;;
    *) sed -n '2,11p' "$0"; exit 2 ;;
esac
