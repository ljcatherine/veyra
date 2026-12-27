#!/usr/bin/env bash
# Builds the engine for the PS5 and links it, with the server, into a title: ps5/lab/build-engine.sh [objects|title]
# Needs what ps5/toolchain/local.sh makes, and takes the driver of ps5/driver/build.sh if it is there.
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/../.." && pwd)"
export VEYRA_WORK=${VEYRA_WORK:-$HOME/veyra-ps5build/work}
W=$VEYRA_WORK env=$VEYRA_WORK/mamba/envs/ps5 vk=$VEYRA_WORK/src/PS5_Vulkan
src=$root/engine/src out=$root/build/ps5
export PATH=$W/shim:$env/bin:/usr/bin:/bin PS5_PAYLOAD_SDK=$vk/.deps/native/ps5-payload-sdk

objects() {
    make -C "$root" -j"$(nproc)" kernels > "$root/build/kernels.log" 2>&1 || { tail -20 "$root/build/kernels.log" >&2; exit 1; }
    mkdir -p "$out/obj" "$out/assets/vulkan" "$out/assets/licenses"
    cc() { sh "$vk/tooling/prospero-clang18" -march=znver2 -ffunction-sections -fdata-sections -I"$vk/.deps/native/radv-release/include" "$@"; }
    local common=(-O3 -D_GNU_SOURCE -DVY_ENGINE -include "$src/vy_port.h" -I"$src" -std=gnu99 -ffast-math -fno-finite-math-only -include "$src/vy_vk.h")
    local f name pids=()
    for f in q36 q36_ssd q36_image q36_distributed q36_prompt_prefix q36_vulkan rax q36_server:veyra_serve_main q36_bench:veyra_bench_main; do
        name=${f#*:}; [[ $name != "$f" ]] || name=main
        cc "${common[@]}" -Dmain="$name" -w -c "$src/${f%:*}.c" -o "$out/obj/${f%:*}.o" & pids+=($!)
    done
    cc "${common[@]}" -Dvy_q36_bench_main=veyra_bench_main -Wall -Wextra -Wno-unreachable-code-generic-assoc -c "$src/vy_engine.c" -o "$out/obj/vy_engine.o" & pids+=($!)
    for f in vy_port vy_table vy_experts vy_files vy_pack vy_texts; do cc -O2 -std=gnu11 -Wall -Wextra -c "$src/$f.c" -o "$out/obj/$f.o" & pids+=($!); done
    for f in "${pids[@]}"; do wait "$f"; done
    find "$out/assets/vulkan" -type f -delete
    cp "$root"/engine/vulkan/*.spv "$src"/vy_kernels.txt "$out/assets/vulkan/"
    cp "$root/engine/LICENSE.quarkstar" "$out/assets/licenses/quarkstar.txt"
    cp "$root/LICENSE" "$out/assets/licenses/veyra.txt"
    echo "ps5: $(find "$out/obj" -name '*.o' | wc -l) objects, $(du -sh "$out/assets" | cut -f1) of kernels"
}

mkdir -p "$root/build"
objects
[[ ${1:-title} == objects ]] && exit 0
[[ -n ${RADV_DIR:-} || ! -d $W/radv-veyra/lib ]] || export RADV_DIR=$W/radv-veyra
ENGINE_OBJECTS="$(find "$out/obj" -name '*.o' | sort | tr '\n' ' ')" ENGINE_ASSETS=$out/assets bash "$root/ps5/lab/build-title.sh"
