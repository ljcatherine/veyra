#!/usr/bin/env bash
# Builds build/lab-llama/llama.bin: the lab title with NexusAI's own llama.cpp in
# place of the engine, to compare the two on one console with one model file.
# Copy it into the lab title's folder as llama.bin; the lab starts it for jobs
# named llama-*.
#
# The libraries are the ones the app links, so run tools/ps5-build/local.sh first.
# APP_TREE names another prepared tree with the same layout.
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/../.." && pwd)"
here=$root/engine/reference
if [[ ${1:-} == --hide-vulkan ]]; then
    # The lab reaches Vulkan through pointers with the commands' names, ggml calls
    # some of the commands by name: hide the lab's in its own two objects.
    shift
    lld=$PS5_PAYLOAD_SDK/bin/ld.lld objcopy=$PS5_PAYLOAD_SDK/bin/llvm-objcopy
    "$lld" -r "$@" -o "$1.all"
    "$objcopy" --keep-global-symbol=main --keep-global-symbol=nx_exit --keep-global-symbol=nx_engine_job "$1.all"
    mv "$1.all" "$1"
    echo 'typedef int nx_empty;' | clang --target=x86_64-unknown-freebsd -x c -c - -o "$2"
    exit 0
fi
W=${NEXUS_WORK:-$HOME/nexus-ps5build/work}
tree=${APP_TREE:-$W/nexusai}
llama=$tree/third_party/llama.cpp
libs=$tree/build/app-ps5/llama
vk=$W/src/PS5_Vulkan
out=$root/build/lab-llama
export PATH=$W/shim:$W/mamba/envs/ps5/bin:/usr/bin:/bin LD_LIBRARY_PATH=$W/mamba/envs/ps5/lib
export PS5_PAYLOAD_SDK=$vk/.deps/native/ps5-payload-sdk PS5_VULKAN_ROOT=$vk
[[ -f $libs/src/libllama.a ]] || { echo "no $libs/src/libllama.a: run tools/ps5-build/local.sh" >&2; exit 2; }
mkdir -p "$out/engine"
"$tree/ps5/app/ps5cxx" -std=c++17 -O3 -Wall -Wextra -fexceptions -fcxx-exceptions -frtti -ffunction-sections -fdata-sections \
    -I "$tree/.deps/ps5-vk-headers/include" -I "$llama/include" -I "$llama/ggml/include" -c "$here/nx_llama.cpp" -o "$out/engine/nx_llama.o"
"$tree/ps5/app/ps5cc" -O2 -c "$tree/ps5/app/compat_app.c" -o "$out/engine/compat_app.o"
rm -f "$out/engine/libcompat.a"
"$PS5_PAYLOAD_SDK/bin/llvm-ar" rcs "$out/engine/libcompat.a" "$out/engine/compat_app.o"
LAB_EXECUTABLE=llama LAB_CFLAGS=-DNX_LAB_LLAMA LAB_PREPARE="bash $here/build.sh --hide-vulkan" CPP_RUNTIME=$tree/ps5/app/cpp_runtime.cpp \
    ENGINE_OBJECTS="$out/engine/nx_llama.o $libs/src/libllama.a $(find "$libs/ggml" -name '*.a' | sort | tr '\n' ' ')$out/engine/libcompat.a" \
    bash "$root/engine/lab/build-title.sh"
git -C "$llama" log -1 --format='llama.cpp %H' | tee "$out/llama.version"
