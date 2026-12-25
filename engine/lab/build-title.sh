#!/usr/bin/env bash
# Builds the engine lab title into build/lab/<TITLE_ID>, from the toolchain
# tools/ps5-build/local.sh makes. Only PS5_Vulkan's driver is needed, not the
# OpenGL SDK. ENGINE_OBJECTS adds the engine's own object files or archives,
# ENGINE_ASSETS a folder to copy into the title.
#
# The link follows PS5_Vulkan's tools/build-radv-title.sh (Mihawk-99, GPL-3.0).
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/../.." && pwd)"
here=$root/engine/lab
W=${NEXUS_WORK:-$HOME/nexus-ps5build/work}
vk=$W/src/PS5_Vulkan
sdk=$vk/.deps/native/ps5-payload-sdk
radv=$vk/.deps/native/radv-release
archive=$radv/lib/libvulkan_radeon.ps5.a
native=$vk/tooling/native
tool=$vk/build/host/ps5-native-tool
title=${TITLE_ID:-PPSA99746}
out=$root/build/lab
[[ $title =~ ^PPSA[0-9]{5}$ && $title != PPSA99581 && $title != PPSA99575 ]] || { echo "bad test title ID $title" >&2; exit 2; }
export PATH=$W/shim:$W/mamba/envs/ps5/bin:/usr/bin:/bin LD_LIBRARY_PATH=$W/mamba/envs/ps5/lib PS5_PAYLOAD_SDK=$sdk
[[ -f $archive ]] || { echo "no $archive: run tools/ps5-build/local.sh" >&2; exit 2; }
mkdir -p "$out/obj" "$out/stubs"

if [[ ! -x $tool ]]; then # PS5_Vulkan's build.sh makes the same tool the same way
    mkdir -p "$(dirname "$tool")"
    z=$vk/.deps/native/zlib/root/usr
    /usr/bin/g++ -std=c++20 -O2 -w -I "$z/include" "$native"/{native_app_builder,self_container,elf_object,sce_module_writer}.cpp \
        "$z/lib/libz.a" -o "$tool"
fi
[[ -f $vk/runtime/libc.prx ]] || (cd "$vk" && bash tools/rebuild-libc.sh)

cc() { sh "$vk/tooling/prospero-clang18" -march=znver2 "$@"; }
: > "$out/obj/probe_shaders.h"
for mode in READ FMA32 FMA16 TINY; do
    glslangValidator -V --target-env vulkan1.2 -D$mode --vn "nx_probe_${mode,,}" "$here/probe.comp" -o "$out/obj/$mode.h" > /dev/null
    cat "$out/obj/$mode.h" >> "$out/obj/probe_shaders.h"
done
cc -std=gnu11 -O2 -Wall -Wextra -ffunction-sections -fdata-sections -I "$radv/include" -I "$out/obj" -c "$here/nx_lab.c" -o "$out/obj/nx_lab.o"
cc -std=gnu11 -O2 -Wall -Wextra -I "$radv/include" -c "$here/nx_vk.c" -o "$out/obj/nx_vk.o"
cc -std=gnu11 -O2 -Wall -Wextra -c "$root/engine/ps5/nx_apr.c" -o "$out/obj/nx_apr.o"
for f in app_crt app_cpp_runtime; do
    cc -std=c++20 -O2 -fno-exceptions -fno-rtti -ffunction-sections -fdata-sections -c "$native/$f.cpp" -o "$out/obj/$f.o"
done

# AGC comes from system modules: these stubs only name the imports RADV makes.
imports=$("$sdk/bin/llvm-nm" -u "$archive" 2>/dev/null | awk '{print $NF}' | grep -E '^sceAgc' | sort -u)
for lib in libSceAgc libSceAgcDriver; do
    for name in $imports; do
        case $name in sceAgcDriver*) owner=libSceAgcDriver ;; *) owner=libSceAgc ;; esac
        [[ $owner != "$lib" ]] || echo "void $name(void) {}"
    done > "$out/stubs/$lib.c"
    cc -O2 -fPIC -c "$out/stubs/$lib.c" -o "$out/obj/${lib}_stub.o"
    "$sdk/bin/prospero-lld" --shared -soname "$lib.prx" -o "$out/stubs/$lib.so" "$out/obj/${lib}_stub.o"
done

# The storage DMA's module, named the same way (as PS5LM's scripts/build-app.sh).
for name in sceAmprCommandBufferConstructor sceAmprCommandBufferReset sceAmprCommandBufferSetBuffer \
    sceAmprAprCommandBufferConstructor sceAmprAprCommandBufferReadFile; do echo "int $name(void) { return -1; }"; done > "$out/stubs/libSceAmpr.c"
cc -O2 -fPIC -c "$out/stubs/libSceAmpr.c" -o "$out/obj/libSceAmpr_stub.o"
"$sdk/bin/prospero-lld" --shared -soname libSceAmpr.prx -o "$out/stubs/libSceAmpr.so" "$out/obj/libSceAmpr_stub.o"

# radv-link.sh looks for Clang's builtins where Debian and Arch keep them.
builtins=$(find "$(clang --print-resource-dir)" -name 'libclang_rt.builtins*.a' | grep -E 'x86_64' | head -1)
mkdir -p "$out/clang/lib/linux"
ln -sf "$builtins" "$out/clang/lib/linux/libclang_rt.builtins-x86_64.a"
printf '#!/bin/sh\n[ "$1" = --print-resource-dir ] && { echo "%s"; exit 0; }\nexec clang "$@"\n' "$out/clang" > "$out/clang/clang"
chmod +x "$out/clang/clang"
# shellcheck source=/dev/null
source "$vk/tools/radv-link.sh"
PS5_CLANG=$out/clang/clang radv_link_recipe "$vk" "$sdk" "$archive"
read -r -a engine <<< "${ENGINE_OBJECTS:-}"
"$sdk/bin/prospero-lld" "${radv_linker_script[@]}" --eh-frame-hdr "${radv_link_flags[@]}" \
    --version-script "$native/app-symbols.map" --exclude-libs=ALL -e _start -o "$out/pie.elf" \
    "$out/obj/app_crt.o" "$out/obj/app_cpp_runtime.o" "$out/obj/nx_lab.o" "$out/obj/nx_vk.o" "$out/obj/nx_apr.o" "${engine[@]}" \
    "$out/stubs/libSceAgc.so" "$out/stubs/libSceAgcDriver.so" "$out/stubs/libSceAmpr.so" "${radv_link_inputs[@]}" --as-needed "$sdk"/target/lib/*.so
"$tool" link --in "$out/pie.elf" --out "$out/eboot.elf" --stub-dir "$sdk/target/lib" --stub "$out/stubs/libSceAgc.so" \
    --stub "$out/stubs/libSceAgcDriver.so" --stub "$out/stubs/libSceAmpr.so" --module-sdk 0x02000009 --companion-sdk 0x08050001 --file-name eboot.elf

app=$out/$title
rm -rf -- "$app"
mkdir -p "$app/sce_sys" "$app/sce_module"
"$tool" self --sign --in "$out/eboot.elf" --out "$app/eboot.bin" --magic 0x1D3D154F
python3 - "$vk/sce_sys/param-radv.json" "$app/sce_sys/param.json" "$title" <<'PY'
import json, sys
source, target, title = sys.argv[1:]
param = json.load(open(source, encoding="utf-8"))
param.update(titleId=title, conceptId=title[4:], contentId=f"UP9000-{title}_00-NEXUSLAB00000001",
             # What PS5LM 0.13.0 ships: 12.19 GiB of direct memory, against 11.44 with its old page-table blocks.
             attribute3=4194304, kernel={"flexibleMemorySize": 268435456})
assert len(param["contentId"]) == 36
param["localizedParameters"]["en-US"]["titleName"] = "Nexus Engine Lab"
json.dump(param, open(target, "w", encoding="utf-8", newline="\n"), indent=2)
PY
cp "$root/assets/icon0.png" "$app/sce_sys/icon0.png" 2>/dev/null || cp "$vk/sce_sys/icon0.png" "$app/sce_sys/icon0.png"
cp "$vk"/sce_sys/pic[01].dds "$app/sce_sys/"
cp "$vk/runtime/libc.prx" "$app/sce_module/libc.prx"
[[ -z ${ENGINE_ASSETS:-} ]] || cp -r "$ENGINE_ASSETS"/. "$app/"
chmod 755 "$app/eboot.bin" "$app/sce_module/libc.prx"
"$tool" self --inspect --file "$app/eboot.bin" > /dev/null
echo "lab title: $app ($(stat -c %s "$app/eboot.bin") bytes)"
