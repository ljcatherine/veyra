#!/usr/bin/env bash
# Builds the engine lab title into build/lab/<TITLE_ID>, from the toolchain
# ps5/toolchain/local.sh makes. Only PS5_Vulkan's driver is needed, not the
# OpenGL SDK. ENGINE_OBJECTS adds the engine's own object files or archives,
# ENGINE_ASSETS a folder to copy into the title. LAB_EXECUTABLE=name builds only
# another executable for the same title, in build/lab-name: ps5/reference
# makes llama.bin that way, with LAB_CFLAGS, LAB_PREPARE (a command that gets the
# lab's object files) and CPP_RUNTIME (a start file that keeps C++ exceptions).
#
# The link follows PS5_Vulkan's tools/build-radv-title.sh (Mihawk-99, GPL-3.0).
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/../.." && pwd)"
here=$root/ps5/lab
W=${VEYRA_WORK:-$HOME/veyra-ps5build/work}
vk=$W/src/PS5_Vulkan
sdk=$vk/.deps/native/ps5-payload-sdk
radv=${RADV_DIR:-$vk/.deps/native/radv-release} # another build of the driver, to try a change
archive=$radv/lib/libvulkan_radeon.ps5.a
native=$vk/tooling/native
tool=$vk/build/host/ps5-native-tool
title=${TITLE_ID:-PPSA99746}
extra=${LAB_EXECUTABLE:-}
out=$root/build/lab${extra:+-$extra}
[[ $title =~ ^PPSA[0-9]{5}$ && $title != PPSA99581 && $title != PPSA99575 ]] || { echo "bad test title ID $title" >&2; exit 2; }
export PATH=$W/shim:$W/mamba/envs/ps5/bin:/usr/bin:/bin LD_LIBRARY_PATH=$W/mamba/envs/ps5/lib PS5_PAYLOAD_SDK=$sdk
[[ -f $archive ]] || { echo "no $archive: run ps5/toolchain/local.sh" >&2; exit 2; }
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
for mode in READ FMA32 FMA16 TINY ECHO SPIN CHECK; do
    glslangValidator -V --target-env vulkan1.2 -D$mode --vn "vy_probe_${mode,,}" "$here/probe.comp" -o "$out/obj/$mode.h" > /dev/null
    cat "$out/obj/$mode.h" >> "$out/obj/probe_shaders.h"
done
cc -std=gnu11 -O2 -Wall -Wextra -ffunction-sections -fdata-sections ${LAB_CFLAGS:-} -I "$radv/include" -I "$out/obj" -I "$root/engine/src" -c "$here/vy_lab.c" -o "$out/obj/vy_lab.o"
cc -std=gnu11 -O2 -Wall -Wextra -I "$radv/include" -I "$root/engine/src" -c "$root/engine/src/vy_vk.c" -o "$out/obj/vy_vk.o"
cc -std=c++20 -O2 -fno-exceptions -fno-rtti -ffunction-sections -fdata-sections -c "$native/app_crt.cpp" -o "$out/obj/app_crt.o"
exceptions=(-fno-exceptions -fno-rtti)
[[ -z ${CPP_RUNTIME:-} ]] || exceptions=(-fexceptions -fcxx-exceptions)
cc -std=c++20 -O2 "${exceptions[@]}" -ffunction-sections -fdata-sections -c "${CPP_RUNTIME:-$native/app_cpp_runtime.cpp}" -o "$out/obj/app_cpp_runtime.o"
[[ -z ${LAB_PREPARE:-} ]] || $LAB_PREPARE "$out/obj/vy_lab.o" "$out/obj/vy_vk.o"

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
for name in CommandBufferConstructor CommandBufferReset CommandBufferSetBuffer CommandBufferGetCurrentOffset \
    AprCommandBufferConstructor AprCommandBufferReadFile; do echo "void sceAmpr$name(void) {}"; done > "$out/stubs/libSceAmpr.c"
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
if [[ -n $extra ]]; then # llama.cpp's support objects bring their own getaddrinfo
    kept=()
    for f in "${radv_link_flags[@]}"; do case $f in --defsym=getaddrinfo=*|--defsym=freeaddrinfo=*) ;; *) kept+=("$f") ;; esac; done
    radv_link_flags=("${kept[@]}")
fi
link() { "$sdk/bin/prospero-lld" "${radv_linker_script[@]}" --eh-frame-hdr "${radv_link_flags[@]}" --wrap=create_mspace \
    --version-script "$native/app-symbols.map" --exclude-libs=ALL -e _start -o "$out/pie.elf" \
    "$out/obj/app_crt.o" "$out/obj/app_cpp_runtime.o" "$out/obj/vy_lab.o" "$out/obj/vy_vk.o" "$@" --start-group "${engine[@]}" --end-group \
    "$out/stubs/libSceAgc.so" "$out/stubs/libSceAgcDriver.so" "$out/stubs/libSceAmpr.so" "${radv_link_inputs[@]}" --as-needed "$sdk"/target/lib/*.so; }
# Linked twice: the second time with a list of what the first one imports, for the job "imports". The SDK names functions
# that a console leaves at address 0, and neither the linker nor a run that does not reach them says so.
link
{ echo 'struct vy_import { const char *name; const void *at; };'
  names=$(readelf --dyn-syms -W "$out/pie.elf" | awk '$7 == "UND" && $4 == "FUNC" || $7 == "UND" && $4 == "NOTYPE" && $8 { sub(/@.*/, "", $8); print $8 }' | sort -u)
  for name in $names; do echo "extern const char import_$name[] __asm__(\"$name\");"; done
  echo 'const struct vy_import vy_imports[] = {'
  for name in $names; do echo "    {\"$name\", import_$name},"; done
  echo '    {0, 0}};'; } > "$out/obj/imports.c"
cc -std=gnu11 -O1 -c "$out/obj/imports.c" -o "$out/obj/imports.o"
link "$out/obj/imports.o"
"$tool" link --in "$out/pie.elf" --out "$out/eboot.elf" --stub-dir "$sdk/target/lib" --stub "$out/stubs/libSceAgc.so" \
    --stub "$out/stubs/libSceAgcDriver.so" --stub "$out/stubs/libSceAmpr.so" --module-sdk 0x02000009 --companion-sdk 0x08050001 --file-name eboot.elf

if [[ -n $extra ]]; then
    "$tool" self --sign --in "$out/eboot.elf" --out "$out/$extra.bin" --magic 0x1D3D154F
    "$tool" self --inspect --file "$out/$extra.bin" > /dev/null
    echo "lab executable: $out/$extra.bin ($(stat -c %s "$out/$extra.bin") bytes)"
    exit 0
fi
app=$out/$title
rm -rf -- "$app"
mkdir -p "$app/sce_sys" "$app/sce_module"
"$tool" self --sign --in "$out/eboot.elf" --out "$app/eboot.bin" --magic 0x1D3D154F
python3 - "$vk/sce_sys/param-radv.json" "$app/sce_sys/param.json" "$title" <<'PY'
import json, sys
source, target, title = sys.argv[1:]
param = json.load(open(source, encoding="utf-8"))
param.update(titleId=title, conceptId=title[4:], contentId=f"UP9000-{title}_00-VEYRALAB00000001",
             # What PS5LM 0.13.0 ships: 12.19 GiB of direct memory, against 11.44 with its old page-table blocks.
             attribute3=4194304, kernel={"flexibleMemorySize": 268435456})
assert len(param["contentId"]) == 36
param["localizedParameters"]["en-US"]["titleName"] = "Veyra Engine"
json.dump(param, open(target, "w", encoding="utf-8", newline="\n"), indent=2)
PY
cp "$root/assets/brand/icon-512.png" "$app/sce_sys/icon0.png"
cp "$vk/runtime/libc.prx" "$app/sce_module/libc.prx"
[[ -z ${ENGINE_ASSETS:-} ]] || cp -r "$ENGINE_ASSETS"/. "$app/"
chmod 755 "$app/eboot.bin" "$app/sce_module/libc.prx"
"$tool" self --inspect --file "$app/eboot.bin" > /dev/null
echo "lab title: $app ($(stat -c %s "$app/eboot.bin") bytes)"
