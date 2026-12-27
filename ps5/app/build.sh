#!/usr/bin/env bash
# Builds Veyra's PS5 titles into build/app-ps5/title/<title ID>: Veyra, and Veyra Engine, the same without a screen. In them: the app and its screen, Veyra's engine, and llama.cpp's
# server for the models Veyra's engine does not run, all on RADV. ps5/toolchain/local.sh makes everything this needs;
# afterwards this script alone rebuilds the title. What takes long and seldom changes (llama.cpp, the OpenGL driver, the
# interface kit) stays in VEYRA_WORK/app/build. VEYRA_CONTROL_PIN names a header with the digest of the one control token
# to accept.
#
# The link follows PS5_Vulkan's tools/build-radv-title.sh (Mihawk-99) and PS5LM Plus's build-app.sh, both GPL-3.0.
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export VEYRA_WORK=${VEYRA_WORK:-$HOME/veyra-ps5build/work}
W=$VEYRA_WORK vk=$VEYRA_WORK/src/PS5_Vulkan app=$root/ps5/app
sdk=$vk/.deps/native/ps5-payload-sdk tool=$vk/build/host/ps5-native-tool
# Our build of the driver (ps5/driver/build.sh) if it is there, else the pinned one.
[[ -n ${RADV_DIR:-} || ! -d $W/radv-veyra/lib ]] || RADV_DIR=$W/radv-veyra
radv=${RADV_DIR:-$vk/.deps/native/radv-release}
archive=$radv/lib/libvulkan_radeon.ps5.a
glsdk=${PS5_OPENGL_SDK:-$W/ps5-opengl/build/sdk/ps5-opengl-gl46}
llama=$W/app/third_party/llama.cpp kit=$W/app/third_party/ps5-homebrew-ui
mbedtls=$W/app/third_party/mbedtls certificates=$W/app/third_party/certificates.pem
cache=$W/app/build out=$root/build/app-ps5 obj=$root/build/app-ps5/obj headers=$W/app/build/vk-headers
if [[ -d $W/mamba/envs/ps5 ]]; then
    export PATH=$W/shim:$W/mamba/envs/ps5/bin:/usr/bin:/bin LD_LIBRARY_PATH=$W/mamba/envs/ps5/lib
fi
export PS5_PAYLOAD_SDK=$sdk PS5_VULKAN_ROOT=$vk
[[ -n ${VEYRA_PAYLOAD_SDK:-} || ! -d $W/payload-sdk/bin ]] || VEYRA_PAYLOAD_SDK=$W/payload-sdk
for f in "$archive" "$tool" "$vk/runtime/libc.prx" "$sdk/bin/prospero-lld" "$glsdk/lib/libPS5OpenGL.a" "$llama/CMakeLists.txt" "$kit/src" "$mbedtls/library" "$certificates"; do
    [[ -e $f ]] || { echo "ps5/app: missing $f: run ps5/toolchain/local.sh" >&2; exit 2; }
done
mkdir -p "$obj" "$out/stubs" "$cache/gl" "$cache/kit"
cc() { sh "$app/ps5cc" -march=znver2 -O2 -ffile-prefix-map="$root/"= -ffunction-sections -fdata-sections "$@"; }
cxx() { sh "$app/ps5cxx" -march=znver2 -std=c++20 -O2 -ffile-prefix-map="$root/"= -ffunction-sections -fdata-sections -fexceptions -fcxx-exceptions "$@"; }

# ---- what seldom changes

# The Vulkan and SPIR-V headers by themselves, so that the cross build never sees the host's libc headers beside them.
if [[ ! -f $headers/include/vulkan/vulkan.hpp ]]; then
    from=${VEYRA_HOST_INCLUDE:-$W/mamba/envs/ps5/include}
    [[ -d $from/vulkan ]] || from=/usr/include
    mkdir -p "$headers/include" "$headers/cmake"
    cp -r "$from"/{vulkan,vk_video,spirv} "$headers/include/"
    printf 'add_library(SPIRV-Headers::SPIRV-Headers INTERFACE IMPORTED)\nset_target_properties(SPIRV-Headers::SPIRV-Headers PROPERTIES\n    INTERFACE_INCLUDE_DIRECTORIES "%s")\nset(SPIRV-Headers_FOUND TRUE)\n' \
        "$headers/include" > "$headers/cmake/SPIRV-HeadersConfig.cmake"
fi

# llama.cpp with our patches, built again when the commit, a patch or a flag changes. Its messages name files from its own
# folder on, not where it was built.
flags="-DSUBPROCESS_HAVE_CWD=0 -I$headers/include -ffile-prefix-map=$llama/="
stamp=$({ git -C "$llama" rev-parse HEAD; echo "$flags"; cat "$app"/patches/llama.cpp/*.patch; } | sha256sum | cut -d' ' -f1)
if [[ $(cat "$cache/llama.stamp" 2> /dev/null) != "$stamp" ]]; then
    git -C "$llama" checkout -q -- .
    for p in "$app"/patches/llama.cpp/*.patch; do git -C "$llama" apply "$p"; done
    # It throws, catches and uses dynamic_cast; the PS5 target turns exceptions and RTTI off by default.
    cmake -S "$llama" -B "$cache/llama" -G Ninja -DCMAKE_TOOLCHAIN_FILE="$app/toolchain.cmake" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags -fexceptions -fcxx-exceptions -frtti" \
        -DBUILD_SHARED_LIBS=OFF -DGGML_BACKEND_DL=OFF -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=OFF \
        -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX512=OFF \
        -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF -DGGML_VULKAN=ON \
        -DVulkan_INCLUDE_DIR="$headers/include" -DVulkan_LIBRARY="$archive" \
        -DVulkan_GLSLC_EXECUTABLE="$(command -v glslc)" -DSPIRV-Headers_DIR="$headers/cmake" -DMATH_LIBRARY=SceLibcInternal \
        -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_UI=ON -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
        > "$cache/llama.log" 2>&1 || { tail -30 "$cache/llama.log" >&2; exit 1; }
    cmake --build "$cache/llama" --target llama-server-impl
    echo "$stamp" > "$cache/llama.stamp"
fi

# The screen: ps5-opengl (EGL, OpenGL 4.6) is a Mesa of its own, and shares thousands of symbol names with RADV's. Linked
# into one object with only the GL and EGL functions left global, the two never meet. What it prints goes through gl_log.c.
gl=$cache/gl/gl_api.o
if [[ ! -f $gl || $glsdk/lib/libPS5OpenGL.a -nt $gl || $app/gl_log.c -nt $gl ]]; then
    gllibs=()
    for l in $(sed -n '/GROUP (/,/)/p' "$glsdk/lib/libPS5OpenGL.a" | grep -oE 'lib[a-z0-9_.]+\.a'); do gllibs+=("$glsdk/lib/$l"); done
    "$sdk/bin/llvm-nm" --defined-only -g "$glsdk"/lib/lib{ps5_opengl_core33,glapi_bridge,glapi}.a 2> /dev/null |
        awk 'NF>=3 && $2 ~ /[TW]/ {print $3}' | grep -E '^(gl|egl)[A-Z]|^ps5_opengl' | sort -u > "$cache/gl/api.txt"
    us=()
    while read -r name; do us+=(-u "$name"); done < "$cache/gl/api.txt"
    "$sdk/bin/ld.lld" -r "${us[@]}" -u ps5_agc_gate2_run --start-group "${gllibs[@]}" --end-group -o "$cache/gl/all.o"
    "$sdk/bin/llvm-objcopy" --keep-global-symbols="$cache/gl/api.txt" --redefine-sym printf=veyra_gl_printf \
        --redefine-sym fprintf=veyra_gl_fprintf "$cache/gl/all.o" "$gl"
    rm -f "$cache/gl/all.o"
fi

# ps5-homebrew-ui's kit: drawing, controls, sound and its console platform layer, without its shell, designs or demo.
kitflags=(-DGL_GLEXT_PROTOTYPES=1 -I "$kit/src" -I "$kit/third_party" -I "$glsdk/include")
mapfile -t sources < <(find "$kit"/src/{gfx,ui,core,audio,third_party,platform/ps5} -type f \( -name '*.cpp' -o -name '*.c' \) \
    ! -name display_egl.cpp | sort)
kit_objects=() pids=()
for src in "${sources[@]}"; do
    o=$cache/kit/$(echo "${src#"$kit/src/"}" | tr / _).o
    kit_objects+=("$o")
    [[ -f $o && $o -nt $src ]] && continue
    if [[ $src == *.c ]]; then cc -std=c11 -w -I "$kit/src" -c "$src" -o "$o" & else cxx "${kitflags[@]}" -w -c "$src" -o "$o" & fi
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

# TLS for downloads, built again when the release or what we take of it changes.
tls=$cache/tls/libtls.a
stamp=$(cat "$mbedtls/include/mbedtls/build_info.h" "$app"/tls/* | sha256sum | cut -d' ' -f1)
if [[ $(cat "$cache/tls.stamp" 2> /dev/null) != "$stamp" ]]; then
    mkdir -p "$cache/tls"
    bash "$app/tls/build.sh" "$mbedtls" "$tls" "$sdk/bin/llvm-ar" sh "$app/ps5cc" -march=znver2 -O2 -ffunction-sections -fdata-sections
    echo "$stamp" > "$cache/tls.stamp"
fi
mapfile -t tlsflags < <(bash "$app/tls/build.sh" "$mbedtls")

# ---- Veyra's engine

# One object with a few functions global: its other names must not meet llama.cpp's or the drivers'.
bash "$root/ps5/lab/build-engine.sh" objects
cc -std=gnu11 -Wall -Wextra -I "$radv/include" -I "$root/engine/src" -c "$root/engine/src/vy_vk.c" -o "$obj/vy_vk.o"
"$sdk/bin/ld.lld" -r "$root"/build/ps5/obj/*.o "$obj/vy_vk.o" -o "$obj/engine_all.o"
"$sdk/bin/llvm-objcopy" --keep-global-symbol=vy_engine_job --keep-global-symbol=vy_server_status --keep-global-symbol=vy_server_stop --keep-global-symbol=vy_server_forget \
    --wildcard --keep-global-symbol='vy_pack_*' --keep-global-symbol='vy_file*' --keep-global-symbol=__wrap_create_mspace "$obj/engine_all.o" "$obj/engine.o"
rm -f "$obj/engine_all.o"

# ---- the app

pids=()
pin=()
if [[ -n ${VEYRA_CONTROL_PIN:-} ]]; then
    [[ -f $VEYRA_CONTROL_PIN && ! -L $VEYRA_CONTROL_PIN && $(stat -c %u:%a "$VEYRA_CONTROL_PIN") == "$(id -u):600" ]] || {
        echo "ps5/app: VEYRA_CONTROL_PIN must be a regular file only you can read" >&2; exit 2; }
    pin=(-DVEYRA_CONTROL_REQUIRE_PROVISIONING_PIN=1 -include "$VEYRA_CONTROL_PIN")
fi
warn=(-Wall -Wextra -I "$root/engine/src" -isystem "$llama/vendor")
cxx "${warn[@]}" "${kitflags[@]}" -frtti -I "$app" -I "$headers/include" -I "$llama/ggml/include" -c "$app/main.cpp" -o "$obj/main.o" & pids+=($!)
cxx "${warn[@]}" "${pin[@]}" -c "$app/control.cpp" -o "$obj/control.o" & pids+=($!)
for f in model_plan settings market manage chat probes updates writer; do cxx "${warn[@]}" -c "$app/$f.cpp" -o "$obj/$f.o" & pids+=($!); done
cxx "${warn[@]}" "${tlsflags[@]}" -c "$app/fetch.cpp" -o "$obj/fetch.o" & pids+=($!)
for f in display stats screen/app_ui screen/screens screen/startup screen/theme; do
    cxx "${warn[@]}" "${kitflags[@]}" -I "$app" -c "$app/$f.cpp" -o "$obj/${f#screen/}.o" & pids+=($!)
done
cc -I "$llama/vendor/hash" -c "$llama/vendor/hash/sha256/sha256.c" -o "$obj/sha256.o" & pids+=($!)
cc -c "$app/compat_app.c" -o "$obj/compat_app.o" & pids+=($!)
cc -Wall -Wextra -c "$app/gl_log.c" -o "$obj/gl_log.o" & pids+=($!)
cxx -fno-exceptions -fno-rtti -c "$vk/tooling/native/app_crt.cpp" -o "$obj/app_crt.o" & pids+=($!)
cxx -c "$app/cpp_runtime.cpp" -o "$obj/app_cpp_runtime.o" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done
# In archives, so that --exclude-libs keeps their names local: the SDK's stub modules define some of the same ones, and
# lld would otherwise export ours to interpose them, which the title converter refuses.
rm -f "$obj"/lib*.a
"$sdk/bin/llvm-ar" rcs "$obj/libcompat.a" "$obj/compat_app.o" "$obj/gl_log.o"
"$sdk/bin/llvm-ar" rcs "$obj/libgl.a" "$gl"
"$sdk/bin/llvm-ar" rcs "$obj/libkit.a" "${kit_objects[@]}"
"$sdk/bin/llvm-ar" rcs "$obj/libengine.a" "$obj/engine.o"

# AGC and AMPR come from system modules: these stubs only name the functions the drivers and the engine import.
imports=$("$sdk/bin/llvm-nm" -u "$gl" "$archive" "$obj/engine.o" 2> /dev/null | awk '{print $NF}' | grep -E '^sce(Agc|Ampr)' | sort -u)
for lib in libSceAgc libSceAgcDriver libSceAmpr; do
    for name in $imports; do
        case $name in sceAgcDriver*) owner=libSceAgcDriver ;; sceAmpr*) owner=libSceAmpr ;; *) owner=libSceAgc ;; esac
        [[ $owner != "$lib" ]] || echo "void $name(void) {}"
    done > "$out/stubs/$lib.c"
    cc -fPIC -c "$out/stubs/$lib.c" -o "$obj/${lib}_stub.o"
    "$sdk/bin/prospero-lld" --shared -soname "$lib.prx" -o "$out/stubs/$lib.so" "$obj/${lib}_stub.o"
done

# radv-link.sh looks for Clang's builtins where Debian and Arch keep them.
builtins=$(find "$(clang --print-resource-dir)" -name 'libclang_rt.builtins*.a' | grep x86_64 | head -1)
mkdir -p "$out/clang/lib/linux"
ln -sf "$builtins" "$out/clang/lib/linux/libclang_rt.builtins-x86_64.a"
printf '#!/bin/sh\n[ "$1" = --print-resource-dir ] && { echo "%s"; exit 0; }\nexec clang "$@"\n' "$out/clang" > "$out/clang/clang"
chmod +x "$out/clang/clang"
# shellcheck source=/dev/null
source "$vk/tools/radv-link.sh"
PS5_CLANG=$out/clang/clang radv_link_recipe "$vk" "$sdk" "$archive"
flags=() # the platform's getaddrinfo always fails; compat_app.c has a numeric one
for f in "${radv_link_flags[@]}"; do case $f in --defsym=getaddrinfo=*|--defsym=freeaddrinfo=*) ;; *) flags+=("$f") ;; esac; done
mapfile -t libs < <(find "$cache/llama/" -name '*.a' | sort)
"$sdk/bin/prospero-lld" "${radv_linker_script[@]}" --eh-frame-hdr "${flags[@]}" --wrap=sceAgcInit --wrap=create_mspace \
    --version-script "$vk/tooling/native/app-symbols.map" --exclude-libs=ALL -e _start -o "$out/pie.elf" \
    "$obj"/{app_crt,app_cpp_runtime,main,control,model_plan,settings,fetch,market,manage,chat,probes,updates,writer,display,stats,app_ui,screens,startup,theme,sha256}.o \
    --start-group "${libs[@]}" "$tls" "$obj"/lib{engine,kit,compat,gl}.a --end-group "$out"/stubs/*.so \
    "${radv_link_inputs[@]}" --as-needed "$sdk"/target/lib/*.so
"$tool" link --in "$out/pie.elf" --out "$out/eboot.elf" --stub-dir "$sdk/target/lib" --stub "$out/stubs/libSceAgc.so" \
    --stub "$out/stubs/libSceAgcDriver.so" --stub "$out/stubs/libSceAmpr.so" --module-sdk 0x02000009 --companion-sdk 0x08050001 --file-name eboot.elf

# ---- the title

title_id=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["titleId"])' "$app/sce_sys/param.json")
title=$out/title/$title_id
rm -rf -- "$out/title"
mkdir -p "$title"/{sce_sys,sce_module,assets/fonts,assets/audio,payloads}
"$tool" self --sign --in "$out/eboot.elf" --out "$title/eboot.bin" --magic 0x1D3D154F
"$tool" self --inspect --file "$title/eboot.bin" > /dev/null
cp "$app/sce_sys/param.json" "$title/sce_sys/"
cp "$root/assets/brand/icon-512.png" "$title/sce_sys/icon0.png"
background=$app/sce_sys/source/background.cpp
if [[ ! -f $out/background.dds || $background -nt $out/background.dds ]]; then
    env -u LD_LIBRARY_PATH "${VEYRA_HOST_CXX:-/usr/bin/g++}" -std=c++20 -O2 "$background" -o "$out/background"
    env -u LD_LIBRARY_PATH "$out/background" "$out/background.dds"
fi
cp "$out/background.dds" "$title/sce_sys/pic0.dds"
cp "$out/background.dds" "$title/sce_sys/pic1.dds"
cp "$vk/runtime/libc.prx" "$title/sce_module/"
cp -r "$root/build/ps5/assets/." "$title/" # the engine's kernels, and licences
cp "$certificates" "$title/certificates.pem" # the authorities a server's certificate may come from
cp "$llama/LICENSE" "$title/licenses/llama.cpp.txt"
cp "$mbedtls/LICENSE" "$title/licenses/mbedtls.txt"
cp "$root/THIRD_PARTY.md" "$title/licenses/"
# The screen's fonts and sounds are ps5-homebrew-ui's, with their licences.
for font in inter-regular inter-semibold montserrat-medium dejavu-sans-mono; do cp "$kit/assets/fonts/$font.huifont" "$title/assets/fonts/"; done
cp "$kit/assets/fonts/"*LICENSE* "$title/assets/fonts/"
cp -r "$kit/assets/audio/sfx" "$title/assets/audio/"
# ps5-exporter (Marice, GPL-3.0): a title may not read the temperature, fan or power sensors, a payload may. The app
# sends it to elfldr when it is not running.
exporter=$cache/ps5-exporter-0.2.0.elf
[[ ! -x $W/llvm21/bin/llvm-config ]] || export LLVM_CONFIG=$W/llvm21/bin/llvm-config
if [[ -n ${VEYRA_PAYLOAD_SDK:-} ]]; then # the release was built with an SDK that does not know firmware 14.40
    exporter=$cache/ps5-exporter/ps5-exporter.elf
    [[ -d $cache/ps5-exporter/.git ]] || git clone -q https://github.com/Marice/ps5-exporter "$cache/ps5-exporter"
    git -C "$cache/ps5-exporter" checkout -q --detach 5a0b3b67c2a8bbc901bc4768e3e36712456588f7
    make -s -C "$cache/ps5-exporter" PS5_PAYLOAD_SDK="$VEYRA_PAYLOAD_SDK"
elif [[ ! -f $exporter ]]; then
    env -u LD_LIBRARY_PATH curl -sSfL -o "$exporter.part" https://github.com/Marice/ps5-exporter/releases/download/v0.2.0/ps5-exporter.elf
    echo "0d19f7a293eeb30178ba562a3712abfdc50f6b6ebbe180ceaad92dc557948ba8  $exporter.part" | sha256sum -c --quiet
    mv "$exporter.part" "$exporter"
fi
cp "$exporter" "$title/payloads/ps5-exporter.elf"
printf '%s\n' "ps5-exporter v0.2.0 by Marice, GPL-3.0-or-later: https://github.com/Marice/ps5-exporter" \
    "Source: https://github.com/Marice/ps5-exporter/tree/v0.2.0" > "$title/payloads/ps5-exporter-NOTICE.txt"
# Our own payload, which writes the big files (ps5/tools/writer.c). Without it everything works, and downloads are slow.
if [[ -n ${VEYRA_PAYLOAD_SDK:-} ]]; then
    PS5_PAYLOAD_SDK=$VEYRA_PAYLOAD_SDK "$VEYRA_PAYLOAD_SDK/bin/prospero-clang" -O2 -Wall -Wextra "$root/ps5/tools/writer.c" -o "$title/payloads/veyra-writer.elf"
fi
chmod 755 "$title/eboot.bin" "$title/sce_module/libc.prx"

# Veyra Engine: the same program, which opens no screen when it finds the file engine-only. No picture either, so that the
# television stays black from the start.
engine_id=PPSA99749 engine=$out/title/PPSA99749
cp -r "$title" "$engine"
rm -rf -- "$engine/assets" "$engine/sce_sys/pic0.dds" "$engine/sce_sys/pic1.dds"
echo "Veyra without a screen: see ps5/app/main.cpp" > "$engine/engine-only"
python3 - "$engine/sce_sys/param.json" "$engine_id" <<'PY'
import json, sys
path, title = sys.argv[1:]
param = json.load(open(path, encoding="utf-8"))
param.update(titleId=title, conceptId=title[4:], contentId=f"UP9000-{title}_00-VEYRAENGINEONLY1")
assert len(param["contentId"]) == 36
param["localizedParameters"]["en-US"]["titleName"] = "Veyra Engine"
with open(path, "w", encoding="utf-8", newline="\n") as f:
    json.dump(param, f, indent=4)
PY

# The launchers are payloads, and need a ps5-payload-sdk that knows the console's firmware; the driver's own is older and
# stops at once on 14.40. Without one, start Veyra from the home screen.
if [[ -n ${VEYRA_PAYLOAD_SDK:-} ]]; then
    for id in "$title_id" "$engine_id"; do
        PS5_PAYLOAD_SDK=$VEYRA_PAYLOAD_SDK "$VEYRA_PAYLOAD_SDK/bin/prospero-clang" -O1 "-DTITLE=\"$id\"" "$root/ps5/tools/launch.c" \
            -o "$out/launch-$id.elf" -lSceSystemService -lSceUserService
    done
fi
echo "titles: $title and $engine ($(stat -c %s "$title/eboot.bin") bytes each)"
