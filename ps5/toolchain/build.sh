#!/usr/bin/env bash
# Builds the NexusAI PS5 title and its whole toolchain from source, each
# dependency at a pinned commit. Run through tools/ps5-build/run.sh: /work is a
# persistent volume (toolchain stages leave a marker and are skipped on reruns),
# /repo the NexusAI checkout, /out where the title is copied, and /pin.h the
# optional private provisioning header. TEST_TITLE_ID installs under a test ID.
# local.sh runs the same steps without Docker, with those four paths elsewhere.
set -euo pipefail
W=${NEXUS_WORK:-/work} REPO=${NEXUS_REPO:-/repo} OUT=${NEXUS_OUT:-/out} PIN=${NEXUS_PIN:-/pin.h}
stage() { [[ -e "$W/.done-$1" ]] && { echo "== $1: done earlier"; return 1; }; echo "== $1"; }
done_() { touch "$W/.done-$1"; }
pin() { # repo-url dir commit: clone and check out an exact commit, refusing any other
    [[ -d "$2/.git" ]] || git clone -q "$1" "$2"
    git -C "$2" checkout -q --detach "$3"
    [[ "$(git -C "$2" rev-parse HEAD)" == "$3" ]]
}
git config --global core.autocrlf false
git config --global --add safe.directory '*'

# The original blackbearreloaded repository is gone; this fork holds the pinned commit.
if stage boilerplate; then
    pin https://github.com/leolobato/ps5-native-app-boilerplate "$W/ps5-native-app-boilerplate" \
        4f531c4b517f80bcb6b1267135848168d2250047
    (cd "$W/ps5-native-app-boilerplate" && bash tools/setup-native-dependencies.sh)
    done_ boilerplate
fi

# ps5-opengl records Clang 21.1.8 for its SDK; newer clang rejects code it only warns about.
if stage llvm21; then
    f="$W/LLVM-21.1.8-Linux-X64.tar.xz"
    curl -fsSL -o "$f" https://github.com/llvm/llvm-project/releases/download/llvmorg-21.1.8/LLVM-21.1.8-Linux-X64.tar.xz
    echo "b3b7f2801d15d50736acea3c73982994d025b01c2f035b91ae3b49d1b575732b  $f" | sha256sum --check --strict
    mkdir -p "$W/llvm21" && tar -xJf "$f" -C "$W/llvm21" --strip-components=1 && rm -f "$f"
    done_ llvm21
fi
llvm21="$W/llvm21/bin/llvm-config"

# The SDK the app's screen links: mihawk-99's copy of ps5-opengl, tag v1.0.0.
# The settings of its release (.github/workflows/release.yml, profile "dynamic"):
# the app picks its display mode while it runs.
if stage opengl-1.0.0-modes; then
    rm -rf "$W/ps5-opengl"  # a failed attempt's objects must not be reused
    pin https://github.com/mihawk-99/ps5-opengl "$W/ps5-opengl" dce74910af7f4274c48d05e0ae001b3038462588
    (cd "$W/ps5-opengl" && export PS5_NATIVE_APP_TEMPLATE="$W/ps5-native-app-boilerplate" LLVM_CONFIG="$llvm21" &&
        export PS5_DYNAMIC_SCANOUT=1 PS5_SCANOUT_HEIGHT=2160 PS5_SCANOUT_FPS=120 &&
        export PS5_GPU_PRESENT_BATCH=1 PS5_DRAW_PROFILE=1 PS5_MULTIDRAW_BATCH=1 PS5_DEFERRED_DRAW_BATCH=1 &&
        make source-fetch && make sdk-gl46)
    done_ opengl-1.0.0-modes
fi

# The driver. The app links RADV, so PS5_Vulkan's own shader compiler and the
# title that uses it (make app) are not built: only RADV, the host tool that
# converts and signs titles, and the libc.prx a title carries.
VK="$W/src/PS5_Vulkan"
if stage vulkan; then
    mkdir -p "$W/src"
    pin https://github.com/mihawk-99/PS5_Vulkan "$VK" 7f492b4c6f67a4e8c8c67a4272cfeef22abea9cc
    # Its scripts export these two from beside it, at the commits they pin.
    pin https://github.com/mihawk-99/PS5_PayloadSDK "$W/src/PS5_PayloadSDK" b83202be73e930050e00de0f1b4d9ec46c0391bf
    pin https://github.com/mihawk-99/PS5_Mesa "$W/src/PS5_Mesa" 1ba9874f478657ccf6da72ce55f0260164cc0bd0
    (cd "$VK" && bash tools/setup-native-dependencies.sh && bash tools/build-radv.sh release &&
        CXX=${NEXUS_HOST_CXX:-clang++} bash tools/rebuild-libc.sh && mkdir -p build/host &&
        cp build/runtime-shim/ps5-native-tool build/host/ps5-native-tool)
    done_ vulkan
fi

[[ -z "${STAGES_ONLY:-}" ]] || { echo "== toolchain ready in $W"; exit 0; }

# The app: always from the current checkout.
T="$W/nexusai"
rm -rf "$T"
bash "$REPO/prepare-build.sh" "$T"
git -C "$T" submodule update --init --depth 1 third_party/llama.cpp
git -C "$T" submodule update --init third_party/ps5-homebrew-ui
[[ "$(git -C "$T/third_party/ps5-homebrew-ui" rev-parse HEAD)" == bf44d80384d5b8f8f4f213cf98d748887211328d ]]
mkdir -p "$T/build"  # build-app.sh logs there before it makes its own folder
[[ -z "${TEST_TITLE_ID:-}" ]] || python3 "$REPO/prepare-test-identity.py" "$T" --test-title-id "$TEST_TITLE_ID"
pin_copy=$(mktemp -d)/nexus-pin.h
trap 'rm -rf "$(dirname "$pin_copy")"' EXIT
if [[ -f "$PIN" ]]; then  # build-app.sh requires an owner-only header owned by the builder
    install -m 600 "$PIN" "$pin_copy"
    export NEXUS_PS5_CONTROL_PIN_HEADER=$pin_copy
else
    echo "warning: no pin header; the control API on :8082 will not start on the console" >&2
fi
sdk=$(find "$W/ps5-opengl/build/sdk" -name libPS5OpenGL.a -path '*/lib/*' | head -1)
[[ -n "$sdk" ]] || { echo "no libPS5OpenGL.a in the built SDK" >&2; exit 1; }
if [[ -n "${NEXUS_HOST_INCLUDE:-}" ]]; then # headers build-app.sh would copy from /usr/include
    h="$T/.deps/ps5-vk-headers"
    mkdir -p "$h/include" "$h/cmake"
    cp -r "$NEXUS_HOST_INCLUDE"/{vulkan,vk_video,spirv} "$h/include/"
    printf 'add_library(SPIRV-Headers::SPIRV-Headers INTERFACE IMPORTED)\nset_target_properties(SPIRV-Headers::SPIRV-Headers PROPERTIES\n    INTERFACE_INCLUDE_DIRECTORIES "%s")\nset(SPIRV-Headers_FOUND TRUE)\n' \
        "$h/include" > "$h/cmake/SPIRV-HeadersConfig.cmake"
fi
(cd "$T" && PS5_VULKAN_ROOT="$VK" PS5_OPENGL_SDK="$(dirname "$(dirname "$sdk")")" bash scripts/build-app.sh)
rm -rf "$OUT/title" && cp -r "$T/build/app-ps5/title" "$OUT/title"
ls -la "$OUT/title"
