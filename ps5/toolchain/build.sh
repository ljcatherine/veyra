#!/usr/bin/env bash
# Builds the Veyra PS5 title and its whole toolchain from source, each
# dependency at a pinned commit. Run through ps5/toolchain/run.sh: /work is a
# persistent volume (toolchain stages leave a marker and are skipped on reruns),
# /repo the Veyra checkout, /out where the title is copied, and /pin.h the
# optional private provisioning header.
# local.sh runs the same steps without Docker, with those four paths elsewhere.
set -euo pipefail
W=${VEYRA_WORK:-/work} REPO=${VEYRA_REPO:-/repo} OUT=${VEYRA_OUT:-/out} PIN=${VEYRA_PIN:-/pin.h}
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

# The SDK the app's screen links: mihawk-99's copy of ps5-opengl, tag v1.0.0, for one fixed display size, 1080p at 60 Hz.
# Memory is what the experts of a model live in, so the screen takes little: the release's "dynamic" profile holds two
# 2160p pictures (64 MiB against 20), and every profile sets aside 256 MiB for small buffers, of which 16 are left here.
# What does not fit there gets memory of its own.
if stage opengl-1.0.0-1080p; then
    rm -rf "$W/ps5-opengl"  # a failed attempt's objects must not be reused
    pin https://github.com/mihawk-99/ps5-opengl "$W/ps5-opengl" dce74910af7f4274c48d05e0ae001b3038462588
    (cd "$W/ps5-opengl" && export PS5_NATIVE_APP_TEMPLATE="$W/ps5-native-app-boilerplate" LLVM_CONFIG="$llvm21" &&
        export PS5_DYNAMIC_SCANOUT=0 PS5_SCANOUT_HEIGHT=1080 PS5_SCANOUT_FPS=60 &&
        export PS5_GPU_PRESENT_BATCH=1 PS5_DRAW_PROFILE=1 PS5_MULTIDRAW_BATCH=1 PS5_DEFERRED_DRAW_BATCH=1 &&
        grep -q 'PS5_RENDER_ARENA_BYTES=0x10000000u' toolchain/ps5-opengl-core33.mk &&
        sed -i 's/PS5_RENDER_ARENA_BYTES=0x10000000u/PS5_RENDER_ARENA_BYTES=0x1000000u/' toolchain/ps5-opengl-core33.mk \
            tests/ps5/verify_gl33_capability_audit.py &&
        make source-fetch && make sdk-gl46)
    done_ opengl-1.0.0-1080p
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
        CXX=${VEYRA_HOST_CXX:-clang++} bash tools/rebuild-libc.sh && mkdir -p build/host &&
        cp build/runtime-shim/ps5-native-tool build/host/ps5-native-tool)
    done_ vulkan
fi

# For the two payloads, the launcher and the sensor reader: an SDK whose start code knows newer firmware than the driver's.
if stage payload-sdk; then
    pin https://github.com/ps5-payload-dev/sdk "$W/src/payload-sdk" dfcd88c5b30c6afd60a8ee771e46fef23e6a6aa0
    LLVM_CONFIG="$llvm21" make -C "$W/src/payload-sdk" DESTDIR="$W/payload-sdk" install
    done_ payload-sdk
fi

[[ -z "${STAGES_ONLY:-}" ]] || { echo "== toolchain ready in $W"; exit 0; }

# What the app is built from beside this repository: llama.cpp for ordinary GGUF files, and the interface kit.
D="$W/app/third_party"
mkdir -p "$D"
[[ -e "$D/llama.cpp/.git" ]] || git init -q "$D/llama.cpp"
if [[ "$(git -C "$D/llama.cpp" rev-parse -q --verify HEAD)" != 620d2225cc436ab0b001e3200e590e3b286ef9ab ]]; then
    git -C "$D/llama.cpp" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp 620d2225cc436ab0b001e3200e590e3b286ef9ab
    git -C "$D/llama.cpp" checkout -q --detach --force FETCH_HEAD
fi
pin https://github.com/abhi245y/ps5-homebrew-ui "$D/ps5-homebrew-ui" bf44d80384d5b8f8f4f213cf98d748887211328d

if [[ -f "$PIN" ]]; then # the build wants a header that only its owner can read
    pin_copy=$(mktemp -d)/pin.h
    trap 'rm -rf "$(dirname "$pin_copy")"' EXIT
    install -m 600 "$PIN" "$pin_copy"
    export VEYRA_CONTROL_PIN=$pin_copy
fi
# /repo is read-only in the container, and the build writes into its tree.
T="$W/veyra"
mkdir -p "$T"
rsync -a --delete --exclude=/build --exclude=.git "$REPO/" "$T/"
bash "$T/ps5/app/build.sh"
rm -rf "$OUT/title" && cp -r "$T/build/app-ps5/title" "$OUT/title"
cp "$T"/build/app-ps5/launch-*.elf "$OUT/"
ls -la "$OUT/title"
