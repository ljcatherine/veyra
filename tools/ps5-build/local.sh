#!/usr/bin/env bash
# Builds the PS5 title without Docker or root: tools/ps5-build/local.sh [pin-header]
# The same pinned steps as run.sh (build.sh), with the host tools from
# conda-forge in a private folder instead of an Arch image. Nothing outside
# NEXUS_WORK (default ~/nexus-ps5build/work) and this checkout's build/ is
# written. NEXUS_WORK must end in /work: prepare-test-identity.py only touches
# generated trees it can recognise. STAGES_ONLY=1 stops before the app.
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/../.." && pwd)"
export NEXUS_WORK=${NEXUS_WORK:-$HOME/nexus-ps5build/work} NEXUS_REPO=$root NEXUS_OUT=$root/build
export NEXUS_PIN=${1:-/nonexistent}
[[ $NEXUS_WORK == */work ]] || { echo "NEXUS_WORK must end in /work" >&2; exit 2; }
mkdir -p "$NEXUS_WORK/bin" "$NEXUS_OUT"

# micromamba 2.10.0-1, one static binary; the environment is versioned by its list.
mamba=$NEXUS_WORK/bin/micromamba
sum=73ffc9f5294c552c6abf3c647a014e3076a19e6dccd01286302e923a1cba9d1d
if ! echo "$sum  $mamba" | sha256sum --check --strict --status 2>/dev/null; then
    curl -fsSL -o "$mamba" https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-1/micromamba-linux-64
    echo "$sum  $mamba" | sha256sum --check --strict
    chmod +x "$mamba"
fi
export MAMBA_ROOT_PREFIX=$NEXUS_WORK/mamba
# LLVM 22 for the host side: mesa_clc needs LLVM, Clang, libclc and the SPIR-V
# translator of one version. ps5-opengl gets its own Clang 21.1.8 in build.sh.
packages=(python=3.12 pip mako markupsafe pyyaml packaging meson ninja cmake make bison flex
    clang=22 clangxx=22 clangdev=22 llvmdev=22 llvm-tools=22 lld=22 compiler-rt=22 libclc=22 libllvmspirv=22
    glslang spirv-tools shaderc libvulkan-headers spirv-headers pkg-config
    git curl wget unzip zip tar xz rsync ccache socat patch perl nodejs=22)
stamp=$NEXUS_WORK/.env-$(printf '%s\n' "${packages[@]}" | sha256sum | cut -c1-12)
if [[ ! -e $stamp ]]; then
    # nodejs builds llama.cpp's web UI from the pinned source; without it the build downloads whichever is latest.
    "$mamba" create -y -q -n ps5 -c conda-forge "${packages[@]}"
    touch "$stamp"
fi
env=$MAMBA_ROOT_PREFIX/envs/ps5
# ps5-opengl names clang-18 for its own checks, as the Arch image has beside 22.
old=$MAMBA_ROOT_PREFIX/envs/clang18
[[ -x $old/bin/clang-18 ]] || "$mamba" create -y -q -n clang18 -c conda-forge clang=18 clangxx=18 lld=18 compiler-rt=18
# conda's pkg-config is a script that adds its own environment to every search,
# so cross builds found the host's SPIRV-Tools. The PS5 SDK's wrapper sets a
# sysroot and means only that: such calls go to the program itself.
mkdir -p "$NEXUS_WORK/shim"
cat > "$NEXUS_WORK/shim/pkg-config" <<EOF
#!/bin/sh
[ -n "\$PKG_CONFIG_SYSROOT_DIR" ] && exec "$env/bin/pkg-config.bin" "\$@"
exec "$env/bin/pkg-config" "\$@"
EOF
chmod +x "$NEXUS_WORK/shim/pkg-config"
printf '#!/bin/sh\nLD_LIBRARY_PATH=%s/lib exec %s/bin/clang-18 "$@"\n' "$old" "$old" > "$NEXUS_WORK/shim/clang-18"
chmod +x "$NEXUS_WORK/shim/clang-18"
export PATH=$NEXUS_WORK/shim:$env/bin:/usr/bin:/bin
export PKG_CONFIG_PATH=$env/lib/pkgconfig:$env/share/pkgconfig LD_LIBRARY_PATH=$env/lib
# build.sh sets git options with --global; keep them out of the user's own file.
export GIT_CONFIG_GLOBAL=$NEXUS_WORK/gitconfig
export NEXUS_HOST_INCLUDE=$env/include NEXUS_HOST_CXX=/usr/bin/g++
touch "$GIT_CONFIG_GLOBAL"
bash "$root/tools/ps5-build/build.sh" 2>&1 | tee "$NEXUS_OUT/ps5-build.log"
