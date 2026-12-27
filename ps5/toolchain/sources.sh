#!/usr/bin/env bash
# Fetches what the app is built from beside this repository into a folder, each at a pinned commit or with a pinned
# checksum: ps5/toolchain/sources.sh FOLDER. The app's tests need it too, and nothing else of the toolchain.
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
D=${1:?a folder}
mkdir -p "$D"

# What the app is built from beside this repository: llama.cpp for ordinary GGUF files, and the interface kit.
[[ -e "$D/llama.cpp/.git" ]] || git init -q "$D/llama.cpp"
if [[ "$(git -C "$D/llama.cpp" rev-parse -q --verify HEAD)" != 620d2225cc436ab0b001e3200e590e3b286ef9ab ]]; then
    git -C "$D/llama.cpp" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp 620d2225cc436ab0b001e3200e590e3b286ef9ab
    git -C "$D/llama.cpp" checkout -q --detach --force FETCH_HEAD
fi
kit=bf44d80384d5b8f8f4f213cf98d748887211328d
[[ -d "$D/ps5-homebrew-ui/.git" ]] || git clone -q https://github.com/abhi245y/ps5-homebrew-ui "$D/ps5-homebrew-ui"
git -C "$D/ps5-homebrew-ui" checkout -q --detach $kit
[[ "$(git -C "$D/ps5-homebrew-ui" rev-parse HEAD)" == $kit ]]
# TLS for downloads, and the authorities it trusts: Mozilla's list, as curl's makers extract it.
fetch() { # address file sha256
    echo "$3  $2" | sha256sum --check --strict --status 2> /dev/null && return
    curl -fsSL -o "$2.part" "$1"
    echo "$3  $2.part" | sha256sum --check --strict --quiet
    mv "$2.part" "$2"
}
fetch https://github.com/Mbed-TLS/mbedtls/releases/download/mbedtls-4.1.2/mbedtls-4.1.2.tar.bz2 "$D/mbedtls-4.1.2.tar.bz2" \
    392215e5e4846df04e2f4c4516079303bd73edde837d8f3e68fb4d4d7ddf0126
if [[ ! -e "$D/mbedtls/.4.1.2" ]]; then
    rm -rf "$D/mbedtls" && mkdir -p "$D/mbedtls"
    tar -xjf "$D/mbedtls-4.1.2.tar.bz2" -C "$D/mbedtls" --strip-components=1
    touch "$D/mbedtls/.4.1.2"
fi
fetch https://curl.se/ca/cacert-2026-12-03.pem "$D/certificates.pem" e356a5219f234da64b8589947e3a6f1ed9fc0906358c8d354d804bf3c0ff2f12
