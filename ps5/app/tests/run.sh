#!/usr/bin/env bash
# The app's tests that need no console and no model: ps5/app/tests/run.sh
# They use llama.cpp's vendored headers, which ps5/toolchain/build.sh fetches (VEYRA_LLAMA names another copy).
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
app=$(dirname "$here")
llama=${VEYRA_LLAMA:-${VEYRA_WORK:-$HOME/veyra-ps5build/work}/app/third_party/llama.cpp}
[[ -r $llama/vendor/nlohmann/json.hpp ]] || { echo "no $llama: run ps5/toolchain/local.sh or set VEYRA_LLAMA" >&2; exit 2; }
out=$(mktemp -d)
trap 'rm -rf -- "$out"' EXIT
cxx=${CXX:-c++} cc=${CC:-cc}
flags=(-std=c++20 -O1 -g -pthread -Wall -Wextra -Werror -I "$app" -isystem "$llama/vendor")

"$cc" -std=c11 -O2 -I "$llama/vendor" -I "$llama/vendor/hash" -c "$llama/vendor/hash/sha256/sha256.c" -o "$out/sha256.o"
"$cxx" "${flags[@]}" -fsanitize=address,undefined "$app/model_plan.cpp" "$here/model_plan_test.cpp" -o "$out/model_plan"
"$out/model_plan"
"$cxx" "${flags[@]}" -fsanitize=address,undefined "$app/chat.cpp" "$here/chat_test.cpp" -o "$out/chat"
"$out/chat"

"$cxx" "${flags[@]}" -fsanitize=address,undefined "$app"/{manage,market,settings,control,model_plan}.cpp "$here/manage_test.cpp" "$out/sha256.o" -o "$out/manage"
(cd "$out" && "$out/manage")

control() {
    "$cxx" "${flags[@]}" "$@" "$app/control.cpp" "$app/model_plan.cpp" "$here/control_test.cpp" "$out/sha256.o" \
        -Wl,--wrap=geteuid -Wl,--wrap=fstat -Wl,--wrap=read -o "$out/control"
    "$out/control"
}
control
# A build can pin the digest of the one token it accepts. The token here is this test's own.
printf '#define VEYRA_CONTROL_PROVISIONING_DIGEST "sha256:%s"\n' \
    "$(printf %s ABCDEF0123456789ABCDEF0123456789 | sha256sum | cut -d' ' -f1)" > "$out/pin.h"
control -DVEYRA_CONTROL_TEST_PLATFORM=1 -DVEYRA_CONTROL_REQUIRE_PROVISIONING_PIN=1 -include "$out/pin.h"
refused() {
    if "$cxx" "${flags[@]}" -fsyntax-only -DVEYRA_CONTROL_REQUIRE_PROVISIONING_PIN=1 "$@" "$app/control.cpp" > /dev/null 2>&1; then
        echo "a wrong pin configuration compiled: $*" >&2
        exit 1
    fi
}
printf '#define VEYRA_CONTROL_PROVISIONING_DIGEST "invalid"\n' > "$out/bad.h"
refused -DVEYRA_CONTROL_TEST_PLATFORM=1                      # no header
refused -DVEYRA_CONTROL_TEST_PLATFORM=1 -include "$out/bad.h"
refused -include "$out/pin.h"                                # neither a PS5 nor a test
echo "control: wrong pin configurations do not compile"

python3 "$here/test_json_numeric_locale.py" "$llama"
