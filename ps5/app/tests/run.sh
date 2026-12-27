#!/usr/bin/env bash
# The app's tests that need no console and no model: ps5/app/tests/run.sh
# They use llama.cpp's vendored headers and Mbed TLS, which ps5/toolchain/build.sh fetches (VEYRA_LLAMA and VEYRA_MBEDTLS
# name other copies).
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
app=$(dirname "$here")
third_party=${VEYRA_WORK:-$HOME/veyra-ps5build/work}/app/third_party
llama=${VEYRA_LLAMA:-$third_party/llama.cpp} mbedtls=${VEYRA_MBEDTLS:-$third_party/mbedtls}
[[ -r $llama/vendor/nlohmann/json.hpp ]] || { echo "no $llama: run ps5/toolchain/local.sh or set VEYRA_LLAMA" >&2; exit 2; }
[[ -r $mbedtls/include/mbedtls/ssl.h ]] || { echo "no $mbedtls: run ps5/toolchain/local.sh or set VEYRA_MBEDTLS" >&2; exit 2; }
out=$(mktemp -d)
trap 'rm -rf -- "$out"' EXIT
cxx=${CXX:-c++} cc=${CC:-cc}
engine=$app/../../engine/src
flags=(-std=c++20 -O1 -g -pthread -Wall -Wextra -Werror -I "$app" -I "$engine" -isystem "$llama/vendor")

"$cc" -std=c11 -O2 -I "$llama/vendor" -I "$llama/vendor/hash" -c "$llama/vendor/hash/sha256/sha256.c" -o "$out/sha256.o"
for f in vy_pack vy_files vy_experts vy_port; do
    "$cc" -std=gnu11 -O2 -g -D_GNU_SOURCE -fsanitize=address,undefined -Wall -Wextra -Werror -I "$engine" -c "$engine/$f.c" -o "$out/$f.o"
done
"$cxx" "${flags[@]}" -fsanitize=address,undefined "$app/model_plan.cpp" "$here/model_plan_test.cpp" -o "$out/model_plan"
"$out/model_plan"
"$cxx" "${flags[@]}" -fsanitize=address,undefined "$app/chat.cpp" "$here/chat_test.cpp" -o "$out/chat"
"$out/chat"

packer=("$out"/{vy_pack,vy_files,vy_experts,vy_port}.o)
"$cxx" "${flags[@]}" -fsanitize=address,undefined "$app"/{market,model_plan}.cpp "$here/market_test.cpp" "${packer[@]}" -o "$out/market"
"$out/market"
"$cxx" "${flags[@]}" -fsanitize=address,undefined "$app"/{manage,market,settings,control,model_plan,updates}.cpp "$here/manage_test.cpp" "${packer[@]}" "$out/sha256.o" -o "$out/manage"
(cd "$out" && "$out/manage")

"$cc" -std=gnu11 -O2 -D_GNU_SOURCE -Wall -Wextra -Werror -static '-DROOTS="/tmp/"' "$app/../tools/writer.c" -o "$out/writer.elf"
"$cxx" "${flags[@]}" -mrdrnd -fsanitize=address,undefined "$app/writer.cpp" "$here/writer_test.cpp" "$out/vy_files.o" -o "$out/writer"
(cd "$out" && ./writer "$out/writer.elf")

bash "$app/tls/build.sh" "$mbedtls" "$out/libtls.a" ar "$cc" -march=x86-64-v3
mapfile -t tls < <(bash "$app/tls/build.sh" "$mbedtls")
"$cxx" "${flags[@]}" -fsanitize=address,undefined "${tls[@]}" "$app/fetch.cpp" "$here/fetch_test.cpp" "$out/libtls.a" -o "$out/fetch"
python3 "$here/fetch_server.py" "$out/fetch"

control() {
    # The test puts itself in the place of read(). Where the compiler hardens calls on its own, they go to __read_chk().
    "$cxx" "${flags[@]}" -U_FORTIFY_SOURCE "$@" "$app/control.cpp" "$app/model_plan.cpp" "$here/control_test.cpp" "$out/sha256.o" \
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
