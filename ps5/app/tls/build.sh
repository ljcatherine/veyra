#!/usr/bin/env bash
# Builds Mbed TLS as far as a client needs it: ps5/app/tls/build.sh SOURCE LIBRARY AR COMPILER...
# ps5/app/tls/build.sh SOURCE prints the flags to compile something that uses it.
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
from=$1 crypto=$1/tf-psa-crypto
use=(-DMBEDTLS_CONFIG_FILE="<$here/mbedtls_config.h>" -DTF_PSA_CRYPTO_CONFIG_FILE="<$here/crypto_config.h>"
    -isystem "$from/include" -isystem "$crypto/include" -isystem "$crypto/drivers/builtin/include")
if (($# == 1)); then
    printf '%s\n' "${use[@]}"
    exit
fi
to=$2 ar=$3 obj=$2.obj
shift 3
mkdir -p "$obj"
flags=(-O2 -w "${use[@]}" -I"$from/library" -I"$crypto"/{core,dispatch,extras,platform,utilities} -I"$crypto/drivers/builtin/src")
pids=()
for f in "$from"/library/*.c "$crypto"/{core,dispatch,extras,platform,utilities,drivers/builtin/src}/*.c; do
    [[ -f $f ]] || continue
    "$@" "${flags[@]}" -c "$f" -o "$obj/$(basename "$f" .c).o" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
rm -f "$to"
"$ar" rcs "$to" "$obj"/*.o
