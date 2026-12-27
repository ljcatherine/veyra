#!/bin/bash
# The Vulkan driver with the patches of this folder, compiled one file at a time into a copy: ps5/driver/build.sh -> $VEYRA_WORK/radv-veyra.
# The driver toolchain/local.sh built stays as it is. SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"; set -- "$here"/*.patch
W=${VEYRA_WORK:-$HOME/veyra-ps5build/work}; V=$W/src/PS5_Vulkan/.deps; B=$V/work/radv-build-ps5-release; O=$W/radv-veyra
mkdir -p $O/src $O/lib; cd $O/src; find . -type f -delete  # nothing stays of a patch that is gone
for p in "$@"; do for f in $(grep '^+++ b/' "$p" | sed 's|^+++ b/||'); do [ -f "$f.kept" ] || { mkdir -p $(dirname $f); cp $V/work/radv-src/$f $f.kept; }; cp $f.kept $f; done; done
for p in "$@"; do patch -p1 --no-backup-if-mismatch < "$p"; done
cp $V/native/radv-release/lib/libvulkan_radeon.ps5.a $O/lib/; ln -sfn $V/native/radv-release/include $O/include
export PATH=$V/work/radv-clc-bin:$W/shim:$W/mamba/envs/ps5/bin:/usr/bin:/bin LD_LIBRARY_PATH=$W/mamba/envs/ps5/lib
ar=$(ls $V/native/ps5-payload-sdk/bin/llvm-ar $W/mamba/envs/ps5/bin/llvm-ar 2>/dev/null | head -1)
for f in $(find . -name "*.c" | sed 's|^\./||'); do
  python3 - "$B" "$f" "$O" > $O/cc.sh <<'PY'
import json,sys,shlex
b,f,o=sys.argv[1:]
c=[e for e in json.load(open(b+"/compile_commands.json")) if e["file"].endswith("radv-src/"+f)]
assert len(c)==1,(len(c),f)
a=shlex.split(c[0]["command"]); i=a.index("-o"); name=a[i+1].split("/")[-1]; a[i+1]=o+"/"+name
j=a.index("-c"); src=a[j+1]; a[j+1]=o+"/src/"+f; a.insert(1,"-I"+src.rsplit("/",1)[0])
for k in ("-MD","-MQ","-MF"):
    if k in a: n=a.index(k); del a[n:n+(1 if k=="-MD" else 2)]
print("cd",shlex.quote(c[0]["directory"]),"&&"," ".join(map(shlex.quote,a)),"&& echo",shlex.quote(name))
PY
  name=$(bash $O/cc.sh); $ar t $O/lib/libvulkan_radeon.ps5.a | grep -c "^$name\$" | grep -qx 1 || { echo "$name is not in the archive once"; exit 1; }
  $ar r $O/lib/libvulkan_radeon.ps5.a $O/$name; echo "replaced $name"
done
sha256sum $O/lib/libvulkan_radeon.ps5.a; cmp $V/native/radv-release/lib/libvulkan_radeon.ps5.a $O/lib/libvulkan_radeon.ps5.a | head -1 || true
