#!/usr/bin/env python3
"""Compare the logits and tokens two engine runs saved for the same prompt.

  compare.py REFERENCE_DIR RUN_DIR

Each folder holds what nx_engine's bench -logits wrote (logits-N.bin,
tokens-N.bin); REFERENCE_DIR may instead hold q36-bench's
frontier_N.logits.json files. Quantised kernels differ in rounding, so the
measures are the ones that decide what a user sees: the same best token, the
overlap of the best tokens, and the KL divergence of the distributions.
SPDX-License-Identifier: GPL-3.0-or-later
"""
import array
import json
import math
import pathlib
import re
import sys


def load(folder):
    logits, tokens = {}, {}
    for path in sorted(pathlib.Path(folder).iterdir()):
        if m := re.fullmatch(r"frontier_0*(\d+)\.logits\.json", path.name):
            logits[int(m[1])] = array.array("f", json.loads(path.read_text())["logits"])
        elif m := re.fullmatch(r"(logits|tokens)-(\d+)\.bin", path.name):
            values = array.array("f" if m[1] == "logits" else "i", path.read_bytes())
            (logits if m[1] == "logits" else tokens)[int(m[2])] = values
    return logits, tokens


def softmax(x):
    top = max(x)
    e = [math.exp(v - top) for v in x]
    total = sum(e)
    return [v / total for v in e]


def best(x, k):
    return sorted(range(len(x)), key=lambda i: -x[i])[:k]


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    (a, ta), (b, tb) = load(sys.argv[1]), load(sys.argv[2])
    sizes = sorted(a.keys() & b.keys())
    if not sizes:
        sys.exit("the folders have no prompt size in common")
    same_top = True
    print("prompt  best token   top-10 shared  KL(ref||run)  max |diff|  mean |diff|")
    for n in sizes:
        x, y = a[n], b[n]
        if len(x) != len(y):
            sys.exit(f"{n}: {len(x)} logits against {len(y)}")
        p, q = softmax(x), softmax(y)
        kl = sum(u * math.log(u / max(v, 1e-30)) for u, v in zip(p, q) if u > 1e-12)
        diff = [abs(u - v) for u, v in zip(x, y)]
        i, j = best(x, 10), best(y, 10)
        same_top &= i[0] == j[0]
        print(f"{n:6d}  {i[0]:6d} {'=' if i[0] == j[0] else '!'} {j[0]:<6d} {len(set(i) & set(j)):6d}/10"
              f"  {kl:13.6f}  {max(diff):10.4f}  {sum(diff) / len(diff):11.5f}")
    for n in sorted(ta.keys() & tb.keys()):
        same = next((k for k, (u, v) in enumerate(zip(ta[n], tb[n])) if u != v), min(len(ta[n]), len(tb[n])))
        print(f"{n:6d}  first {same} of {min(len(ta[n]), len(tb[n]))} generated tokens are the same")
    return 0 if same_top else 1


if __name__ == "__main__":
    sys.exit(main())
