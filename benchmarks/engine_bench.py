#!/usr/bin/env python3
"""Compare inference engines on identical token sequences over /completion.

Unlike benchmark.py, which times whole chat requests, this sends prompts of an
exact token count with prompt caching off and EOS ignored, so two engines (or
two builds of one) do the same work. It records the client's view (time to
first token, inter-token latency percentiles) next to the server's own timings.

Only sizes, times and a hash of the generated token ids are saved.
"""
import argparse
import hashlib
import json
import pathlib
import statistics
import sys
import time
import urllib.request

# Fixed, original text: the prompt is this, repeated and cut to length.
SEED_TEXT = (
    "The harbour master kept a ledger of every vessel that entered the bay. "
    "On clear mornings she counted masts from the tower, noted the wind, and "
    "compared the tide against the marks cut into the old stone pier. "
    "When 3 ships of 120 tonnes arrived together, she wrote: draft 4.5 m, "
    "berth 7, cargo of copper, salt and timber. def moor(ship, berth): "
    "return berth.free and ship.draft < berth.depth\n"
)


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    at = (len(ordered) - 1) * q
    low = int(at)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (at - low)


def post(base, path, body, timeout):
    request = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=timeout)


def prompt_tokens(base, count, timeout):
    """`count` token ids of the seed text, from the server's own tokenizer."""
    text = SEED_TEXT
    while True:
        with post(base, "/tokenize", {"content": text, "add_special": True}, timeout) as r:
            ids = json.load(r)["tokens"]
        if len(ids) >= count:
            return ids[:count]
        text *= max(2, count // max(1, len(ids)) + 1)


def run_once(base, ids, n_predict, timeout):
    body = {"prompt": ids, "n_predict": n_predict, "temperature": 0, "top_k": 1,
            "ignore_eos": True, "cache_prompt": False, "stream": True,
            "return_tokens": True}
    start = time.perf_counter()
    stamps, tokens, final = [], [], None
    with post(base, "/completion", body, timeout) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError(f"server error: {event['error']}")
            new = event.get("tokens") or []
            if new:
                stamps.append(time.perf_counter())
                tokens.extend(new)
            if event.get("stop"):
                final = event
    if final is None:
        raise RuntimeError("the stream ended without a final event")
    timings = final.get("timings") or {}
    gaps = [(b - a) * 1000 for a, b in zip(stamps, stamps[1:])]
    if timings.get("prompt_n") not in (None, len(ids)):
        raise RuntimeError(f"the server processed {timings['prompt_n']} of {len(ids)} prompt tokens")
    return {
        "ttft_ms": (stamps[0] - start) * 1000 if stamps else None,
        "itl_ms": {"p50": percentile(gaps, .5), "p95": percentile(gaps, .95),
                   "p99": percentile(gaps, .99), "max": max(gaps, default=None)},
        "client_tg_tps": (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else None,
        "pp_tps": timings.get("prompt_per_second"),
        "tg_tps": timings.get("predicted_per_second"),
        "generated": len(tokens),
        "tokens_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
    }


def summarise(runs):
    def middle(key):
        values = [r[key] for r in runs if r[key] is not None]
        return round(statistics.median(values), 2) if values else None
    return {
        "ttft_ms": middle("ttft_ms"), "pp_tps": middle("pp_tps"), "tg_tps": middle("tg_tps"),
        "client_tg_tps": middle("client_tg_tps"),
        "itl_ms": {k: round(statistics.median([r["itl_ms"][k] for r in runs]), 2)
                   for k in ("p50", "p95", "p99", "max") if all(r["itl_ms"][k] is not None for r in runs)},
        "same_tokens_every_run": len({r["tokens_sha256"] for r in runs}) == 1,
        "tokens_sha256": runs[0]["tokens_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True, help="e.g. http://192.168.1.10:8081")
    parser.add_argument("--label", required=True, help="engine and build, e.g. llama.cpp-620d222")
    parser.add_argument("--prompts", default="32,512,2048,8192", help="prompt lengths in tokens")
    parser.add_argument("--n-predict", type=int, default=128)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--note", default="", help="settings worth recording")
    parser.add_argument("--out", type=pathlib.Path, help="write JSON here (never overwrites)")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    with urllib.request.urlopen(base + "/v1/models", timeout=30) as r:
        model = json.load(r)["data"][0]
    result = {"label": args.label, "note": args.note, "model": model["id"].rsplit("/", 1)[-1],
              "model_bytes": (model.get("meta") or {}).get("size"),
              "n_ctx": (model.get("meta") or {}).get("n_ctx"),
              "n_predict": args.n_predict, "runs": args.runs,
              "date": time.strftime("%Y-%m-%dT%H:%M:%S"), "results": []}
    # One short unmeasured request, so pipeline creation is not in the first row.
    run_once(base, prompt_tokens(base, 32, args.timeout), 8, args.timeout)
    print(f"{args.label}: {result['model']}")
    print(f"{'prompt':>7} {'PP t/s':>9} {'TG t/s':>8} {'TTFT ms':>9} {'ITL p50':>8} {'p95':>7} {'p99':>7}  repeatable")
    for count in (int(c) for c in args.prompts.split(",")):
        ids = prompt_tokens(base, count, args.timeout)
        runs = [run_once(base, ids, args.n_predict, args.timeout) for _ in range(args.runs)]
        row = {"prompt_tokens": count, "median": summarise(runs), "all": runs}
        result["results"].append(row)
        m = row["median"]
        itl = m["itl_ms"]
        print(f"{count:>7} {m['pp_tps'] or 0:>9.1f} {m['tg_tps'] or 0:>8.2f} {m['ttft_ms']:>9.0f} "
              f"{itl.get('p50', 0):>8.2f} {itl.get('p95', 0):>7.2f} {itl.get('p99', 0):>7.2f}  "
              f"{m['same_tokens_every_run']}", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, indent=1)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
