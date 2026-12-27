#!/usr/bin/env python3
"""Tokens per second of a running server, as a client sees them: three prompts, 400 tokens each, temperature 0, no thinking.

  VEYRA_API_KEY=... python benchmarks/speed.py [--url http://HOST:8081] [--rounds 3]

The time runs from the server's first sign, when it has read the prompt, to the last piece of text. So it holds all tokens, also the
thinking that a server keeps to itself. This is where the API figures of docs/BENCHMARKS.md come from.
SPDX-License-Identifier: GPL-3.0-or-later
"""
import argparse
import json
import os
import time
import urllib.request

PROMPTS = {
    "prose": "Write an essay of about 500 words about how lighthouses changed coastal trade.",
    "cpp": "Write a C++17 LRU cache class template with get, put and erase, then a short main that tests it.",
    "agent": "You are planning a refactor. List the steps to split a 3000 line server.c into modules, with file names and reasons.",
}


def ask(url, key, prompt, tokens):
    body = {"model": "any", "stream": True, "stream_options": {"include_usage": True}, "max_tokens": tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": prompt}]}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    start, begun, first, last, usage = time.perf_counter(), None, None, None, {}
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), headers)
    try:
        answer = urllib.request.urlopen(request, timeout=300)
    except OSError as error:
        raise SystemExit(f"{url}: {error}")
    with answer:
        for line in answer:
            if not line.startswith(b"data: {"):
                continue
            piece = json.loads(line[6:])
            usage = piece.get("usage") or usage
            if not piece.get("choices"):
                continue
            begun, said = begun or time.perf_counter(), piece["choices"][0]["delta"]
            if said.get("content") or said.get("reasoning_content"):  # some models think whatever they are asked
                last = time.perf_counter()
                first = first or last
    if not first or last - begun < 0.01 or not usage:
        raise SystemExit("the server sent no text that can be timed")
    count = usage["completion_tokens"]
    return {"tokens": count, "tokens_per_second": round(count / (last - begun), 2), "first_token_s": round(first - start, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=os.environ.get("VEYRA_URL", "http://127.0.0.1:8081"))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=400)
    args = parser.parse_args()
    for turn in range(args.rounds):
        for name, prompt in PROMPTS.items():
            print(json.dumps({"round": turn, "text": name, **ask(args.url, os.environ.get("VEYRA_API_KEY"), prompt, args.tokens)}), flush=True)


if __name__ == "__main__":
    main()
