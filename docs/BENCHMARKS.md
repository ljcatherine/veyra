# Benchmarks

All on one retail PS5, firmware 14.40, December 2026, one request at a time. "First" is a text the engine has not seen
since it started, "repeat" the same text again, when more of its experts are already in memory. Tokens per second.

## Qwen4-35B-A3B at 3.25 to 4.25 bits (UD-IQ3_XXS), experts paged from the drive

The file is 16.3 GiB as a pack. A title has 12.2 GiB, so about two thirds of the 13.2 GiB of experts fit.

**Through the API**, as a client sees it: 400 tokens, temperature 0, no thinking, three texts.

| Title | Memory for experts | prose | C++ | agent |
| --- | ---: | ---: | ---: | ---: |
| Without a screen (lab) | 8.67 GiB | 54 | 58 | 71 |
| **Veyra Engine** | 8.57 GiB | **54** | **58** | **71** |
| **The app** | 8.57 GiB | **53** | **56** | **69** |
| Lab, held to less memory | 7.65 GiB | 47 | 48 | 59.6 |

These are repeats; the first time after loading, the app wrote 49, 53 and 66. First token after 0.8 to 1.1 s.
Memory decides: about 7 tokens per second for each GiB. The app is 1 to 2 tokens per second behind Veyra Engine, which has
no screen.

**Long contexts.** The cache takes memory from the experts, so writing gets slower as the text grows:

| Prompt | Where | Reading | Writing | Experts in memory |
| ---: | --- | ---: | ---: | ---: |
| 71,169 tokens | app | 277 | 31, then 48 | 7.60 GiB |
| **522,246 tokens** | app | 121 | 15, then 20 | 3.49 GiB |
| 149,245 tokens | app, an earlier memory layout | 258 | 30, then 44 | |
| 130,000 tokens | lab, an earlier memory layout | 289 | 57 | |

"Then" is a second question about the same text; its first token came after 0.8 s. In the app, a fact hidden in the text
was found both times. After the 71,169 tokens, a short text got the memory back (8.45 GiB) and wrote 51, 54 and 66.

The 522,246 tokens took 72 minutes to read: 284 tokens per second up to 67,000 tokens, 155 at 244,000, about 75 after
394,000, where batches are smaller and most experts come from the drive. The fact in the text was found, the next question
about it was answered after 1.8 s, and a short text after that wrote at 56 again.

**The engine alone** (`veyra job bench` in the lab), 1,024 tokens of prompt, 128 written, first / repeat:

| Text | Reading | Writing, no drafts | Writing, drafts up to 4 |
| --- | ---: | ---: | ---: |
| agent | 301 / 393 | 53.4 / 55.1 | **73.0 / 82.0** |
| C++ | 298 / 397 | 52.1 / 55.0 | **72.8 / 83.2** |
| prose | 319 / 434 | 64.1 / 70.2 | **71.2 / 80.6** |
| wiki | 315 / 431 | 64.1 / 68.1 | **70.6 / 79.8** |

With drafts, reading is 5 to 10 % slower. Raw: `benchmarks/results/2026-12-26-ps5-lab-qwen4-iq3-paged.jsonl`. The API
figures above are lower: other texts and longer answers.

With drafts the text is identical. 8 answers with thinking and tool calls took 80.2 s with drafts, 97.7 s without.

## Muse-Glimmer-1.5-30B at 3 bits (GSQ-RCO-IQ3_XXS), all in memory

In the lab, tokens per second. "Before" are the kernels taken over from Quarkstar, "now" those of this version.

| Context already held | Alone, before | Alone, now | With drafter, before | With drafter, now |
| ---: | ---: | ---: | ---: | ---: |
| 32k | 19.7 | **25.1** | 19.1 | **24.4** |
| 130k | 15.0 | **23.4** | 15.8 | **28.7** |
| 260k | 11.8 | **21.5** | 10.8 | **24.1** |
| 524k | 8.0 | **18.4** | no room | no room |

The contexts of this table were empty (`bench -empty`), so it shows the cost of a long cache, not the quality of an
answer, and how many drafts are taken there means little.

Real texts with the drafter (DFlash2 Q2, up to 4 drafts), 256 tokens after 512, 1,024, 3,072 and 6,000 tokens of prompt:

| Text | Before | Now |
| --- | ---: | ---: |
| story | 32.3 | **37.6** |
| prose | 22.1 | **24.4** |

Without the drafter every text is written at 26.5 (after 512 tokens). So where few drafts are taken, as in prose, the
drafter costs a little.
Reading: 164 to 174, before 145 to 166. The loss is 1.8656 against 1.8633 before.

In the app, through the API, 400 tokens with the drafter, thinking counted: prose 26, C++ 33, agent 28. The app gives it
512k of context; llama.cpp has no room for this file on the console.

## Other models

| Model | Engine | Prompt tokens | Reading | Writing |
| --- | --- | ---: | ---: | ---: |
| Qwen4-35B-A3B UD-IQ2_XXS, all in memory | Veyra | 32 | 171 | 60.8 |
| Spark-X2.6-4B Q8_0, PS5LM Plus 0.8.4, which NexusAI was built on | llama.cpp | 2048 | 530 | 63.8 |
| Spark-X2.6-4B Q8_0, PS5LM 0.13.0 | llama.cpp | 2048 | 988 | 64.9 |
| Spark-X2.6-4B Q8_0, in Veyra's app | llama.cpp | short | | 61 |

**There is no llama.cpp number for the 16.3 GiB model**: it does not fit in memory, and llama.cpp cannot page it here. So
no "x times faster" is claimed.

## The app

| What | Measured |
| --- | --- |
| First picture after the start | 214 to 237 ms |
| Models found and read | 0.8 s (22 s before a change to how headers are read) |
| Qwen4 ready | 6.7 to 7.2 s after the start |
| Pictures per second, start animation | 59.2 to 60.0 |
| Pictures per second, a run with a model load in it | 55.7 on average, longest gap 469 ms |
| Memory in use before a model is loaded | 0.15 GiB (0.4 GiB before the screen was set to 1080p only) |

NexusAI's app was not timed in the same way before it was replaced, so there is no before-and-after for the start as a
whole.

## Quality

Mean loss of the next token over 1,900 tokens of each text, in unmodified llama.cpp on a computer; lower is better:

| File | agent | C++ | prose | wiki |
| --- | ---: | ---: | ---: | ---: |
| **UD-IQ3_XXS** | **0.486** | **0.711** | **0.309** | **1.163** |
| UD-IQ2_XXS | 0.505 | 0.732 | 0.389 | 1.176 |
| GSQ-RCO-IQ3_XXS | 0.498 | 0.735 | 0.480 | 1.255 |

Veyra on the console agrees with llama.cpp within the noise between builds (2.216 against 2.197 on 256 tokens,
UD-IQ2_XXS), and repeated runs give the same bits.

## Measure again

```bash
python ps5/lab/lab.py HOST run bench -m /data/veyra/models/NAME/model.gguf -p TEXT.txt -s 1024 -n 128 -r 2 -mtp 4
python benchmarks/speed.py --url http://HOST:8081  # the API table above; the key in VEYRA_API_KEY
python benchmarks/engine_bench.py --help      # servers with /completion (llama.cpp), exact token counts
python benchmarks/latency.py --help           # time to the first token
```

More raw results are in `benchmarks/results/`. Compare only runs with the same text, token count and order: a repeat is
up to 20 % faster than a first run.
