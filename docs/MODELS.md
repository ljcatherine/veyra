# Models

What runs on a PS5, which files it takes, and how they get there. Models are not part of Veyra; each has its own licence.

| Model | Engine | On the drive | Tokens per second | Context |
| --- | --- | ---: | ---: | --- |
| [Qwen4 35B A3B](#qwen4-35b-a3b), 3 bits | Veyra, experts from the drive | 36.6 GiB | 53 to 69 | up to 512k |
| [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b), 3 bits | Veyra, all in memory | 11.8 GiB | 26 to 33 | up to 512k |
| [Any other GGUF](#any-other-gguf) | llama.cpp, all in memory | what fits | 61 with a 4B model at 8 bits | what fits |

The speeds are from the app; [Benchmarks](BENCHMARKS.md) says how they were measured. A title has 12.2 GiB of memory.

## Qwen4 35B A3B

The model is larger than the memory. Veyra keeps the experts in use there and reads the others from the drive. For that
its file is taken apart once, on a computer with Windows or Linux. That needs 37 GiB of free space and about a minute.

**1. Download two files** from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main):

| File | Size | What it is |
| --- | ---: | --- |
| `UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` | 16.0 GiB | the model |
| `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` | 20.3 GiB | its table of n-grams, in 8 bits |

The second half of the model, `…-00002-of-00002.gguf`, is the same table in 4 bits (10.7 GiB). The engine can read that one
too, but it was not tested on the console.

**2. Take them apart:**

```bash
veyra job pack -m Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf -table Qwen4-35B-A3B-engram-Q8_0.gguf_file -o Qwen4-35B-A3B-UD-IQ3_XXS
```

This makes two folders, `Qwen4-35B-A3B-UD-IQ3_XXS` and `Qwen4-35B-A3B-UD-IQ3_XXS-ngram`. Both hold pieces of 512 MiB,
because the console reads those many times faster than one large file.

**3. Copy both to the console**, with `veyra_ps5.py` from the PS5 download:

```bash
python veyra_ps5.py 192.168.1.20 copy Qwen4-35B-A3B-UD-IQ3_XXS Qwen4-35B-A3B-UD-IQ3_XXS-ngram
```

A copy that was interrupted goes on with the next file when you run it again. Any FTP program works too: the folders belong
in `/data/veyra/models`. The two folders on the computer can go afterwards.

Other quantizations of Qwen4 35B A3B can be taken apart in the same way if their experts have one of these types: IQ1_M,
IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q5_K, Q6_K. The more bits, the fewer experts fit in memory, and the
slower it writes.

## Muse Glimmer 1.5 30B

It fits in memory and needs no preparation. The tested file is `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (11.8 GiB) from
[ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF). The
console can fetch it itself: under Models > Discover, or from a computer:

```bash
veyra ps5 download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf
```

**A drafter is optional.** It is a small model that guesses the next words. It helps most with stories and code, and costs a
little with some prose. Put it in the same folder, with `dflash`, `draft` or `assistant` in its name. Ours is a DFlash2 file
of 0.56 GiB at 2 bits; others were not tested.

`"muse_on_veyra": false` in `settings.json` takes llama.cpp instead, which has no room for this file on the console.

## Any other GGUF

It runs on llama.cpp, if it fits in memory with its context. The library on the television and `veyra ps5 models` say
which do.

```bash
veyra ps5 search gemma            # GGUF models on Hugging Face
veyra ps5 files OWNER/NAME        # what a repository has, and what is too big
veyra ps5 download OWNER/NAME FILE
```

## Where Veyra looks

| Place | |
| --- | --- |
| `/data/veyra/models` | the console's own drive; downloads go here |
| `veyra/models` on a USB drive or an extended storage | works without copying. Speeds were measured with the console's own drive only |
| `/data/PS5LM/models` | the folder of NexusAI and PS5LM Plus. Veyra reads it and changes nothing there |

If Veyra runs while you copy a model, start it again afterwards, or run `veyra ps5 rescan`.

## How much context

Veyra gives each model the longest context that fits, up to 524,288 tokens. Its memory grows with the text, so a short
conversation keeps its speed and a long one writes slower: Qwen4 writes 53 to 69 tokens per second at first, and 15 to 20
after half a million tokens. `longest_context` in the settings sets a lower limit.

The chat on the television and `veyra claude` sum a conversation up when it fills 80 % of the context, and go on with the
summary.
