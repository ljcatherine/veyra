# Models

What runs on a PS5, which files it takes, and how they get there. Models are not part of Veyra; each has its own licence.

| Model | Engine | On the drive | Tokens per second | Context |
| --- | --- | ---: | ---: | --- |
| [Qwen4 35B A3B](#qwen4-35b-a3b), 3 bits | Veyra, experts from the drive | 36.6 GiB | 51 to 65 | up to 512k |
| The same at 2 bits | Veyra | 31.6 GiB | 88 to 121 | up to 512k |
| [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b), 3 bits | Veyra, all in memory | 11.8 GiB | 26 to 32 | up to 512k |
| [Any other GGUF](#any-other-gguf) | llama.cpp, all in memory | what fits | 61 with a 4B model at 8 bits | what fits |

The speeds are from the app; [Benchmarks](BENCHMARKS.md) says how they were measured. A title has 12.2 GiB of memory.

## Qwen4 35B A3B

The model is larger than the memory. Veyra keeps the experts in use there and reads the others from the drive. For that a
file is taken apart while it arrives; the console does it, and no computer is needed.

**On the television:** Models > Discover, choose "Qwen4", then a repository and a file. Every file shows how fast it should
write on your console. The first Qwen4 also brings its table of n-grams (20.3 GiB), so it needs about 37 GiB of free space.
Every further variant is only its own 11 to 16 GiB. At 65 MB/s, 16 GiB take about 4 minutes and the table 6.

**From a computer:**

```bash
veyra ps5 files unsloth/Qwen4-35B-A3B-GGUF      # what there is, and the speed to expect
veyra ps5 download unsloth/Qwen4-35B-A3B-GGUF UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
veyra ps5 downloads
```

Without a file from that list, `veyra ps5 pack NAME` takes a Qwen4 apart that is on the console already.

### Which variant

| File | On the drive | prose | C++ | agent | Loss: prose | C++ | agent | wiki |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [**UD-IQ3_XXS**](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), recommended | 16.0 GiB | 51 | 54 | 65 | 0.34 | 0.72 | 0.50 | 1.16 |
| UD-Q2_K_XL, same repository | 15.1 GiB | 58 | 57 | 68 | 0.35 | 0.73 | 0.49 | 1.17 |
| **UD-IQ2_XXS**, same repository, the fastest | 11.1 GiB | **88** | **121** | **100** | 0.41 | 0.75 | 0.51 | 1.17 |
| [GSQ-RCO-IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 14.5 GiB | 62 | 73 | 74 | 0.51 | 0.75 | 0.51 | 1.25 |
| [Huihui, abliterated](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF), GSQ-RCO-IQ3_XXS | 14.5 GiB | 62 | 71 | 73 | 0.55 | 0.76 | 0.53 | 1.26 |
| [Heretic v3, uncensored](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF), GSQ-RCO-IQ3_XXS | 14.5 GiB | 67 | 73 | 72 | 0.51 | 0.79 | 0.54 | 1.31 |
| [Swift, fine-tuned](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF), GSQ-RCO-IQ3_XXS | 14.5 GiB | 61 | 75 | 76 | 0.50 | 0.74 | 0.51 | 1.25 |

Speeds are tokens per second through the API of the app. The loss is what the model gives away at the next word of a text,
lower is better: 1,900 tokens of each kind, measured on the console. That is little text, so a difference of 0.02 says
nothing, and none of it says how a variant answers. The two abliterated ones lose a little more than the GSQ file they are
made from.

**Memory decides the speed**, not the maker: UD-IQ2_XXS is the fastest because nearly all of its experts fit. With more than
16 GiB it gets slow: 44 tokens per second are expected at 4 bits (IQ4_XS), 27 at 6.

**What runs:** experts and other weights in every type that 94 of 96 published files use, among them Q2_K to Q6_K, IQ1_S to
IQ4_XS and Q4_0. NVFP4 and Q1_0 do not run, nor do files whose experts are in BF16 or Q8_0. The
8-bit table of n-grams was the same in all seven repositories checked, so it is stored once.

### By hand, with a computer

`veyra job pack` does the same on Windows and Linux, with the file and its table downloaded there:

```bash
veyra job pack -m Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf -table Qwen4-35B-A3B-engram-Q8_0.gguf_file -o Qwen4-35B-A3B-UD-IQ3_XXS
python veyra_ps5.py 192.168.1.20 copy Qwen4-35B-A3B-UD-IQ3_XXS Qwen4-35B-A3B-UD-IQ3_XXS-ngram
```

The table is `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` in unsloth's repository. Any FTP program works too: both folders
belong in `/data/veyra/models`.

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
veyra ps5 files OWNER/NAME        # what a repository has, how fast, and what is too big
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
conversation keeps its speed and a long one writes slower: Qwen4 at 3 bits writes 51 to 65 tokens per second at first, and 15 to 20
after half a million tokens. `longest_context` in the settings sets a lower limit.

What a model has read is kept on the drive, up to 16 GiB for all models together: after a restart or another model, a
conversation goes on without reading it again, and an agent's next conversation starts after its instructions. These files are
not encrypted. Settings has rows for how much is kept and for deleting it, and so has `veyra ps5` (`settings kept_texts_gib=8`,
`forget`).

The chat on the television and `veyra claude` sum a conversation up when it fills 80 % of the context, and go on with the
summary.
