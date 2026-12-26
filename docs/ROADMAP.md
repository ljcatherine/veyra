# Roadmap

What Veyra should get next, and in which order. There are no dates: an item is finished when its check passes on a console,
and a measurement can change the order.

| Version | Goal | What you notice |
| --- | --- | --- |
| [1.2](#12-easier-to-start) | Easier to start | Qwen4 and its variants run without preparing files on a computer |
| [1.3](#13-long-texts-that-stay) | Long texts that stay | Half a million tokens are read once, not again after a restart; abliterated Muse models run too |
| [1.4](#14-faster) | Faster | Agent work at 80 tokens per second in the app, 69 today |
| [1.5](#15-more-at-once-more-to-choose-from) | More at once, more to choose from | Claude Code's helpers do not wait for each other |
| [2.0](#20-closed-by-default) | Closed by default | Every port wants a key |
| [Later](#later) | Veyra on PCs | The engine on a PC's graphics card |

"Measured" was seen on a PS5. "Computed" comes from file sizes, instruction counts or replayed runs, and may turn out wrong.

## 1.2: Easier to start

1. **Qwen4 straight onto the console.** Today it takes two downloads, 80 GB of free space on a computer and three commands.
   The finished pack and its n-gram table (36.6 GiB) go to Hugging Face, and Discover and `veyra ps5 download` learn to
   fetch folders. The model and the quantized files are both listed as Apache-2.0 there.
   *Done when a console without models gives its first answer with nothing but the controller.*
2. **Any variant of Qwen4 35B A3B, at full speed.** Abliterated and fine-tuned versions have the same structure and a draft
   layer. Going by the headers of 12 files, `veyra job pack` takes 8 of them today; only original ones were run on a PS5. A
   file with the same types as the tested one should write just as fast, 53 to 69 tokens per second (computed). What is
   missing:
   - The other four need more types: IQ1_S, Q2_0, Q2_K, Q3_K and Q4_0 for experts, Q4_0 for embeddings.
   - Variants come as GGUF files, so the console learns to take them apart itself after the download.
   - The 8-bit n-gram table was the same in all seven repositories checked. So a second variant needs only its model, 12 to
     16 GiB. For variants with a table of their own, the app has to pick the right one; today it takes the first it finds.
   - Discover lists the variants with the speed to expect, and [Models](MODELS.md) says what each one loses against the
     original.

   *Done when variants from three makers, one of them abliterated, run from Discover within 5 % of the original's speed at
   the same types.*
3. **Reading shows how far it is.** The screen says "Writing" while a question is still being read, and half a million tokens
   take 72 minutes (measured). *Done when the TV and `veyra ps5 status` show percent and time left.*
4. **A notice when a new version is out**, on the TV and in `veyra version`. It asks once and stays off without a yes.
5. **Tests on every push**, for Linux and Windows. Today they only run by hand. The parts that need a model or a PS5 stay
   manual.
6. **Reports from other consoles.** Everything was tested on one PS5 with firmware 14.40. A form for firmware, loader, model
   and speed, and a table of the results. *Done when a second firmware is in the table.*

## 1.3: Long texts that stay

1. **Save what Muse has read.** After a restart, a long text has to be read again. Saving is built, but off: it wrote 17 MB/s
   and fell to about 1 MB/s after 1.9 GB (measured). It writes through C's buffered files, which reached 18.5 MB/s in an
   earlier test on the console, while large direct writes reached 232 (measured). So that changes first; whether it also
   cures the fall is not known.
2. **The same for Qwen4.** Only its tokens can be saved today, so its state needs a file format first. *Done when 512k
   (5.2 GiB) are saved within two minutes and back ten seconds after a restart.*
3. **Give memory back earlier.** A long text takes memory from the experts, and it returns only when a new text needs less
   than half.
4. **Read long, new texts faster**, with each layer's experts read once for 1,024 tokens. The drive is 13 to 24 % of the
   reading time (measured), so the gain cannot be larger than that.
5. **Muse with a long text.** Its longest real text had 29,000 tokens. *Done when it finds facts in 128k and in 512k.*
6. **A harder test than two facts.** Ten or more, spread over the whole text, for both models.
7. **Abliterated versions of Muse Glimmer 1.5 30B.** None was run yet. Going by their headers, the engine takes 5 of the 6
   files checked, and one of them has the same types as the tested file in all 731 tensors, so it should be just as fast
   (computed). The sixth has its output layer in Q6_K, which the engine refuses today. The drafter was made for the original,
   so its guesses may be taken less often. *Done when one runs in the app with its context of 512k, with speed, drafts taken
   and loss measured next to the original, and a file with a type the engine does not know is refused before the download.*

## 1.4: Faster

About 7 tokens per second come with every GiB for experts (measured), and an agent's token takes 14.5 ms. The text must stay
the same, or its loss is measured.

| Work | What it should bring | Basis |
| --- | --- | --- |
| A small read just before the experts are asked for, so that the drive is awake | 20 to 40 % less waiting for the drive | computed with an earlier memory layout; the lab can test it without new code |
| The output head in two steps: a rough pass finds candidates, an exact one decides | about 0.7 ms a token | computed; kept the best token in 1,750 of 1,750 steps of a small model |
| Read an expert once for all rows of a draft block | 0.5 to 2.4 ms a step of 3 to 4 rows | computed |
| The first half of the routed experts in one dispatch | 0.3 ms a token | computed |
| Smaller stacks and fewer heap arenas | 47 to 127 MiB for experts, under 1 token per second | computed and guessed |
| Muse: no drafts where few are taken | prose at 26.5 instead of 24.4 tokens per second | measured |
| Muse: drafts copied from the text | about 50 tokens per second where a text repeats itself, as in edits to code | computed; brought nothing for Qwen4 |

80 needs nearly all of the Qwen4 items to hold. *Done when agent work reaches it through the API, repeated, with 400 tokens.*

## 1.5: More at once, more to choose from

1. **Several answers at once.** Claude Code starts helpers side by side, and today they wait in line. The server has the code
   from Quarkstar; nobody measured it with experts on the drive. *Done when two requests together end sooner than one after
   the other, with the same text as alone.*
2. **Qwen4 at 4.3 bits** (UD-IQ4_XS) for better answers. It should fit and write 31 to 34 tokens per second in agent work
   and 52 to 54 in prose, without drafts (computed). First comes its loss: if it is not clearly lower, this item is dropped.
3. **Other models with experts that are larger than memory.** Only Qwen4 can leave experts on the drive.
4. **Faster loading with llama.cpp.** A model of 4.1 GiB took 45 to 52 seconds; Veyra's engine reads 2 GiB in 1.5 (measured).

## 2.0: Closed by default

These break clients that work today, so they wait for a 2.0.

1. **A key for llama.cpp on the PS5.** Its port is open to everyone in the network, as it was in NexusAI.
2. **llama.cpp's file tools off** until you turn them on.
3. **An encrypted connection** between `veyra` and the console. Keys and conversations travel as plain HTTP. How is open.

## Later

**Veyra's engine on a PC's graphics card.** It loads a model on an RTX 3070, and nothing more was checked. First its results
against the processor's, then speed. This needs a computer set aside for testing.

## Not planned

| Idea | Why |
| --- | --- |
| Dense models larger than memory | Every weight is needed for every token: 100 MB left on the drive cost 31 ms a token (computed) |
| Guessing the experts of later layers | More wrong reads than right ones (measured) |
| Qwen4's keys in 4 bits, to halve that part of the cache | 0.8 to 2.3 % more loss on code (measured) |
| Storage DMA | Does not find files in `/data` (measured) |

## How this list changes

Finished items go to the [changelog](../CHANGELOG.md), failed ones to "Tried, and not used" in [ENGINE.md](ENGINE.md), with
the number that decided it. The smaller technical items are there under "Open". Wishes and results from other consoles are
welcome as [issues](https://github.com/ljcatherine/veyra/issues).
