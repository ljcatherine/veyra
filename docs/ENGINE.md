# State, decisions and what is open

The working record of Veyra. Update it with every change that matters, failures included. Numbers are from a retail PS5
with firmware 14.40 unless a line says otherwise; speeds are in [BENCHMARKS.md](BENCHMARKS.md).

## State (December 2026, 1.0.0)

| Part | State |
| --- | --- |
| Engine on the PS5, Qwen4-35B-A3B with experts on the drive | works; the default for packs |
| Server: OpenAI, Responses, Anthropic, keys, `/health` | works, one generation at a time |
| PS5 app: screens, chat, library, startup, control API | works; checked on the console |
| `veyra` on Linux and Windows as a client, `veyra claude` | works; Claude Code fixed two bugs in a test project with the PS5's model in 30 s, without asking |
| Engine on Linux, processor | works; the reference |
| Engine on a PC's graphics card | Windows: loads on an RTX 3070, nothing more was checked. Linux: builds |
| Releases, website | 1.0.0 on GitHub: PS5 title, Windows and Linux programs; https://veyra.liamjc.dev |

## Decisions

1. **Start from Quarkstar, not from nothing.** It is a C and Vulkan engine for a board with the PS5's graphics generation
   (GFX1013), with a fixed plan per model family. Its names (`q36_*`) stay, so its fixes can still be taken over.
2. **Keep llama.cpp on the PS5** for every GGUF our engine does not run.
3. **Page experts, do not shrink the model.** At 3 bits and more, Qwen4 loses clearly less than at 2 bits; it does not fit,
   so what is used least stays on the drive.
4. **Pack experts into pieces of 512 MiB**, all three parts of one expert together. The console reads such files in
   parallel, but not one large file.
5. **Drafts never change the text.** A draft stays only if it is the token the model draws itself.
6. **A key by default** for other computers. llama.cpp stays open as it was, for existing clients.
7. **Restart to change models.** It is the only sure way to get graphics memory back.
8. **The context grows.** Its cache takes 10.5 KiB a token (K q8_0, V q4_0): 0.33 GiB for 32k, 5.2 GiB for 512k. It starts at
   32k and takes 32k or more at a time from the experts, which are read again in about 3 seconds. A long prompt takes it in
   pieces of 64k. From 256k, batches have 256 rows instead of 512, because each row scores the whole index.
9. **Conversations are summed up at 80 % of the context, by the client.** The chat on the TV and Claude Code do it, because they
   know what was said; the server never changes what another client sends and answers `context_length_exceeded`. The request
   for the summary starts with the text the server has already read. If even that is too long, the model's oldest answers are
   left out first, never what the user said while there is room. On the console: a chat of 8,159 of 8,192 tokens went on with
   429, and a fact from its first message was still there.
10. **Muse's cache can grow where it is** (`VEYRA_MUSE_CACHE=pieces`, off by default). Its 13 global layers take 5.3 KiB a
    token (K q8_0, V q4_0), its 39 window layers a fixed 34 MiB. The addresses of the whole context are taken at the start
    and memory is bound behind them as the text grows, `VEYRA_MUSE_PIECE` tokens at a time (32768). Nothing is copied, and
    kernels see one buffer that never moves. `VEYRA_MUSE_KEEP_MIB` (128) stay free. Where a text no longer fits beside the
    drafter, the drafter's memory goes to the text, and it returns with the next new text that leaves room. `whole` takes
    all of the context at the start; `copy` is what Quarkstar does. Tested on a computer with a software driver, where all
    three give the same bits; **not yet on the console**, where the speed of memory bound this way has to be measured.

    What the app's planner counts for it (computed from the source and two measured runs of up to 2,048 tokens):

    | MiB | context over 32k | 32k and less |
    | --- | ---: | ---: |
    | Buffers for a batch of 128 or 512 tokens | 77 | 210 |
    | Window layers, and their copy for going back in a text | 67 | 79 |
    | Driver, shaders, heap and stacks (what the runs leave unexplained: 333 and 378) | 378 | 378 |
    | Kept free, and half-full units of 2 MiB | 154 | 154 |
    | **Together** (the plan takes 0.70 and 0.85 GiB) | **676** | **821** |
    | The drafter's rows and buffers, beside its file (the plan takes 0.15 GiB) | 78 | 142 |
11. **A title of its own** (PPSA99748), so that NexusAI and PS5LM stay installed and untouched.
12. **Without a screen, the same program** (PPSA99749, Veyra Engine), not a second one: what works in one works in the other.

## Findings that shaped it

| Finding | Consequence |
| --- | --- |
| Mapping a 12 GB file used up the system's memory and froze the console | `vy_port.c` reserves addresses and reads what is needed |
| `pread` into memory the graphics card has mapped fails | reads go through a buffer |
| More than about 8 MiB of reads waiting: some sleep for half a second | at most 5 MiB at once, cut at borders of 64 KiB |
| 8 to 12 threads load fastest (6 to 7 s for 8.9 GiB); 16 and more take twice as long | 12 |
| `vkWaitForFences` notices the end 0.34 to 1.05 ms late | the fence is polled |
| A barrier costs about 1 µs, a submission 16 µs plus 10 µs of waiting | few submissions, fused kernels, independent work side by side |
| No fast integer dot product, no cooperative matrices | fp16 kernels |
| The driver kept 45 MiB of shader files in memory | they are freed once the pipelines exist |
| Compiling shaders during the first answer needs memory experts could have | known kernels are made before the budget is set |
| The system gives out memory from the lowest address, large buffers in units of 2 MiB; small ones settle in the gaps and later split the free block | pools and caches are whole units; caches go to the highest addresses, small buffers to the lowest, the experts between them |
| The display library set aside 320 MiB for modes up to 4K | built for 1080p60 only: 36 MiB |
| `libSceRandom` can be linked but sits at address 0; the SDK's `arc4random` starts from the clock | keys come from the processor's `RDRAND`, checked |
| Payloads linked with the driver's older SDK die on firmware 14.40 | launcher and sensor reader use a current SDK |
| Seeking in a file empties its read buffer | model headers are read in blocks of 1 MiB: 0.8 s instead of 22 s |

## Tried, and not used

| Idea | Result |
| --- | --- |
| Expert kernels with a lane for every row | 7 to 14 % faster alone, nothing in the model |
| Asking for the experts of later layers early (`VEYRA_GUESS=1` measures it) | One layer ahead, 75 to 84 % of the experts are guessed right, but only 43 to 48 % of those *missing from memory*, with more wrong reads than right ones. The lead is 0.7 ms, a read takes 0.7 to 1.4. Further ahead the guesses are worse |
| Dropping drafts the model is less sure of (margin 3) | slower: most dropped drafts were right |
| K cache in q4_0 instead of q8_0, to halve it | 0.8 to 2.3 % more loss on code. Not worth it while q8_0 fits |
| Drawing fewer pictures while the model writes | no gain; the screen stays at 60 |
| Storage DMA (`libSceAmpr`) | does not find files in `/data` |

## Open

In the order of what they should bring. "Computed" is not measured.

1. **Take the memory of a long context back earlier.** It shrinks when a new text needs less than half.
2. **Read an expert once for all rows of a draft block that chose it** (R4). Computed: 0.5 to 2.4 ms of a step of 3 to 4
   rows. It needs a kernel for 4 rows; lowering the present limit alone does not help.
3. **The first half of the routed experts in one dispatch.** Computed: 0.3 ms a token.
4. **Less memory for threads.** Smaller stacks for 27 threads (47 MiB, computed) and fewer heap arenas (up to 80 MiB, a
   guess). Measure how deep the stacks go first.
5. **Read each layer's experts once for 1,024 tokens of a long, new prompt.** The drive is 13 to 24 % of the reading time
   there, which bounds the gain. Nothing for repeated prompts.
6. **Several answers at once** on the PS5. The server has the code from Quarkstar; nobody measured it with paged experts.
7. **The engine on PC graphics cards**: check logits against the processor, then speed.
8. The screen says "Writing" also while the question is still being read.
9. **Attention of Muse over a long context** (`VEYRA_MUSE_ATTN=1`, off by default). `vy_muse_attn.comp` takes one or two
    rows for one read of the cache, with 16-bit arithmetic, for q8_0 or q4_0 keys and q4_0 values. Computed from the
    compiler's output: 15 ns per token of context and row, 13 for two rows together, where the present kernel needs 66 by
    the same count. On the PC it differs from the present kernel by 1e-3 of the output's size, which is far less than what
    rounding the cache does, and a row has the same bits alone and in a batch. Needs the lab's `kernels -only muse` on the
    console and a comparison of losses. Caches saved with the switch cannot be read without it.
10. **Matrices of Muse** (`VEYRA_MUSE_MM=1`, off by default). `vy_dense.comp` takes the weights of Q2_K, Q3_K, IQ1_S, IQ1_M,
    IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S apart once and multiplies them with one to four rows, in packed 16-bit
    numbers. A row costs the same bits alone and in a batch, so drafts are checked as they would be generated. Computed
    from the compiler's output, for the types as the IQ3_XXS file mixes them: 2.9 operations per weight for one row
    where today's kernels need 4.6, and 5.3 for four rows where they need 9.5. One row is then limited by the memory, not
    by the arithmetic. On the PC the results differ from today's kernels by at most 1.2e-5 of their size (the order of the
    sum). Needs the lab's `kernels -only dense` on the console, which also shows whether the input should be widened in
    the kernel (`2`) or before it (`3`).
11. **Store of keys and values of Muse** (`VEYRA_MUSE_STORE=1`, with `VEYRA_MUSE_ATTN=1`). `vy_muse_store.comp` looks for the scale of a
    q4_0 block in 32-bit arithmetic with all lanes at once, and stores keys and values in one dispatch.
12. **Muse on the console with 128k tokens and more**: the speed with `VEYRA_MUSE_CACHE=pieces`, the memory left at 256k and
    512k with and without the drafter, and what K in q4_0 costs this model. Until then the app runs Muse on llama.cpp;
    `"muse_on_veyra": true` in its `settings.json` changes that.
13. llama.cpp on the PS5 with a key, once no client needs it open.

A caution about one development computer: a memory test found that its RAM flips a bit now and then. Repeat any result
from it that is wrong in a single byte. The console's files were compared and are right.
