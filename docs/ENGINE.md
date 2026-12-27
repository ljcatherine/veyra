# State, decisions and what is open

The working record of Veyra. Update it with every change that matters, failures included. Numbers are from a retail PS5
with firmware 14.40 unless a line says otherwise; speeds are in [BENCHMARKS.md](BENCHMARKS.md).

## State (December 2026, 1.2.0)

| Part | State |
| --- | --- |
| Engine on the PS5, Qwen4-35B-A3B with experts on the drive | works; seven variants from five makers were run, one of them all but in memory |
| Qwen4 straight onto the console | works: fetched and taken apart in one go. The table of n-grams was fetched in parts only, since 20.3 GiB more did not fit on the test console |
| Server: OpenAI, Responses, Anthropic, keys, `/health` | works, one generation at a time |
| PS5 app: screens, chat, library, startup, control API | works; checked on the console |
| `veyra` on Linux and Windows as a client, `veyra claude` | works; Claude Code fixed two bugs in a test project with the PS5's model in 30 s, without asking |
| Engine on Linux, processor | works; the reference |
| Engine on a PC's graphics card | Windows: loads on an RTX 3070, nothing more was checked. Linux: builds |
| Muse Glimmer 1.5 30B on Veyra's engine | works in the app, 512k of context; the longest real text had 29,000 tokens |
| Veyra Engine, the title without a screen | works, worked from a computer |
| Tests | `make test`, the app's tests, and [on every push](DEVELOPMENT.md#test) on Linux and Windows |
| Releases, website | 1.2.0 on GitHub: both PS5 titles, Windows and Linux programs; https://veyra.liamjc.dev follows the newest release ([how](DEVELOPMENT.md#release)) |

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
   The memory goes back at the start of a prompt that needs 96k less, or 64k and half as much; anything else from 32k on goes
   back after 10 seconds without a question. The size never changes an answer: the lab compares the logits.
9. **Conversations are summed up at 80 % of the context, by the client.** The chat on the TV and Claude Code do it, because they
   know what was said; the server never changes what another client sends and answers `context_length_exceeded`. The request
   for the summary starts with the text the server has already read. If even that is too long, the model's oldest answers are
   left out first, never what the user said while there is room. On the console: a chat of 8,159 of 8,192 tokens went on with
   429, and a fact from its first message was still there.
10. **Muse's cache grows where it is** (`VEYRA_MUSE_CACHE=pieces`, set by the app). Its 13 global layers take 5.3 KiB a
    token (K q8_0, V q4_0), its 39 window layers a fixed 34 MiB. The addresses of the whole context are taken at the start
    and memory is bound behind them as the text grows, `VEYRA_MUSE_PIECE` tokens at a time (32768). Nothing is copied, and
    kernels see one buffer that never moves. `VEYRA_MUSE_KEEP_MIB` (128) stay free. Where a text no longer fits beside the
    drafter, the drafter's memory goes to the text, and it returns with the next new text that leaves room. `whole` takes
    all of the context at the start; `copy` is what Quarkstar does. On the console all three give the same bits. With keys
    in q8_0 up to 390,000 tokens fit; for more the app takes keys in q4_0 (loss 1.8662 against 1.8674 over 4,096 tokens,
    no difference).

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
13. **Muse has three kernels of its own**, which the app sets (`VEYRA_MUSE_ATTN=1`, `VEYRA_MUSE_STORE=1`, `VEYRA_MUSE_MM=4`).
    `vy_muse_attn.comp` takes one or two rows for one read of the cache, in 16-bit arithmetic: 350 instead of 1,956
    microseconds at 131k tokens, 1,230 instead of 7,196 at 524k. `vy_dense.comp` takes the weights apart once and multiplies
    them with one to four rows, and a row has the same bits alone and in a batch, so drafts are checked as they would be
    generated. It knows nine small types, but on the console it wins only for Q2_K, Q3_K, IQ1_S and IQ1_M, so `4` takes it
    for those. `vy_muse_store.comp` stores keys and values in one dispatch, without 64-bit arithmetic. All three together
    change the loss from 1.8633 to 1.8656. Texts saved to the drive with these kernels cannot be read without them.
14. **A model is taken apart while it arrives.** `vy_pack.c` takes a GGUF's bytes in order, in pieces of any size, and writes
    each to its last place, so a variant needs its own size on the drive and not twice that. It notes what is done and goes on
    there after an end of the program. Types without a kernel are changed on the way into ones that have one: IQ1_S exactly,
    Q4_0 outside of the experts exactly, and in a draft layer within 0.5 %. The same code runs in `veyra job pack`.
15. **Expert types are free to differ** from layer to layer and part to part, since makers choose them so. Which layouts are
    published was read from the headers of 96 files; `make layouts` opens and calculates each kind on a driver that computes
    nothing, and compares what would be sent to the graphics card.
16. **One list of GPU programs**, `engine/src/vy_kernels.txt` with 477 entries. The first start makes them before the weights
    are loaded: 34.7 seconds, and 0.7 at every later start. Until 1.1.0 some were made during the first answers, in memory
    that experts could have had. `ps5/driver/give-back.patch` lets the driver give the compiler's memory back afterwards.
17. **A shortage is not an end.** Beside the experts, 120 MiB are counted for threads, heap and small buffers, and 128 stay free,
    which a download beside the model needs. A step that finds no memory takes some from the experts and is calculated again from its start; the text is the same.
18. **Writing goes through a helper.** The system slows down a title that writes much (below), so the app starts
    `ps5/tools/writer.c` through the console's ELF loader and hands it the bytes. Without a loader the title writes itself.
19. **Before a download, its speed.** From the header, the app computes how much of the experts will not fit, x, and expects
    `9.6 + 16·x + 81·x^3.8` milliseconds a token, a third more without a draft layer. That fits seven measured points, from
    101 to 27 tokens per second, within 4 %.
20. **What was read stays on the drive** (`vy_texts.c`, for Qwen4 and Muse). The rows of a text are files of 4,096 tokens, which
    all texts with that beginning share; a mark adds what cannot be cut off at any token: Qwen4's state, Muse's windows, the
    tool calls as the model wrote them, and the logits, so an answer after a restart is the one it would have been. Rows are
    written after 3 seconds without work, a mark after 10, and before another text or the end of the program takes the memory.
    A mark is made where a prompt ends and not where its answer ends, because every later prompt of the conversation goes
    through there, also from a client that leaves the model's reasoning out. A second one is made where the instructions and
    tools end, so the next conversation of an agent starts there. Every 4 MiB have a checksum, a file appears under its name
    when it is whole, and what was not used longest goes first.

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
| A title's own writes slow down: 240 MB/s for the first 1.3 GB, then 25, 8 and at last 2 | a helper outside of the title writes: 264 MB/s without an end |
| With llama.cpp, a title's small writes slow down after two minutes of answers, from 0.7 ms to as much as 920 ms. Its log queue holds 512 lines and makes the caller wait when it is full, so answers stood still for up to 17 s | the log is written once a second in one piece, a full queue drops lines, and the display driver's messages stop after eight. 63 answers in 7 minutes: 6.6 to 6.8 s each. Why the writes slow down is not known: the same number of them, at the end of a file or in turns at two places, stays at 0.7 ms without a model and beside Veyra's engine |
| The system's HTTP library brought 3 to 10 MB/s from a server 98 ms away | our own client (Mbed TLS) with up to 32 connections: 65 MB/s |
| Compilers leave the heap full of holes: a few bytes kept between freed blocks hold their pages | what lives longer is allocated in one piece |
| Seeking in a file empties its read buffer | model headers are read in blocks of 1 MiB: 0.8 s instead of 22 s |

## Tried, and not used

| Idea | Result |
| --- | --- |
| Expert kernels with a lane for every row | 7 to 14 % faster alone, nothing in the model |
| Asking for the experts of later layers early (`VEYRA_GUESS=1` measures it) | One layer ahead, 75 to 84 % of the experts are guessed right, but only 43 to 48 % of those *missing from memory*, with more wrong reads than right ones. The lead is 0.7 ms, a read takes 0.7 to 1.4. Further ahead the guesses are worse |
| Dropping drafts the model is less sure of (margin 3) | slower: most dropped drafts were right |
| K cache in q4_0 instead of q8_0, to halve it | 0.8 to 2.3 % more loss on code. Not worth it while q8_0 fits |
| Drawing fewer pictures while the model writes | no gain; the screen stays at 60 |
| Storage DMA (`libSceAmpr`) | does not find files in `/data`; by what others published, it does find those inside an installed package |
| Keeping the graphics driver from sleeping while it waits, against the pauses with llama.cpp | no change: 43.6 tokens per second in the mean and 15 at worst. The log was the cause (above) |

## Open

In the order of what they should bring. "Computed" is not measured. [ROADMAP.md](ROADMAP.md) says which version should
bring what.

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
8. llama.cpp on the PS5 with a key, once no client needs it open.
9. **Fewer drafts for Muse where few are taken.** Prose is written at 24.4 tokens per second with the drafter and 26.5
    without; a story at 37.6 with it.
10. **Faster loading with llama.cpp on the PS5.** A model of 4.1 GiB took 45 to 52 seconds; Veyra's engine reads 2 GiB of
    weights in 1.5.

A caution about one development computer: a memory test found that its RAM flips a bit now and then. Repeat any result
from it that is wrong in a single byte. The console's files were compared and are right.
