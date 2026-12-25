# The native engine: state, decisions and measurements

The working record for replacing llama.cpp in NexusAI with an engine made for the PS5. Update it with every change that
matters. Measured numbers come from a retail PS5 on firmware 14.40 unless a line says otherwise; raw logs are in
`benchmarks/results/`.

Evidence: **VERIFIED** measured or reproduced here, **STRONG** follows from a measurement here, **PROBABLE** from someone
else's measurement on close hardware, **EXPERIMENTAL** an idea.

## State

| Step | Status |
| --- | --- |
| Toolchain without Docker (`tools/ps5-build/local.sh`) | works |
| Headless lab title that runs jobs sent over FTP (`engine/lab`) | works on the console |
| Engine port (`engine/quarkstar`) | builds and links for the PS5; not run on the console yet |
| Reference logits (unmodified engine, CPU, Linux) | at 32, 128 and 512 tokens; the port's CPU backend gives the same bits |
| llama.cpp baseline on the same model | open: does not fit the graphical app |
| Backend interface, server on 8081/8082, default switch | open |

llama.cpp stays the default, and the rollback, until the engine is correct, stable and measurably faster.

## Decisions

1. **Start from Quarkstar, not from nothing.** [Quarkstar](https://github.com/Ninnix/q36) (MIT) is a C and Vulkan engine
   whose fast path is written for the BC-250, a board with the PS5's GPU generation (GFX1013). It runs a fixed plan per
   model family instead of a general graph, which is the approach the brief asks for. The pinned commit and every change
   are in `engine/quarkstar/build.sh` and `ps5.patch`. PolyStrata's own kernels are CUDA and HIP, which the PS5 lacks.
2. **Never map a model file.** See the first finding.
3. **One job per process.** The lab restarts its title after every engine job, so no run inherits memory, caches or a
   lost device from the one before.
4. **Two references.** The unmodified engine's CPU backend gives logits for the same file; llama.cpp gives an independent
   check and the speed to beat.
5. **PS5LM 0.13.0 is the bar, not NexusAI's pinned base.** It is up to twice as fast at prompts (below).

## Findings

| Rank | Evidence | Finding | Consequence |
| --- | --- | --- | --- |
| CRITICAL | VERIFIED | Mapping a 12 GB GGUF with `mmap` used up the system's memory. The title slept in a page fault that could not be killed, and the shell froze until a restart. | `nx_port.c` reserves addresses and reads what is needed |
| CRITICAL | VERIFIED | The Vulkan stack (RADV) runs on 14.40: 440 GB/s reads, 10.1 TFLOPS fp32, 20.4 TFLOPS fp16. | A GPU engine is feasible |
| HIGH | VERIFIED | `vkWaitForFences` notices completion 0.34 to 1.05 ms late (median). Polling the fence takes 34 to 98 µs. | The port polls. Its gain per token is not measured yet |
| HIGH | VERIFIED | `pread` into memory the GPU has mapped fails (EFAULT), also with `O_DIRECT`. | Staging, unless a second mapping of the same memory works (`window` job) |
| HIGH | VERIFIED | `pread` speed depends on its size: 0.18 GB/s at 128 KiB, 2.2 GB/s at 16 MiB, 3.2 GB/s with 4 threads of 1 MiB. | Large reads. Small ones probably explain llama.cpp's loads of about 84 MB/s |
| HIGH | VERIFIED | A headless title gets 12.17 GiB of GPU memory in one block. The 35B MoE (11.24 GiB) fits there, but the graphical app refused it (12.1 GiB needed, 11.8 free). | The dashboard's memory cost counts |
| HIGH | VERIFIED | The app serves `read_file`, `write_file` and `edit_file` tools on `0.0.0.0:8081` without a key, by upstream's default. NexusAI has no patch for it. | To close before a release |
| HIGH | VERIFIED | NexusAI's clean build failed: llama.cpp downloaded a web UI newer than the pinned source. | Patch 0010 |
| MEDIUM | VERIFIED | The storage DMA (`libSceAmpr`) does not find files on `/data` (`sceKernelAprResolveFilepathsToIds` returns -1). PS5LM uses it only for models inside a signed package under `/app0`. | Not usable for ordinary models; our module for it is in commit 2d8b828 |
| MEDIUM | VERIFIED | Logits depend on the compiler: GCC's fused multiply-adds alone move them by 0.2 on average (KL up to 0.017 after 128 tokens). | The floor for judging GPU against CPU logits |
| MEDIUM | VERIFIED | The GPU has no accelerated integer dot product and no cooperative matrices. | fp16 kernels |
| MEDIUM | VERIFIED | A barrier costs about 1.1 µs, a submission 16 µs and its wait at least 10 µs. | Few submissions, fused kernels |
| MEDIUM | VERIFIED | The CPU reads GPU memory as fast as its own heap (about 50 GB/s with 12 threads). | CPU and GPU can share buffers without copies |
| MEDIUM | VERIFIED | The app's `ps5-exporter` payload crashes every 60 s on 14.40. | Fix or stop resending |
| MEDIUM | PROBABLE | On a BC-250 the engine runs Qwen3.6-35B-A3B at 883 t/s for prompts and 90.6 t/s decoding (151 with its draft head), by its authors' numbers. | The expected range here |

## Measurements

llama.cpp, Spark-X2.6-4B Q8_0, 128 tokens generated, 3 runs, in the graphical app, tokens per second:

| Prompt | 0.8.4 prompt | 0.8.4 decode | 0.13.0 prompt | 0.13.0 decode |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 319.9 | 66.52 | 346.9 | 69.20 |
| 512 | 488.1 | 64.81 | 984.6 | 65.99 |
| 2048 | 530.1 | 63.80 | 987.6 | 64.85 |
| 8192 | 499.9 | 57.65 | 900.4 | 60.52 |

The projected decode ceiling is the memory bandwidth over the bytes read per token: 440 GB/s over about 4.4 GB is about
100 t/s, so llama.cpp already reaches 60 to 70 % of it. A MoE reads only the experts it picks, which is where a dedicated
engine should have more to gain.

Storage, `pread` to ordinary memory on `/data` (one run; repeat, since the system was short of memory at the time):
128 KiB 0.183 GB/s, 1 MiB 1.105, 4 MiB 1.925, 16 MiB 2.198, 4 threads of 1 MiB 3.194. Runs after that one fell to 0.25 to
0.31 GB/s.

## Next

1. `read()` into GPU memory through a second mapping (`window` job), and the storage speeds again (`io` job).
2. The engine's first run: logits against the reference, then speed at 32, 512, 2048 and 8192 tokens.
3. llama.cpp on the same model in the lab title.
