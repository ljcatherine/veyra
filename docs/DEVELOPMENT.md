# Developing Veyra

## Build

Linux needs a C compiler, GNU make, the Vulkan headers and `glslc` (from shaderc).

```bash
make                  # build/linux/veyra, veyrad
make cpu              # without Vulkan: the reference for correct results
make windows          # veyra.exe, on Linux with llvm-mingw (WINDOWS_CC names the compiler)
make install          # PREFIX=/usr/local
make dist             # build/veyra-VERSION-PLATFORM.tar.gz or .zip
```

`ARCH=x86-64-v3` builds for other computers than this one. The version is in `engine/src/veyra_version.h`; the PS5
title has its own numbers in `ps5/app/sce_sys/param.json`. The PS5 build is in [ps5/README.md](../ps5/README.md).

## Test

| Command | Needs | Covers |
| --- | --- | --- |
| `make test` | nothing | files, table, pager, sampling, drafts, prompt parsing, tool calls, API, command line |
| `bash ps5/app/tests/run.sh` | C++20 compiler | the app's planner, chat, control API, JSON on a PS5 locale |
| `python3 -m unittest` in `benchmarks/` and in `integrations/deepseek-harness/` | Linux | the tools there. Some check file modes, which Windows does not have |
| [engine/tests/README.md](../engine/tests/README.md) | a model | logits against a reference |

There is no hosted CI. Run the first two before a commit.

## Change the engine

1. **Correct first.** Save logits before and after (`veyra job bench … -logits DIR`, `engine/tests/compare.py`). A change
   that only moves work must give the same bits. One that changes arithmetic needs `-nll` on real texts, and its loss
   goes into the notes.
2. **Then measure on the console**, with a real text, the first run and a repeat. Keep a change only if it is faster
   there. A kernel that is faster alone is often no faster in the model.
3. Write the result into [ENGINE.md](ENGINE.md), also when it failed.

Rules that cost a console restart to learn: never map a model file into memory on the PS5; keep no more than 5 MiB of
reads waiting; ask titles to end and never kill them; a system function can be linked and still be at address 0 (the
lab's `imports` job lists them).

## Names

`VEYRA_*` is the environment, `vy_`/`VY_` our code, `q36_`/`Q36_` code from Quarkstar. Do not rename the last: it keeps
upstream's fixes easy to take.

Useful variables: `VEYRA_CONFIG`, `VEYRA_MODELS`, `VEYRA_HOME`, `VEYRA_URL`, `VEYRA_API_KEY`, `VEYRA_SHADER_ROOT`. For
experiments: `VEYRA_EXPERT_MIB` (memory for experts), `VEYRA_EXPERT_THREADS`, `VEYRA_PROF` (time per kernel),
`VEYRA_TIMELINE`, `VEYRA_ROUTE_TRACE`, `VEYRA_DRAFTS`, `VEYRA_MUSE_ATTN`,
`VEYRA_MUSE_MM`, `VEYRA_MUSE_STORE`, `VEYRA_MUSE_SUBMIT`.

## Commits

One subject that says what is different. Numbers belong in the body, with what they were measured on. Never commit
models, keys, addresses of real machines, or build output. `.gitignore` covers the usual ones.
