# Developing Veyra

## Build

Linux needs a C compiler, GNU make, the Vulkan headers and `glslc` (from shaderc). The `glslc` of Ubuntu 24.04 is too old
for two of the GPU programs. Releases and the hosted tests use shaderc 2026.5 from conda-forge.

```bash
make                  # build/linux/veyra, veyrad
make cpu              # without Vulkan: the reference for correct results
make windows          # veyra.exe, on Linux with llvm-mingw (WINDOWS_CC names the compiler)
make install          # PREFIX=/usr/local
make dist             # build/veyra-VERSION-PLATFORM.tar.gz or .zip
make ps5-dist         # the PS5 download, both titles, after ps5/app/build.sh
```

`ARCH=x86-64-v3` builds for other computers than this one. The version is in `engine/src/veyra_version.h`; the PS5
title has its own numbers in `ps5/app/sce_sys/param.json`. The PS5 build is in [ps5/README.md](../ps5/README.md).

## Test

| Command | Needs | Covers |
| --- | --- | --- |
| `make test` | nothing | files, table, pager, packer, sampling, drafts, prompt parsing, tool calls, API, command line |
| `make layouts` | Vulkan headers | opens and calculates every published kind of Qwen4 file on a driver that computes nothing, and compares the GPU programs asked for with `engine/src/vy_kernels.txt`. `WRITE=1` makes that list again |
| `bash ps5/app/tests/run.sh` | C++20 compiler, llama.cpp and Mbed TLS | the app's planner, library, downloads, chat, control API, JSON on a PS5 locale |
| `make windows-tests` | llvm-mingw | the packer's and the command line's tests as Windows programs |
| `python3 -m unittest` in `benchmarks/` and in `integrations/deepseek-harness/` | Linux | the tools there. Some check file modes, which Windows does not have |
| [engine/tests/README.md](../engine/tests/README.md) | a model | logits against a reference |

[`.github/workflows/tests.yml`](../.github/workflows/tests.yml) runs all of them but the last on every push, on Linux and
Windows. Run `make test` and the app's tests before a commit all the same: it is faster. The app's tests find their sources
in `VEYRA_WORK`; without the PS5 toolchain, `ps5/toolchain/sources.sh FOLDER` fetches them, and `VEYRA_LLAMA` and
`VEYRA_MBEDTLS` say where they are. What needs a model or a console stays manual.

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

A new GPU program, or a new combination of its constants, belongs in `engine/src/vy_kernels.txt`: `make layouts` fails until
it is there. The console makes everything on that list before a model is loaded.

## Release

1. Set the version in `engine/src/veyra_version.h`. Give its section in [CHANGELOG.md](../CHANGELOG.md) the heading
   `## X.Y.Z (YYYY-MM-DD)`. Go through [website.json](website.json): numbers, what works, and the list of documents.
2. Run the tests, then build all three downloads:

   ```bash
   make dist ARCH=x86-64-v3 && make dist PLATFORM=windows
   bash ps5/app/build.sh && make ps5-dist && make sums
   ```

3. Install both titles from the finished zip on a console, and connect with the finished program.
4. Push, tag `vX.Y.Z`, and publish the three files together with `SHA256SUMS`:

   ```bash
   gh release create vX.Y.Z --verify-tag --notes-file NOTES.md build/veyra-X.Y.Z-ps5.zip build/veyra-X.Y.Z-windows.zip \
     build/veyra-X.Y.Z-linux.tar.gz build/SHA256SUMS
   ```

**The website follows by itself**, within about ten minutes. veyra.liamjc.dev reads `SHA256SUMS` of the newest release: the
file names in it give the version and the downloads. At that version's tag it reads `CHANGELOG.md`, `docs/website.json` and
the documents named there, and shows them under `/docs`. A pre-release, or a release without `SHA256SUMS`, changes nothing.
The site's own code is only on https://git.liamjc.dev/veyra-site/, not on GitHub.

## Commits

One subject that says what is different. Numbers belong in the body, with what they were measured on. Never commit
models, keys, addresses of real machines, or build output. `.gitignore` covers the usual ones.
