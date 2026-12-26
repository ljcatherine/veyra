# Changelog

Veyra follows [semantic versioning](https://semver.org). Breaking changes are marked.

## Unreleased

### Added

- Long conversations are summed up when they fill 80 % of the context. The chat on the TV asks the model for a summary and
  goes on with it; the screen and the saved file keep every word. `veyra claude` tells Claude Code to do the same at 80 %.
- Muse: a new attention kernel for long contexts, off until it is measured on the console (`VEYRA_MUSE_ATTN=1`).
- Muse: one kernel for matrices of nine small types that reads the weights once for up to four rows (`VEYRA_MUSE_MM=1`), and a
  store of keys and values without 64-bit arithmetic (`VEYRA_MUSE_STORE=1`). Both are off until they are measured.
- Muse: contexts up to 524,288 tokens; it was made for 1,048,576. `VEYRA_MUSE_CACHE=pieces` lets its cache grow without a
  copy, and gives a long text the drafter's memory. Off by default: not yet measured on the console.
- Muse: the disk cache (`--kv-disk-dir`) also works with a drafter, and keeps the drafter's rows.
- PS5 app: a plan for Muse Glimmer on Veyra's engine, with its drafter and up to 512k of context. Off until it is measured:
  `"muse_on_veyra": true` in `settings.json`.
- `bench -empty` measures a long Muse text without reading it, and `-file` checks a saved cache.
- **Veyra Engine** for the PS5, a second title without a screen: the television stays black, and servers, Claude Code, model
  switch and downloads work as in the app. It installs beside it and shares its folder.
- `veyra ps5`: models, downloads, settings and logs of a PS5 from a computer.
- The control API also changes settings, searches and downloads models, reads the models again and ends Veyra.
- `ps5/tools/veyra_ps5.py key FILE` saves the server's key on the computer.

### Changed

- The disk cache saves a growing Muse text every 32,768 tokens instead of every 10,240, because each file holds the whole
  text. `--kv-cache-continued-interval-tokens` still sets another distance.
- The build makes `launch-PPSA99748.elf` and `launch-PPSA99749.elf` instead of `launch.elf`.

### Fixed

- PS5 app: a drafter file is no longer listed as a model.
- The disk cache removes files that a program left unfinished when it ended while saving. They counted for no limit.
- Qwen4 stopped at 458,740 tokens: the last step to 524,288 needed the old cache and the new one at once. The cache now takes
  its full size one step earlier, and fills the memory that the experts could not use because it lay in small pieces.
- PS5: a model that llama.cpp was still loading was called ready. The screen and `veyra ps5` now wait for the server.
- The engine's log says why a prompt failed.
- `ps5/tools/veyra_ps5.py`: the app could read a request before it was written.

## 1.0.0 (2026-12-26)

The first version under this name. Coming from NexusAI, read [docs/MIGRATION.md](docs/MIGRATION.md).

### Added

- An inference engine of its own, from Quarkstar q36, with experts read from the drive: Qwen4-35B-A3B at 3 bits and more
  runs on a PS5 with 12 GiB.
- Drafts that leave the text as it is, also with a temperature, thinking and tools.
- `veyra` for Linux and Windows: `run`, `serve`, `claude`, `connect`, `status`, `models`, `doctor`, `bench`. `veyrad` is
  the server.
- OpenAI, Responses and Anthropic APIs with a key, and `/health`.
- Contexts up to 524,288 tokens for Qwen4 with experts on the drive. The cache starts with room for 32k and grows with the
  text, so a short conversation keeps its speed.
- `veyra claude`: Claude Code on a model of your own. It starts with `--dangerously-skip-permissions`; `--ask` leaves that out.
- PS5 app: new screens and startup animation, chat with history, model packs, a key made on the console.
- `ps5/tools/veyra_ps5.py`: deploy, start and test from a computer.

### Changed

- **Breaking:** the PS5 app is a new title (PPSA99748) with its data in `/data/veyra`.
- The PS5 app has five sections with tabs instead of ten pages, and its screen takes about 280 MiB less memory.
- **Breaking:** Veyra's engine answers other computers only with the key.
- The control API is `/v1/control`. `/v1/nexus` still answers.

### Fixed

- Reading the headers of all models takes 0.8 s instead of 22 s.
- The launcher and the sensor reader crashed on firmware 14.40.

### Removed

- Everything that served the Nexus installation: preflight, provenance checks, test-title tools, artwork.

Earlier: [NexusAI](docs/history/CHANGELOG-NexusAI.md), [PS5LM Plus](docs/history/CHANGELOG-PS5LM-Plus.md).
