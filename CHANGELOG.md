# Changelog

Veyra follows [semantic versioning](https://semver.org). Breaking changes are marked.

## 1.1.0 (2026-12-27)

A second PS5 title without a screen, Muse on Veyra's engine, and a full context of 512k read to its end.

### Added

- Long conversations are summed up when they fill 80 % of the context. The chat on the TV asks the model for a summary and
  goes on with it; the screen and the saved file keep every word. `veyra claude` tells Claude Code to do the same at 80 %.
- **Muse Glimmer 1.5 30B on Veyra's engine** in the PS5 app, with its drafter and contexts up to 524,288 tokens. Three new
  kernels (attention over a long context, matrices of small types, the store of keys and values) make it faster, most of all
  with long texts: 23.4 instead of 15.0 tokens per second at 130k. `"muse_on_veyra": false` in `settings.json` goes back to
  llama.cpp.
- Muse: the cache grows without a copy, and a long text gets the drafter's memory.
- Muse: the disk cache (`--kv-disk-dir`) also works with a drafter, and keeps the drafter's rows. In the app it is off
  (`saved_texts_gib`), because the console's drive slows down to 1 MB/s while large files are saved.
- `bench -empty` measures a long Muse text without reading it, and `-file` checks a saved cache.
- **Veyra Engine** for the PS5, a second title without a screen: the television stays black, and servers, Claude Code, model
  switch and downloads work as in the app. It installs beside it and shares its folder.
- `veyra ps5`: models, downloads, settings and logs of a PS5 from a computer.
- The control API also changes settings, searches and downloads models, reads the models again and ends Veyra.
- `ps5/tools/veyra_ps5.py key FILE` saves the server's key on the computer, and `copy PATH` copies models to the console.
- `veyra job pack -table FILE` cuts Qwen4's n-gram table into the pieces the PS5 needs. Until now nothing said how to make
  them. Packing was tried on Windows too.
- Documents for users: [models](docs/MODELS.md), [commands](docs/COMMANDS.md), [API](docs/API.md) and
  [troubleshooting](docs/TROUBLESHOOTING.md). They are also on https://veyra.liamjc.dev/docs, next to a
  [setup guide](https://veyra.liamjc.dev/setup).

### Changed

- The disk cache saves a growing Muse text every 32,768 tokens instead of every 10,240, because each file holds the whole
  text. `--kv-cache-continued-interval-tokens` still sets another distance.
- The PS5 download holds both titles, Veyra and Veyra Engine.
- The build makes `launch-PPSA99748.elf` and `launch-PPSA99749.elf` instead of `launch.elf`.

### Fixed

- PS5 app: a drafter file is no longer listed as a model.
- The disk cache removes files that a program left unfinished when it ended while saving. They counted for no limit.
- Qwen4 stopped at 458,740 tokens: the last step to 524,288 needed the old cache and the new one at once. The cache now takes
  its full size one step earlier, and fills the memory that the experts could not use because it lay in small pieces.
- PS5: a model that llama.cpp was still loading was called ready. The screen and `veyra ps5` now wait for the server.
- The engine's log says why a prompt failed.
- `ps5/tools/veyra_ps5.py`: the app could read a request before it was written.
- `veyra connect --key-file FILE` remembers the whole path of the file. Before, `veyra claude` found the key only in the
  folder where you had connected.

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
