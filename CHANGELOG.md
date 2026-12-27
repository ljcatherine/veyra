# Changelog

Veyra follows [semantic versioning](https://semver.org). Breaking changes are marked.

## 1.3.0 (not released yet)

### Added

- **A long text is read once.** What Qwen4 and Muse have read is kept on the console's drive. After a restart, another model or
  another conversation, the same text is there again in a tenth of a second instead of a minute, with the same answer to the
  bit. An agent's next conversation starts after its instructions and tools: 0.5 instead of 55 seconds for 15,000 tokens.
  Settings has rows for how much is kept (16 GiB, or nothing) and for deleting it, `veyra ps5 forget` does the same from a
  computer. The files are not encrypted.

### Changed

- `veyra ps5 unload` waits until the memory is free, and `load` right after an answer no longer fails with "inference is active".
- Closing Veyra or changing the model saves the last text first, and the screen shows it: 1 second for 10,000 tokens.
- A short question after a long text no longer runs at the long text's speed. The long text's memory goes back to the model's
  experts at once, or after 10 seconds without a question. After a text of 101,000 tokens, which wrote 40 tokens per second, a
  short one started at 53 and went on at 77. The long text was back from the drive in 3.4 seconds.

### Fixed

- Muse read the whole conversation again after most answers: 68 seconds with 9,700 tokens before the answer counted as
  finished, and after every answer to an agent.
- `/v1/completions` with Qwen4 read everything again when an answer ended by itself.

### Removed

- The old cache of texts for Muse (`saved_texts_gib`, `saved-texts/`, `.kv` files). The folder is deleted at the first start.
  On a computer, `--kv-disk-dir` and `--kv-disk-space-mb` now mean the new one, and the options `--kv-cache-…` do nothing.

## 1.2.0 (2026-12-27)

Qwen4 and its variants go straight onto the console: no computer, no preparation.

### Added

- **Qwen4 35B A3B from the console itself.** Discover downloads a variant and takes it apart while it arrives, with the
  controller or with `veyra ps5 download`. The table of n-grams comes along once and serves every variant.
- **Any published variant.** Abliterated and fine-tuned files run as fast as the original with the same types. 94 of the 96
  files whose headers were read use only types that Veyra runs, from IQ1_S to Q6_K. [Models](docs/MODELS.md#which-variant)
  has speeds and losses of seven, measured on a PS5.
- Every file in Discover and in `veyra ps5 files` shows how fast it should write on this console, or why it cannot run.
- The screen and `veyra ps5 status` say how much of a question is read and how long the rest takes, with both engines.
- The app on the television says when a new version is out. It learns that from veyra.liamjc.dev, and only after you said yes
  to its one question. Veyra Engine and the program on a computer never look.
- The app's home page shows as a ring how much of the context is used.
- Settings, About has a button to star Veyra on GitHub, with a code for your phone.
- `veyra ps5 pack NAME` takes a Qwen4 apart that is on the console already. `veyra ps5 delete NAME` removes a model.
- Tests on every push, on Linux and Windows.
- A [form](https://github.com/ljcatherine/veyra/issues/new/choose) for results from other consoles, and
  [a table](docs/CONSOLES.md) of them.

### Changed

- Downloads use up to 32 connections: 65 MB/s instead of 3 to 10. They go on where they stopped, also after the app was closed.
  A download that 1.1 left unfinished starts again.
- The first start after an update makes all GPU programs at once, in about 35 seconds, and says so. Later starts take under a
  second for them. Before, some were made in the middle of an answer.
- More memory stays free while the model writes, so Qwen4 at 3 bits (UD-IQ3_XXS) writes 3 to 6 % slower than with 1.1.0: 51, 54
  and 65 tokens per second. The faster variants more than make up for it.
- `benchmarks/speed.py` counts the time a model thinks, also when the server hides it. It gave too high a speed for such
  models.

### Fixed

- PS5: with llama.cpp, answers stood still for up to 17 seconds, again and again, from the second or third minute on. The
  console had slowed down the log's writes, and the answer waited for them. 1.1.0 had this too. Now 63 answers in a row over
  7 minutes ran at the same speed.
- A step that finds no memory gives the experts less and goes on, instead of ending the answer.
- An answer that fails is an error for the client. It could be an empty answer.
- `veyra run` and `veyra serve` say it when there is no graphics card they can use. They ended without a word.
- A value of the wrong kind in `settings.json` or `downloads.json` no longer ends the app at the start.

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
