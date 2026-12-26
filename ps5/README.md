# Veyra on a PS5

| Folder | What it holds |
| --- | --- |
| `app/` | The app: screen, chat, model library, servers, control API. `app/build.sh` makes the title |
| `toolchain/` | Everything the app is built with, at pinned versions. `local.sh` needs no root and no Docker, `run.sh` uses Docker |
| `driver/` | Our change to the Vulkan driver, and how to build it (optional; the app takes it if it is there) |
| `lab/` | A title without a screen that runs engine jobs sent over FTP. For measuring |
| `reference/` | llama.cpp as a job of the lab, to compare the two engines on one console |
| `tools/` | Deploy, start, stop, press buttons, take screenshots, read logs, from a computer |

You need a console that already runs homebrew, with an FTP server (port 2121) and an ELF loader (port 9021). Veyra has no
exploits, keys or instructions for that. It was tested on firmware 14.40 only.

## Build

On Linux or in WSL, about 30 GB of free disk:

```bash
bash ps5/toolchain/local.sh       # all of it; the first run also compiles Mesa, OpenGL and llama.cpp
bash ps5/app/build.sh             # afterwards, only the app and the engine
```

Both use `VEYRA_WORK` (default `~/veyra-ps5build/work`) for everything they download. `local.sh` leaves the titles in
`build/title/` and their launchers in `build/`; `app/build.sh` leaves them in `build/app-ps5/`.

## Install and start

With the release `veyra-VERSION-ps5.zip`, unpack it and run this in its folder (needs Python 3):

```bash
python veyra_ps5.py 192.168.1.20 cycle title/PPSA99748
```

The console's homebrew loader has to mount titles from `/data/homebrew`. With a build of your own:

```bash
python ps5/tools/veyra_ps5.py 192.168.1.20 cycle build/app-ps5/title/PPSA99748
```

`cycle` ends a running Veyra, uploads the title to `/data/homebrew`, reads every byte back to compare it, and starts it.
The tool's own help lists the rest. Never kill a title that is drawing: consoles have stopped answering after it. `quit` asks.

## Two versions

| | Veyra, `PPSA99748` | Veyra Engine, `PPSA99749` |
| --- | --- | --- |
| On the television | home, chat, models, settings | black, and a notification when the model is ready |
| Worked with | the controller, or a computer | a computer only |
| Servers, models, Claude Code | the same | the same |
| Speed, Qwen4 35B IQ3_XXS | 52.9 to 69.0 tokens/s | 54.3 to 71.1 tokens/s, about 3 % more |

Both use `/data/veyra`, so they share models, key and settings. Run one at a time. Veyra Engine starts with the default
model, else the last one used, else the largest that fits. From a computer:

```bash
python veyra_ps5.py 192.168.1.20 cycle title/PPSA99749   # install and start it
python veyra_ps5.py 192.168.1.20 key key.txt             # there is no screen to read the key from
veyra connect 192.168.1.20 --key-file key.txt
veyra claude
veyra ps5 models                                         # veyra ps5 --help: load, download, settings, log, close
```

## Models

Copy them to `/data/veyra/models`, or to `veyra/models` on a USB drive.

- **A Veyra pack** runs on Veyra's engine. It is a folder with `model.gguf` and the experts in pieces, made once on a
  computer: `veyra job pack -m MODEL.gguf -o NAME`. Experts that do not fit in memory are read from the drive while the
  model works. This is for Qwen4 mixture-of-experts files.
- **Any other GGUF** runs on llama.cpp, if it fits in memory. The library says which do.
- **Muse Glimmer 1.5 30B** can run on Veyra's engine, with a context of up to 512k: `"muse_on_veyra": true` in
  `settings.json`. Not yet tested on the console, so it is off. Put its drafter in the same folder, with `dflash`, `draft`
  or `assistant` in the name.

## Files on the console

Everything is in `/data/veyra`:

| Path | What it is |
| --- | --- |
| `models/`, `conversations/`, `settings.json` | what the names say |
| `saved-texts/` | texts Veyra's engine has read, with Muse and `muse_on_veyra` only: at most `saved_texts_gib` in `settings.json` (16; 0 for none), and a quarter of the free drive |
| `api-key` | the server's key, made at the first start, shown under System > Connect |
| `app.log`, `engine.log` | what happened since the last start |
| `control.lan` | if this empty file exists, Veyra's control API answers other computers. Veyra Engine's always does |
| `last-model.txt` | the last model that was loaded |
| `control.token` | optional: `sha256:` and the hash of a separate token for the control API |
| `app-args.txt` | optional: one engine argument per line, instead of the planner's choice |

## Checks

```bash
bash ps5/app/tests/run.sh         # planner, chat, control API and the JSON fix, on the computer
bash ps5/app/preview.sh           # every screen as a picture, with sample data
```

A pass says nothing about the console. Whatever changes the screen, memory or the engine is tested there.

## Lab

`make ps5-lab` builds it, `python ps5/lab/lab.py HOST run JOB …` sends a job and prints the log. It uses the same
`/data/veyra`. Run either the lab or the app, not both: together they need more memory than there is.
