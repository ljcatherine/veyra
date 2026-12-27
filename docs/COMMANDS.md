# Commands

`veyra` is one program for Windows and Linux. Most people use it as the client of a PS5; it also contains the engine.
`veyra help COMMAND` prints every option of a command.

| Command | What it does |
| --- | --- |
| [`veyra connect`](#connect) | remembers a server and its key |
| [`veyra claude`](#claude) | starts Claude Code on that server's model |
| [`veyra ps5`](#ps5) | loads models, downloads them, changes settings and reads logs on a PS5 |
| `veyra status` | asks the server how it is doing |
| [`veyra run`, `veyra serve`](#run-and-serve) | runs a model on this computer |
| `veyra models`, `veyra doctor` | lists the models here; says what this computer can run |
| `veyra bench`, [`veyra job`](#job) | measures; prepares models |
| `veyra version` | the version |

## Install

Unpack the download and put the folder where it can stay. To type `veyra` in any folder, add that folder to `PATH`:

```powershell
# Windows, in PowerShell, in the unpacked folder
[Environment]::SetEnvironmentVariable("Path", [Environment]::GetEnvironmentVariable("Path", "User") + ";$PWD", "User")
```

```bash
# Linux, in the unpacked folder
mkdir -p ~/.local/bin && ln -s "$PWD/veyra" ~/.local/bin/veyra
```

Open a new terminal afterwards. Windows may warn that it does not know the program, because it is not signed. The release
has a file `SHA256SUMS` to compare the download with.

## connect

```bash
veyra connect 192.168.1.20                      # asks for the key
veyra connect 192.168.1.20 --key-file key.txt   # takes it from a file
```

Veyra on a PS5 shows its key under System > Connect. Veyra Engine has no screen: get the key with
`python veyra_ps5.py 192.168.1.20 key key.txt`. The key goes to a file that only you can read.

## claude

```bash
veyra claude                          # Claude Code on the model you are connected to
veyra claude --ask                    # it asks before it changes files or runs commands
veyra claude -- -p "Fix the test"     # what follows -- goes to Claude Code
```

| Option | Meaning |
| --- | --- |
| `--ask` | Claude Code asks first. **Without it, it does not:** Veyra passes `--dangerously-skip-permissions`, so start it in a folder you can restore |
| `--full` | all of Claude Code's tools and its long instructions, about 25,000 tokens before your first word. Needs 48,000 tokens of context, otherwise 16,000 are enough |
| `--own-settings` | your own `~/.claude`, with its plugins and memories, instead of a separate folder |
| `--url`, `--key-file` | another server than the one `veyra connect` remembers |
| `--show` | prints the environment and the command, and starts nothing |

Only this one process uses Veyra. Your normal Claude Code keeps its login and settings.

## ps5

Works Veyra on the console from a computer. Veyra Engine always answers. Veyra with a screen answers only if the empty file
`/data/veyra/control.lan` exists.

| Command | What it does |
| --- | --- |
| `veyra ps5 status` | model, speed, free memory; how much of a long question is read and how long the rest takes |
| `veyra ps5 models` | the models there, `*` for the loaded one, and the speed to expect of a Qwen4 |
| `veyra ps5 load NAME` | loads another model; a part of its name is enough |
| `veyra ps5 unload` | loads none, and says when the memory is free |
| `veyra ps5 rescan` | looks for models again |
| `veyra ps5 search WORDS` | finds GGUF models on Hugging Face |
| `veyra ps5 files OWNER/NAME` | what a repository has. Of a Qwen4 it reads every header, up to 20 seconds, and says how fast each file should write |
| `veyra ps5 download OWNER/NAME FILE` | fetches one onto the console. A Qwen4 is taken apart as it arrives, and the first one brings its table of n-grams |
| `veyra ps5 pack NAME` | takes a Qwen4 apart that is on the console in one file. The file stays |
| `veyra ps5 delete NAME` | deletes a model there, after a question (`--yes` skips it). Only models in Veyra's own folder |
| `veyra ps5 downloads` | the queue. With `pause`, `resume` or `remove` and a number, changes it |
| `veyra ps5 settings` | shows the settings. With `NAME=VALUE`, changes them for the next load |
| `veyra ps5 forget` | deletes what models have read and the console has kept on its drive. Conversations stay |
| `veyra ps5 log`, `log engine` | the last lines of a log |
| `veyra ps5 close` | ends Veyra on the console |

The settings are `longest_context`, `kv_type` (`auto`, `f16`, `q8_0`, `q4_0`), `drafts`, `tools`, `scratch_limit_gib`,
`kept_texts_gib` (0 for none), `auto_load` and `default_model`.

## run and serve

```bash
veyra doctor                                    # what this computer can run, and what is missing
veyra run Qwen4-35B-A3B                         # a chat in the terminal; a part of the name is enough
veyra run Qwen4-35B-A3B -p "Why is the sky blue?"
veyra serve Qwen4-35B-A3B --ctx 32768           # the server, on http://127.0.0.1:8081
```

To let other computers in, the server needs a key: `--host 0.0.0.0 --api-key-file FILE`. [API](API.md) says how to talk to it.

The engine is made for the PS5. On Linux the processor works and is slow; graphics cards of a PC are early work.

## job

```bash
veyra job pack -m MODEL.gguf -table ENGRAM.gguf_file -o NAME   # a Qwen4 file for the PS5: see Models
veyra job bench -m MODEL.gguf -p TEXT.txt                      # exact token counts, for comparing builds
```

The console does the first one itself; [Models](MODELS.md#by-hand-with-a-computer) says when a computer helps.

## Settings on a computer

`veyra help` prints the file it reads: `%APPDATA%\Veyra\veyra.conf` on Windows, `~/.config/veyra/veyra.conf` on Linux.
[veyra.conf.example](veyra.conf.example) shows what can be in it. The environment wins over the file, and the command line
over both.

| Variable | Meaning |
| --- | --- |
| `VEYRA_URL`, `VEYRA_API_KEY` | the server to talk to, and its key |
| `VEYRA_CONFIG` | another settings file |
| `VEYRA_MODELS` | other folders with models |
| `VEYRA_HOME` | another folder for Veyra's own files |

## veyra_ps5.py

Part of the PS5 download, for what needs FTP or the ELF loader. It needs Python 3 and nothing else.

| Command | What it does |
| --- | --- |
| `python veyra_ps5.py HOST cycle title/PPSA99748` | ends a running Veyra, uploads this version, compares every byte, starts it |
| `… copy PATH …` | copies models to `/data/veyra/models` |
| `… key FILE` | saves the console's key in a file |
| `… quit` | asks Veyra to end |
| `… log`, `log engine.log` | the whole log |
| `… screenshot FILE`, `press BUTTON …` | for tests: a picture of the screen, buttons |

`HOST` is the console's address. The variable `PS5_HOST` can hold it instead.
