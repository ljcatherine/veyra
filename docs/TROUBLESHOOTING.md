# When something does not work

First look at the logs: `veyra ps5 log` and `veyra ps5 log engine`, or System > Log on the television. Without a
connection, `python veyra_ps5.py HOST log` reads them over FTP.

## Installing on the PS5

| What you see | What to do |
| --- | --- |
| "was sent, but the console has not registered it" | Your homebrew loader does not mount titles from `/data/homebrew`. ShadowMountPlus does |
| `veyra_ps5.py` cannot connect | The FTP server (port 2121) or the ELF loader (port 9021) does not run. They have to be started again after each reboot of the console. `PS5_FTP_PORT` and `PS5_PORT` name other ports |
| "Veyra cannot reach this console's storage" | Nothing opened `/data` to the title. Update ShadowMountPlus to v1.7-beta5fix1 or newer, or with OnionHEN add the title to `app_jailbreak.exact_title_ids` in `/data/OnionHEN/config.ini` |
| The television stays black | That is Veyra Engine, which has no screen. It shows a notification when the model is ready. For the screens, install `PPSA99748` |
| Neither starts, or one closes | Run only one of Veyra, Veyra Engine and NexusAI: together they need more memory than there is |

Never kill a title that is drawing: consoles have stopped answering after it. `veyra ps5 close` and `veyra_ps5.py HOST quit`
ask it to end.

## Models

| What you see | What to do |
| --- | --- |
| "needs its n-gram table" | Qwen4 needs a second folder with `ngram` in its name. A Qwen4 from Discover brings it. If its download was removed, download any Qwen4 again |
| "Veyra has to take it apart first" | The Qwen4 is there in one file. Press X on it, or `veyra ps5 pack NAME` |
| A download starts at 60 MB/s and falls to 2 | The console holds back what a title writes. Veyra writes through a small helper instead, which needs the ELF loader (port 9021). Start the loader, then Veyra again |
| A download runs at 8 MB/s | A model is loaded, and the download leaves it the console. Unload it, and the rest comes at full speed |
| A model is not in the list | It was copied while Veyra ran: `veyra ps5 rescan`, or start Veyra again. Of a model in several files, all parts have to be there |
| "too big" | It does not fit in 12.2 GiB with its context. Take fewer bits, or a smaller `longest_context` |
| "Its experts are of type …" | This quantization cannot be taken apart. [Models](MODELS.md#which-variant) lists what runs |
| "… programs for the GPU are ready" | This happens once after an installation or an update, and takes about half a minute |
| The first answer is slower than the next ones | The experts it needs come from the drive once. From the second text on most of them are in memory |

## Connecting from a computer

| What you see | What to do |
| --- | --- |
| "no server at …" | Is a model loaded, and is the address right? The console shows it under System > Connect. Both devices have to be in the same network |
| "needs its API key", "does not accept the key" | `veyra connect ADDRESS` again. The key is under System > Connect, or `python veyra_ps5.py HOST key key.txt` |
| "no control API at …" | With a screen, Veyra answers `veyra ps5` only if the empty file `/data/veyra/control.lan` exists. Create it over FTP and start Veyra again |
| "is still loading its model" | Qwen4 takes about 7 seconds, a model on llama.cpp up to a minute |
| "Claude Code needs … or more" | The model's context is too short. Raise `longest_context`, or leave `--full` away |
| "no graphics card here that the engine can use" | `veyra run` and `veyra serve` run a model on this computer. For the one on the PS5, use `veyra connect` and `veyra claude` |
| Windows warns about `veyra.exe` | The program is not signed. Compare it with `SHA256SUMS` of the release |

## It is slower than on this page

- **A long conversation writes slower.** Its memory comes from the experts. A new, short one is fast again.
- **Other quantizations have other speeds.** More bits mean that fewer experts fit in memory.
- **The numbers are for one request at a time**, with the model on the console's own drive.

[Benchmarks](BENCHMARKS.md) has the texts and settings behind every number.

## Report a problem

Open an [issue](https://github.com/ljcatherine/veyra/issues) with the version (Settings > About, or `veyra version`), the
console's firmware, the model file, and the log. System > Log can make a debug report. Read it before you post it: it lists
the models, drives and games on the console. Security problems go to **Security > Report a vulnerability** instead.
