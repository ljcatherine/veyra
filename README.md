<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/wordmark-on-dark.svg">
  <img src="assets/brand/wordmark-on-light.svg" alt="Veyra" width="380">
</picture>

**Intelligence without overhead.**

A standalone AI engine that runs large language models on hardware you own, with a server for the APIs your tools speak.

[Setup guide](https://veyra.liamjc.dev/setup) · [Claude Code](#claude-code) · [PS5](ps5/README.md) · [Models](docs/MODELS.md) · [API](docs/API.md) · [Benchmarks](docs/BENCHMARKS.md) · [Changelog](CHANGELOG.md) · [Website](https://veyra.liamjc.dev)

</div>

![Veyra's home screen on a PS5, drawn with sample data](docs/images/home.png)

<sub>The PS5 app. The picture shows sample data, not a measurement.</sub>

## What it does

- **Runs models larger than memory.** Of a mixture-of-experts model, the experts in use stay in memory and the others are
  read from the drive when needed. Qwen4-35B-A3B at 3 bits and more, 16.3 GiB, runs on a PS5 with 12 GiB.
- **Fetches and prepares models itself.** Discover on the television lists the original Qwen4 and its variants, abliterated and
  fine-tuned ones too, with the speed to expect. The console takes a file apart while it arrives.
- **Is fast there.** 51 to 65 tokens per second at 3 bits and 88 to 121 at 2, through the API in the app.
  [How that was measured](docs/BENCHMARKS.md).
- **Holds long texts.** Up to 524,288 tokens of context with Qwen4 and Muse. The memory for it grows with the text; long
  ones write slower. Qwen4 read 522,246 tokens on the PS5 in 72 minutes, found a fact hidden in them, and answered the next
  question after 2 seconds.
- **Speaks what your tools speak.** OpenAI chat, completions and responses, and Anthropic messages.
- **Drafts ahead without changing the text.** A guessed token stays only if it is the one the model picks itself.

## What works where

| | State |
| --- | --- |
| PS5 app: engine, server, screen, chat, model library | Works, tested on [firmware 14.40](docs/CONSOLES.md) |
| Veyra Engine on the PS5: the same without a screen, worked from a computer | Works, tested on firmware 14.40 |
| `veyra` on Windows and Linux as a client: `connect`, `status`, `claude`, `ps5` | Works |
| Engine on Linux, processor | Works; the reference for correct results |
| Engine on Linux with a Vulkan card | Builds; not tested on a card by us. Quarkstar's authors use theirs on a BC-250 |
| Engine on Windows with a Vulkan card | Loads a model on an RTX 3070; not tested further |
| Qwen4 35B A3B and its variants | Main target; [seven files from five makers](docs/MODELS.md#which-variant) were run |
| Muse Glimmer 1.5 30B with its drafter | On the PS5 with Veyra's engine, room for 512k of context; the longest real text so far had 29,000 tokens |
| Qwen3.6, Inkling | Inherited from Quarkstar, tested less |
| Any other GGUF | On the PS5, through llama.cpp |

Downloads for the PS5, Windows and Linux are in the [releases](https://github.com/ljcatherine/veyra/releases). The PS5 download
holds both titles, with and without a screen.

## Start

**On a computer**, with a download, or built from source (Linux, or WSL for the Windows program):

```bash
make                        # or: make windows
build/linux/veyra doctor    # what this computer can run, and what is missing
build/linux/veyra run MODEL.gguf
build/linux/veyra serve MODEL.gguf --ctx 32768
```

The server listens on `http://127.0.0.1:8081`. To let other computers in, give it a key: `--host 0.0.0.0 --api-key-file FILE`.

```bash
curl http://127.0.0.1:8081/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"any","messages":[{"role":"user","content":"Hello"}]}'
```

**On a PS5** that already runs homebrew: the [setup guide](https://veyra.liamjc.dev/setup), or [ps5/README.md](ps5/README.md).

`veyra help` lists the commands, `veyra help COMMAND` their options. Settings can live in a file:
[docs/veyra.conf.example](docs/veyra.conf.example).

## Claude Code

Claude Code can use the model on your PS5, or on this computer:

```bash
veyra connect 192.168.1.20:8081     # once; asks for the key in the app, under System > Connect
veyra claude                        # Claude Code on that model
veyra claude -- -p "Fix the failing test"
```

Your normal Claude Code keeps its login and settings; only this one process uses Veyra. By default it gets a short set of
tools and instructions, since a local model reads long prompts slowly; `--full` gives it all of them. A 35B model at 3 bits
is not Claude: give it small, clear tasks.

**It works without asking.** `veyra claude` starts Claude Code with `--dangerously-skip-permissions`: it changes files and runs
commands on its own. Start it in a folder whose contents you can restore, or use `veyra claude --ask`.

When the model's context is 80 % full, Claude Code sums the conversation up and goes on with the summary. Below about 100,000
tokens of context it does so earlier.

[DeepSeek Harness](integrations/deepseek-harness/README.md) has a helper too.

## Security in short

The server answers this computer only, until you give it a key. Traffic is plain HTTP: keep it in your home network or a
VPN, and never forward its ports to the internet. More in [SECURITY.md](SECURITY.md).

## Documents

[Models](docs/MODELS.md) · [Commands](docs/COMMANDS.md) · [API](docs/API.md) · [When something does not work](docs/TROUBLESHOOTING.md) ·
[Benchmarks](docs/BENCHMARKS.md) · [Architecture](docs/ARCHITECTURE.md) · [Development](docs/DEVELOPMENT.md) ·
[Roadmap](docs/ROADMAP.md) · [State, decisions and what is open](docs/ENGINE.md) · [Coming from NexusAI](docs/MIGRATION.md) ·
[Consoles it ran on](docs/CONSOLES.md) · [Third-party work](THIRD_PARTY.md) · [For agents](AGENTS.md)

## Origins and licence

Veyra is made by [ljcatherine](https://github.com/ljcatherine). It began as NexusAI, an app built on [PS5LM Plus](https://github.com/abhi245y/PS5LM-Plus) by abhi245y, itself from
[PS5LM](https://github.com/cobanov/PS5LM) by Mert Cobanov. Its engine started from
[Quarkstar](https://github.com/Ninnix/q36). It is developed on its own now, with thanks to them and to everyone in
[THIRD_PARTY.md](THIRD_PARTY.md).

GNU General Public License, version 3 or later: [LICENSE](LICENSE). Models are not included and have their own licences.
