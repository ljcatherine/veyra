# How Veyra is built

```
 veyra (command line)      Claude Code, other API clients      the PS5 app's screen
        |                              |                               |
        |                              v                               |
        |               HTTP server, engine/src/q36_server.c  <--------+
        |                 OpenAI, Responses, Anthropic                 |
        v                              |                               v
  engine/src/q36.c  <------------------+               llama.cpp, for GGUF files
  a fixed plan per model family                        Veyra's engine does not run
        |                                                      (PS5 only)
        +--> q36_vulkan.c + vulkan/*.comp     the graphics card
        +--> vy_experts*                      experts from the drive
        +--> vy_table                         n-gram table from the drive
        +--> the CPU backend                  the reference for correctness
```

## Engine (`engine/`)

C99, and Vulkan compute shaders. There is no general graph: each model family has its own code that records its layers
straight into command buffers. That leaves room to fuse steps and to run independent work side by side.

- `q36*` files come from Quarkstar and keep its names, so its later fixes can still be taken over. `vy_*` files are ours.
- `vy_port.*` hides what the PS5, Linux and Windows do differently: memory, files, threads. `vy_vk.*` loads Vulkan while
  running, so one program works with and without a driver. `engine/windows/` has the rest for Windows.
- **Experts on the drive** (`vy_experts*`). Of a mixture-of-experts model, a token uses only 8 of 256 experts per layer.
  A pack stores each expert in one piece. The GPU asks for the experts it chose; a reader thread fetches the missing ones
  over those used least, while the GPU does work that does not depend on them. The budget is what is really free after
  the caches, minus what the buffers add up to.
- **Drafts.** The model's own draft layer proposes tokens and the model checks several at once. A draft stays only if it
  is what the model draws itself, so the text is the same as without drafts, also with a temperature.
- **Attention cache** in q8_0 (keys) and q4_0 (values). No loss was measurable against f16.

Supported by the engine: Qwen4, Qwen3.6, Muse and Inkling files in the formats of the original project. Veyra's own work
and tests are on Qwen4-35B-A3B; the other families were inherited and are checked less.

## Server

`veyrad`, or `veyra serve`. One worker generates; other requests wait.

| Path | What it is |
| --- | --- |
| `GET /health` | loaded, busy, context, speed. The only path that needs no key |
| `GET /v1/models` | the loaded model |
| `POST /v1/chat/completions`, `/v1/completions` | OpenAI |
| `POST /v1/responses` | OpenAI Responses |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Anthropic; what Claude Code uses |

It listens on 127.0.0.1:8081. Another address needs a key, or an explicit `--no-api-key`.

## Command line (`cli/`)

One program; it takes the name `veyrad` for the server. Settings come from `veyra.conf`, then the environment, then the
command line. `veyra claude` starts Claude Code with variables set for that one process, and by default with its own
settings folder and a short tool list, because a local model reads a long prompt slowly. It passes
`--dangerously-skip-permissions` unless told `--ask`.

## PS5 app (`ps5/app/`)

One process: the main thread draws, reads the controller and plays sounds; a server thread runs Veyra's engine or
llama.cpp; slow preparation (scanning models) happens beside the startup animation. The engine is linked as one object
that shows three names, so it cannot collide with llama.cpp.

| File | Work |
| --- | --- |
| `main.cpp` | startup, choosing and starting an engine, requests from the network |
| `model_plan.cpp` | reads GGUF headers and decides what fits, with which context |
| `screen/` | five sections with their pages, theme, startup animation |
| `stats.cpp` | live numbers. Only measured values are shown; a missing one is a dash |
| `control.cpp`, `manage.cpp` | the control API: the server and its token, and what it does |

**Loading another model restarts the app**, the only sure way to give graphics memory back.

**Veyra Engine** (PPSA99749) is the same program without a screen. It finds the file `engine-only` in its title and opens
no OpenGL, controller or sound; servers, planner, model switch and downloads are the same code. The control API is then
the only way to work it. At its start it loads the default model, else the last one, else the largest that fits, packs first.

### Control API, port 8082

Bearer token: the server's key, or the token whose hash is in `control.token`. It answers only the console itself unless
`control.lan` exists; in Veyra Engine it always answers other computers too. It cannot name paths or run commands, and
writes only models from Hugging Face into the models folder and the settings listed here. Values go into the address, never
into a body.

| Request | Result |
| --- | --- |
| `GET /v1/control/status` | state, model, context, speeds, memory |
| `GET /v1/control/models` | installed models: id, name, size, architecture, whether each fits |
| `POST /v1/control/models/{id}/load`, `/v1/control/models/unload` | 202, and the app restarts |
| `POST /v1/control/models/rescan` | looks for models again |
| `GET /v1/control/logs/app`, `/logs/llama`, with `?after=` | new log lines since a cursor |
| `GET /v1/control/settings`, `POST` with `?NAME=VALUE&…` | `longest_context`, `kv_type`, `drafts`, `tools`, `scratch_limit_gib`, `auto_load`, `default_model` (an id). All or nothing; for the next load |
| `GET /v1/control/market?search=WORDS`, `?repo=OWNER/NAME` | repositories, or the GGUF files of one |
| `GET /v1/control/downloads`, `POST` with `?repo=…&file=…` | the queue, or one more in it. Only a file that the repository lists |
| `POST /v1/control/downloads/{number}/pause`, `/resume`, `/remove` | 202 |
| `POST /v1/control/quit` | 202, and Veyra ends |

`veyra ps5` on a computer uses these.

`/v1/nexus/…` still answers as another name for `/v1/control/…`.

## File formats

A pack's first bytes are `NXEXPRT1`, from an earlier name of the project. They stay: packs on consoles use them.

## Not there yet

See [ENGINE.md](ENGINE.md#open). In short: more than one generation at a time on the PS5, a checked Windows engine,
packs for families other than Qwen4.
