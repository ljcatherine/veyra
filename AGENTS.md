# For agents working in this repository

Veyra is an AI inference engine (C, Vulkan), its command line, and a PS5 app (C++). It is a product of its own; do not
add anything that depends on Nexus.

Read first: [docs/ENGINE.md](docs/ENGINE.md) for the state, decisions and what is open; then
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

- Test with `make test` and `bash ps5/app/tests/run.sh`. Linux or WSL.
- Models run on the PS5, not on the development computer, unless the user asks otherwise.
- Correct before fast. Same bits, or a measured loss. Speed counts only when measured on the console.
- Ask a title to quit; never kill it. Never map a model file there. Touch no title but PPSA99748 (app),
  PPSA99749 (the app without a screen) and the lab's.
- `/data/veyra/api-key` is a secret: never print, log or commit it. Neither real addresses, models or build output.
- `q36_*` names stay (upstream), ours are `vy_*` and `VEYRA_*`. Keep licence notices; new files are GPL-3.0-or-later.
- The repository is public. Releases, websites and another licence are the owner's decision.
- In documents: plain words, only what was measured, and say what is untested. Update ENGINE.md and CHANGELOG.md with
  the change they describe.
