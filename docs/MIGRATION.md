# From NexusAI to Veyra

Veyra began as NexusAI, and its git history includes NexusAI's. It is now a project of its own: nothing in it needs a
Nexus gateway, app or account, and NexusAI's repository is unchanged.

## On the console

The two install side by side; Veyra has its own title ID (PPSA99748) and its own folder.

| NexusAI | Veyra |
| --- | --- |
| `/data/PS5LM` | `/data/veyra`. On its first start Veyra takes over `settings.json`; it changes nothing in the old folder |
| `/data/PS5LM/models` | Still listed. New downloads go to `/data/veyra/models` |
| `nexus-control.token`, `nexus-control.lan` | `control.token`, `control.lan`, same contents. Copy them if you use them |
| Conversations | Not taken over |

Run one of them at a time: they use the same ports and all of the memory. To go back, quit Veyra and start NexusAI.

## For clients

| Before | Now |
| --- | --- |
| `:8081`, no key | **A Veyra pack needs the key** from System > Connect in the app, as a bearer token or `x-api-key`. Other GGUF files (llama.cpp) answer without one, as before |
| `:8082/v1/nexus/…` | `:8082/v1/control/…`. The old paths still work |
| Control API needs a token file | The server's key works too; `control.token` still does |
| `NEXUSAI_API_KEY`, `NEXUSAI_*` | `VEYRA_API_KEY`, `VEYRA_*` |
| `scripts/nexusai-dsh.py`, `~/.dsh/nexusai.patch.yml`, route `nexusai` | `integrations/deepseek-harness/veyra-dsh.py`, `~/.dsh/veyra.patch.yml`, route `veyra` |

## For builders

| Before | Now |
| --- | --- |
| `prepare-build.sh`: clone PS5LM Plus, apply patches | The sources are in `ps5/app`. Only llama.cpp still gets patches, at build time |
| `tools/ps5-build/` | `ps5/toolchain/` |
| `NEXUS_PS5_CONTROL_PIN_HEADER`, `NEXUS_CONTROL_PROVISIONING_DIGEST` | `VEYRA_CONTROL_PIN`, `VEYRA_CONTROL_PROVISIONING_DIGEST` |
| `NX_*` engine variables | `VEYRA_*` |

Removed, because they served NexusAI's installation: the test-title generator and verifier, the security preflight and
service provenance checks, the tool that repaired the token file's owner, the Nexus artwork.
