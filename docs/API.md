# API

Veyra answers on your own network and speaks the APIs of OpenAI and Anthropic. Programs made for those work with it when you
give them another address and key.

| | Address |
| --- | --- |
| A PS5 | `http://192.168.1.20:8081`, with the console's address |
| This computer, `veyra serve` | `http://127.0.0.1:8081` |

**The key.** Veyra on a PS5 makes one at its first start and shows it under System > Connect. Send it as
`Authorization: Bearer KEY` or `x-api-key: KEY`. Only `/health` answers without it. Models that run on llama.cpp answer
everyone in the network, also without a key.

**The traffic is plain HTTP.** Keep it in your home network or a VPN, and never forward port 8081 or 8082 to the internet.

## Try it

```bash
curl http://192.168.1.20:8081/v1/chat/completions \
  -H "Authorization: Bearer $VEYRA_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "any", "messages": [{"role": "user", "content": "Hello"}]}'
```

With OpenAI's library for Python:

```python
from openai import OpenAI

client = OpenAI(base_url="http://192.168.1.20:8081/v1", api_key="KEY")
answer = client.chat.completions.create(model="any", messages=[{"role": "user", "content": "Hello"}])
print(answer.choices[0].message.content)
```

With Anthropic's:

```python
from anthropic import Anthropic

client = Anthropic(base_url="http://192.168.1.20:8081", api_key="KEY")
answer = client.messages.create(model="any", max_tokens=500, messages=[{"role": "user", "content": "Hello"}])
print(answer.content[-1].text)
```

`model` can be any text: the server uses the model that is loaded.

## Paths

| Path | What it is |
| --- | --- |
| `GET /health` | loaded, busy, context, speed. Needs no key |
| `GET /v1/models` | the loaded model |
| `POST /v1/chat/completions`, `/v1/completions` | OpenAI |
| `POST /v1/responses` | OpenAI Responses |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Anthropic; what Claude Code uses |

Streaming, tools and system prompts work as in the original APIs. One request is answered at a time, and others wait.

**Thinking** is on by default. `"reasoning_effort": "none"` turns it off, as does
`"chat_template_kwargs": {"enable_thinking": false}`. Qwen4 also takes `low`, `high` and `xhigh`.

**The same beginning costs nothing twice.** When a request starts with the text of the last one, only what is new is read.
Clients that send the whole conversation each time get this without doing anything.

## Errors

| Status | Meaning |
| --- | --- |
| 400, `context_length_exceeded` | the text is longer than the context. The answer says how long both are |
| 401 | the key is missing or wrong |
| 500 | the engine could not finish the answer; a stream ends with an `error` event. If memory runs short, it reads the text again with more room first, and only then gives up |
| 503 | the model is still loading |

## Control API

Port 8082 on a PS5: models, downloads, settings and logs. `veyra ps5` uses it.

Send the server's key as a bearer token, or the token whose hash is in `control.token`. It answers only the console itself
unless `/data/veyra/control.lan` exists; Veyra Engine always answers other computers too. It cannot name paths or run
commands, and writes only models from Hugging Face into the models folder and the settings listed here. Values go into the
address, never into a body.

| Request | Result |
| --- | --- |
| `GET /v1/control/status` | state, model, context, speeds, memory, `kept_texts_gib` on the drive. `reading_tokens` of `reading_total` and `reading_seconds_left` while a question is read, `kernels_made` of `kernels_total` during a first start |
| `GET /v1/control/models` | installed models: id, name, size, architecture, whether each fits, `tokens_per_second` to expect |
| `POST /v1/control/models/{id}/load`, `/v1/control/models/unload` | 202, and Veyra restarts |
| `POST /v1/control/models/{id}/pack`, `/delete` | 202. Takes a Qwen4 in one file apart, or deletes a model in Veyra's folder |
| `POST /v1/control/models/rescan` | looks for models again |
| `GET /v1/control/logs/app`, `/logs/llama`, with `?after=` | new log lines since a cursor |
| `GET /v1/control/settings`, `POST` with `?NAME=VALUE&…` | `longest_context`, `kv_type`, `drafts`, `tools`, `scratch_limit_gib`, `kept_texts_gib`, `auto_load`, `default_model` (an id). All or nothing; for the next load |
| `POST /v1/control/texts/delete` | 202. Deletes what models have read and the drive has kept. Conversations stay |
| `GET /v1/control/market?search=WORDS`, `?repo=OWNER/NAME` | repositories, or the GGUF files of one. A Qwen4's have `tokens_per_second`, or a `note` that says why not. That takes up to 45 seconds |
| `GET /v1/control/downloads`, `POST` with `?repo=…&file=…` | the queue, or one more in it. Only a file that the repository lists |
| `POST /v1/control/downloads/{number}/pause`, `/resume`, `/remove` | 202 |
| `POST /v1/control/quit` | 202, and Veyra ends |

`/v1/nexus/…` still answers as another name for `/v1/control/…`.
