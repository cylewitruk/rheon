# Agent harnesses against `rheon serve`

Pinned configurations that complete a tool call, its result and a final reply on Qwen4, alone and as the routing rank of two
hosts, with the server at `http://127.0.0.1:8000/v1` serving the id `qwen4`: `rheon serve --model DIR --id qwen4`, alone or with
`--role lead` beside `rheon run --model DIR --role helper` on the other host. The same configurations serve GLM-5.3-Flash with the
changes [below](#glm-53-flash). They were recorded with the program that `rheon serve`
replaced, whose options it keeps. Each runs with an empty home folder, so no user
skills, instructions or settings reach the prompt, and its own configuration folder:

```bash
export HOME=$(mktemp -d)
```

The server's tests replay Qwen4's captured requests ([`tests/harnesses`](../tests/harnesses)), from a task that fixes `calc.py`.

| Harness | Version | API |
| ---- | ---- | ---- |
| Codex CLI | 0.171.0 | Responses |
| Pi (`@mariozechner/pi-coding-agent`) | 0.73.1 | Chat Completions |
| mini-swe-agent, through LiteLLM 1.112.3 | 2.4.6 | Chat Completions |

## Codex CLI

`$CODEX_HOME/config.toml`. Web search and subagents are off, so every tool it sends is a function:

```toml
model = "qwen4"
model_provider = "rheon"
web_search = "disabled"

[agents]
enabled = false

[model_providers.rheon]
name = "rheon"
base_url = "http://127.0.0.1:8000/v1"
wire_api = "responses"
```

```bash
CODEX_HOME=codex-home codex exec --skip-git-repo-check -s workspace-write "TASK" < /dev/null
```

## Pi

`$PI_CODING_AGENT_DIR/models.json`. Qwen4's reasoning efforts are `off`, `low`, `high` and `xhigh`, so Pi's `minimal` and `medium`
are marked unsupported:

```json
{"providers": {"rheon": {"baseUrl": "http://127.0.0.1:8000/v1", "api": "openai-completions", "apiKey": "none",
  "models": [{"id": "qwen4", "reasoning": true, "contextWindow": 262144, "maxTokens": 8192,
    "thinkingLevelMap": {"minimal": null, "medium": null}}]}}}
```

```bash
PI_CODING_AGENT_DIR=pi-home pi --provider rheon --model qwen4 --thinking high -p "TASK" < /dev/null
```

## mini-swe-agent

```bash
MSWEA_GLOBAL_CONFIG_DIR=mini-home MSWEA_CONFIGURED=true mini -m openai/qwen4 -y -l 0 -c mini.yaml \
  -c model.model_kwargs.api_base=http://127.0.0.1:8000/v1 -c model.model_kwargs.api_key=none \
  -c model.cost_tracking=ignore_errors -c agent.confirm_exit=false -t "TASK" < /dev/null
```

## GLM-5.3-Flash

Recorded with `rheon serve` itself and a task that fixes a mean in `stats.py`, with `glm5` for `qwen4` in each harness (Codex's
`model`, Pi's `--model` and entry, mini's `-m openai/glm5`). Two hosts, with the settings the runs gave in files, and each rank's
link set up as for any two-host run (its rank, devices and coordinator):

```bash
rheon serve --role lead --model RANK_FOLDER --id glm5 --set store.gib=24 --set store.whole_records=false
rheon run --role helper --model MODEL_FOLDER --set store.gib=33 --set store.whole_records=false --set 'store.sources=["COPY_1", "COPY_2"]'
```

Each folder is a paletted copy (`rheon migrate`), the routing rank's of its own experts. Alone, the serving rank's settings serve
with `rheon serve`. The first prompt, with experts read from disk, took minutes, so the harnesses waited longer:

- **Codex CLI:** `stream_idle_timeout_ms = 3600000` under `[model_providers.rheon]`.
- **Pi:** GLM-5.3-Flash always thinks, at `low`, `high` or `max`, and ran at `high`. Its entry: `{"id": "glm5", "reasoning": true,
  "contextWindow": 1048576, "maxTokens": 8192, "thinkingLevelMap": {"minimal": null, "medium": null, "xhigh": null}}`. `off` is
  left selectable, as recorded, though GLM-5's format refuses thinking turned off.
- **mini-swe-agent:** `-c model.model_kwargs.timeout=3600`.
