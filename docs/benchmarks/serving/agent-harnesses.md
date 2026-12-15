# Agent harnesses on real checkpoints

Whether public agent harnesses work against `rheon serve`: each is given a task, to fix a bug, and has to make a tool call, read its
result and give a final reply, over the API it speaks. It records that requests were answered and tasks done, and no speed. The
pinned configurations are in [the harnesses' page](../../../crates/rheon-serve/docs/harnesses.md). No revision was recorded; Qwen4's
runs were served by the program that `rheon serve` replaced.

- **Harnesses:** Codex CLI 0.171.0 over Responses; Pi 0.73.1 and mini-swe-agent 2.4.6 (through LiteLLM 1.112.3) over Chat
  Completions. Codex sends function tools only with web search and subagents off. Pi's `minimal` and `medium` efforts, which Qwen4
  doesn't have, are marked unsupported; on GLM-5.3-Flash, whose efforts are `low`, `high` and `max`, Pi ran at `high`.
- **Two hosts:** the server on the routing rank, and the serving rank running `rheon run --role helper`.

| Model | Ran on | Outcome |
| ---- | ---- | ---- |
| Qwen4 | One host alone, and two hosts | All three completed the task; every request answered 200; prompts reused across turns |
| GLM-5.3-Flash, 4 bits, paletted copies, experts read from disk, a task of its own | Alone on a 48 GB Apple silicon host, and on two hosts with expert stores of 24 and 33 GiB | All three completed the task; 13 and 14 harness requests, every one answered 200; later turns went on from the earlier ones' prompts |

What two hosts do when they start, stop or fail, seen with both models unless a row says which:

| Event | What the server did |
| ---- | ---- |
| Start | Health `starting` until the serving rank answered; requests wait (Qwen4) |
| Ctrl-C | Between requests, both ranks ended (GLM-5.3-Flash). Running requests end, then the link closes and the serving rank returns (Qwen4) |
| The serving rank killed mid-reply | A whole reply answered 500 (Qwen4). A stream, already answered 200, ended with its error event and no `[DONE]`, its telemetry line 500 (GLM-5.3-Flash). Then health `stopped` (503) and the next request 500 |
| The serving rank killed between requests | Health stayed `ready` until the next request found the link gone (500) (GLM-5.3-Flash) |

Qwen4's requests, captured with an empty home folder, are fixtures of the server's tests: each harness's first request, and Codex's
and Pi's first tool result.
