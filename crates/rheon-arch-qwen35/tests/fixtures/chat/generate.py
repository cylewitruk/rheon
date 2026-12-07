# /// script
# requires-python = ">=3.12"
# dependencies = ["transformers==5.26.0", "tokenizers==0.23.3", "jinja2==3.1.6", "huggingface_hub==2.6.0"]
# ///
"""Qwen3.5's chat template and reply parsing, by transformers: `apply_chat_template` and the serving fallback for `qwen3_5`.

    uv run generate.py

Reads the checkpoint at the revision below from the Hugging Face cache (offline). Writes, beside this file:

- `chat_template.jinja` and `special_tokens.json`: the checkpoint's template and the special tokens transformers passes to it, so
  rendering can be tested without the checkpoint.
- `chat.json`: `cases`, each conversation of `rheon-chat`'s `conversations.json` rendered with a generation prompt and the case's
  settings (tool-call arguments sent as JSON strings decoded first, as rheon does), as text and ids, or the template's error; `replies`, replies as the model writes them after a prompt, their ids, and
  what transformers' parser reads from them, given that prompt.
"""

import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer
from transformers.cli.serving.utils import get_response_template

REPO, REVISION = "Qwen/Qwen3.5-35B-A3B", "2508b2437e382c605eb0fc52b83f5545960f6b4a"
HERE = Path(__file__).parent
CONVERSATIONS = HERE.parents[3] / "rheon-chat" / "tests" / "fixtures" / "conversations.json"

# (name, settings of the prompt, text after it)
REPLIES = [
    ("answer", {}, "Simple.\n</think>\n\nThe answer is 4.<|im_end|>"),
    ("thinking_off", {"enable_thinking": False}, "Hi!<|im_end|>"),
    ("call", {}, "Need weather.\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
     "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>"),
    ("two_calls_and_text", {}, "x\n</think>\n\nBefore.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n"
     "</function>\n</tool_call>\nBetween.\n<tool_call>\n<function=search.web-v2>\n<parameter=query>\n{\"a\": [1, 2]}\n"
     "</parameter>\n</function>\n</tool_call><|im_end|>"),
    ("typed_arguments", {}, "t\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=detailed>\nTrue\n</parameter>\n"
     "<parameter=days>\n1\n</parameter>\n<parameter=precision>\n0.5\n</parameter>\n</function>\n</tool_call><|im_end|>"),
    ("unfinished_reasoning", {}, "Still thinking about"),
]


def with_decoded_arguments(messages: list[dict]) -> list[dict]:
    """Tool-call arguments sent as JSON strings, decoded, as rheon does for templates that expect mappings."""
    out = []
    for message in messages:
        calls = message.get("tool_calls")
        if calls:
            message = {**message, "tool_calls": [
                {**call, "function": {**call["function"], "arguments": json.loads(call["function"]["arguments"])}}
                if isinstance(call["function"].get("arguments"), str) else call
                for call in calls
            ]}
        out.append(message)
    return out


def main() -> None:
    path = snapshot_download(REPO, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(path)
    config = AutoConfig.from_pretrained(path)
    conversations = json.loads(CONVERSATIONS.read_text())
    template = Path(path, "chat_template.jinja").read_text()
    (HERE / "chat_template.jinja").write_text(template)
    (HERE / "special_tokens.json").write_text(json.dumps(tokenizer.special_tokens_map, ensure_ascii=False, indent=1) + "\n")

    cases = {}
    for case in conversations["cases"]:
        tools = conversations["tools"].get(case.get("tools")) if case.get("tools") else None
        settings = case.get("settings", {})
        messages = with_decoded_arguments(case["messages"])
        try:
            text = tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False, **settings)
        except Exception as error:  # the template's raise_exception
            cases[case["name"]] = {"error": str(error)}
            continue
        ids = tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=True, return_dict=True, **settings)
        cases[case["name"]] = {"text": text, "ids": ids["input_ids"]}

    response_template = get_response_template(tokenizer, config)
    prompt_case = next(c for c in conversations["cases"] if c["name"] == "tools_offered")
    tools = conversations["tools"]["weather"]
    replies = {}
    for name, settings, text in REPLIES:
        prompt = tokenizer.apply_chat_template(
            prompt_case["messages"], tools=tools, add_generation_prompt=True, tokenize=True, return_dict=True, **settings
        )["input_ids"]
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        try:
            parsed = tokenizer.parse_response(ids, response_template, prefix=prompt, tools=tools)
        except Exception as error:
            parsed = {"error": str(error)}
        replies[name] = {"settings": settings, "prompt": prompt, "ids": ids, "parsed": parsed}

    out = {"repo": REPO, "revision": REVISION, "cases": cases, "replies": replies}
    (HERE / "chat.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
