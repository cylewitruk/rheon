# /// script
# requires-python = ">=3.12"
# dependencies = ["transformers==5.26.0", "tokenizers==0.23.3", "tiktoken==0.14.0", "jinja2==3.1.6", "huggingface_hub==2.6.0"]
# ///
"""Qwen4's chat encoding and reply parsing, by its authors' code (`encoding_qwen4.py`, `tokenization_qwen4.py`).

    uv run generate.py

Reads the checkpoint at the revision below from the Hugging Face cache (offline). Writes `chat.json` beside this file:

- `cases`: each conversation of `rheon-chat`'s `conversations.json`, encoded with a generation prompt and the case's thinking
  settings: the segments (text, whether control tokens may appear), the ids, or the error the encoder raises.
- `replies`: replies written as the model writes them (after the prefilled `<think>`), their ids, and what
  `parse_assistant_response_ids` reads from them, or its error.
"""

import importlib
import json
import os
import sys
import types
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

from huggingface_hub import snapshot_download

REPO, REVISION = "Qwen/Qwen4-35B-A3B", "849378c8db0d4537b7c6731738147378729d8920"
HERE = Path(__file__).parent
CONVERSATIONS = HERE.parents[3] / "rheon-chat" / "tests" / "fixtures" / "conversations.json"

# (name, segments after the prefilled <think>): text with control tokens allowed, or data.
REPLIES = [
    ("answer", [("Simple.", False), ("</think>", True), ("\n\nThe answer is 4.", False), ("<|im_end|>", True)]),
    ("no_reasoning", [("</think>", True), ("Hi!", False), ("<|im_end|>", True)]),
    ("call", [("Need weather.", False), ("</think>", True), ("\n\n", False), ("<tool_call>\n", True),
              ("<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n", False),
              ("</tool_call>", True), ("<|im_end|>", True)]),
    ("two_calls_and_text", [("x", False), ("</think>", True), ("Before.", False), ("<tool_call>\n", True),
                            ("<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n", False), ("</tool_call>", True),
                            ("\nBetween.", False), ("<tool_call>\n", True),
                            ("<function=search.web-v2>\n<parameter=query>\n{\"a\": [1, 2]}\n</parameter>\n</function>\n", False),
                            ("</tool_call>", True), ("<|im_end|>", True)]),
    ("spelled_tags", [("</think>", True), ("The text <tool_call> is spelled, not a call.", False), ("<|im_end|>", True)]),
    ("unfinished_reasoning", [("Still thinking about", False)]),
    ("unfinished_call", [("</think>", True), ("<tool_call>\n", True), ("<function=get_weather>\n<parameter=city>\nPar", False)]),
    ("bad_markup", [("</think>", True), ("<tool_call>\n", True), ("<function=get_weather>\nno parameters here\n", False), ("</tool_call>", True)]),
]


def authors_module(path: str, name: str):
    package = types.ModuleType("authors")
    package.__path__ = [path]
    sys.modules["authors"] = package
    return importlib.import_module(f"authors.{name}")


def main() -> None:
    path = snapshot_download(REPO, revision=REVISION, local_files_only=True)
    tokenizer = authors_module(path, "tokenization_qwen4").Qwen4Tokenizer.from_pretrained(path)
    encoding = authors_module(path, "encoding_qwen4")
    encoder = encoding.Qwen4ChatEncoder(tokenizer)
    conversations = json.loads(CONVERSATIONS.read_text())

    cases = {}
    for case in conversations["cases"]:
        tools = conversations["tools"].get(case.get("tools")) if case.get("tools") else None
        settings = case.get("settings", {})
        kwargs = {key: settings[key] for key in ("enable_thinking", "reasoning_effort", "preserve_thinking") if key in settings}
        try:
            segments = encoder.encode(case["messages"], tools, add_generation_prompt=True, **kwargs)
        except ValueError as error:
            cases[case["name"]] = {"error": str(error)}
            continue
        cases[case["name"]] = {
            "segments": [[s.text, s.allow_special] for s in segments],
            "ids": encoder.to_tokens(segments),
        }

    think = tokenizer.tokenize_segment("<think>", allow_special=True)
    replies = {}
    for name, segments in REPLIES:
        ids = list(think)
        for text, special in segments:
            ids += tokenizer.tokenize_segment(text, allow_special=special)
        try:
            parsed = encoding.parse_assistant_response_ids(ids, tokenizer)
        except ValueError as error:
            parsed = {"error": str(error)}
        replies[name] = {"ids": ids, "parsed": parsed}

    out = {"repo": REPO, "revision": REVISION, "cases": cases, "replies": replies}
    (HERE / "chat.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
