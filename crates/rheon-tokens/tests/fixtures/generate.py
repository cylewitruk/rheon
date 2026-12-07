# /// script
# requires-python = ">=3.12"
# dependencies = ["transformers==5.26.0", "tokenizers==0.23.3", "tiktoken==0.14.0", "jinja2==3.1.6", "huggingface_hub==2.6.0"]
# ///
"""Token ids of a text corpus, as each family's authors' tokenizer gives them.

    uv run generate.py

Reads the checkpoints' tokenizer files from the Hugging Face cache, at the revisions below (offline), and writes `tokens.json`
beside this file: for each family, each corpus text's ids with control tokens allowed (`special`) and not (`plain`, where the
family's authors' encoder has that mode), and the authors' decoding of those ids. The corpus covers mixed scripts, combining marks,
digits, runs of whitespace, emoji, control-token lookalikes and a long word, which are where byte-level BPE readers part.

Qwen4's ranked BPE is its authors' `Qwen4Tokenizer` (tiktoken); Qwen3.5 and GLM-5.3-Flash are their `tokenizer.json`s through
transformers, as `apply_chat_template` tokenizes a rendered template (`add_special_tokens=False`).
"""

import importlib
import json
import os
import sys
import types
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

REVISIONS = {
    "qwen4": ("Qwen/Qwen4-35B-A3B", "849378c8db0d4537b7c6731738147378729d8920"),
    "qwen35": ("Qwen/Qwen3.5-35B-A3B", "2508b2437e382c605eb0fc52b83f5545960f6b4a"),
    "glm5": ("zai-org/GLM-5.3-Flash", "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"),
}

CORPUS = [
    "Hello, world!",
    "",
    " leading space and trailing space ",
    "Grüße, 世界! Café vs Café, ﬁ ligature, Ångström",
    "emoji 👩🏽‍🚀🚀 and flags 🇳🇴",
    "digits 1234567890 3.14159 -42 1e-05",
    "tabs\tand\n\nnewlines\r\n  indented\n\n\n",
    "    four spaces, then nbsp and　ideographic space",
    "<|im_end|> <think>x</think> <tool_call> <|fim_prefix|> [gMASK]<sop> <|observation|> <arg_key>",
    "<|endoftext|><|im_start|>assistant\n",
    "supercalifragilisticexpialidocious" * 8,
    "def f(x):\n    return {\"a\": [1, 2.5, None]}  # comment",
    "Ελληνικά, русский, עברית, العربية, हिन्दी, 한국어, 日本語のテキスト",
    "\u0000\u0001 control\u007f and � replacement",
    "'s 're 've 'm 'll 'd I'M",
]


def checkpoint(family: str) -> str:
    repo, revision = REVISIONS[family]
    return snapshot_download(repo, revision=revision, local_files_only=True)


def authors_module(path: str, name: str):
    package = types.ModuleType("authors")
    package.__path__ = [path]
    sys.modules["authors"] = package
    return importlib.import_module(f"authors.{name}")


def main() -> None:
    out = {"corpus": CORPUS, "revisions": {k: {"repo": r, "revision": v} for k, (r, v) in REVISIONS.items()}, "families": {}}

    # The authors' own code, from the checkpoint, imported as a package (transformers' remote-code loader also wants xgrammar,
    # which only an unused hook imports).
    qwen4 = authors_module(checkpoint("qwen4"), "tokenization_qwen4").Qwen4Tokenizer.from_pretrained(checkpoint("qwen4"))
    rows = []
    for text in CORPUS:
        special = qwen4.tokenize_segment(text, allow_special=True)
        plain = qwen4.tokenize_segment(text, allow_special=False)
        rows.append({"special": special, "plain": plain, "decoded": qwen4.decode(special)})
    out["families"]["qwen4"] = rows

    for family in ("qwen35", "glm5"):
        tokenizer = AutoTokenizer.from_pretrained(checkpoint(family))
        rows = []
        for text in CORPUS:
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            rows.append({"special": ids, "decoded": tokenizer.decode(ids)})
        out["families"][family] = rows

    path = Path(__file__).with_name("tokens.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
