# /// script
# requires-python = ">=3.12"
# dependencies = ["transformers==5.26.0", "tokenizers==0.23.3", "jinja2==3.1.6", "huggingface_hub==2.6.0"]
# ///
"""The `mixed` prompt set's ids as GLM-5.3-Flash's checkpoint template gives them, by transformers' `apply_chat_template`.

    uv run generate.py

Reads the checkpoint at the revision below from the Hugging Face cache (offline). Writes `mixed_glm5.json` beside this file: each
prompt of `bench/prompts/mixed`, as one user's turn with a generation prompt and the template's defaults, as ids.
"""

import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

REPO, REVISION = "zai-org/GLM-5.3-Flash", "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"
HERE = Path(__file__).parent
PROMPTS = HERE.parents[4] / "bench" / "prompts" / "mixed"


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(snapshot_download(REPO, revision=REVISION, local_files_only=True))
    ids = {}
    for path in sorted(PROMPTS.glob("*.txt")):
        messages = [{"role": "user", "content": path.read_text()}]
        encoded = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True)
        ids[path.stem] = encoded["input_ids"]
    out = {"repo": REPO, "revision": REVISION, "ids": ids}
    (HERE / "mixed_glm5.json").write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
