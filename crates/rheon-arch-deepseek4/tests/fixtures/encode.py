# /// script
# requires-python = ">=3.12"
# dependencies = ["transformers==5.26.0", "tokenizers==0.23.3", "jinja2==3.1.6", "huggingface_hub==2.6.0"]
# ///
"""A prompt's text as DeepSeek-V4.1's ids, as the authors' `inference/generate.py` makes them: one user's turn through
`encode_messages` of the checkpoint's `encoding/encoding.py`, generation prefix included, then the checkpoint's tokenizer's `encode`.

    uv run encode.py CHECKPOINT TEXT OUT [--thinking-mode chat] [--reasoning-effort EFFORT]

`--thinking-mode` is `chat` (the authors' default) or `thinking`; `--reasoning-effort` is passed on only if given. Writes OUT as
`bench/prompts`' `.tok` files are: decimal ids, one a line.
"""

import argparse
import sys
from pathlib import Path

from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("text", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--thinking-mode", default="chat")
    parser.add_argument("--reasoning-effort")
    a = parser.parse_args()
    sys.path.insert(0, str(a.checkpoint / "encoding"))
    from encoding import encode_messages

    effort = {} if a.reasoning_effort is None else {"reasoning_effort": a.reasoning_effort}
    messages = [{"role": "user", "content": a.text.read_text()}]
    prompt = encode_messages(messages, thinking_mode=a.thinking_mode, **effort)
    ids = AutoTokenizer.from_pretrained(a.checkpoint).encode(prompt)
    a.out.write_text("".join(f"{i}\n" for i in ids))
    print(f"{a.out}: {len(ids)} ids")


if __name__ == "__main__":
    main()
