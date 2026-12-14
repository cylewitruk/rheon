# /// script
# requires-python = ">=3.12"
# dependencies = ["transformers==5.26.0", "tokenizers==0.23.3", "jinja2==3.1.6"]
# ///
"""A tokenizer written for the text tests, shaped as GLM-5.3-Flash's, and what transformers makes of it with GLM-5's template.

    uv run generate.py

Writes, beside this file:

- `tokenizer.json`, `tokenizer_config.json` and `generation_config.json`: a byte-level BPE with GLM-5's pre-tokenizer and decoder,
  the 256 bytes and three merges as its vocabulary, then GLM-5's added tokens in its order; its end tokens as GLM-5's checkpoint
  lists them. The template is GLM-5's, from `rheon-arch-glm5`'s fixtures.
- `text.json`: each conversation of `rheon-chat`'s `conversations.json`, rendered by transformers' `apply_chat_template` with a
  generation prompt and the case's settings (tool-call arguments sent as JSON strings decoded first, as rheon does), as text and
  ids, or the template's error; and the ids of that text through the tokenizer alone, and their text decoded, control tokens kept.
  GLM-5's template renders nothing for a developer message, and GLM-5's format renders one as a system message: a conversation
  with one also has the ids of its developer messages sent as system ones (`as_system`).
"""

import json
import tempfile
from pathlib import Path

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

HERE = Path(__file__).parent
CRATES = HERE.parents[3]
CONVERSATIONS = CRATES / "rheon-chat" / "tests" / "fixtures" / "conversations.json"
TEMPLATE = CRATES / "rheon-arch-glm5" / "tests" / "fixtures" / "chat" / "chat_template.jinja"

# GLM-5's pre-tokenizer's split.
SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# GLM-5's added tokens, in its order, and whether each is special.
ADDED = [
    ("<|endoftext|>", True), ("[MASK]", True), ("[gMASK]", True), ("[sMASK]", True), ("<sop>", True), ("<eop>", True),
    ("<|system|>", True), ("<|user|>", True), ("<|assistant|>", True), ("<|observation|>", True),
    ("<|begin_of_image|>", True), ("<|end_of_image|>", True), ("<|begin_of_video|>", True), ("<|end_of_video|>", True),
    ("<|begin_of_audio|>", True), ("<|end_of_audio|>", True), ("<|begin_of_transcription|>", True),
    ("<|end_of_transcription|>", True), ("<|code_prefix|>", False), ("<|code_middle|>", False), ("<|code_suffix|>", False),
    ("<think>", False), ("</think>", False), ("<tool_call>", False), ("</tool_call>", False), ("<tool_response>", False),
    ("</tool_response>", False), ("<arg_key>", False), ("</arg_key>", False), ("<arg_value>", False), ("</arg_value>", False),
    ("/nothink", False), ("<|begin_of_box|>", False), ("<|end_of_box|>", False), ("<|image|>", False), ("<|video|>", False),
]
MERGES = [("Ġ", "t"), ("h", "e"), ("Ġt", "he")]
ENDS = ["<|endoftext|>", "<|user|>", "<|observation|>"]


def bytes_to_unicode() -> list[str]:
    """GPT-2's map of bytes to the characters byte-level BPE spells them with."""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    out, extra = {}, 0
    for b in range(256):
        if b in printable:
            out[b] = chr(b)
        else:
            out[b] = chr(0x100 + extra)
            extra += 1
    return [out[b] for b in range(256)]


def tokenizer() -> Tokenizer:
    vocab = {c: i for i, c in enumerate(bytes_to_unicode())}
    for a, b in MERGES:
        vocab[a + b] = len(vocab)
    made = Tokenizer(models.BPE(vocab=vocab, merges=MERGES, ignore_merges=True))
    made.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(SPLIT), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    made.decoder = decoders.ByteLevel()
    for content, special in ADDED:
        made.add_tokens([AddedToken(content, special=special, normalized=False)])
    return made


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
    made = tokenizer()
    made.save(str(HERE / "tokenizer.json"))
    config = {"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "<|endoftext|>", "pad_token": "<|endoftext|>"}
    (HERE / "tokenizer_config.json").write_text(json.dumps(config, indent=1) + "\n")
    ids = {content: made.token_to_id(content) for content, _ in ADDED}
    generation = {"eos_token_id": [ids[end] for end in ENDS], "pad_token_id": ids["<|endoftext|>"], "temperature": 1.0, "top_p": 0.95}
    (HERE / "generation_config.json").write_text(json.dumps(generation, indent=1) + "\n")

    with tempfile.TemporaryDirectory() as folder:
        for name in ("tokenizer.json", "tokenizer_config.json"):
            Path(folder, name).write_text((HERE / name).read_text())
        Path(folder, "chat_template.jinja").write_text(TEMPLATE.read_text())
        loaded = PreTrainedTokenizerFast.from_pretrained(folder)
        conversations = json.loads(CONVERSATIONS.read_text())
        cases = {}
        for case in conversations["cases"]:
            tools = conversations["tools"].get(case.get("tools")) if case.get("tools") else None
            settings = case.get("settings", {})
            messages = with_decoded_arguments(case["messages"])
            try:
                text = loaded.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False, **settings)
            except Exception as error:  # the template's raise_exception
                cases[case["name"]] = {"error": str(error)}
                continue
            chat = loaded.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=True, return_dict=True, **settings)
            raw = loaded(text, add_special_tokens=False)["input_ids"]
            decoded = loaded.decode(raw, skip_special_tokens=False)
            cases[case["name"]] = {"text": text, "ids": chat["input_ids"], "raw": raw, "decoded": decoded}
            if any(message["role"] == "developer" for message in messages):
                system = [{**m, "role": "system"} if m["role"] == "developer" else m for m in messages]
                kept = loaded.apply_chat_template(system, tools=tools, add_generation_prompt=True, tokenize=True, return_dict=True, **settings)
                cases[case["name"]]["as_system"] = kept["input_ids"]

    out = {"vocab": made.get_vocab_size(with_added_tokens=True), "cases": cases}
    (HERE / "text.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
