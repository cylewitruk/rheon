# rheon-tokens

A checkpoint's tokenizer: text to ids and back, and ids decoded as they come, releasing text only once a character is whole. Use it
to give an engine ids for text, or to show a reply while it is decoded.

## Where it fits

It reads two formats, each by its own implementation: a `tokenizer.json` (through the `tokenizers` crate), whose ordinary tokens
must be byte-level, and ranked byte BPE (a file of ranks such as `tiktoken.model`, with its split pattern and specials, through
`tiktoken-rs`). Either way every id's bytes are known, so decoding is exact.

It knows no family and no engine. A family's crate builds its tokenizer with it (Qwen4 from its ranks, GLM-5.3-Flash and Qwen3.5
from their `tokenizer.json`), `rheon-chat`'s formats encode with it, `rheon-serve` decodes with it, and the facade re-exports it as
`rheon::tokens`. DeepSeek-V4.1 also uses its `Normalizer` for the text its n-grams hash.
[Text and serving](../../docs/design/text-and-serving.md#tokenizers) owns the subject.

## How it is used

```rust,ignore
use rheon_tokens::{Specials, Tokens};

let tokens = Tokens::from_ranks(folder.join("tiktoken.model"), pattern, specials)?;
// Or: Tokens::from_tokenizer_json(folder.join("tokenizer.json"))?
let ids = tokens.encode(text, Specials::Allowed)?;
let text = tokens.decode(&ids);

let mut decoder = tokens.decoder();
let mut shown: String = ids.iter().map(|&id| decoder.push(id)).collect();
shown.push_str(&decoder.finish());
```

The rest is in [the crate's documentation](src/lib.rs).

## State

Built: both formats, exact and streamed decoding (`Decoder`, and `Utf8` for bytes alone), lookups of added and special tokens,
`Normalizer` (the `tokenizers` crate's normalizers in sequence) and `cached`, where the Hugging Face cache keeps a repository at a
revision.

Tested on the CPU: a small file of ranks, in CI. Against the authors' tokenizers, over a corpus of mixed scripts, combining marks,
digits, white space, emoji and control-token lookalikes, for Qwen4, Qwen3.5 and GLM-5.3-Flash (`tests/fixtures/tokens.json`, from
`tests/fixtures/generate.py`): those tests are ignored by default and run only where the checkpoints' tokenizer files are in
the Hugging Face cache. `Normalizer` is tested only through DeepSeek-V4.1's n-gram tests. Nothing is measured.

## To know

- `Specials::Allowed` turns a control token's spelling into that token, as a rendered template is tokenized. `Specials::Plain`
  keeps every byte ordinary text, so data can't write a control token; only ranked BPE offers it, and a `tokenizer.json` refuses it.
- A `tokenizer.json` whose decoder isn't byte-level is refused.
- `decode` joins the ids' bytes and replaces invalid UTF-8, as the authors' decoders do; `decode_kept` is a `tokenizer.json`'s own
  decoder, special tokens kept.
