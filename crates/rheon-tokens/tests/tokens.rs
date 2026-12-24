//! Tokenizers against their authors' ids (`fixtures/tokens.json`, from `fixtures/generate.py`), and streaming decoding.
//!
//! The checkpoints' tokenizer files are read from the Hugging Face cache at the fixture's revisions; tests that need them are
//! ignored by default (run them with `--run-ignored all` where the files are). A small file of ranks covers the rest everywhere.

use std::{
    assert_matches, env, fs,
    io::ErrorKind,
    path::{Path, PathBuf},
};

use rheon_tokens::{Error, FormatError, Specials, Tokens, Unsupported, Utf8, cached};
use serde_json::{Value, json};

fn fixture() -> Value {
    let text = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tokens.json"),
    )
    .unwrap();
    serde_json::from_str(&text).unwrap()
}

fn revision(fixture: &Value, family: &str) -> PathBuf {
    let r = &fixture["revisions"][family];
    cached(r["repo"].as_str().unwrap(), r["revision"].as_str().unwrap())
}

/// Qwen4's tokenizer as its authors' `Qwen4Tokenizer` builds it: the ranks, then 276 special or reserved slots, named from the
/// configuration or `<|reserved_token_{id}|>`.
fn qwen4(folder: &Path) -> Tokens {
    let config: Value =
        serde_json::from_str(&fs::read_to_string(folder.join("tokenizer_config.json")).unwrap())
            .unwrap();
    let pattern = config["pretokenize_regex"].as_str().unwrap();
    let known = config["added_tokens_decoder"].as_object().unwrap();
    let first = 248_044_u32;
    let specials = (first..first + 276).map(|id| {
        let name = known.get(&id.to_string()).map_or_else(
            || format!("<|reserved_token_{id}|>"),
            |token| token["content"].as_str().unwrap().to_owned(),
        );
        (name, id)
    });
    Tokens::from_ranks(folder.join("tiktoken.model"), pattern, specials).unwrap()
}

fn ids(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
        .collect()
}

/// Every corpus text encodes to the authors' ids, decodes to their text, and decodes the same streamed one id at a time.
fn check(tokens: &Tokens, fixture: &Value, family: &str) {
    let corpus = fixture["corpus"].as_array().unwrap();
    let rows = fixture["families"][family].as_array().unwrap();
    for (text, row) in corpus.iter().zip(rows) {
        let text = text.as_str().unwrap();
        let want = ids(&row["special"]);
        assert_eq!(
            tokens.encode(text, Specials::Allowed).unwrap(),
            want,
            "{family}: {text:?}"
        );
        if let Some(plain) = row.get("plain") {
            assert_eq!(
                tokens.encode(text, Specials::Plain).unwrap(),
                ids(plain),
                "{family} plain: {text:?}"
            );
        }
        assert_eq!(
            tokens.decode(&want),
            row["decoded"].as_str().unwrap(),
            "{family}: {text:?}"
        );
        let mut decoder = tokens.decoder();
        let mut streamed: String = want.iter().map(|&id| decoder.push(id)).collect();
        streamed.push_str(&decoder.finish());
        assert_eq!(
            streamed,
            tokens.decode(&want),
            "{family} streamed: {text:?}"
        );
    }
}

#[test]
#[ignore = "needs Qwen4's tokenizer files in the Hugging Face cache"]
fn qwen4_ids_are_its_authors() {
    let fixture = fixture();
    check(&qwen4(&revision(&fixture, "qwen4")), &fixture, "qwen4");
}

#[test]
#[ignore = "needs Qwen3.5's tokenizer files in the Hugging Face cache"]
fn qwen35_ids_are_its_authors() {
    let fixture = fixture();
    let tokens =
        Tokens::from_tokenizer_json(revision(&fixture, "qwen35").join("tokenizer.json")).unwrap();
    check(&tokens, &fixture, "qwen35");
    // Its tags are added tokens, not special ones.
    let think = tokens.added("<think>").unwrap();
    assert!(!tokens.is_special(think));
    assert!(tokens.is_special(tokens.added("<|im_end|>").unwrap()));
    assert_matches!(
        tokens.encode("x", Specials::Plain),
        Err(Error::Unsupported(Unsupported::Plain))
    );
}

#[test]
#[ignore = "needs GLM-5.3-Flash's tokenizer files in the Hugging Face cache"]
fn glm5_ids_are_its_authors() {
    let fixture = fixture();
    let tokens =
        Tokens::from_tokenizer_json(revision(&fixture, "glm5").join("tokenizer.json")).unwrap();
    check(&tokens, &fixture, "glm5");
}

/// Ranks of every byte, then `ab`, `abc` and the two bytes of `é`; specials after them.
fn small() -> Tokens {
    let dir = env::temp_dir().join(format!("rheon-tokens-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ranks.model");
    let mut lines: Vec<String> = (0..=255_u8).map(|b| format!("{} {b}", b64(&[b]))).collect();
    for (n, token) in [&b"ab"[..], b"abc", "é".as_bytes()].iter().enumerate() {
        lines.push(format!("{} {}", b64(token), 256 + n));
    }
    fs::write(&path, lines.join("\n")).unwrap();
    let pattern = r"\p{L}+|\p{N}|\s+|[^\s\p{L}\p{N}]+";
    let tokens = Tokens::from_ranks(
        &path,
        pattern,
        [("<|end|>".to_owned(), 259), ("<|call|>".to_owned(), 260)],
    )
    .unwrap();
    fs::remove_dir_all(&dir).unwrap();
    tokens
}

fn b64(bytes: &[u8]) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

#[test]
fn ranked_bpe_merges_by_rank_and_keeps_data_plain() {
    let tokens = small();
    assert_eq!(tokens.len(), 261);
    assert_eq!(tokens.encode("abc", Specials::Plain).unwrap(), [257]);
    assert_eq!(tokens.encode("abcab", Specials::Plain).unwrap(), [257, 256]);
    assert_eq!(
        tokens.encode("x<|end|>", Specials::Allowed).unwrap(),
        [u32::from(b'x'), 259]
    );
    // In data, a special's spelling is ordinary text.
    let plain = tokens.encode("<|end|>", Specials::Plain).unwrap();
    assert!(!plain.contains(&259));
    assert_eq!(tokens.decode(&plain), "<|end|>");
    assert_eq!(tokens.added("<|call|>"), Some(260));
    assert!(tokens.is_special(260) && !tokens.is_special(258));
}

#[test]
fn streaming_releases_only_whole_characters() {
    let tokens = small();
    let e_acute = "é".as_bytes();
    let (first, second) = (u32::from(e_acute[0]), u32::from(e_acute[1]));
    let mut decoder = tokens.decoder();
    assert_eq!(decoder.push(u32::from(b'a')), "a");
    assert_eq!(decoder.push(first), "");
    assert!(decoder.holds());
    assert_eq!(decoder.push(second), "é");
    assert!(!decoder.holds());
    // Cut short at the end: replaced, as the authors' decoders do.
    assert_eq!(decoder.push(first), "");
    assert_eq!(decoder.finish(), "\u{fffd}");
    // A byte that can't begin a character is released at once, replaced.
    assert_eq!(decoder.push(second), "\u{fffd}");
    assert_eq!(tokens.decode(&[first]), "\u{fffd}");
    assert_eq!(tokens.bytes(9999), b"");
}

#[test]
fn a_hole_in_the_vocabulary_isnt_in_it() {
    let dir = env::temp_dir().join(format!("rheon-tokens-holes-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ranks.model");
    let lines: Vec<String> = (0..=255_u8).map(|b| format!("{} {b}", b64(&[b]))).collect();
    fs::write(&path, lines.join("\n")).unwrap();
    let tokens = Tokens::from_ranks(&path, r"\S+|\s+", [("<|end|>".to_owned(), 300)]).unwrap();
    fs::remove_dir_all(&dir).unwrap();
    assert_eq!(tokens.len(), 301);
    let members: Vec<bool> = [255, 256, 299, 300, 301]
        .map(|id| tokens.contains(id))
        .to_vec();
    assert_eq!(members, [true, false, false, true, false]);
}

#[test]
fn text_after_an_invalid_byte_is_released_with_it() {
    let mut utf8 = Utf8::default();
    assert_eq!(utf8.push(&[0xff, b'a', 0xc3]), "\u{fffd}a");
    assert!(utf8.holds());
    assert!(!utf8.breaks(&[0xa9]) && utf8.breaks(b"a"));
    assert_eq!(utf8.push(&[0xa9]), "é");
    assert!(!utf8.breaks(b"a"));
}

/// A byte-level `tokenizer.json` of `vocab` and `added` tokens (content, id, whether special), without merges.
fn byte_level(vocab: &Value, added: &[(&str, u32, bool)]) -> Result<Tokens, Error> {
    let added: Vec<Value> = (added.iter())
        .map(|&(content, id, special)| {
            json!({"id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false,
                "normalized": false, "special": special})
        })
        .collect();
    let json = json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": added, "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "vocab": vocab, "merges": []},
    });
    Tokens::from_tokenizer_json_str(&json.to_string())
}

#[test]
fn ids_above_a_gap_keep_their_own() {
    // Ids 0 and 2, an empty token at 3, and an added special at 6, spelled in the vocabulary as files spell theirs.
    let vocab = json!({"a": 0, "c": 2, "": 3, "<|end|>": 6});
    let tokens = byte_level(&vocab, &[("<|end|>", 6, true)]).unwrap();
    assert_eq!((tokens.len(), tokens.count()), (7, 4));
    let ids: Vec<u32> = tokens.ids().map(|(id, _)| id).collect();
    assert_eq!(ids, [0, 2, 3, 6]);
    let members = [0, 1, 2, 3, 4, 5, 6, 7].map(|id| tokens.contains(id));
    assert_eq!(
        members,
        [true, false, true, true, false, false, true, false]
    );
    assert_eq!(
        (tokens.bytes(2), tokens.bytes(3), tokens.bytes(1)),
        (&b"c"[..], &b""[..], &b""[..])
    );
    let ids = tokens.encode("ac<|end|>", Specials::Allowed).unwrap();
    assert_eq!(ids, [0, 2, 6]);
    assert_eq!(tokens.decode(&ids), "ac<|end|>");
    assert_eq!(
        (tokens.added("<|end|>"), tokens.is_special(6)),
        (Some(6), true)
    );

    // The highest id there is: held as its tokens, not a row for each id below it; refused where one past it isn't addressable.
    let extreme = byte_level(&json!({"a": 0, "b": u32::MAX}), &[]);
    match usize::try_from(u64::from(u32::MAX) + 1) {
        Ok(len) => {
            let tokens = extreme.unwrap();
            assert_eq!((tokens.len(), tokens.count()), (len, 2));
            let ids: Vec<u32> = tokens.ids().map(|(id, _)| id).collect();
            assert_eq!(ids, [0, u32::MAX]);
            assert!(tokens.contains(u32::MAX) && !tokens.contains(1));
            let ab = tokens.encode("ab", Specials::Allowed).unwrap();
            assert_eq!(ab, [0, u32::MAX]);
            assert_eq!(tokens.decode(&ab), "ab");
        }
        Err(_) => assert_matches!(extreme, Err(Error::Format(FormatError::Address(u32::MAX)))),
    }

    // One only added is numbered from the vocabulary's size, as `tokenizers` numbers it, whatever id the file gives.
    let renumbered = byte_level(&json!({"a": 0, "c": 3}), &[("<|end|>", 6, true)]).unwrap();
    assert_eq!(renumbered.added("<|end|>"), Some(2));
    assert_eq!((renumbered.len(), renumbered.count()), (4, 3));
}

#[test]
fn an_empty_token_is_in_the_vocabulary() {
    let json = json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [], "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "vocab": {"": 0, "a": 1},
            "merges": []},
    });
    let tokens = Tokens::from_tokenizer_json_str(&json.to_string()).unwrap();
    let members: Vec<bool> = [0, 1, 2].map(|id| tokens.contains(id)).to_vec();
    assert_eq!(members, [true, true, false]);
    assert_eq!(tokens.bytes(0), b"");
}

/// File access, deserialization and unsupported features are independent failures.
#[test]
fn tokenizer_failures_keep_their_cause() {
    let file = env::temp_dir().join(format!("missing-rheon-{}.json", std::process::id()));
    assert_matches!(
        Tokens::from_tokenizer_json(&file),
        Err(Error::Read { path, source }) if path == file && source.kind() == ErrorKind::NotFound
    );
    assert_matches!(
        Tokens::from_tokenizer_json_str("{"),
        Err(Error::Format(FormatError::Json(source))) if source.is_eof()
    );
    assert_matches!(
        Tokens::from_tokenizer_json_str(r#"{"decoder":{"type":"ByteLevel"},"model":false}"#),
        Err(Error::Format(FormatError::Definition(_)))
    );
    assert_matches!(
        Tokens::from_tokenizer_json_str(r#"{"decoder":{"type":"WordPiece"}}"#),
        Err(Error::Unsupported(Unsupported::Decoder))
    );
    assert_matches!(
        small().spelling(0),
        Err(Error::Unsupported(Unsupported::Spelling))
    );
}

/// Invalid ranked BPE data retains the failing line and parser.
#[test]
fn invalid_rank_lines() {
    let file = env::temp_dir().join(format!("rheon-bad-ranks-{}", std::process::id()));
    let load = |data: &str| {
        fs::write(&file, data).unwrap();
        Tokens::from_ranks(&file, ".", [])
    };
    assert_matches!(
        load("YQ== 0\nYg=="),
        Err(Error::Format(FormatError::MissingRank { line: 2 }))
    );
    assert_matches!(
        load("? 0"),
        Err(Error::Format(FormatError::Base64 { line: 1, .. }))
    );
    assert_matches!(
        load("YQ== bad"),
        Err(Error::Format(FormatError::Rank { line: 1, .. }))
    );
    assert_matches!(
        load("YQ== 0\nYg== 0"),
        Err(Error::Format(FormatError::DuplicateRank(0)))
    );
    fs::remove_file(file).unwrap();
}
