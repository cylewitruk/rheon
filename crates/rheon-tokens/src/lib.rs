//! Tokenizers: a checkpoint's text to ids and back, streamed.
//!
//! Two formats, each read by its own implementation: `tokenizer.json` by the `tokenizers` crate, and ranked byte BPE (a file of
//! ranks, such as `tiktoken.model`, with its split pattern and specials) by `tiktoken-rs`'s core BPE. Either way every id has its
//! bytes, so decoding is exact and [`Decoder`] can release text as it becomes whole.

#![forbid(unsafe_code)]

use std::{
    collections::{HashMap, HashSet},
    env, fmt, fs,
    path::{Path, PathBuf},
};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use rustc_hash::FxHashMap;
use tiktoken_rs::CoreBPE;

/// What can go wrong reading or using a tokenizer.
#[derive(Debug)]
pub enum Error {
    /// A file couldn't be read.
    Io(std::io::Error),
    /// A file isn't what its format says.
    Format(String),
    /// What was asked isn't something this tokenizer does.
    Unsupported(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "reading a tokenizer: {error}"),
            Self::Format(what) => write!(f, "a tokenizer file: {what}"),
            Self::Unsupported(what) => write!(f, "unsupported: {what}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// A result of this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Whether control tokens may appear in the text being encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Specials {
    /// A control token's spelling becomes that token, as a rendered template is tokenized.
    Allowed,
    /// Every byte is ordinary text, so data can't write a control token.
    Plain,
}

/// A checkpoint's tokenizer.
pub struct Tokens {
    kind: Kind,
    /// Each id's bytes; none for a hole in the vocabulary.
    bytes: Vec<Option<Vec<u8>>>,
    /// Ids whose spelling is one token outside the ordinary vocabulary: added and special tokens.
    added: HashMap<String, u32>,
    /// Ids of special tokens.
    special: HashSet<u32>,
}

enum Kind {
    Json(Box<tokenizers::Tokenizer>),
    Ranked(Box<CoreBPE>, HashSet<String>),
}

impl fmt::Debug for Tokens {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self.kind {
            Kind::Json(_) => "tokenizer.json",
            Kind::Ranked(..) => "ranked BPE",
        };
        f.debug_struct("Tokens")
            .field("kind", &kind)
            .field("ids", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

impl Tokens {
    /// Reads a `tokenizer.json`. Its ordinary tokens must decode byte-level (each character one byte, as GPT-2 maps them), which is
    /// what makes every id's bytes known.
    pub fn from_tokenizer_json(path: impl AsRef<Path>) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        Self::from_tokenizer_json_str(&text)
    }

    /// Reads a `tokenizer.json`'s text.
    pub fn from_tokenizer_json_str(text: &str) -> Result<Self> {
        let file: serde_json::Value =
            serde_json::from_str(text).map_err(|error| Error::Format(error.to_string()))?;
        if file["decoder"]["type"] != "ByteLevel" {
            return Err(Error::Unsupported(
                "a tokenizer.json whose decoder isn't byte-level",
            ));
        }
        let tokenizer: tokenizers::Tokenizer = text
            .parse()
            .map_err(|error: tokenizers::Error| Error::Format(error.to_string()))?;
        let size = tokenizer.get_vocab_size(true);
        let unicode = unicode_to_byte();
        let mut bytes = vec![None; size];
        let added_tokens = tokenizer.get_added_tokens_decoder();
        for (spelling, id) in tokenizer.get_vocab(false) {
            let raw: Option<Vec<u8>> = spelling.chars().map(|c| unicode.get(&c).copied()).collect();
            // An added token may be in the vocabulary too, as it is spelled; its content is its bytes.
            let raw = match raw {
                Some(raw) => raw,
                None if added_tokens.contains_key(&id) => continue,
                None => {
                    return Err(Error::Format(format!(
                        "token {id} isn't byte-level: {spelling:?}"
                    )));
                }
            };
            *slot(&mut bytes, id)? = Some(raw);
        }
        let mut added = HashMap::new();
        let mut special = HashSet::new();
        for (id, token) in added_tokens {
            *slot(&mut bytes, id)? = Some(token.content.clone().into_bytes());
            added.insert(token.content.clone(), id);
            if token.special {
                special.insert(id);
            }
        }
        Ok(Self {
            kind: Kind::Json(Box::new(tokenizer)),
            bytes,
            added,
            special,
        })
    }

    /// Reads a file of ranks (each line a token's bytes in base64 and its rank), with the split `pattern` and the special tokens
    /// after the ranks, by spelling and id.
    pub fn from_ranks(
        path: impl AsRef<Path>,
        pattern: &str,
        specials: impl IntoIterator<Item = (String, u32)>,
    ) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        let mut ranks = FxHashMap::default();
        for (n, line) in text
            .lines()
            .enumerate()
            .filter(|(_, line)| !line.is_empty())
        {
            let (token, rank) = line
                .split_once(' ')
                .ok_or_else(|| Error::Format(format!("line {} has no rank", n + 1)))?;
            let token = STANDARD
                .decode(token)
                .map_err(|error| Error::Format(format!("line {}: {error}", n + 1)))?;
            let rank: u32 = rank
                .parse()
                .map_err(|error| Error::Format(format!("line {}: {error}", n + 1)))?;
            ranks.insert(token, rank);
        }
        let specials: FxHashMap<String, u32> = specials.into_iter().collect();
        let size = ranks
            .values()
            .chain(specials.values())
            .max()
            .map_or(0, |&id| id as usize + 1);
        let mut bytes = vec![None; size];
        for (token, &rank) in &ranks {
            *slot(&mut bytes, rank)? = Some(token.clone());
        }
        for (spelling, &id) in &specials {
            *slot(&mut bytes, id)? = Some(spelling.clone().into_bytes());
        }
        let names = specials.keys().cloned().collect();
        let core = CoreBPE::new(ranks, specials.clone(), pattern)
            .map_err(|error| Error::Format(error.to_string()))?;
        let special = specials.values().copied().collect();
        Ok(Self {
            kind: Kind::Ranked(Box::new(core), names),
            bytes,
            added: specials.into_iter().collect(),
            special,
        })
    }

    /// The ids of `text`. With [`Specials::Allowed`], a control token's spelling is that token; with [`Specials::Plain`], every byte
    /// is ordinary text, which only ranked BPE offers (a `tokenizer.json` always matches its added tokens).
    pub fn encode(&self, text: &str, specials: Specials) -> Result<Vec<u32>> {
        match (&self.kind, specials) {
            (Kind::Json(tokenizer), Specials::Allowed) => tokenizer
                .encode_fast(text, false)
                .map(|encoding| encoding.get_ids().to_vec())
                .map_err(|error| Error::Format(error.to_string())),
            (Kind::Json(_), Specials::Plain) => Err(Error::Unsupported(
                "encoding a tokenizer.json's text with its added tokens as ordinary text",
            )),
            (Kind::Ranked(core, names), Specials::Allowed) => {
                let allowed: HashSet<&str> = names.iter().map(String::as_str).collect();
                core.encode(text, &allowed)
                    .map(|(ids, _)| ids)
                    .map_err(|error| Error::Format(error.to_string()))
            }
            (Kind::Ranked(core, _), Specials::Plain) => Ok(core.encode_ordinary(text)),
        }
    }

    /// The text of `ids`, as the authors' decoders give it: their bytes joined, with each invalid UTF-8 sequence replaced.
    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&id| self.bytes(id)).copied().collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// The text of `ids` as the tokenizer's own decoder gives it, special tokens kept: a `tokenizer.json`'s decoder, which reads added
    /// tokens' content as it reads the vocabulary's spellings; for ranked BPE, [`decode`](Self::decode).
    pub fn decode_kept(&self, ids: &[u32]) -> Result<String> {
        match &self.kind {
            Kind::Json(tokenizer) => {
                (tokenizer.decode(ids, false)).map_err(|error| Error::Format(error.to_string()))
            }
            Kind::Ranked(..) => Ok(self.decode(ids)),
        }
    }

    /// An id's bytes; none for an id not in the vocabulary.
    pub fn bytes(&self, id: u32) -> &[u8] {
        self.bytes
            .get(id as usize)
            .and_then(Option::as_deref)
            .unwrap_or_default()
    }

    /// Whether `id` is in the vocabulary: below [`len`](Self::len) and not a hole in it.
    pub fn contains(&self, id: u32) -> bool {
        self.bytes.get(id as usize).is_some_and(Option::is_some)
    }

    /// An id's spelling in the vocabulary, as `tokenizer.json` writes it (a byte-level token's characters, an added token's
    /// content); none for an id past it. Ranked BPE has no spellings but its bytes.
    pub fn spelling(&self, id: u32) -> Result<Option<String>> {
        match &self.kind {
            Kind::Json(tokenizer) => Ok(tokenizer.id_to_token(id)),
            Kind::Ranked(..) => Err(Error::Unsupported("spellings of ranked BPE")),
        }
    }

    /// The id of a token outside the ordinary vocabulary (an added or special token), by its spelling.
    pub fn added(&self, spelling: &str) -> Option<u32> {
        self.added.get(spelling).copied()
    }

    /// Whether `id` is a special token.
    pub fn is_special(&self, id: u32) -> bool {
        self.special.contains(&id)
    }

    /// One past the highest id.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// A decoder that releases text as it becomes whole.
    pub fn decoder(&self) -> Decoder<'_> {
        Decoder {
            tokens: self,
            utf8: Utf8::default(),
        }
    }
}

/// A step of a [`Normalizer`]: the `tokenizers` crate's own normalizer of the same name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Normal {
    /// Unicode compatibility composition.
    Nfkc,
    /// Unicode canonical decomposition.
    Nfd,
    /// Combining marks removed.
    StripAccents,
    /// Lowercase.
    Lowercase,
    /// Each match of a regular expression replaced by a text.
    ReplaceRegex(String, String),
    /// Each occurrence of a text replaced by another.
    Replace(String, String),
    /// White space removed from both ends.
    Strip,
}

/// Text normalized by a sequence of steps, as the `tokenizers` crate normalizes it.
pub struct Normalizer(tokenizers::normalizers::Sequence);

impl fmt::Debug for Normalizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Normalizer").finish_non_exhaustive()
    }
}

impl Normalizer {
    /// The steps `steps`, in order.
    pub fn new(steps: &[Normal]) -> Result<Self> {
        use tokenizers::normalizers::{
            Lowercase, NFD, NFKC, NormalizerWrapper as W, Replace, Strip, StripAccents,
            replace::ReplacePattern,
        };
        let format = |error: tokenizers::Error| Error::Format(error.to_string());
        let steps = (steps.iter())
            .map(|step| {
                Ok(match step {
                    Normal::Nfkc => W::NFKC(NFKC),
                    Normal::Nfd => W::NFD(NFD),
                    Normal::StripAccents => W::StripAccents(StripAccents),
                    Normal::Lowercase => W::Lowercase(Lowercase),
                    Normal::ReplaceRegex(pattern, with) => W::Replace(
                        Replace::new(ReplacePattern::Regex(pattern.clone()), with.as_str())
                            .map_err(format)?,
                    ),
                    Normal::Replace(text, with) => {
                        W::Replace(Replace::new(text.as_str(), with.as_str()).map_err(format)?)
                    }
                    Normal::Strip => W::StripNormalizer(Strip::new(true, true)),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self(tokenizers::normalizers::Sequence::new(steps)))
    }

    /// `text`, normalized.
    pub fn normalize(&self, text: &str) -> Result<String> {
        use tokenizers::{NormalizedString, Normalizer as _};
        let mut normalized = NormalizedString::from(text);
        (self.0)
            .normalize(&mut normalized)
            .map_err(|error| Error::Format(error.to_string()))?;
        Ok(normalized.get().to_owned())
    }
}

/// Where the Hugging Face cache keeps `repo` at `revision`: under `HF_HUB_CACHE`, else `HF_HOME/hub`, else
/// `~/.cache/huggingface/hub`. The folder may not exist.
pub fn cached(repo: &str, revision: &str) -> PathBuf {
    let hub = env::var_os("HF_HUB_CACHE").map_or_else(
        || {
            env::var_os("HF_HOME")
                .map_or_else(
                    || {
                        PathBuf::from(env::var_os("HOME").unwrap_or_default())
                            .join(".cache/huggingface")
                    },
                    PathBuf::from,
                )
                .join("hub")
        },
        PathBuf::from,
    );
    hub.join(format!("models--{}", repo.replace('/', "--")))
        .join("snapshots")
        .join(revision)
}

fn slot(bytes: &mut [Option<Vec<u8>>], id: u32) -> Result<&mut Option<Vec<u8>>> {
    bytes
        .get_mut(id as usize)
        .ok_or_else(|| Error::Format(format!("id {id} past the vocabulary")))
}

/// Byte-level BPE's characters back to their bytes: GPT-2's map, which writes the printable bytes as themselves and the others as
/// the characters from U+0100 on.
fn unicode_to_byte() -> HashMap<char, u8> {
    let printable = |b: u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    let mut next = 0x100_u32;
    (0..=u8::MAX)
        .map(|b| {
            let c = if printable(b) {
                char::from(b)
            } else {
                let c = char::from_u32(next).unwrap_or(char::REPLACEMENT_CHARACTER);
                next += 1;
                c
            };
            (c, b)
        })
        .collect()
}

/// Decodes ids as they come, releasing text only up to the last whole UTF-8 character.
#[derive(Debug)]
pub struct Decoder<'a> {
    tokens: &'a Tokens,
    utf8: Utf8,
}

impl Decoder<'_> {
    /// Takes `id`, and returns the text that is now whole, as [`Utf8::push`] does of its bytes.
    pub fn push(&mut self, id: u32) -> String {
        self.utf8.push(self.tokens.bytes(id))
    }

    /// The text held at the end, as [`Utf8::finish`] gives it.
    pub fn finish(&mut self) -> String {
        self.utf8.finish()
    }

    /// Whether text is held: bytes of a character not yet whole.
    pub fn holds(&self) -> bool {
        self.utf8.holds()
    }
}

/// Decodes bytes as they come, releasing text only up to the last whole UTF-8 character.
#[derive(Debug, Default)]
pub struct Utf8 {
    held: Vec<u8>,
}

impl Utf8 {
    /// Takes `bytes`, and returns the text that is now whole. A byte sequence that can't begin a character is released replaced at
    /// once.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.held.extend_from_slice(bytes);
        // Everything but a character cut short at the end; an invalid sequence is released, replaced as at the end.
        let mut whole = 0;
        loop {
            match std::str::from_utf8(&self.held[whole..]) {
                Ok(_) => {
                    whole = self.held.len();
                    break;
                }
                Err(error) => {
                    whole += error.valid_up_to();
                    match error.error_len() {
                        Some(len) => whole += len,
                        None => break,
                    }
                }
            }
        }
        let out = String::from_utf8_lossy(&self.held[..whole]).into_owned();
        self.held.drain(..whole);
        out
    }

    /// The text held at the end, replaced as the authors' decoders replace a cut character.
    pub fn finish(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.held).into_owned();
        self.held.clear();
        out
    }

    /// Whether text is held: bytes of a character not yet whole.
    pub fn holds(&self) -> bool {
        !self.held.is_empty()
    }

    /// Whether `bytes` break the held character off: it is released replaced before them, instead of going on with them.
    pub fn breaks(&self, bytes: &[u8]) -> bool {
        let held = self.held.len();
        if held == 0 || bytes.is_empty() {
            return false;
        }
        let joined = [self.held.as_slice(), bytes].concat();
        std::str::from_utf8(&joined).is_err_and(|error| {
            error.valid_up_to() == 0 && error.error_len().is_some_and(|len| len <= held)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_byte_map_is_gpt2s() {
        let map = unicode_to_byte();
        assert_eq!(map.len(), 256);
        assert_eq!(map[&'A'], b'A');
        assert_eq!(map[&'\u{0120}'], b' ');
        assert_eq!(map[&'\u{010A}'], b'\n');
        assert_eq!(map[&'\u{0100}'], 0);
    }
}
