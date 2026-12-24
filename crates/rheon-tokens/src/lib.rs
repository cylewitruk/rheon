//! Tokenizers: a checkpoint's text to ids and back, streamed.
//!
//! Two formats, each read by its own implementation: `tokenizer.json` by the `tokenizers` crate, and ranked byte BPE (a file of
//! ranks, such as `tiktoken.model`, with its split pattern and specials) by `tiktoken-rs`'s core BPE. Either way every id has its
//! bytes, so decoding is exact and [`Decoder`] can release text as it becomes whole.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    env, fmt, fs, io,
    num::ParseIntError,
    path::{Path, PathBuf},
};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use rustc_hash::FxHashMap;
use tiktoken_rs::CoreBPE;

/// Loading, encoding or decoding a tokenizer.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A tokenizer file could not be read.
    #[error("reading {path:?}: {source}")]
    Read {
        /// Input file.
        path: PathBuf,
        /// Original I/O error.
        source: io::Error,
    },
    /// Invalid tokenizer contents.
    #[error("{0}")]
    Format(#[from] FormatError),
    /// The tokenizer does not implement this operation.
    #[error("{0}")]
    Unsupported(#[from] Unsupported),
    /// Encoding input failed.
    #[error("encoding text: {0}")]
    Encode(#[source] tokenizers::Error),
    /// Decoding token IDs failed.
    #[error("decoding tokens: {0}")]
    Decode(#[source] tokenizers::Error),
    /// The normalization sequence could not be built.
    #[error("building a normalizer: {0}")]
    Normalizer(#[source] tokenizers::Error),
    /// A normalizer failed on the input.
    #[error("normalizing text: {0}")]
    Normalize(#[source] tokenizers::Error),
}

/// A tokenizer definition or rank file is invalid.
#[derive(Debug, thiserror::Error)]
pub enum FormatError {
    /// The tokenizer document is invalid JSON.
    #[error("tokenizer JSON: {0}")]
    Json(#[source] serde_json::Error),
    /// The tokenizer library rejected the document.
    #[error("loading tokenizer: {0}")]
    Definition(#[source] tokenizers::Error),
    /// A vocabulary entry has no byte representation.
    #[error("token {id} isn't byte-level: {spelling:?}")]
    Spelling {
        /// Vocabulary index.
        id: u32,
        /// Encoded token.
        spelling: String,
    },
    /// A line has no rank field.
    #[error("line {line} has no rank")]
    MissingRank {
        /// One-based line number.
        line: usize,
    },
    /// The token is not valid base64.
    #[error("token on line {line}: {source}")]
    Base64 {
        /// One-based line number.
        line: usize,
        /// Decoder error.
        source: base64::DecodeError,
    },
    /// A rank is not an unsigned integer.
    #[error("rank on line {line}: {source}")]
    Rank {
        /// One-based line number.
        line: usize,
        /// Integer parser error.
        source: ParseIntError,
    },
    /// Different tokens share one rank.
    #[error("more than one token has rank {0}")]
    DuplicateRank(u32),
    /// The ranked BPE constructor failed.
    #[error("building ranked BPE: {0}")]
    Ranked(#[source] Box<dyn std::error::Error + Send + Sync>),
    /// An index cannot be represented on this host.
    #[error("id {0} past what this host addresses")]
    Address(u32),
}

/// An unsupported tokenizer operation or encoding.
#[derive(Debug, thiserror::Error)]
pub enum Unsupported {
    /// Only byte-level JSON decoders are supported.
    #[error("a tokenizer.json whose decoder isn't byte-level")]
    Decoder,
    /// The JSON implementation always matches control tokens.
    #[error("encoding a tokenizer.json's text with its added tokens as ordinary text")]
    Plain,
    /// Ranked BPE has no spelling table.
    #[error("spellings of ranked BPE")]
    Spelling,
}

/// Read a tokenizer document or rank file.
fn read(path: &Path) -> Result<String> {
    fs::read_to_string(path).map_err(|source| Error::Read {
        path: path.to_owned(),
        source,
    })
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
    /// Each id's bytes.
    bytes: Table,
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
            .field("tokens", &self.count())
            .finish_non_exhaustive()
    }
}

impl Tokens {
    /// Reads a `tokenizer.json`. Its ordinary tokens must decode byte-level (each character one byte, as GPT-2 maps them), which is
    /// what makes every id's bytes known.
    pub fn from_tokenizer_json(path: impl AsRef<Path>) -> Result<Self> {
        let text = read(path.as_ref())?;
        Self::from_tokenizer_json_str(&text)
    }

    /// Reads a `tokenizer.json`'s text.
    pub fn from_tokenizer_json_str(text: &str) -> Result<Self> {
        let file: serde_json::Value = serde_json::from_str(text).map_err(FormatError::Json)?;
        if file["decoder"]["type"] != "ByteLevel" {
            return Err(Unsupported::Decoder.into());
        }
        let tokenizer: tokenizers::Tokenizer = text.parse().map_err(FormatError::Definition)?;
        let unicode = unicode_to_byte();
        let mut bytes = BTreeMap::new();
        let added_tokens = tokenizer.get_added_tokens_decoder();
        for (spelling, id) in tokenizer.get_vocab(false) {
            let raw: Option<Vec<u8>> = spelling.chars().map(|c| unicode.get(&c).copied()).collect();
            // An added token may be in the vocabulary too, as it is spelled; its content is its bytes.
            let raw = match raw {
                Some(raw) => raw,
                None if added_tokens.contains_key(&id) => continue,
                None => {
                    return Err(FormatError::Spelling { id, spelling }.into());
                }
            };
            bytes.insert(id, raw);
        }
        let mut added = HashMap::new();
        let mut special = HashSet::new();
        for (id, token) in added_tokens {
            bytes.insert(id, token.content.clone().into_bytes());
            added.insert(token.content.clone(), id);
            if token.special {
                special.insert(id);
            }
        }
        Ok(Self {
            kind: Kind::Json(Box::new(tokenizer)),
            bytes: Table::new(bytes)?,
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
        let text = read(path.as_ref())?;
        let mut ranks = FxHashMap::default();
        for (n, line) in text
            .lines()
            .enumerate()
            .filter(|(_, line)| !line.is_empty())
        {
            let (token, rank) = line
                .split_once(' ')
                .ok_or(FormatError::MissingRank { line: n + 1 })?;
            let token = STANDARD
                .decode(token)
                .map_err(|source| FormatError::Base64 {
                    line: n + 1,
                    source,
                })?;
            let rank: u32 = rank.parse().map_err(|source| FormatError::Rank {
                line: n + 1,
                source,
            })?;
            ranks.insert(token, rank);
        }
        let specials: FxHashMap<String, u32> = specials.into_iter().collect();
        // CoreBPE requires a one-to-one rank table and panics on collisions.
        let mut bytes = BTreeMap::new();
        for (token, &rank) in &ranks {
            if bytes.insert(rank, token.clone()).is_some() {
                return Err(FormatError::DuplicateRank(rank).into());
            }
        }
        for (spelling, &id) in &specials {
            bytes.insert(id, spelling.clone().into_bytes());
        }
        let names = specials.keys().cloned().collect();
        let core = CoreBPE::new(ranks, specials.clone(), pattern)
            .map_err(|source| FormatError::Ranked(source.into_boxed_dyn_error()))?;
        let special = specials.values().copied().collect();
        Ok(Self {
            kind: Kind::Ranked(Box::new(core), names),
            bytes: Table::new(bytes)?,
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
                .map_err(Error::Encode),
            (Kind::Json(_), Specials::Plain) => Err(Unsupported::Plain.into()),
            (Kind::Ranked(core, names), Specials::Allowed) => {
                let allowed: HashSet<&str> = names.iter().map(String::as_str).collect();
                core.encode(text, &allowed)
                    .map(|(ids, _)| ids)
                    .map_err(|source| Error::Encode(Box::new(source)))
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
            Kind::Json(tokenizer) => (tokenizer.decode(ids, false)).map_err(Error::Decode),
            Kind::Ranked(..) => Ok(self.decode(ids)),
        }
    }

    /// An id's bytes; none for an id not in the vocabulary.
    pub fn bytes(&self, id: u32) -> &[u8] {
        self.bytes.get(id).unwrap_or_default()
    }

    /// Whether `id` is in the vocabulary: below [`len`](Self::len) and not a hole in it.
    pub fn contains(&self, id: u32) -> bool {
        self.bytes.get(id).is_some()
    }

    /// An id's spelling in the vocabulary, as `tokenizer.json` writes it (a byte-level token's characters, an added token's
    /// content); none for an id past it. Ranked BPE has no spellings but its bytes.
    pub fn spelling(&self, id: u32) -> Result<Option<String>> {
        match &self.kind {
            Kind::Json(tokenizer) => Ok(tokenizer.id_to_token(id)),
            Kind::Ranked(..) => Err(Unsupported::Spelling.into()),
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
        self.bytes.len() == 0
    }

    /// How many tokens there are, as the tokenizer counts them: for a `tokenizer.json`, its vocabulary's entries and the added tokens
    /// outside it (transformers' `len(tokenizer)`); for ranked BPE, the ids that are tokens. Neither need be [`len`](Self::len) nor
    /// the number of [`ids`](Self::ids): a gap in the ids makes it fewer than the first, and an added token numbered onto a
    /// vocabulary token's id more than the second.
    pub fn count(&self) -> usize {
        match &self.kind {
            Kind::Json(tokenizer) => tokenizer.get_vocab_size(true),
            Kind::Ranked(..) => self.bytes.count(),
        }
    }

    /// Each id that is a token and its bytes, in order of id.
    pub fn ids(&self) -> impl Iterator<Item = (u32, &[u8])> {
        self.bytes.iter()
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
        let steps = (steps.iter())
            .map(|step| {
                Ok(match step {
                    Normal::Nfkc => W::NFKC(NFKC),
                    Normal::Nfd => W::NFD(NFD),
                    Normal::StripAccents => W::StripAccents(StripAccents),
                    Normal::Lowercase => W::Lowercase(Lowercase),
                    Normal::ReplaceRegex(pattern, with) => W::Replace(
                        Replace::new(ReplacePattern::Regex(pattern.clone()), with.as_str())
                            .map_err(Error::Normalizer)?,
                    ),
                    Normal::Replace(text, with) => W::Replace(
                        Replace::new(text.as_str(), with.as_str()).map_err(Error::Normalizer)?,
                    ),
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
            .map_err(Error::Normalize)?;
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

/// Each id's bytes: a row for every id up to the highest, a hole none; or, where holes would outnumber the tokens, the tokens alone,
/// so that what it holds grows with the tokens, not with their ids.
enum Table {
    Dense {
        rows: Vec<Option<Vec<u8>>>,
        count: usize,
    },
    Sparse {
        tokens: BTreeMap<u32, Vec<u8>>,
        len: usize,
    },
}

impl Table {
    fn new(tokens: BTreeMap<u32, Vec<u8>>) -> Result<Self> {
        let len = match tokens.last_key_value() {
            None => 0,
            Some((&id, _)) => (usize::try_from(id).ok())
                .and_then(|id| id.checked_add(1))
                .ok_or(FormatError::Address(id))?,
        };
        if len > tokens.len().saturating_mul(2) {
            return Ok(Self::Sparse { tokens, len });
        }
        let (mut rows, count) = (vec![None; len], tokens.len());
        for (id, bytes) in tokens {
            rows[id as usize] = Some(bytes);
        }
        Ok(Self::Dense { rows, count })
    }

    fn get(&self, id: u32) -> Option<&[u8]> {
        match self {
            Self::Dense { rows, .. } => rows.get(id as usize)?.as_deref(),
            Self::Sparse { tokens, .. } => tokens.get(&id).map(Vec::as_slice),
        }
    }

    /// One past the highest id.
    fn len(&self) -> usize {
        match self {
            Self::Dense { rows, .. } => rows.len(),
            Self::Sparse { len, .. } => *len,
        }
    }

    fn count(&self) -> usize {
        match self {
            Self::Dense { count, .. } => *count,
            Self::Sparse { tokens, .. } => tokens.len(),
        }
    }

    fn iter(&self) -> impl Iterator<Item = (u32, &[u8])> {
        let (rows, tokens) = match self {
            Self::Dense { rows, .. } => (rows.as_slice(), None),
            Self::Sparse { tokens, .. } => (&[][..], Some(tokens)),
        };
        let dense = (rows.iter().enumerate())
            .filter_map(|(id, row)| Some((u32::try_from(id).ok()?, row.as_deref()?)));
        let sparse = (tokens.into_iter().flatten()).map(|(&id, bytes)| (id, bytes.as_slice()));
        dense.chain(sparse)
    }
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
