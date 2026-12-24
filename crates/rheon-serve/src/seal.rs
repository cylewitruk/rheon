//! Reasoning sealed for the client to hold: XChaCha20-Poly1305 under the server's key, the served model's id as associated data, a
//! fresh nonce per seal carried before the sealed text, all in standard base64.

use std::fmt;
#[cfg(test)]
use std::sync::atomic::{AtomicU64, Ordering};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use chacha20poly1305::{
    KeyInit as _, XChaCha20Poly1305, XNonce,
    aead::{Aead as _, Payload},
};

/// A failure obtaining randomness or sealing reasoning.
#[derive(Debug, thiserror::Error)]
pub enum SealError {
    /// The system could not provide a key or nonce.
    #[error("obtaining randomness for reasoning: {0}")]
    Random(#[from] getrandom::Error),
    /// The authenticated encryption operation failed.
    #[error("sealing reasoning: {0}")]
    Encrypt(#[from] chacha20poly1305::Error),
    /// A test source declined to issue a nonce.
    #[cfg(test)]
    #[error("no nonce")]
    MissingNonce,
}

/// A nonce's length.
const NONCE: usize = 24;

/// Where nonces come from: the OS; in tests, a count, or nowhere, to fail.
#[derive(Debug)]
enum Nonces {
    /// Random.
    Random,
    /// Numbered in order from 0.
    #[cfg(test)]
    Counted(AtomicU64),
    /// None: sealing fails.
    #[cfg(test)]
    Failing,
}

/// A key that seals reasoning, which `Debug` doesn't show.
#[derive(Clone, Copy)]
pub struct SealingKey(pub [u8; 32]);

impl fmt::Debug for SealingKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SealingKey(..)")
    }
}

/// A key from the OS's random source.
fn own_key() -> Result<[u8; 32], SealError> {
    let mut key = [0; 32];
    getrandom::fill(&mut key)?;
    Ok(key)
}

/// Seals and opens reasoning for one served model.
pub struct Sealer {
    cipher: XChaCha20Poly1305,
    model: String,
    nonces: Nonces,
}

impl Sealer {
    /// A sealer under `key`, or a key of its own; for the served model `model`. Its nonces are random.
    pub fn new(key: Option<SealingKey>, model: &str) -> Result<Self, SealError> {
        Self::with(key, model, Nonces::Random)
    }

    fn with(key: Option<SealingKey>, model: &str, nonces: Nonces) -> Result<Self, SealError> {
        let key = key.map_or_else(own_key, |key| Ok(key.0))?;
        Ok(Self {
            cipher: XChaCha20Poly1305::new(&key.into()),
            model: model.to_owned(),
            nonces,
        })
    }

    /// A sealer that fails to seal.
    #[cfg(test)]
    pub fn failing() -> Self {
        Self::with(Some(SealingKey([0; 32])), "made", Nonces::Failing).unwrap()
    }

    /// `text`, sealed.
    pub fn seal(&self, text: &str) -> Result<String, SealError> {
        let mut nonce = [0; NONCE];
        match &self.nonces {
            Nonces::Random => getrandom::fill(&mut nonce)?,
            #[cfg(test)]
            Nonces::Counted(next) => {
                nonce[..8].copy_from_slice(&next.fetch_add(1, Ordering::Relaxed).to_le_bytes());
            }
            #[cfg(test)]
            Nonces::Failing => return Err(SealError::MissingNonce),
        }
        let sealed = self.cipher.encrypt(
            XNonce::from_slice(&nonce),
            Payload {
                msg: text.as_bytes(),
                aad: self.model.as_bytes(),
            },
        )?;
        Ok(STANDARD.encode([&nonce[..], &sealed].concat()))
    }

    /// The text sealed in `envelope`, if it opens: sealed by this server's key, for this model.
    pub fn open(&self, envelope: &str) -> Option<String> {
        let bytes = STANDARD.decode(envelope).ok()?;
        let (nonce, sealed) = bytes.split_at_checked(NONCE)?;
        let text = self
            .cipher
            .decrypt(
                XNonce::from_slice(nonce),
                Payload {
                    msg: sealed,
                    aad: self.model.as_bytes(),
                },
            )
            .ok()?;
        String::from_utf8(text).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counted() -> Nonces {
        Nonces::Counted(AtomicU64::new(0))
    }

    #[test]
    fn what_is_sealed_opens_only_under_its_key_and_model() {
        let sealer = Sealer::with(Some(SealingKey([7; 32])), "made", counted()).unwrap();
        let envelope = sealer.seal("why").unwrap();
        assert_eq!(sealer.open(&envelope).as_deref(), Some("why"));
        // Counted nonces make the same bytes.
        let again = Sealer::with(Some(SealingKey([7; 32])), "made", counted()).unwrap();
        assert_eq!(again.seal("why").unwrap(), envelope);
        let other_key = Sealer::with(Some(SealingKey([8; 32])), "made", counted()).unwrap();
        let other_model = Sealer::with(Some(SealingKey([7; 32])), "other", counted()).unwrap();
        assert_eq!(other_key.open(&envelope), None);
        assert_eq!(other_model.open(&envelope), None);
        assert_eq!(sealer.open("not base64!"), None);
        assert_eq!(sealer.open(&STANDARD.encode([0; 8])), None);
        // A key of its own, and random nonces: two seals of one text differ, and each opens.
        let own = Sealer::new(None, "made").unwrap();
        let (a, b) = (own.seal("why").unwrap(), own.seal("why").unwrap());
        assert_ne!(a, b);
        assert_eq!(
            (own.open(&a), own.open(&b)),
            (Some("why".into()), Some("why".into()))
        );
    }
}
