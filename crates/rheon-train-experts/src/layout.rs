//! Portable registration of an owning endpoint and its projection records.

use std::collections::BTreeMap;

use rheon_core::{Error, ExpertKey, ProductKey, Result};
use rheon_layers::ffn::Projection;
use rheon_parallel_expert::UpdateError;
use serde::{Deserialize, Serialize};

/// A trainable projection of an expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Product {
    /// The expert whose base record contains the projection.
    pub key: ExpertKey,
    /// Which projection to adapt.
    pub projection: Projection,
}

impl Product {
    /// The projection's address in an owner term file.
    pub fn address(self) -> Result<ProductKey> {
        let part = match self.projection {
            Projection::Gate => "gate",
            Projection::Up => "up",
            Projection::Down => "down",
        };
        ProductKey::new([
            "experts".to_string(),
            self.key.layer.to_string(),
            self.key.expert.to_string(),
            part.to_string(),
        ])
    }

    /// A projection's address in a portable owner descriptor.
    fn parse(address: &str) -> Option<Self> {
        let path = ProductKey::parse(address).ok()?;
        let [experts, layer, expert, projection] = path.segments() else {
            return None;
        };
        if experts != "experts" {
            return None;
        }
        let projection = match projection.as_str() {
            "gate" => Projection::Gate,
            "up" => Projection::Up,
            "down" => Projection::Down,
            _ => return None,
        };
        Some(Self {
            key: ExpertKey {
                layer: layer.parse().ok()?,
                expert: expert.parse().ok()?,
            },
            projection,
        })
    }
}

/// The dimensions and parameter storage of one configured term.
pub struct Slot {
    /// Its projection.
    pub product: Product,
    /// Matrix dimensions, output then input.
    pub shape: [usize; 2],
    /// Byte counts of the trainable tensors in their term-defined order.
    pub parameters: Vec<usize>,
    /// Settings that determine the term's shape or arithmetic.
    pub configuration: BTreeMap<&'static str, String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProjectionLayout {
    address: String,
    shape: [usize; 2],
    parameters: Vec<usize>,
    configuration: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    term: String,
    slots: Vec<ProjectionLayout>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Registration {
    format: u8,
    rank: u16,
    instance: u64,
    profile: Profile,
}

/// An owner's lifetime identity and stable term layout, readable without device materialization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    registered: Registration,
    products: Vec<Product>,
    bytes: Vec<u8>,
}

impl Layout {
    /// Registers a new owner, with no device objects in its portable output.
    pub(super) fn register(rank: u16, term: &str, slots: Vec<Slot>) -> Result<Self> {
        let instance = rheon_weights_safetensors::nonce().map_err(Error::backend)?;
        let slots = slots
            .into_iter()
            .map(|slot| {
                Ok(ProjectionLayout {
                    address: slot.product.address()?.to_string(),
                    shape: slot.shape,
                    parameters: slot.parameters,
                    configuration: slot
                        .configuration
                        .into_iter()
                        .map(|(key, value)| (key.into(), value))
                        .collect(),
                })
            })
            .collect::<Result<_>>()?;
        Self::validated(Registration {
            format: 1,
            rank,
            instance,
            profile: Profile {
                term: term.to_owned(),
                slots,
            },
        })
    }

    /// Decodes a portable owner descriptor, validating its tag, addresses and shapes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let registered = serde_json::from_slice(bytes).map_err(Error::mismatch)?;
        Self::validated(registered)
    }

    /// Validates and stores the canonical descriptor.
    fn validated(registered: Registration) -> Result<Self> {
        if registered.format != 1 || registered.profile.term.is_empty() {
            return Err(Error::mismatch(UpdateError::Layout));
        }
        let mut products = Vec::with_capacity(registered.profile.slots.len());
        for slot in &registered.profile.slots {
            let product = Product::parse(&slot.address)
                .ok_or_else(|| Error::mismatch(UpdateError::Layout))?;
            if products.last().is_some_and(|last| last >= &product)
                || product.address()?.to_string() != slot.address
                || slot.shape.contains(&0)
            {
                return Err(Error::mismatch(UpdateError::Layout));
            }
            products.push(product);
        }
        let bytes = serde_json::to_vec(&registered).map_err(Error::contract)?;
        Ok(Self {
            registered,
            products,
            bytes,
        })
    }

    /// The rank whose catalog and store supply these projections.
    pub fn rank(&self) -> u16 {
        self.registered.rank
    }

    /// This owning endpoint's lifetime identity.
    pub fn instance(&self) -> u64 {
        self.registered.instance
    }

    /// Which projection records the owner holds.
    pub fn products(&self) -> &[Product] {
        &self.products
    }

    /// The exact descriptor expected at the link's owning end.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The off-device name of the kind of term.
    pub fn kind(&self) -> &str {
        &self.registered.profile.term
    }

    /// The stable checkpoint layout, separate from the live endpoint identity.
    pub(super) fn profile(&self) -> Result<String> {
        serde_json::to_string(&self.registered.profile).map_err(Error::contract)
    }
}
