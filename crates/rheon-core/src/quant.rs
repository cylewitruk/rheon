//! Weight quantization formats.

/// A weight quantization format. Op families are generic over it, so a backend opts into each format.
pub trait QuantFormat: Send + Sync + 'static {
    /// Short name, for diagnostics.
    const NAME: &'static str;
}

/// Unquantized weights, stored in the tensor's own dtype.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Dense;

impl QuantFormat for Dense {
    const NAME: &'static str = "dense";
}
