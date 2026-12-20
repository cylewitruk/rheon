//! Op families: the traits a backend implements, their default compositions, and the weight, state and shape
//! descriptions they take. A module a family; a model's bounds name the families it needs.
//!
//! | Module | Families |
//! | ---- | ---- |
//! | [`base`] | Matrices, embeddings, norms and choosing tokens |
//! | [`embed`] | Embeddings beside a token's own |
//! | [`attn`] | Attention |
//! | [`ssm`] | Recurrent layers |
//! | [`ffn`] | Dense feed-forward layers |
//! | [`moe`] | Mixtures of experts |
//! | [`residual`] | Residuals |

#![forbid(unsafe_code)]

pub mod attn;
pub mod base;
pub mod embed;
pub mod ffn;
pub mod moe;
pub mod residual;
pub mod ssm;
#[cfg(feature = "testing")]
pub mod testing;
