//! The `train_plain_f32` fixture's update, which training tests share.

use rheon_testing::fixtures;
use rheon_train::Example;

/// The fixture's update: two sequences with their targets and masks.
pub fn update() -> Vec<Example> {
    (0..2)
        .map(|n| {
            let floats = |name: &str| -> Vec<f32> {
                fixtures!("train_plain_f32", &format!("seq{n}.{name}"))
            };
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "token ids the fixture keeps as floats"
            )]
            let ids = |values: Vec<f32>| values.into_iter().map(|v| v as u32).collect();
            Example {
                tokens: ids(floats("tokens")),
                targets: ids(floats("targets")),
                mask: floats("mask").into_iter().map(|m| m != 0.0).collect(),
            }
        })
        .collect()
}
