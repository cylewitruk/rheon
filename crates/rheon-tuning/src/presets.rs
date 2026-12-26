//! What a model's preset says for one backend, in TOML, over what the preset in its family's crate says for any.

/// GLM-5.3-Flash's, on Metal.
pub const GLM5_FLASH_ON_METAL: &str = include_str!("../presets/glm5-flash.metal.toml");

/// Qwen4's with experts, on Metal.
pub const QWEN4_ON_METAL: &str = include_str!("../presets/qwen4.metal.toml");

/// Qwen4's without experts, on Metal.
pub const QWEN4_DENSE_ON_METAL: &str = include_str!("../presets/qwen4-dense.metal.toml");

/// DeepSeek-V4.1's, on Metal.
pub const DEEPSEEK4_ON_METAL: &str = include_str!("../presets/deepseek4.metal.toml");
