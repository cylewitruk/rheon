//! The settings measured for each model, in TOML. A preset is a program's first layer, followed by its values for the backend in use. A host
//! adds its own memory budget and paths.

/// GLM-5.3-Flash's, on two Apple hosts.
pub const GLM5_FLASH: &str = include_str!("../presets/glm5-flash.toml");

/// GLM-5.3-Flash's, on Metal.
pub const GLM5_FLASH_ON_METAL: &str = include_str!("../presets/glm5-flash.metal.toml");

/// Qwen4's with experts, on Apple hosts.
pub const QWEN4: &str = include_str!("../presets/qwen4.toml");

/// Qwen4's with experts, on Metal.
pub const QWEN4_ON_METAL: &str = include_str!("../presets/qwen4.metal.toml");

/// Qwen4's without experts.
pub const QWEN4_DENSE: &str = include_str!("../presets/qwen4-dense.toml");

/// Qwen4's without experts, on Metal.
pub const QWEN4_DENSE_ON_METAL: &str = include_str!("../presets/qwen4-dense.metal.toml");
