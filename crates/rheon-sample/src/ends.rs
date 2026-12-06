//! The tokens that end a checkpoint's replies.

use std::{fs, path::Path};

use serde_json::Value;

/// The end tokens of the checkpoint in `folder`, read once from the checkpoint: `generation_config.json`'s `eos_token_id`, else
/// `config.json`'s, as transformers' `generate` resolves them; `None` if neither names any.
pub fn checkpoint_ends(folder: &Path) -> Option<Vec<u32>> {
    let read = |name: &str| -> Option<Value> {
        serde_json::from_str(&fs::read_to_string(folder.join(name)).ok()?).ok()
    };
    let ends = |file: Option<Value>| file.and_then(|file| ids(&file["eos_token_id"]));
    ends(read("generation_config.json")).or_else(|| ends(read("config.json")))
}

fn ids(value: &Value) -> Option<Vec<u32>> {
    let id = |value: &Value| value.as_u64().and_then(|id| u32::try_from(id).ok());
    match value {
        Value::Array(items) => Some(items.iter().filter_map(id).collect()),
        single => id(single).map(|id| vec![id]),
    }
}

#[cfg(test)]
mod tests {
    use std::env;

    use super::*;

    #[test]
    fn generation_config_wins_over_config() {
        let dir = env::temp_dir().join(format!("rheon-ends-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), r#"{"eos_token_id": 5}"#).unwrap();
        assert_eq!(checkpoint_ends(&dir), Some(vec![5]));
        fs::write(
            dir.join("generation_config.json"),
            r#"{"eos_token_id": [7, 5]}"#,
        )
        .unwrap();
        assert_eq!(checkpoint_ends(&dir), Some(vec![7, 5]));
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(checkpoint_ends(&dir), None);
    }
}
