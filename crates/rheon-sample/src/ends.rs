//! The tokens that end a checkpoint's replies.

use std::{fs, io, path::Path};

use rheon_core::{Error, Result};
use serde_json::Value;

/// The end tokens of the checkpoint in `folder`, read once from the checkpoint: `generation_config.json`'s `eos_token_id`, else
/// `config.json`'s, as transformers' `generate` resolves them; `None` if neither names any. A file that exists but isn't a JSON
/// object, or an id that isn't one, is an error.
pub fn checkpoint_ends(folder: &Path) -> Result<Option<Vec<u32>>> {
    for name in ["generation_config.json", "config.json"] {
        if let Some(file) = settings(folder, name)?
            && let Some(ids) = ids(&file["eos_token_id"])
                .map_err(|what| Error::InvalidConfig(format!("{name}'s eos_token_id: {what}")))?
        {
            return Ok(Some(ids));
        }
    }
    Ok(None)
}

/// A checkpoint's settings file as a JSON object; `None` if there is none.
pub fn settings(folder: &Path, name: &str) -> Result<Option<Value>> {
    let wrong = |what: String| Error::InvalidConfig(format!("{name}: {what}"));
    let text = match fs::read_to_string(folder.join(name)) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(wrong(error.to_string())),
    };
    let file: Value = serde_json::from_str(&text).map_err(|error| wrong(error.to_string()))?;
    if !file.is_object() {
        return Err(wrong("not a JSON object".into()));
    }
    Ok(Some(file))
}

/// Ids, as one or a list; `None` if absent.
fn ids(value: &Value) -> std::result::Result<Option<Vec<u32>>, String> {
    let id = |value: &Value| {
        value
            .as_u64()
            .and_then(|id| u32::try_from(id).ok())
            .ok_or_else(|| format!("{value} isn't an id"))
    };
    match value {
        Value::Null => Ok(None),
        Value::Array(items) => items
            .iter()
            .map(id)
            .collect::<std::result::Result<_, _>>()
            .map(Some),
        single => id(single).map(|id| Some(vec![id])),
    }
}

#[cfg(test)]
mod tests {
    use std::env;

    use super::*;

    #[test]
    fn generation_config_wins_and_malformed_files_are_errors() {
        let dir = env::temp_dir().join(format!("rheon-ends-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        assert_eq!(checkpoint_ends(&dir).unwrap(), None);
        fs::write(dir.join("config.json"), r#"{"eos_token_id": 5}"#).unwrap();
        assert_eq!(checkpoint_ends(&dir).unwrap(), Some(vec![5]));
        fs::write(
            dir.join("generation_config.json"),
            r#"{"eos_token_id": [7, 5]}"#,
        )
        .unwrap();
        assert_eq!(checkpoint_ends(&dir).unwrap(), Some(vec![7, 5]));
        fs::write(
            dir.join("generation_config.json"),
            r#"{"eos_token_id": ["bad"]}"#,
        )
        .unwrap();
        assert!(checkpoint_ends(&dir).is_err());
        fs::write(dir.join("generation_config.json"), "[]").unwrap();
        assert!(checkpoint_ends(&dir).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }
}
