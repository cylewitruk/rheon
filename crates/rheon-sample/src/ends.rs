//! The tokens that end a checkpoint's replies.

use std::{
    fs, io,
    path::{Path, PathBuf},
};

use serde_json::Value;

/// The end tokens of the checkpoint in `folder`, read once from the checkpoint: `generation_config.json`'s `eos_token_id`, else
/// `config.json`'s (its own, else its text model's), as transformers' `generate` resolves them; `None` if neither names any. A file that exists but isn't a JSON
/// object, or an id that isn't one, is an error.
pub fn checkpoint_ends(folder: &Path) -> Result<Option<Vec<u32>>, SettingsFileError> {
    let generation = settings(folder, "generation_config.json")?.unwrap_or(Value::Null);
    ends_after(folder, &generation, Fallback::ConfigJson)
}

/// What a checkpoint's end tokens are where its `generation_config.json` names none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fallback<'a> {
    /// `config.json`'s own, else its `text_config`'s: of a config that is the folder's.
    ConfigJson,
    /// These, of a config given in code: the model's own.
    Given(&'a [u32]),
}

/// The end tokens given the checkpoint's `generation_config.json` already read (or null): its own, else `fallback`'s. Empty ends (`[]`)
/// are said, and end nowhere; absent ones pass to the next.
pub fn ends_after(
    folder: &Path,
    generation: &Value,
    fallback: Fallback<'_>,
) -> Result<Option<Vec<u32>>, SettingsFileError> {
    if let Some(ids) = ends_in(generation, "generation_config.json")? {
        return Ok(Some(ids));
    }
    let given = match fallback {
        Fallback::Given(ends) => return Ok(Some(ends.to_vec())),
        Fallback::ConfigJson => settings(folder, "config.json")?,
    };
    match given {
        Some(config) => match ends_in(&config, "config.json")? {
            Some(ids) => Ok(Some(ids)),
            None => ends_in(&config["text_config"], "config.json's text_config"),
        },
        None => Ok(None),
    }
}

/// End tokens from a document or nested configuration section.
fn ends_in(file: &Value, name: &'static str) -> Result<Option<Vec<u32>>, SettingsFileError> {
    let id = |value: &Value| {
        value
            .as_u64()
            .and_then(|id| u32::try_from(id).ok())
            .ok_or_else(|| SettingsFileError::EndToken {
                document: name,
                value: Box::new(value.clone()),
            })
    };
    match &file["eos_token_id"] {
        Value::Null => Ok(None),
        Value::Array(items) => items.iter().map(id).collect::<Result<_, _>>().map(Some),
        single => id(single).map(|id| Some(vec![id])),
    }
}

/// A checkpoint settings document is unreadable or invalid.
#[derive(Debug, thiserror::Error)]
pub enum SettingsFileError {
    /// An end token cannot be represented by a token ID.
    #[error("{document}'s eos_token_id: {value} isn't an id")]
    EndToken {
        /// Settings document or nested section.
        document: &'static str,
        /// Rejected JSON value.
        value: Box<Value>,
    },
    /// Reading the file failed.
    #[error("{path:?}: {source}")]
    Read {
        /// File path.
        path: PathBuf,
        /// Underlying I/O failure.
        source: io::Error,
    },
    /// The document is not valid JSON.
    #[error("{path:?}: {source}")]
    Json {
        /// File path.
        path: PathBuf,
        /// Original parser failure.
        source: serde_json::Error,
    },
    /// The document is not an object.
    #[error("{0:?}: not a JSON object")]
    Object(PathBuf),
}

/// A checkpoint's settings file as a JSON object; `None` if there is none.
pub fn settings(folder: &Path, name: &str) -> Result<Option<Value>, SettingsFileError> {
    let path = folder.join(name);
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(source) => return Err(SettingsFileError::Read { path, source }),
    };
    let file: Value = serde_json::from_slice(&bytes).map_err(|source| SettingsFileError::Json {
        path: path.clone(),
        source,
    })?;
    if !file.is_object() {
        return Err(SettingsFileError::Object(path));
    }
    Ok(Some(file))
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, env};

    use super::*;

    #[test]
    fn generation_config_wins_and_malformed_files_are_errors() {
        let dir = env::temp_dir().join(format!("rheon-ends-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        assert_eq!(checkpoint_ends(&dir).unwrap(), None);
        fs::write(
            dir.join("config.json"),
            r#"{"text_config": {"eos_token_id": 3}}"#,
        )
        .unwrap();
        assert_eq!(checkpoint_ends(&dir).unwrap(), Some(vec![3]));
        fs::write(
            dir.join("config.json"),
            r#"{"eos_token_id": 5, "text_config": {"eos_token_id": 3}}"#,
        )
        .unwrap();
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
        assert_matches!(
            checkpoint_ends(&dir),
            Err(SettingsFileError::EndToken { document: "generation_config.json", value }) if *value == "bad"
        );
        fs::write(dir.join("generation_config.json"), "[]").unwrap();
        assert_matches!(checkpoint_ends(&dir), Err(SettingsFileError::Object(_)));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_given_configs_ends_come_after_generation_configs_and_empty_ones_are_said() {
        let dir = env::temp_dir().join(format!("rheon-given-ends-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), r#"{"eos_token_id": 5}"#).unwrap();
        let given = Fallback::Given(&[8]);
        assert_eq!(
            ends_after(&dir, &Value::Null, given).unwrap(),
            Some(vec![8])
        );
        assert_eq!(
            ends_after(&dir, &Value::Null, Fallback::Given(&[])).unwrap(),
            Some(vec![])
        );

        // Generation's win, even none.
        let generation = serde_json::json!({"eos_token_id": [7]});
        assert_eq!(ends_after(&dir, &generation, given).unwrap(), Some(vec![7]));
        let generation = serde_json::json!({"eos_token_id": []});
        assert_eq!(ends_after(&dir, &generation, given).unwrap(), Some(vec![]));
        let config = Fallback::ConfigJson;
        assert_eq!(ends_after(&dir, &generation, config).unwrap(), Some(vec![]));
        fs::remove_dir_all(&dir).unwrap();
    }
}
