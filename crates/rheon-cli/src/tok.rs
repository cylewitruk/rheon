//! `.tok` files: ids in decimal, separated by white space, one a line as written; a JSON array of ids is read too.

use std::{fmt::Write as _, fs, path::Path};

use crate::Failure;

/// The ids in `path`.
pub fn read(path: &Path) -> Result<Vec<u32>, Failure> {
    let text = fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
    parse(&text).map_err(|error| format!("{}: {error}", path.display()).into())
}

/// The ids in `text`.
pub fn parse(text: &str) -> Result<Vec<u32>, Failure> {
    if text.trim_start().starts_with('[') {
        return Ok(serde_json::from_str(text)?);
    }
    (text.split_whitespace())
        .map(|id| {
            id.parse()
                .map_err(|error| format!("an id {id:?}: {error}").into())
        })
        .collect()
}

/// `ids`, one a line.
pub fn written(ids: &[u32]) -> String {
    ids.iter().fold(String::new(), |mut out, id| {
        let _ = writeln!(out, "{id}");
        out
    })
}

/// Writes `ids` to `path`.
pub fn write(path: &Path, ids: &[u32]) -> Result<(), Failure> {
    fs::write(path, written(ids)).map_err(|error| format!("{}: {error}", path.display()).into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_read_as_written_and_as_json() {
        let ids = [3, 1, 4_294_967_295];
        assert_eq!(parse(&written(&ids)).unwrap(), ids);
        assert_eq!(parse(" 3\t1  4294967295\n").unwrap(), ids);
        assert_eq!(parse("[3, 1, 4294967295]").unwrap(), ids);
        assert!(parse("3 x").is_err());
        assert!(parse("4294967296").is_err());
    }
}
