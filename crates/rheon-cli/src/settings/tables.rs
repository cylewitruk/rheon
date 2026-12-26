//! `[tables]`, which says where the tables of a model's parts are, such as n-grams'.

use rheon::builder::Tables;
use rheon_settings::Section;
use serde::{Deserialize, Serialize};

use super::{Kib, Memory, Mib};

/// `[tables]`.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct Tuning {
    /// Whether their rows are read from the files of the model's folder, as unless said otherwise, rather than the tables read into memory.
    pub on_disk: Option<bool>,
    /// KiB read around each row, aligned to its file.
    pub window_kb: Kib,
    /// Threads that read.
    pub threads: usize,
    /// MiB of rows kept in memory.
    pub cache_mib: Mib,
}

/// The builder's.
impl Default for Tuning {
    fn default() -> Self {
        let tables = Tables::on_disk();
        Self {
            on_disk: None,
            window_kb: Memory(tables.window_kib()),
            threads: tables.threads(),
            cache_mib: Memory(tables.cache_mib()),
        }
    }
}

impl Section for Tuning {
    const NAME: &'static str = "tables";
}

impl Tuning {
    /// Where they are, for a model that has a folder.
    pub fn tables(self) -> Tables {
        if self.on_disk == Some(false) {
            return Tables::in_memory();
        }
        let tables = Tables::on_disk()
            .with_window_kib(self.window_kb.into())
            .with_threads(self.threads)
            .with_cache_mib(self.cache_mib.into());
        tables.into()
    }
}

#[cfg(test)]
mod tests {
    use rheon_settings::{Layers, Settings};

    use super::*;
    use crate::settings::testing::read;

    #[test]
    fn tables_are_where_their_section_says() {
        let told = |changes: &[&str]| read(changes, Settings::section::<Tuning>).tables();
        assert_eq!(told(&[]), Tables::on_disk().into());
        assert_eq!(told(&["tables.on_disk=false"]), Tables::in_memory());

        let tuned = told(&[
            "tables.window_kb=8",
            "tables.threads=2",
            "tables.cache_mib=1",
        ]);
        let wanted = Tables::on_disk().with_window_kib(8).with_threads(2);
        assert_eq!(tuned, wanted.with_cache_mib(1).into());

        // More than can be addressed is refused by name.
        for name in ["tables.window_kb", "tables.cache_mib"] {
            let layers = Layers::new().change(&format!("{name}={}", 1_u64 << 60));
            let mut settings = layers.unwrap().settings().unwrap();
            let error = settings.section::<Tuning>().unwrap_err().to_string();
            assert!(error.contains(name), "{error}");
        }
    }
}
