//! A made-up checkpoint of three small experts, shared by this crate's tests.
#![allow(dead_code, reason = "each test uses a part of it")]

use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
    process,
    sync::Arc,
};

use rheon_core::{
    Activations, DType, Dense, Expert, ExpertCatalog, ExpertKey, Set, TensorDesc, TensorSource,
    TensorView,
};
use rheon_weights_safetensors::write;

/// Two matrices: two rows of three bytes, and one of four.
pub struct Two;

impl Expert for Two {
    type Params = ();

    fn shapes((): &()) -> Vec<[usize; 2]> {
        vec![[2, 3], [1, 4]]
    }

    fn activations((): &()) -> Activations {
        Activations {
            dtype: DType::U8,
            width: 3,
        }
    }
}

pub type Experts = Set<Two, Dense, ()>;

pub const SHAPES: [[usize; 2]; 2] = [[2, 3], [1, 4]];

/// Expert `expert`'s tensor `matrix` ("a" or "b"), its shape and bytes.
pub fn tensor(expert: u8, matrix: usize) -> (String, TensorDesc, Vec<u8>) {
    let name = format!("e{expert}{}.weight", ["a", "b"][matrix]);
    let shape = SHAPES[matrix];
    let bytes =
        (0..shape[0] * shape[1]).map(|i| expert * 32 + u8::try_from(matrix * 16 + i).unwrap());
    (name, TensorDesc::new(DType::U8, shape), bytes.collect())
}

/// Tensors in memory.
pub struct Source(pub HashMap<String, (TensorDesc, Vec<u8>)>);

impl TensorSource for Source {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (desc, bytes) = self.0.get(name)?;
        TensorView::new(desc.clone(), bytes).ok()
    }
}

/// Three experts of layer 0, all of whose tensors are known.
pub fn catalog() -> Arc<ExpertCatalog<Experts>> {
    let all = (0..3).flat_map(|e| (0..2).map(move |m| tensor(e, m)));
    let source = Source(
        all.map(|(name, desc, bytes)| (name, (desc, bytes)))
            .collect(),
    );
    let names: Vec<Vec<String>> = (0..3)
        .map(|e| vec![format!("e{e}a"), format!("e{e}b")])
        .collect();
    let mut catalog = ExpertCatalog::default();
    catalog.add(&Dense, &source, 0, (), &names).unwrap();
    Arc::new(catalog)
}

pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("rheon-ssd-{name}-{}", process::id()));
        drop(fs::remove_dir_all(&dir));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    /// A file of `tensors`, each of an expert and a matrix, with `desc` in place of a tensor's own if given.
    pub fn put(&self, file: &str, tensors: &[(u8, usize, Option<TensorDesc>)]) {
        let tensors: Vec<_> = (tensors.iter())
            .map(|&(e, m, ref desc)| {
                let (name, own, bytes) = tensor(e, m);
                (name, desc.clone().unwrap_or(own), bytes)
            })
            .collect();
        let views = (tensors.iter()).map(|(name, desc, bytes)| {
            (name.as_str(), TensorView::new(desc.clone(), bytes).unwrap())
        });
        fs::write(self.0.join(file), write(views, &BTreeMap::new()).unwrap()).unwrap();
    }

    /// Experts 0 and 1 over two files, without expert 2.
    pub fn checkpoint(name: &str) -> Self {
        let dir = Self::new(name);
        dir.put("a.safetensors", &[(0, 0, None), (0, 1, None), (1, 0, None)]);
        dir.put("b.safetensors", &[(1, 1, None)]);
        dir
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        drop(fs::remove_dir_all(&self.0));
    }
}

pub const fn key(expert: u16) -> ExpertKey {
    ExpertKey { layer: 0, expert }
}

/// Expert `expert`'s record.
pub fn record(catalog: &ExpertCatalog<Experts>, expert: u8) -> Vec<u8> {
    let [a, b] = [0, 1].map(|m| tensor(expert, m).2);
    catalog
        .layout(key(expert.into()))
        .unwrap()
        .pack([&a[..], &b[..]])
        .unwrap()
}
