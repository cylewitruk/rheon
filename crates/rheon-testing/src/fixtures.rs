//! A crate's fixture files.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use rheon_core::{Backend, DType, TensorSource as _, TensorView};
use rheon_weights_safetensors::Safetensors;

/// The fixture folder of the crate that calls it; or, of its file `{file}.safetensors`, the tensor `name` as `f32`s.
#[macro_export]
macro_rules! fixtures {
    () => {
        $crate::fixtures::Fixtures::of(env!("CARGO_MANIFEST_DIR"))
    };
    ($file:expr, $name:expr) => {
        $crate::fixtures!().floats($file, $name)
    };
}

/// A folder of fixtures.
#[derive(Clone, Debug)]
pub struct Fixtures(PathBuf);

impl Fixtures {
    /// Those of the crate whose manifest is in `manifest_dir`: its `tests/fixtures`.
    pub fn of(manifest_dir: &str) -> Self {
        Self(Path::new(manifest_dir).join("tests/fixtures"))
    }

    /// Those of the crate `name` in the folder beside this crate's. A crate finds its own with [`fixtures!`](crate::fixtures!).
    pub fn of_crate(name: &str) -> Self {
        Self::of(&format!("{}/../{name}", env!("CARGO_MANIFEST_DIR")))
    }

    /// Where the file `name` is.
    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    /// The file `{file}.safetensors`.
    pub fn file(&self, file: &str) -> Safetensors<Vec<u8>> {
        Safetensors::read(&self.path(&format!("{file}.safetensors"))).unwrap()
    }

    /// Tensor `name` of the file `{file}.safetensors`, as `f32`s.
    pub fn floats(&self, file: &str, name: &str) -> Vec<f32> {
        self.file(file).require(name).unwrap().to_f32s().unwrap()
    }

    /// Case `case` of the file `{file}.safetensors`, in the type named.
    pub fn case(&self, file: &str, case: &str, (name, dtype): (&str, DType)) -> Case {
        Case {
            file: Arc::new(self.file(file)),
            key: format!("{case}.{name}"),
            dtype,
        }
    }
}

/// A case of a fixture, in one type.
pub struct Case {
    /// The file it is in.
    pub file: Arc<Safetensors<Vec<u8>>>,
    /// What its tensors' names start with.
    pub key: String,
    /// The type of its activations.
    pub dtype: DType,
}

impl Case {
    /// Its tensor `name`.
    pub fn tensor(&self, name: &str) -> TensorView<'_> {
        self.file.require(&format!("{}.{name}", self.key)).unwrap()
    }

    /// Its tensor `name`, as `f32`s.
    pub fn floats(&self, name: &str) -> Vec<f32> {
        self.tensor(name).to_f32s().unwrap()
    }

    /// Its tensor `name`, of 32-bit integers.
    pub fn ints(&self, name: &str) -> Vec<u32> {
        let tensor = self.tensor(name);
        let words = tensor.bytes().as_chunks().0.iter();
        words.map(|&w| u32::from_le_bytes(w)).collect()
    }

    /// Its tensor `name`, in a buffer.
    pub fn buffer<B: Backend>(&self, backend: &B, name: &str) -> B::Buffer {
        backend.upload(&self.tensor(name)).unwrap()
    }
}
