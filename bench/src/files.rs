//! The inputs' files, read again.

use std::{collections::BTreeSet, fmt::Display, path::Path};

use rheon_bench::{Error, Result};
use rheon_core::{DType, TensorDesc, TensorSource, TensorView};
use rheon_weights_safetensors::Safetensors;
use serde_json::{Value, json};

/// `error` for the harness.
pub fn told(error: impl Display) -> Error {
    Error::new(error.to_string())
}

/// A tensor that a file has to have.
pub fn tensor<'a, S: AsRef<[u8]>>(file: &'a Safetensors<S>, name: &str) -> Result<TensorView<'a>> {
    file.get(name)
        .ok_or_else(|| Error::new(format!("no {name} in the inputs")))
}

/// Experts' tensors, each a part of one that is stacked over all of them. Expert 3's gate has its scales in `3.gate.scales`.
pub struct Stacked<S>(pub Safetensors<S>);

impl<S: AsRef<[u8]>> TensorSource for Stacked<S> {
    fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (expert, name) = name.split_once('.')?;
        let expert: usize = expert.parse().ok()?;
        let stacked = self.0.get(name)?;
        let [experts, shape @ ..] = &stacked.desc().shape[..] else {
            return None;
        };
        if expert >= *experts {
            return None;
        }
        let desc = TensorDesc::new(stacked.desc().dtype, shape);
        let size = desc.byte_len();
        // All views are of the file, which `self` holds.
        let bytes = stacked.bytes().get(expert * size..(expert + 1) * size)?;
        TensorView::new(desc, bytes).ok()
    }
}

/// What each sample does.
pub struct Trace {
    file: Safetensors<Vec<u8>>,
    /// How many samples there are.
    pub samples: usize,
    /// Rows of each.
    pub rows: usize,
    /// Picks of a row.
    pub top: usize,
    batches: usize,
}

impl Trace {
    /// The trace in `folder`.
    pub fn read(folder: &Path) -> Result<Self> {
        let file = Safetensors::read(&folder.join("trace.safetensors")).map_err(told)?;
        let shape = tensor(&file, "picks")?.desc().shape.clone();
        let [samples, rows, top] = shape[..] else {
            return Err(Error::new("picks that aren't by sample, row and place"));
        };
        let batches = tensor(&file, "x")?.desc().shape[0];
        Ok(Self {
            file,
            samples,
            rows,
            top,
            batches,
        })
    }

    /// The words of sample `id` in tensor `name`.
    fn words(&self, name: &str, id: usize) -> Result<Vec<[u8; 4]>> {
        let words = tensor(&self.file, name)?.bytes().as_chunks().0;
        let each = self.rows * self.top;
        let own = words.get(id * each..(id + 1) * each);
        Ok(own
            .ok_or_else(|| Error::new(format!("no sample {id}")))?
            .to_vec())
    }

    /// Its picks, row by row.
    pub fn picks(&self, id: usize) -> Result<Vec<u32>> {
        let words = self.words("picks", id)?;
        Ok(words.into_iter().map(u32::from_le_bytes).collect())
    }

    /// Their weights.
    pub fn weights(&self, id: usize) -> Result<Vec<f32>> {
        let words = self.words("weights", id)?;
        Ok(words.into_iter().map(f32::from_le_bytes).collect())
    }

    /// Which of the rows' batches sample `id` has.
    pub const fn batch(&self, id: usize) -> usize {
        id % self.batches
    }

    /// Every batch of rows.
    pub fn batches(&self) -> Result<Vec<TensorView<'_>>> {
        let x = tensor(&self.file, "x")?;
        let desc = TensorDesc::new(x.desc().dtype, &x.desc().shape[1..]);
        let size = desc.byte_len();
        // Copied views of the one tensor's bytes.
        let bytes = x.bytes();
        (0..self.batches)
            .map(|batch| {
                let own = &bytes[batch * size..][..size];
                TensorView::new(desc.clone(), own).map_err(told)
            })
            .collect()
    }

    /// The route of sample `id` in the form that a router's kernel writes it: for each row its picks, then their weights.
    pub fn route(&self, id: usize) -> Result<Vec<u8>> {
        let (picks, weights) = (self.picks(id)?, self.weights(id)?);
        let rows = picks.chunks(self.top).zip(weights.chunks(self.top));
        Ok(rows
            .flat_map(|(picks, weights)| {
                let picks = picks.iter().flat_map(|p| p.to_le_bytes());
                picks.chain(weights.iter().flat_map(|w| w.to_le_bytes()))
            })
            .collect())
    }

    /// How much of a layer, whose records have `size` bytes, the samples touch.
    pub fn touched(&self, size: usize) -> Result<Value> {
        let mut all = BTreeSet::<u32>::new();
        let (mut each, mut again) = (0, 0);
        let mut before = BTreeSet::new();
        for id in 0..self.samples {
            let own: BTreeSet<u32> = self.picks(id)?.into_iter().collect();
            each += own.len();
            again += own.intersection(&before).count();
            all.extend(&own);
            before = own;
        }
        let per_sample = each as f64 / self.samples as f64;
        Ok(json!({
            "experts": all.len(),
            "experts_per_sample": per_sample,
            "bytes_per_sample": per_sample * size as f64,
            "also_in_the_sample_before": again as f64 / each as f64,
        }))
    }

    /// Type of the rows.
    pub fn dtype(&self) -> Result<DType> {
        Ok(tensor(&self.file, "x")?.desc().dtype)
    }
}
