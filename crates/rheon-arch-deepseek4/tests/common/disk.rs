//! The made-up DeepSeek-V4.1 with its experts and n-gram tables read from disk, as the checkpoint stores them: the bytes of the model
//! with every expert resident and its tables in memory.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process, slice,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use rheon_arch_deepseek4::{Config, Experts};
use rheon_core::{Profile, Sequence};
use rheon_experts::OnDemand;
use rheon_experts_ssd::{DiskRows, Disks, Reading, Safetensors};
use rheon_quant_fp::{BlockFloat, ScaledRows};

use super::{
    fixture, fixtures,
    whole::{Model, Runs, bits, loaded_with, logits_seen, logits_seen_of, profiled},
};

/// The made-up model, its experts loaded from disk as routes pick them, its tables' rows read from disk.
pub type FromDisk<B> =
    Model<B, OnDemand<B, Disks<Experts<BlockFloat>>>, ScaledRows<DiskRows, DiskRows>>;

/// Slots of the store: fewer than the made-up model's 40 experts, so that experts are dropped and read again.
const SLOTS: u32 = 8;

/// A folder holding the made-up model's checkpoint alone, removed when dropped.
pub struct Folder(PathBuf);

impl Folder {
    pub fn new() -> Self {
        static MADE: AtomicUsize = AtomicUsize::new(0);
        let at = MADE.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("rheon-deepseek4-{}-{at}", process::id()));
        drop(fs::remove_dir_all(&dir));
        fs::create_dir_all(&dir).unwrap();
        let file = "model.safetensors";
        fs::copy(fixtures().join(file), dir.join(file)).unwrap();
        Self(dir)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        drop(fs::remove_dir_all(&self.0));
    }
}

/// The made-up model of `config` on `b`, its experts and tables read from the checkpoint in `dir`.
pub fn from_disk<B: Runs>(b: &B, config: &Config, dir: &Path) -> FromDisk<B> {
    let source = fixture("model.safetensors");
    let store = |b: &B, catalog: &Arc<_>| {
        let disks = Disks::new(Arc::clone(catalog)).with(Safetensors::open(dir)?)?;
        OnDemand::new(Arc::new(b.clone()), SLOTS, disks)
    };
    let reading = Reading {
        window: 4096,
        threads: 2,
        budget: 1 << 10,
    };
    let plane = |name: &String| DiskRows::open(dir, slice::from_ref(name), reading);
    let open = |names: &[String]| ScaledRows::new(plane(&names[0])?, plane(&names[1])?);
    loaded_with(
        b,
        (config, &source),
        |map, count| (map, count),
        store,
        &open,
    )
    .unwrap()
}

/// Experts and tables read from disk give every row's logits, and every route and value passed between layers, of resident ones.
pub fn from_disk_is_resident<B: Runs>(b: &B, profile: Profile) {
    let c = profiled(profile);
    let (want, want_seen) = logits_seen(b, &c);
    let folder = Folder::new();
    let model = from_disk(b, &c, folder.path());
    let sequence = Sequence::new(model.state().unwrap());
    let (got, got_seen) = logits_seen_of(b, (&model, &c), sequence);
    assert_eq!(bits(&got), bits(&want), "{profile:?}");
    assert_eq!(got_seen.len(), want_seen.len());
    for (step, (got, want)) in got_seen.iter().zip(&want_seen).enumerate() {
        got.chose_as(want, 0.0, &format!("{profile:?}, step {step}"));
    }
}
