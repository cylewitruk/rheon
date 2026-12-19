//! The made-up DeepSeek-V4.1 with its experts and n-gram tables read from disk, as the checkpoint stores them: the bytes of the model
//! with every expert resident and its tables in memory.

use std::{fs, path::Path, sync::Arc};

use rheon_arch_deepseek4::{Config, Experts};
use rheon_core::{ExpertCatalog, Profile, Result, Sequence};
use rheon_experts::OnDemand;
use rheon_experts_ssd::{DiskRows, Disks, Reading, Safetensors};
use rheon_quant_fp::BlockFloat;
use rheon_testing::{folder::Folder, values};

use super::{
    fixtures,
    whole::{
        ByHand, Model, Runs, by_hand_with, loaded_with, logits_seen, logits_seen_of, profiled,
    },
};

/// The store of the made-up model's experts on disk, loaded as routes pick them.
pub type Store<B> = OnDemand<B, Disks<Experts<BlockFloat>>>;

/// The made-up model built of its spec, its experts loaded from disk as routes pick them, its tables' rows read from disk.
pub type FromDisk<B> = Model<B, Store<B>, DiskRows>;

/// Slots of the store: fewer than the made-up model's 40 experts, so that experts are dropped and read again.
const SLOTS: u32 = 8;

/// A folder holding the made-up model's checkpoint alone, removed when dropped.
pub fn checkpoint() -> Folder {
    let folder = Folder::new("deepseek4");
    let file = "model.safetensors";
    fs::copy(fixtures().path(file), folder.path().join(file)).unwrap();
    folder
}

/// What makes the store of the experts of the checkpoint in `dir` of their catalog, on `b`.
fn store<B: Runs>(
    dir: &Path,
) -> impl FnOnce(&B, &Arc<ExpertCatalog<Experts<BlockFloat>>>) -> Result<Store<B>> {
    move |b, catalog| {
        let disks = Disks::new(Arc::clone(catalog)).with(Safetensors::open(dir)?)?;
        OnDemand::new(Arc::new(b.clone()), SLOTS, disks)
    }
}

/// What opens each plane of a table of the checkpoint in `dir`.
fn opener(dir: &Path) -> impl Fn(&[String]) -> Result<DiskRows> {
    let reading = Reading {
        window: 4096,
        threads: 2,
        budget: 1 << 10,
    };
    move |names| DiskRows::open(dir, names, reading)
}

/// The made-up model of `config` on `b`, built of its spec, its experts and tables read from the checkpoint in `dir`.
pub fn from_disk<B: Runs>(b: &B, config: &Config, dir: &Path) -> FromDisk<B> {
    let source = fixtures().file("model");
    let map = |map, count| (map, count);
    loaded_with(b, (config, &source), map, store(dir), &opener(dir)).unwrap()
}

/// The same, loaded by its hand loader.
pub fn by_hand_from_disk<B: Runs>(
    b: &B,
    config: &Config,
    dir: &Path,
) -> ByHand<B, Store<B>, DiskRows> {
    let source = fixtures().file("model");
    by_hand_with(b, (config, &source), store(dir), &opener(dir)).unwrap()
}

/// Experts and tables read from disk give every row's logits, and every route and value passed between layers, of resident ones.
pub fn from_disk_is_resident<B: Runs>(b: &B, profile: Profile) {
    let c = profiled(profile);
    let (want, want_seen) = logits_seen(b, &c);
    let folder = checkpoint();
    let model = from_disk(b, &c, folder.path());
    let sequence = Sequence::new(model.state().unwrap());
    let (got, got_seen) = logits_seen_of(b, (&model, model.config()), sequence);
    assert_eq!(values::bits(&got), values::bits(&want), "{profile:?}");
    assert_eq!(got_seen.len(), want_seen.len());
    for (step, (got, want)) in got_seen.iter().zip(&want_seen).enumerate() {
        got.chose_as(want, 0.0, &format!("{profile:?}, step {step}"));
    }
}
