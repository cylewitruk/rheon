//! The made-up DeepSeek-V4.1 with its experts and n-gram tables read from disk, as the checkpoint stores them: the bytes of the model
//! with every expert resident and its tables in memory.

use std::{fs, path::Path, slice, sync::Arc};

use rheon_arch_deepseek4::{Config, Experts};
use rheon_core::{Profile, Sequence};
use rheon_experts::OnDemand;
use rheon_experts_ssd::{DiskRows, Disks, Reading, Safetensors};
use rheon_quant_fp::{BlockFloat, ScaledRows};
use rheon_testing::{folder::Folder, values};

use super::{
    fixtures,
    whole::{Model, Runs, loaded_with, logits_seen, logits_seen_of, profiled},
};

/// The made-up model, its experts loaded from disk as routes pick them, its tables' rows read from disk.
pub type FromDisk<B> =
    Model<B, OnDemand<B, Disks<Experts<BlockFloat>>>, ScaledRows<DiskRows, DiskRows>>;

/// Slots of the store: fewer than the made-up model's 40 experts, so that experts are dropped and read again.
const SLOTS: u32 = 8;

/// A folder holding the made-up model's checkpoint alone, removed when dropped.
pub fn checkpoint() -> Folder {
    let folder = Folder::new("deepseek4");
    let file = "model.safetensors";
    fs::copy(fixtures().path(file), folder.path().join(file)).unwrap();
    folder
}

/// The made-up model of `config` on `b`, its experts and tables read from the checkpoint in `dir`.
pub fn from_disk<B: Runs>(b: &B, config: &Config, dir: &Path) -> FromDisk<B> {
    let source = fixtures().file("model");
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
    let folder = checkpoint();
    let model = from_disk(b, &c, folder.path());
    let sequence = Sequence::new(model.state().unwrap());
    let (got, got_seen) = logits_seen_of(b, (&model, &c), sequence);
    assert_eq!(values::bits(&got), values::bits(&want), "{profile:?}");
    assert_eq!(got_seen.len(), want_seen.len());
    for (step, (got, want)) in got_seen.iter().zip(&want_seen).enumerate() {
        got.chose_as(want, 0.0, &format!("{profile:?}, step {step}"));
    }
}
