//! Single-rank resident expert adapter updates.

use rheon_layers::ffn::Projection;
use rheon_parallel_expert::{OwnerVersion, Placement};
use rheon_train::Adam;
use rheon_train_experts::{Owner, Product, Ranks};

use super::*;

/// Different nonzero A and B matrices for all three sizes.
pub(super) fn adapter<B: Device>(
    backend: &B,
    outputs: usize,
    inputs: usize,
    offset: u16,
) -> LowRankRecord<B> {
    fn values(rows: usize, width: usize, offset: u16) -> TensorFile {
        let mut file = TensorFile::default();
        let all = (0..rows * width)
            .flat_map(|i| {
                let n = u16::try_from(i % 11).unwrap() + offset;
                ((f32::from(n % 11) - 5.0) * 0.017).to_le_bytes()
            })
            .collect();
        file.insert(
            "weights".into(),
            TensorDesc::new(DType::F32, [rows, width]),
            all,
        )
        .unwrap();
        file
    }
    let a = values(RANK, inputs, offset);
    LowRankRecord {
        a: backend.upload(&a.tensor("weights").unwrap()).unwrap(),
        b: backend
            .alloc(&TensorDesc::new(DType::F32, [outputs, RANK]))
            .unwrap(),
        rank: RANK,
        scale: SCALE,
    }
}

pub(super) fn resident_at<B: Device>(
    backend: &B,
    catalog: &Arc<ExpertCatalog<Experts>>,
    weights: &WeightsOf,
    placement: &Placement,
    rank: u16,
) -> Arc<Resident<B>> {
    let reader = SourceReader::new(Arc::clone(catalog), weights);
    Arc::new(Resident::load(backend, &reader, placement.keys_of(rank)).unwrap())
}

pub(super) fn terms_at<B: Device>(
    backend: &B,
    catalog: &ExpertCatalog<Experts>,
    placement: &Placement,
    rank: u16,
) -> BTreeMap<Product, LowRankRecord<B>> {
    let mut terms = BTreeMap::new();
    for key in placement.keys_of(rank) {
        // One colocated expert stays frozen and may even be a rank's only expert.
        if key.expert == 1 {
            continue;
        }
        let layer = catalog.layer(key.layer).unwrap();
        let p = layer.params();
        for (projection, outputs, inputs) in [
            (Projection::Gate, p.intermediate, p.hidden),
            (Projection::Up, p.intermediate, p.hidden),
            (Projection::Down, p.hidden, p.intermediate),
        ] {
            if key.expert == 2 && projection != Projection::Down {
                continue;
            }
            let product = Product { key, projection };
            terms.insert(product, adapter(backend, outputs, inputs, key.expert));
        }
    }
    terms
}

pub(super) fn records<B: ReadBack>(
    owner: &Owner<B, Dense, LowRank, Adam, impl Sized>,
    version: OwnerVersion,
) -> BTreeMap<Product, Vec<f32>>
where
    LowRank: rheon_layers::base::TermBack<B, Record = LowRankRecord<B>>,
    Adam: rheon_train::Optimizer<B, State = Vec<[B::Buffer; 2]>>,
{
    owner
        .read(version, |slots| {
            slots
                .iter()
                .map(|(&key, (term, adam))| {
                    let values = [&term.a, &term.b]
                        .into_iter()
                        .chain(adam.iter().flatten())
                        .flat_map(|b| read(&*owner.backend, DType::F32, b))
                        .collect();
                    (key, values)
                })
                .collect()
        })
        .unwrap()
}

/// A resident pass with no routing terms updates its own records across chunks.
#[test]
fn resident_expert_adapter_updates_cpu() {
    let backend = Arc::new(rheon_backend_cpu::Backend::new());
    let (desc, weights) = described::<Fused, OnHost>(PickWeight::Activation);
    let names = desc.experts().unwrap();
    let placement = Placement::new(
        0,
        names
            .iter()
            .map(|(name, _)| (name.layer, vec![0; COUNT]))
            .collect(),
    );
    let catalog = expert_catalog(&weights, names);
    let store = resident_at(&*backend, &catalog, &weights, &placement, 0);
    let terms = terms_at(&*backend, &catalog, &placement, 0);
    let owner = Arc::new(
        Owner::<_, _, LowRank, _, _>::new(
            0,
            (Arc::clone(&backend), backend.new_queue().unwrap()),
            Arc::clone(&catalog),
            Arc::clone(&store),
            (terms, adam()),
        )
        .unwrap(),
    );
    let model = spec::build_with(
        desc,
        Arc::clone(&backend),
        &Dense,
        &weights,
        (catalog, store),
    )
    .unwrap();
    let config = model.config().clone();
    let pass = Ranks::new(
        Arc::clone(&owner),
        Arc::new(()),
        &placement,
        BTreeMap::new(),
    )
    .unwrap()
    .into_pass();
    let mut trainer = Trainer::new(
        (Arc::clone(&backend), backend.new_queue().unwrap()),
        (model, config),
        vec![],
        (CrossEntropy, adam()),
    )
    .chunks(NonZeroUsize::new(3).unwrap())
    .keeping(false)
    .with_passes(pass);
    let base = trainer.passes().work().selected();
    let before = records(&owner, base);

    let preview = trainer.gradients(&update()).unwrap().unwrap();
    assert!(preview.sums.is_empty());
    assert_eq!(records(&owner, base), before);
    let loss = trainer.update(&update()).unwrap().unwrap();
    let selected = trainer.passes().work().selected();

    assert_eq!(loss.to_bits(), preview.loss.to_bits());
    assert_eq!(trainer.count(), 1);
    assert_eq!(selected.count, 1);
    assert_ne!(records(&owner, selected), before);
}

/// A head budget that covers its own backward must also cover expert-owned uses.
#[test]
fn expert_only_blocked_head_accounts_for_input_gradient_cpu() {
    use rheon_backend_cpu::Backend;
    use rheon_decoder::{Blocking, Blocks, StatsError, Whole};

    let backend = Arc::new(Backend::new());
    let (desc, weights) =
        described_with_head::<Fused, OnHost, Table<Whole, Blocks>>(PickWeight::Output, 1);
    let names = desc.experts().unwrap();
    let placement = Placement::new(
        0,
        names
            .iter()
            .map(|(n, _)| (n.layer, vec![0; COUNT]))
            .collect(),
    );
    let catalog = expert_catalog(&weights, names);
    let store = resident_at(&*backend, &catalog, &weights, &placement, 0);
    let terms = terms_at(&*backend, &catalog, &placement, 0);
    let owner = Arc::new(
        Owner::<_, _, LowRank, _, _>::new(
            0,
            (Arc::clone(&backend), backend.new_queue().unwrap()),
            Arc::clone(&catalog),
            Arc::clone(&store),
            (terms, adam()),
        )
        .unwrap(),
    );
    let mut model = spec::build_with(
        desc,
        Arc::clone(&backend),
        &Dense,
        &weights,
        (catalog, store),
    )
    .unwrap();
    let config = model.config().clone();

    let chunk = NonZeroUsize::new(3).unwrap();
    let blocked = Blocking::Rows(NonZeroUsize::new(1).unwrap());
    let source = source().0;
    let ceiling = (source.vocab + source.hidden) * 4 * chunk.get() * size_of::<f32>();
    let mut fits = false;
    for budget in (0..=ceiling).step_by(4) {
        model = model.with_head(blocked, budget);
        if model.uses(&[], chunk.get()).is_ok() {
            fits = true;
            break;
        }
    }
    assert!(fits, "the head fits a budget without expert gradients");

    let pass = Ranks::new(owner, Arc::new(()), &placement, BTreeMap::new())
        .unwrap()
        .into_pass();
    let mut trainer = Trainer::new(
        (Arc::clone(&backend), backend.new_queue().unwrap()),
        (model, config),
        vec![],
        (CrossEntropy, adam()),
    )
    .chunks(chunk)
    .with_passes(pass);
    let error = trainer.update(&update()).unwrap_err();
    std::assert_matches!(
        rheon_testing::cause::<StatsError>(&error),
        StatsError::Budget
    );
    assert_eq!(trainer.count(), 0);
}
