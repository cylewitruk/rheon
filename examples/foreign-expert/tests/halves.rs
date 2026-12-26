//! A provider of this crate's own through the builder: each expert shared by two backends gives one backend's tokens, logits
//! and log probabilities, whichever experts are shared, and each half makes some of them.

#![cfg(unix)]

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

use foreign_expert::halves::Halves;
use rheon::{
    Dense, Engine, ExpertCatalog, ExpertKey, Experts, Result, Sequence, TensorDesc,
    TensorSource as _, TensorView,
    builder::{
        ExpertPool, LocalExperts, Ready,
        guesser::Lookahead,
        placement::{AssignExperts, HelperShare, Owners, Target, Who},
        provider::OwnDevice,
        store::EqualSlots,
    },
    cluster::Host,
    cpu::{Backend, Cpu},
    family::Tensors,
    safetensors::{Checkpoint, write},
    testing::{Config, MadeUpRouted, cores, picks},
};
use rheon_testing::steps::step_passed;

/// The prompt every run reads.
const PROMPT: [u32; 6] = [3, 1, 4, 1, 5, 2];
/// Tokens decoded after it, at most.
const NEW: usize = 8;

/// What `run` gives of the folder of the made-up routed model, but for its experts' down projections, of which each output reads one inner
/// value alone, and none where `lacks` says so of that value's place and how many there are.
///
/// So one half of an expert makes an output's value and the other makes zero, and adding them rounds nothing: how the products are parted
/// changes no byte. Of other weights the halves' sums would round apart from the whole's.
fn on_folder<R>(lacks: fn(usize, usize) -> bool, run: impl FnOnce(&Path) -> R) -> R {
    let made = MadeUpRouted::folder();
    let read = Checkpoint::read(&made.0).unwrap();
    let mut tensors = BTreeMap::<String, (TensorDesc, Vec<u8>)>::new();
    for name in read.names() {
        let view = read.require(name).unwrap();
        let (desc, mut bytes) = (view.desc().clone(), view.bytes().to_vec());
        if name.contains(".experts.") && name.ends_with(".down.weight") {
            let (inner, size) = (desc.shape[1], desc.dtype.size_bytes());
            for (output, row) in bytes.chunks_exact_mut(inner * size).enumerate() {
                // Spread over both halves.
                let reads = (output * 7 + 3) % inner;
                for (at, value) in row.chunks_exact_mut(size).enumerate() {
                    if at != reads || lacks(at, inner) {
                        value.fill(0);
                    }
                }
            }
        }
        tensors.insert(name.to_owned(), (desc, bytes));
    }

    let views = tensors.iter().map(|(name, (desc, bytes))| {
        let view = TensorView::new(desc.clone(), bytes).unwrap();
        (name.as_str(), view)
    });
    let file = write(views, &BTreeMap::new()).unwrap();
    fs::write(made.0.join("model.safetensors"), file).unwrap();
    run(&made.0)
}

/// Room for every expert on the model's device.
const EVERY: u32 = 12;

/// What the model of the folder `$dir` says, with room for every expert, and otherwise chosen as `$choose` says: the bits of every logit of a step that reads the prompt
/// and of one that decodes a token, and what it picks after the prompt, with log probabilities.
macro_rules! said {
    ($dir:expr, $choose:expr) => {{
        let dir: &Path = $dir;
        let tensors = Checkpoint::read(dir).unwrap();
        let mut ready = Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
            .on(&cores())
            .with_experts(|experts| experts.cached_in(EqualSlots::with_slots(EVERY)))
            .with_experts($choose)
            .build()
            .unwrap();

        let engine = ready.engine();
        let model = (engine.model(), engine.model().config());
        let mut sequence = Sequence::new(engine.model().state().unwrap());
        let logits: Vec<Vec<u32>> = [&PROMPT[..], &[4]]
            .map(|tokens| {
                let passes = engine.passes();
                let logits = step_passed(engine.backend(), model, passes, &mut sequence, tokens);
                logits.iter().map(|logit| logit.to_bits()).collect()
            })
            .into();
        assert_eq!(logits[0].len(), PROMPT.len() * Config::routed().vocab);

        let got = (logits, picks(ready.engine(), &PROMPT, NEW));
        ready.finish(Ok(got)).unwrap()
    }};
}

#[test]
fn experts_shared_by_two_devices_give_one_devices_tokens() {
    on_folder(
        |_, _| false,
        |dir| {
            let want = said!(dir, |experts| experts);

            // Every expert shared; every second one, the others whole on the model's device; and none of a layer.
            let rules: [fn(ExpertKey) -> bool; 3] =
                [|_| true, |key| key.expert % 2 == 1, |key| key.layer == 1];
            for takes in rules {
                let halves = Halves::beside(Backend::new()).taking(takes);
                let got = said!(dir, |experts| experts.provided_by(halves));
                assert_eq!(got, want);
            }

            // Beside a guesser of the model's device's own.
            let halves = Halves::beside(Backend::new()).taking(|key| key.expert < 3);
            let got = said!(dir, |experts| {
                (experts.guessed_by(Lookahead::ahead([2]))).provided_by(halves)
            });
            assert_eq!(got, want);
        },
    );
}

/// Gives each expert to the last target that can run it and has a slot left for its layer.
struct LastWithRoom;

impl AssignExperts for LastWithRoom {
    fn assign<X: Experts>(
        self,
        catalog: &ExpertCatalog<X>,
        targets: &[Target<'_>],
    ) -> Result<Owners> {
        let mut owners = Owners::new();
        for (layer, experts) in catalog.layers() {
            let mut left: Vec<_> = targets
                .iter()
                .map(|target| target.offer.slots.unwrap_or(usize::MAX))
                .collect();
            for expert in experts.ids() {
                let takes = |at: &usize| targets[*at].offer.takes(ExpertKey { layer, expert });
                let target = (0..targets.len())
                    .rev()
                    .find(|at| takes(at) && left[*at] > 0);
                let target = target.unwrap_or(0);
                left[target] = left[target].saturating_sub(1);
                owners.entry(layer).or_default().push(target as u16);
            }
        }
        Ok(owners)
    }
}

/// A rule of this crate's own places by what a pool's targets offer, this crate's provider among them.
#[test]
fn a_rule_of_ones_own_places_by_what_is_offered() {
    on_folder(
        |_, _| false,
        |dir| {
            let want = said!(dir, |experts| experts);
            let desk = Host::local("desk");
            let [gpu, beside] =
                ["gpu", "beside"].map(|name| desk.device(name).driven_by(Cpu).host_memory());
            let tensors = Checkpoint::read(dir).unwrap();
            // Two of a layer's six on the device beside, and the rest with the halves, which say no slots.
            let beside = LocalExperts::on(&beside).cached_in(EqualSlots::with_slots(2));
            let pool = ExpertPool::over(OwnDevice)
                .and(Halves::beside(Backend::new()))
                .and(beside)
                .placed_by(LastWithRoom);
            let mut ready = Engine::for_model::<MadeUpRouted>()
                .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
                .on(&gpu)
                .with_experts(|experts| {
                    (experts.cached_in(EqualSlots::with_slots(EVERY))).provided_by(pool)
                })
                .build()
                .unwrap();
            let got = picks(ready.engine(), &PROMPT, NEW);
            assert_eq!(got, want.1);
            // Both answer: the halves, target 1, and the device beside, target 2.
            let answers = ready.marks().answers().kept;
            let asked: BTreeSet<_> = answers.iter().map(|answer| answer.peer).collect();
            assert_eq!(asked, BTreeSet::from([1, 2]));
            let ((), report) = Ready::finish(ready, Ok(())).unwrap();
            assert_eq!(report["exchanges"]["desk.beside"]["room"][0], 2);
        },
    );
}

/// In a pool beside the model's device and another, it is one more target, which needs both of its devices, and borrows the model's.
#[test]
fn halves_are_one_of_a_pool() {
    on_folder(
        |_, _| false,
        |dir| {
            let want = said!(dir, |experts| experts);
            let desk = Host::local("desk");
            let [gpu, beside] =
                ["gpu", "beside"].map(|name| desk.device(name).driven_by(Cpu).host_memory());
            let tensors = Checkpoint::read(dir).unwrap();
            let halves = Halves::beside(Backend::new());
            // Known by the name that it gives itself.
            let share = HelperShare::of(0.7)
                .with_weight(&beside, 1.0)
                .with_weight(Who::Other("halves".into()), 2.0);
            let store = || EqualSlots::with_slots(EVERY);
            let beside = LocalExperts::on(&beside).cached_in(store());
            let mut ready = Engine::for_model::<MadeUpRouted>()
                .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
                .on(&gpu)
                .with_experts(|experts| {
                    let pool = ExpertPool::over(beside).and(OwnDevice).and(halves);
                    (experts.cached_in(store())).provided_by(pool.placed_by(share))
                })
                .build()
                .unwrap();
            assert_eq!(picks(ready.engine(), &PROMPT, NEW), want.1);
            ready.finish(Ok(())).unwrap();
        },
    );
}

/// The model says something else without what either half makes, so a half that made nothing would be noticed.
#[test]
fn both_halves_make_some_of_what_the_model_says() {
    let whole = on_folder(|_, _| false, |dir| said!(dir, |experts| experts));
    let lacks: [fn(usize, usize) -> bool; 2] =
        [|at, inner| at < inner / 2, |at, inner| at >= inner / 2];
    for lacks in lacks {
        let part = on_folder(lacks, |dir| said!(dir, |experts| experts));
        assert_ne!(part, whole);
    }
}
