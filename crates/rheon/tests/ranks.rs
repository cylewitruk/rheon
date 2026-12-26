//! Three and four ranks through the builder, in one process on the CPU, over the made-up family: whatever each rank holds, its
//! budget and who runs what, they give one rank's tokens and log probabilities; what can't run is refused, naming what is missing or
//! differs; and whichever rank fails, and when, every other ends soon.

#![cfg(unix)]

use std::{
    assert_matches,
    collections::{BTreeMap, HashSet},
    fs, io,
    ops::Range,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use rheon::{
    Backend, DType, Dense, Engine, Error, ExpertCatalog, ExpertKey, Experts, Result, TensorFile,
    TransportError,
    builder::{
        BuildError, BuildResult, LinkedExperts, MakeRequesting, Ready, Requesting, Served,
        ServedExperts, StoreError,
        guesser::Lookahead,
        link::MakeLink,
        parts::{AgreementError, ExpertError},
        placement::{
            AssignExperts, ByUse, CannotRun, HelperShare, Offer, Owners, PlacementError, Target,
            Who,
        },
        store::{Disks, EqualSlots, Faded, Given, OnDemand},
    },
    experts_ssd::contiguous::{self, Writing},
    experts_store::{PolicyError, Ways},
    family::Tensors,
    parallel_expert::{Copied, HandshakeError},
    quant_mlx::{Affine, AffineParams, MetadataError},
    ranks::RankError,
    records::RecordError,
    safetensors::Checkpoint,
    sched_single::SettingsError,
    tensor::TensorError,
    testing::{
        self, Config, MadeUpRouted, ROUTED, Seen, Watched, Written, cores, folder_of,
        forms::{Said, copies, folder, in_groups, paletted, said, stacked},
        let_go, slots, weights, worker,
    },
    transport::{Requests, inproc},
};
use rheon_testing::{cause, folder::Folder};
use serde_json::{Value, json};

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// Unplaced expert.
    #[error("{key:?} is nowhere")]
    Missing {
        /// Requested key.
        key: ExpertKey,
    },
    /// The fixture rejected the operation.
    #[error("no placement today")]
    Refused,
}

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 70, 33, 202, 8, 104, 6, 1, 33, 250];
/// Tokens decoded after it, at most.
const NEW: usize = 12;
/// Bytes of an expert's record in `f32`.
const RECORD: u64 = 3 * 24 * 16 * 4;
/// How long ranks of which one fails may take to end: less than any of them waits for a message, or for a link to be let go of.
const SOON: Duration = Duration::from_secs(9);

/// A rank: the folder it reads, and how it is told to run.
#[derive(Clone)]
struct Rank<'a> {
    dir: &'a Path,
    /// Tokens of the prompt that a step reads at most.
    chunk: usize,
    /// Whether it compares nothing of the model with the others.
    trusts: bool,
    store: EqualSlots,
    guesser: Lookahead,
}

/// One that reads `folder`, with room for every expert, which guesses none.
fn rank(folder: &Folder) -> Rank<'_> {
    Rank {
        dir: &folder.0,
        chunk: 512,
        trusts: false,
        store: slots(12),
        guesser: Lookahead::ahead([]),
    }
}

impl Rank<'_> {
    /// The same, its experts in `store`.
    fn cached_in(self, store: EqualSlots) -> Self {
        Self { store, ..self }
    }

    /// The same, reading at most `chunk` tokens of the prompt in a step.
    fn in_chunks(self, chunk: usize) -> Self {
        Self { chunk, ..self }
    }

    /// The same, comparing nothing of the model with the others.
    fn trusting(self) -> Self {
        Self {
            trusts: true,
            ..self
        }
    }
}

/// What the model in `$dir` says alone, its tensors in the form `$form`.
macro_rules! alone {
    ($form:ty, $dir:expr) => {{
        let dir: &Path = $dir;
        let tensors = Checkpoint::read(dir).unwrap();
        let mut ready = Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(dir, &tensors).stored_as::<$form>())
            .on(&cores())
            .with_experts(|experts| experts.cached_in(slots(12)))
            .build()
            .unwrap();
        let got = said(ready.engine(), &PROMPT, NEW);
        ready.finish(Ok(())).unwrap();
        got
    }};
}

/// Runs the routing rank `$lead` and the serving ranks `$helpers`, their tensors in the form `$form`, each expert run where `$place` says,
/// over the links that `$link` makes of the requesting ends, in the ranks' order: what the routing rank says,
/// and what each serving rank did, or why each failed. Each rank's tensors are as `$open` opens its folder, its store is what
/// `$choose` makes of the one it was told, and what the routing rank gives is what `$gives` takes of it ready; by default, what it says.
macro_rules! over_ranks {
    ($form:ty, $lead:expr, $helpers:expr, $place:expr, $link:expr) => {
        over_ranks!(
            $form,
            $lead,
            $helpers,
            $place,
            $link,
            |dir: &Path| Checkpoint::read(dir).unwrap(),
            |store| store,
            |ready| said(ready.engine(), &PROMPT, NEW)
        )
    };
    ($form:ty, $lead:expr, $helpers:expr, $place:expr, $link:expr, $open:expr, |$store:ident| $choose:expr, |$ready:ident| $gives:expr) => {{
        let (lead, helpers): (Rank<'_>, &[Rank<'_>]) = ($lead, $helpers);
        let tensors = $open(lead.dir);
        let (asks, answers): (Vec<_>, Vec<_>) = helpers.iter().map(|_| inproc::link()).unzip();
        thread::scope(|scope| {
            let serving: Vec<_> = (helpers.iter().zip(answers))
                .map(|(rank, link)| {
                    let rank = rank.clone();
                    scope.spawn(move || {
                        let tensors = $open(rank.dir);
                        let tensors = Tensors::new(rank.dir, tensors).stored_as::<$form>();
                        let $store = rank.store;
                        let experts = ServedExperts::of_model::<MadeUpRouted>(tensors)
                            .cached_in($choose)
                            .guessed_by(rank.guesser);
                        let experts = if rank.trusts {
                            experts.without_model_agreement()
                        } else {
                            experts
                        };
                        worker(&cores(), experts).run_over(link)
                    })
                })
                .collect();
            let routing = Engine::for_model::<MadeUpRouted>()
                .with_tensors(Tensors::new(lead.dir, tensors).stored_as::<$form>())
                .on(&cores())
                .with_prompt_chunk(lead.chunk);
            let routing = if lead.trusts {
                routing.without_model_agreement()
            } else {
                routing
            };
            let routing = routing
                .with_experts(|experts| {
                    let $store = lead.store;
                    (experts.cached_in($choose).guessed_by(lead.guesser))
                        .provided_by(LinkedExperts::over($link(asks)).placed_by($place))
                })
                .build()
                .and_then(|mut $ready| {
                    let got = $gives;
                    $ready.finish(Ok(got)).map_err(Into::into)
                });
            let served: Vec<BuildResult<Served>> = serving
                .into_iter()
                .map(|rank| rank.join().unwrap())
                .collect();
            (routing, served)
        })
    }};
}

/// What ranks over plain links come to, placed as the builder does or as the strategy given says.
fn ranks<P: AssignExperts>(
    lead: Rank<'_>,
    helpers: &[Rank<'_>],
    placed: P,
) -> (BuildResult<Said>, Vec<BuildResult<Served>>) {
    over_ranks!(Dense, lead, helpers, placed, |asks: Vec<
        inproc::Requester,
    >| asks)
}

/// The experts `held` of each layer, of [`Config::routed`]'s six, in a folder with the rest of the model.
fn holding(held: [&[usize]; 2]) -> Folder {
    let lacks = |name: &str| {
        held.iter().enumerate().any(|(layer, held)| {
            (0..6)
                .filter(|expert| !held.contains(expert))
                .any(|expert| name.starts_with(&format!("layers.{layer}.experts.{expert}.")))
        })
    };
    folder_of(&Config::routed(), ROUTED, lacks)
}

const ALL: &[usize] = &[0, 1, 2, 3, 4, 5];

#[test]
fn ranks_of_any_number_holding_any_parts_are_one() {
    let whole = MadeUpRouted::folder();
    let want = alone!(Dense, &whole.0);
    assert!(want[0].1.len() > 200, "{} tokens", want[0].1.len());
    let none = holding([&[], &[]]);
    let some = holding([&[0, 3], &[1]]);
    // Parts that hold nothing alike, those that share some, and one that has none of a layer.
    let apart = [
        holding([&[0, 1], &[4, 5]]),
        holding([&[2, 3], &[0, 3]]),
        holding([&[4, 5], &[1, 2]]),
    ];
    let alike = [holding([&[0, 1, 2, 3], &[]]), holding([&[2, 4, 5], ALL])];
    let sets: [&[&Folder]; 6] = [
        &[&whole, &whole],
        &[&whole, &whole, &whole],
        &[&apart[0], &apart[1], &apart[2]],
        &[&apart[2], &apart[0], &apart[1]],
        &[&alike[0], &alike[1]],
        &[&alike[0], &apart[0], &alike[1]],
    ];
    // Uneven budgets: the last has room for the fewest. Then with a guesser on every rank.
    let budgets = [12, 8, 6];
    for (share, guesses) in [(0.0, false), (0.5, false), (1.0, false), (0.5, true)] {
        let guesser = if guesses {
            Lookahead::ahead([3]).with_all_from(1)
        } else {
            Lookahead::ahead([])
        };
        let of = |folder, room| Rank {
            store: slots(room),
            guesser: guesser.clone(),
            ..rank(folder)
        };
        for lead in [&whole, &some, &none] {
            for set in sets {
                let helpers: Vec<_> = (set.iter().zip(budgets))
                    .map(|(folder, room)| of(folder, room))
                    .collect();
                let (got, served) = ranks(of(lead, 7), &helpers, HelperShare::of(share));
                assert_eq!(got.unwrap(), want, "{share}");
                for (served, room) in served.into_iter().zip([12, 8, 6]) {
                    let served = served.unwrap();
                    // One that is given no experts takes no room for any.
                    let idle = served.room[0] == 0 && served.answered == 0;
                    assert!(served.room[0] == room || idle, "{served:?}");
                    assert_eq!(served.guessed.is_some(), guesses);
                    // It runs some, unless the routing rank keeps what it holds.
                    if std::ptr::eq(lead, &raw const none) || share >= 1.0 {
                        assert!(served.answered > 0, "{served:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn each_rank_runs_what_is_placed_on_its_number() {
    let whole = MadeUpRouted::folder();
    let want = alone!(Dense, &whole.0);
    // Two experts for rank 1, six for rank 2, three for rank 3, and one for the routing rank.
    let placed = Written(vec![vec![2, 1, 2, 3, 2, 0], vec![2, 2, 3, 1, 3, 2]]);
    let first = || rank(&whole).cached_in(slots(12).loaded_by(OnDemand::new().with_preload()));
    let (got, served) = ranks(first(), &[first(), first(), first()], placed);
    assert_eq!(got.unwrap(), want);
    // Each loads those it runs first, and no others ever.
    let read: Vec<u64> = (served.into_iter())
        .map(|served| served.unwrap().read[0] / RECORD)
        .collect();
    assert_eq!(read, [2, 6, 3]);
}

/// Each request is in the routing rank's report with its step, layer and sizes, and the picks it counts are those the ranks ran.
#[test]
fn a_report_holds_each_answer_and_how_often_each_expert_was_picked() {
    let whole = MadeUpRouted::folder();
    // The prompt of ten tokens is read four at a time.
    let four = || rank(&whole).in_chunks(4);
    let owners = vec![vec![2, 1, 2, 3, 2, 0], vec![2, 2, 3, 1, 3, 2]];
    let (report, served) = over_ranks!(
        Dense,
        four(),
        &[four(), four(), four()],
        Written(owners.clone()),
        |asks| asks,
        |dir: &Path| Checkpoint::read(dir).unwrap(),
        |store| store,
        |ready| {
            said(ready.engine(), &PROMPT, NEW);
            Ready::report(&mut ready).unwrap()
        }
    );
    let report = report.unwrap();
    // Of each layer, by the number of what it is about: how many answers or picks, and how many values they come to.
    let sums = |rows: Vec<(u64, u64, u64)>| {
        let mut sums = BTreeMap::<(u64, u64), u64>::new();
        for (layer, of, count) in rows {
            *sums.entry((layer, of)).or_default() += count;
        }
        sums
    };

    // Step, layer, peer, rows, request, reply, landed, nanoseconds, when.
    let answers: Vec<Vec<Value>> = serde_json::from_value(
        report["answers_step_layer_peer_rows_request_reply_landed_ns_at"].clone(),
    )
    .unwrap();
    let number = |answer: &[Value], at: usize| answer[at].as_u64().unwrap();
    assert_eq!(report["answers_dropped"], 0);
    assert!(report["marks_began_unix_s"].as_f64().unwrap() > 0.0);
    for (rank, served) in (1..).zip(served) {
        let answered = answers.iter().filter(|answer| number(answer, 2) == rank);
        assert_eq!(answered.count(), served.unwrap().answered, "rank {rank}");
    }

    // Each part of the prompt is a step, then each token decoded.
    let steps: BTreeMap<u64, u64> = (answers.iter())
        .map(|answer| (number(answer, 0), number(answer, 3)))
        .collect();
    let parts: Vec<u64> = steps.values().take(3).copied().collect();
    assert_eq!(parts, [4, 4, 2]);
    assert!(
        steps.keys().copied().eq(1..=steps.len() as u64),
        "{steps:?}"
    );
    assert!(steps.values().skip(3).all(|&rows| rows == 1), "{steps:?}");
    assert!(answers.iter().all(|answer| answer[6] == json!(false)));

    // Each request carries the step's rows, and each reply is a row for each pick of an expert that its rank runs.
    let config = Config::routed();
    let row = config.hidden as u64 * 4;
    assert!((answers.iter()).all(|answer| number(answer, 4) > number(answer, 3) * row));
    let replied = sums(
        (answers.iter())
            .map(|answer| {
                (
                    number(answer, 1),
                    number(answer, 2),
                    number(answer, 5) / row,
                )
            })
            .collect(),
    );
    let picks: Vec<(u64, u64, u64)> =
        serde_json::from_value(report["picks_layer_expert_count"].clone()).unwrap();
    let owners: BTreeMap<(u64, u64), u64> = (0..)
        .zip(&owners)
        .flat_map(|(layer, ranks)| {
            (0..)
                .zip(ranks)
                .map(move |(expert, &rank)| ((layer, expert), rank.into()))
        })
        .collect();
    let mut ran = sums(
        (picks.iter())
            .map(|&(layer, expert, count)| (layer, owners[&(layer, expert)], count))
            .collect(),
    );
    ran.retain(|&(_, rank), _| rank != 0);
    assert_eq!(replied, ran);

    // Every row of every step picks as many in each layer.
    let rows: u64 = steps.values().sum();
    for layer in 0..config.layers as u64 {
        let picked: u64 = (picks.iter())
            .filter(|&&(of, ..)| of == layer)
            .map(|&(.., count)| count)
            .sum();
        assert_eq!(picked, rows * config.top as u64, "layer {layer}");
    }
}

/// How often a run of three ranks over `whole`, its experts placed as `placed` says, reports that each expert was picked, and what each
/// that serves answered. It says `want`.
fn reported<P: AssignExperts>((whole, want): (&Folder, &Said), placed: P) -> (Value, Vec<usize>) {
    let (got, served) = over_ranks!(
        Dense,
        rank(whole),
        &[rank(whole), rank(whole)],
        placed,
        |asks| asks,
        |dir: &Path| Checkpoint::read(dir).unwrap(),
        |store| store,
        |ready| (
            said(ready.engine(), &PROMPT, NEW),
            Ready::report(&mut ready).unwrap()
        )
    );
    let (said, report) = got.unwrap();
    assert_eq!(said, *want);
    let answered: Vec<usize> = (served.into_iter())
        .map(|served| served.unwrap().answered)
        .collect();
    (report["picks_layer_expert_count"].clone(), answered)
}

/// What one run's report counts places the next: the same tokens, the most used experts where there was room for them.
#[test]
fn a_run_is_placed_by_what_another_counted() {
    let whole = MadeUpRouted::folder();
    let want = alone!(Dense, &whole.0);
    let all = || HelperShare::of(1.0);
    // Without counts, the two that serve share every expert.
    let (picks, answered) = reported((&whole, &want), all());
    assert!(answered.iter().all(|&count| count > 0), "{answered:?}");

    // With room on the first of them for every expert that was used, it alone is asked.
    let folder = Folder::new("uses");
    let path = folder.path().join("uses.json");
    fs::write(&path, picks.to_string()).unwrap();
    let room = picks.as_array().unwrap().len();
    let by_use = ByUse::read_from(&path)
        .with_room_on(Who::Rank(1), room)
        .otherwise(all());
    let (again, answered) = reported((&whole, &want), by_use);
    assert_eq!(again, picks);
    assert!(answered[0] > 0);
    assert_eq!(answered[1], 0);
}

/// Gives each expert to the rank that holds it and has been given the fewest, and checks what it is told that they hold.
#[derive(Clone)]
struct Fewest(Vec<Offer>);

impl AssignExperts for Fewest {
    fn assign<X: Experts>(
        self,
        catalog: &ExpertCatalog<X>,
        targets: &[Target<'_>],
    ) -> Result<Owners> {
        // The model's device, then a rank for each link.
        assert_matches!(targets[0].who, Some(Who::Device(_)));
        for (rank, target) in (0..).zip(targets).skip(1) {
            assert_eq!(target.who, Some(&Who::Rank(rank)));
        }
        let offers: Vec<Offer> = targets.iter().map(|target| target.offer.clone()).collect();
        assert_eq!(offers, self.0);
        let mut given = vec![0; offers.len()];
        let mut owners = Owners::new();
        for key in catalog.keys() {
            let holding = (0_u16..).zip(&offers).filter(|(_, offer)| offer.takes(key));
            let rank = holding
                .map(|(rank, _)| rank)
                .min_by_key(|&rank| given[usize::from(rank)]);
            let rank = rank.ok_or_else(|| Error::request(FixtureError::Missing { key }))?;
            given[usize::from(rank)] += 1;
            owners.entry(key.layer).or_default().push(rank);
        }
        Ok(owners)
    }
}

/// The experts of `layers`, as a rank holds them.
fn held(layers: [&[usize]; 2]) -> Offer {
    let keys = (0..).zip(layers).flat_map(|(layer, held)| {
        held.iter().map(move |&expert| ExpertKey {
            layer,
            expert: u16::try_from(expert).unwrap(),
        })
    });
    Offer::holding(keys)
}

/// A copy of layer `layer`'s `experts` alone of the folder `made`, beside `at`.
fn copy_of(made: &Path, at: &Folder, layer: u16, experts: Range<u16>) -> PathBuf {
    let tensors = Checkpoint::read(made).unwrap();
    let catalog = Arc::new(testing::catalog(&Config::routed(), &Dense, &tensors).unwrap());
    let copy = at.0.join("copy");
    let writing = Writing {
        experts: Some(experts.map(|expert| ExpertKey { layer, expert }).collect()),
        ..Writing::default()
    };
    contiguous::write(&catalog, made, &Ways::default(), &copy, &writing).unwrap();
    copy
}

#[test]
fn what_assigns_experts_is_told_what_each_ranks_disks_hold() {
    let whole = MadeUpRouted::folder();
    let want = alone!(Dense, &whole.0);
    let (some, part) = (holding([&[0, 3], &[1]]), holding([&[0, 1, 2, 4], &[0, 1]]));
    // Rank 2's folder describes every expert, but it reads a copy that holds four of one layer.
    let beside = Folder::new("copies");
    let copy = Disks::of([copy_of(&whole.0, &beside, 1, 2..6)]);
    let helpers = [
        rank(&part),
        rank(&whole).cached_in(slots(12).read_by(copy)),
        rank(&whole),
    ];
    let sets = vec![
        held([&[0, 3], &[1]]),
        held([&[0, 1, 2, 4], &[0, 1]]),
        held([&[], &[2, 3, 4, 5]]),
        held([ALL, ALL]),
    ];
    let (got, served) = ranks(rank(&some), &helpers, Fewest(sets));
    assert_eq!(got.unwrap(), want);
    for served in served {
        assert!(served.unwrap().answered > 0);
    }
}

/// How `HelperShare` places `layers` of six experts over ranks that hold `held`.
fn shared(offers: &[Offer], share: f64) -> Owners {
    let config = Config::routed();
    let catalog = testing::catalog(&config, &Dense, &weights(&config)).unwrap();
    let targets = offers.iter().map(|offer| Target { who: None, offer });
    let targets: Vec<_> = targets.collect();
    HelperShare::of(share).assign(&catalog, &targets).unwrap()
}

#[test]
fn a_share_is_spread_over_the_ranks_that_hold_it() {
    let all = || held([ALL, ALL]);
    // Over one serving rank that holds everything, as it always was.
    let two = shared(&[all(), all()], 0.5);
    let want = [(0, vec![1, 0, 0, 1, 1, 0]), (1, vec![0, 1, 1, 0, 0, 1])];
    assert_eq!(two, want.into());
    // Over three, the same experts stay on the routing rank, and each of the others goes where it is held.
    let parts = [
        held([&[0, 1, 2, 3], &[]]),
        held([&[2, 4, 5], ALL]),
        held([&[1, 4], &[0, 2]]),
    ];
    let sets = [&[all()][..], &parts].concat();
    let many = shared(&sets, 0.5);
    for (layer, owners) in &many {
        for ((expert, &owner), &alone) in (0..).zip(owners).zip(&two[layer]) {
            let key = ExpertKey {
                layer: *layer,
                expert,
            };
            assert_eq!(owner == 0, alone == 0, "{key:?}");
            assert!(sets[usize::from(owner)].holds.contains(&key), "{key:?}");
        }
    }
    // All given away, each rank runs some.
    let given: HashSet<u16> = shared(&sets, 1.0).into_values().flatten().collect();
    assert_eq!(given, HashSet::from([1, 2, 3]));
}

/// A config whose matrices' rows are whole groups.
fn wide() -> Config {
    Config {
        hidden: 64,
        inner: 128,
        ..Config::routed()
    }
}

fn bits(bits: u8) -> AffineParams {
    AffineParams::new(bits, 32).unwrap()
}

/// [`wide`]'s model, quantized as `params` say but for its routers.
fn quantized(params: AffineParams) -> TensorFile {
    let file = weights(&wide());
    let [quantized, _] = copies(&file, params, DType::F32, |name| {
        in_groups(&file, name) && !name.ends_with(".router")
    });
    quantized
}

/// What a config says of matrices quantized as `params` say.
fn block(params: AffineParams) -> Value {
    json!({"bits": params.bits(), "group_size": params.group_size()})
}

/// A folder of `file`, quantized as `params` say, with the experts `held` alone.
fn affine_folder(file: &TensorFile, params: AffineParams, held: [&[usize]; 2]) -> Folder {
    said_folder(file, &block(params), held)
}

/// A folder of `file`, quantized as its config's block `said` says, if it isn't null, with the experts `held` alone.
fn said_folder(file: &TensorFile, said: &Value, held: [&[usize]; 2]) -> Folder {
    let mut document = serde_json::to_value(wide()).unwrap();
    document["model_type"] = ROUTED.into();
    document["quantization"] = said.clone();
    let mut file = file.clone();
    file.tensors.retain(|name, _| {
        let expert = name.split_once(".experts.").map(|(layer, rest)| {
            let number = |text: &str| text.parse::<usize>().unwrap();
            let expert = rest.split_once('.').unwrap().0;
            (
                number(layer.strip_prefix("layers.").unwrap()),
                number(expert),
            )
        });
        expert.is_none_or(|(layer, expert)| held[layer].contains(&expert))
    });
    folder("ranks", &document.to_string(), &file)
}

/// What ranks over plain links come to, their tensors in affine.
fn affine_ranks(
    lead: Rank<'_>,
    helpers: &[Rank<'_>],
    placed: [Vec<u16>; 2],
) -> (BuildResult<Said>, Vec<BuildResult<Served>>) {
    over_ranks!(
        Affine,
        lead,
        helpers,
        Written(placed.into()),
        |asks: Vec<inproc::Requester>| asks
    )
}

#[test]
fn a_rank_runs_its_own_copy_of_what_another_has_in_another_encoding() {
    let plain = quantized(bits(4));
    let palettes = paletted(&plain, bits(4), |name| name.contains(".experts."));
    let of = |file, held| affine_folder(file, bits(4), held);
    let want = alone!(Affine, &of(&plain, [ALL, ALL]).0);
    let copies = of(&palettes, [ALL, ALL]);
    assert_eq!(alone!(Affine, &copies.0), want);
    let (lead, first) = (of(&plain, [&[0, 1], &[]]), of(&plain, [&[2, 3, 4, 5], ALL]));
    let (none, whole) = (of(&plain, [&[], &[]]), of(&plain, [ALL, ALL]));
    // Experts that both serving ranks have, on the one with palettes, and on the one without; also such that the routing rank has.
    let placed = [vec![0, 2, 1, 2, 2, 1], vec![2, 1, 2, 1, 2, 1]];
    for (lead, first, placed) in [
        (&lead, &first, placed.clone()),
        (&none, &whole, [vec![2; 6], vec![2; 6]]),
        (&copies, &whole, placed),
    ] {
        let helpers = [rank(first), rank(&copies)];
        for swapped in [false, true] {
            let (helpers, placed) = if swapped {
                let swap = |rank: &u16| [0, 2, 1][usize::from(*rank)];
                let placed = placed
                    .each_ref()
                    .map(|layer| layer.iter().map(swap).collect());
                ([helpers[1].clone(), helpers[0].clone()], placed)
            } else {
                (helpers.clone(), placed.clone())
            };
            let (got, served) = affine_ranks(rank(lead), &helpers, placed);
            assert_eq!(got.unwrap(), want);
            for served in served {
                served.unwrap();
            }
        }
    }
}

/// The one rank expected to report a local failure and how to check it.
type LocalFailure = (usize, fn(&BuildError));

/// Runs a failed build. Only the named serving rank may fail independently.
#[track_caller]
fn refused<T>(
    local: Option<LocalFailure>,
    ranks: impl FnOnce() -> (BuildResult<T>, Vec<BuildResult<Served>>),
) -> BuildError {
    let begun = Instant::now();
    let (got, served) = ranks();
    let took = begun.elapsed();
    let error = got.map(drop).unwrap_err();
    assert!(took < SOON, "{took:?}");

    for (rank, served) in (1..).zip(served) {
        if let Some((_, check)) = local.filter(|(at, _)| *at == rank) {
            check(&served.map(drop).unwrap_err());
        } else {
            match served {
                Ok(served) => assert_eq!(served.answered, 0, "rank {rank}"),
                // One whose link the rank that routes never took up hears that it stopped.
                Err(error @ BuildError::Component(Error::Contract(_))) => {
                    assert_matches!(cause(&error), RankError::Stopped);
                }
                Err(error) => drop(let_go::<Served>(Err(error))),
            }
        }
    }
    error
}

/// The model with each layer's experts stacked as MLX stacks them, of the products that `parts` names, where `held` says, and none of
/// them where it doesn't, in a folder with the rest of the model.
fn stacked_holding(held: [bool; 2], parts: &[&str]) -> Folder {
    let mut file = stacked(&weights(&Config::routed()));
    file.tensors.retain(|name, _| {
        let Some((layer, product)) = name.split_once(".switch_mlp.") else {
            return true;
        };
        let layer: usize = layer.trim_start_matches("layers.").parse().unwrap();
        held[layer] && parts.iter().any(|part| product.starts_with(part))
    });
    let mut document = serde_json::to_value(Config::routed()).unwrap();
    document["model_type"] = ROUTED.into();
    folder("stacked", &document.to_string(), &file)
}

/// Every product of an expert.
const PRODUCTS: &[&str] = &["gate.", "up.", "down."];

/// What the routing rank says, and its store's room.
type SaidIn = (Said, [usize; 2]);

/// What ranks over plain links come to, placed as the builder does, each reading its experts from the tensors it is given, which it
/// holds in an `Arc`.
fn given_ranks(
    lead: Rank<'_>,
    helpers: &[Rank<'_>],
) -> (BuildResult<SaidIn>, Vec<BuildResult<Served>>) {
    over_ranks!(
        Dense,
        lead,
        helpers,
        HelperShare::of(0.5),
        |asks: Vec<inproc::Requester>| asks,
        |dir: &Path| Arc::new(Checkpoint::read(dir).unwrap()),
        |store| store.read_by(Given),
        |ready| (said(ready.engine(), &PROMPT, NEW), ready.room())
    )
}

#[test]
fn ranks_reading_experts_from_the_tensors_given_run_what_their_stacks_hold() {
    let whole = MadeUpRouted::folder();
    let want = alone!(Dense, &whole.0);
    assert_eq!(alone!(Dense, &stacked_holding([true; 2], PRODUCTS).0), want);
    // Each layer's stacks on a serving rank of their own, of uneven budgets; the routing rank holds none of them, then the first's.
    let [none, first, second] =
        [[false, false], [true, false], [false, true]].map(|held| stacked_holding(held, PRODUCTS));
    let helpers = [
        rank(&first).cached_in(slots(8)),
        rank(&second).cached_in(slots(6)),
    ];
    // A store's slots are as large as the largest record its rank holds; there are none in a rank that holds none.
    let record = usize::try_from(RECORD).unwrap();
    for (lead, room) in [(&none, [0, 0]), (&first, [7, record])] {
        let (got, served) = given_ranks(rank(lead).cached_in(slots(7)), &helpers);
        assert_eq!(got.unwrap(), (want.clone(), room));
        let served: Vec<Served> = served.into_iter().map(BuildResult::unwrap).collect();
        let rooms: Vec<[usize; 2]> = served.iter().map(|served| served.room).collect();
        assert_eq!(rooms, [[8, record], [6, record]]);
        // The second layer's experts are the second serving rank's alone.
        assert!(served[1].answered > 0, "{served:?}");
    }
    // A rank whose stacks hold only some of a record's matrices is refused, naming one of them.
    let part = stacked_holding([true, false], &["gate.", "up."]);
    let error = refused(None, || given_ranks(rank(&part), &helpers));
    assert_matches!(
        cause(&error),
        RecordError::Incomplete { layer: 0, expert: 0, matrix, .. }
            if matrix == "layers.0.experts.0.gate"
    );
}

#[test]
fn what_ranks_hold_must_agree_and_be_everything() {
    let whole = MadeUpRouted::folder();
    // Nobody has two experts: the first is named.
    let [a, b, c] = [
        holding([&[0, 1, 2], &[0, 1]]),
        holding([ALL, &[2, 5]]),
        holding([&[3], &[0]]),
    ];
    let helpers = [rank(&b), rank(&c)];
    let error = refused(None, || ranks(rank(&a), &helpers, HelperShare::of(0.5)));
    assert_matches!(
        cause(&error),
        RecordError::Gap { layer: 1, expert: 3, matrices }
            if matrices[0] == "layers.1.experts.3.gate"
    );

    // The placement names an absent rank, assigns an absent expert or skips an expert.
    let written = |first: [u16; 6], second: &[u16]| {
        let placed = Written(vec![first.into(), second.into()]);
        let helpers = [rank(&whole), rank(&c)];
        refused(None, || ranks(rank(&whole), &helpers, placed))
    };
    assert_matches!(
        written([0, 1, 2, 0, 3, 0], &[0; 6]),
        BuildError::Placement(PlacementError::Unknown {
            layer: 0,
            expert: 4,
            rank: 3,
            ranks: 3
        })
    );
    assert_matches!(
        written([0, 1, 0, 2, 2, 0], &[0; 6]),
        BuildError::Placement(PlacementError::CannotRun(CannotRun::Missing {
            key: ExpertKey {
                layer: 0,
                expert: 4
            },
            target: 2
        }))
    );
    assert_matches!(
        written([0; 6], &[1; 4]),
        BuildError::Placement(PlacementError::Unassigned {
            layer: 1,
            expert: 4
        })
    );

    // Two ranks have an expert quantized otherwise, which the routing rank lacks; or which it has too.
    let (four, eight) = (quantized(bits(4)), quantized(bits(8)));
    let lead = affine_folder(&four, bits(4), [&[0, 1, 2], ALL]);
    let one = affine_folder(&four, bits(4), [&[3, 4, 5], &[]]);
    let placed = || [vec![0, 0, 0, 1, 1, 1], vec![0; 6]];
    // The numbers of the experts alone are other ones: their other matrices go unread.
    let other = affine_folder(&eight, bits(8), [&[4], &[]]);
    let helpers = [rank(&one), rank(&other)];
    let error = refused(None, || affine_ranks(rank(&lead), &helpers, placed()));
    assert_matches!(
        cause(&error),
        HandshakeError::Disagree { layer: 0, expert: 4, a: 1, b: 2, one, other }
            if one != other
    );

    // Ranks that trust each other don't compare it: the first that has it describes it, held to the routing rank's format, and they
    // give one rank's bytes.
    let want = alone!(Affine, &affine_folder(&four, bits(4), [ALL, ALL]).0);
    let helpers = [rank(&one).trusting(), rank(&other).trusting()];
    let (got, served) = affine_ranks(rank(&lead).trusting(), &helpers, placed());
    assert_eq!(got.unwrap(), want);
    for served in served {
        served.unwrap();
    }
    let other = affine_folder(&eight, bits(8), [&[1], &[]]);
    let helpers = [rank(&one), rank(&other)];
    let error = refused(
        Some((2, |error| {
            assert_matches!(
                cause(error),
                AgreementError::Expert {
                    key: ExpertKey {
                        layer: 0,
                        expert: 1
                    },
                    ..
                }
            );
        })),
        || affine_ranks(rank(&lead), &helpers, placed()),
    );
    assert_matches!(
        error,
        BuildError::Rank(Error::Rank { rank: 2, source, .. })
            if matches!(source.primary(), Error::Transport(TransportError::Rejected(_)))
    );
}

/// [`wide`]'s model in 4 bits in groups of 32, but for layer 0's expert 4: that one is quantized as `params` say, or not at all.
fn unlike(params: Option<AffineParams>) -> TensorFile {
    let file = weights(&wide());
    let own = |name: &str| name.starts_with("layers.0.experts.4.");
    let others = |name: &str| in_groups(&file, name) && !name.ends_with(".router") && !own(name);
    let [quantized, _] = copies(&file, bits(4), DType::F32, others);
    match params {
        Some(params) => copies(&quantized, params, DType::F32, own)[0].clone(),
        None => quantized,
    }
}

/// `block` with an entry that says `said` of each matrix of layer 0's expert 4.
fn entry(mut block: Value, said: &Value) -> Value {
    for part in ["gate", "up", "down"] {
        block[format!("layers.0.experts.4.{part}")] = said.clone();
    }
    block
}

/// What another rank describes is held against what this rank's files or its call say of it, as its own experts are.
#[test]
fn an_expert_that_another_rank_describes_is_as_this_ranks_files_say() {
    let held: [&[usize]; 2] = [&[0, 1, 2, 3, 5], ALL];
    let placed = || [vec![0, 1, 0, 0, 1, 0], vec![0; 6]];
    let (four, eight, wider) = (bits(4), bits(8), AffineParams::new(4, 64).unwrap());
    let same_product = bits(8);
    // The declared and stored quantization differ in size, grouping or presence.
    for (said, theirs, expected) in [
        (block(four), Some(eight), Some(four)),
        (
            entry(block(four), &block(wider)),
            Some(same_product),
            Some(wider),
        ),
        (entry(block(four), &block(eight)), Some(four), Some(eight)),
        (entry(block(four), &false.into()), Some(four), None),
        (entry(block(four), &block(four)), None, Some(four)),
    ] {
        let file = unlike(theirs);
        let lead = said_folder(&file, &said, held);
        // Its own config says what its expert is.
        let own = match theirs {
            Some(params) => entry(block(four), &block(params)),
            None => block(four),
        };
        let helper = said_folder(&file, &own, [ALL, ALL]);
        let error = refused(None, || {
            affine_ranks(rank(&lead), &[rank(&helper)], placed())
        });
        assert_matches!(&error, BuildError::Rank(Error::Rank { rank: 1, .. }));
        assert_matches!(
            cause(&error),
            ExpertError::Description {
                key: ExpertKey {
                    layer: 0,
                    expert: 4
                },
                ..
            }
        );
        let (name, stored, declared) = match cause(&error) {
            MetadataError::Parameters { name, stored, said } => (name, Some(*stored), Some(*said)),
            MetadataError::Dense { name, params } => (name, None, Some(*params)),
            MetadataError::Quantized { name, stored } => (name, *stored, None),
            other => panic!("unexpected metadata error: {other:?}"),
        };
        assert_eq!(name, "layers.0.experts.4.gate");
        assert_eq!((stored, declared), (theirs, expected));
    }
    // Said as it is, or not at all, it is taken.
    let file = unlike(Some(eight));
    let own = entry(block(four), &block(eight));
    let helper = said_folder(&file, &own, [ALL, ALL]);
    let want = alone!(Affine, &helper.0);
    for said in [own, Value::Null] {
        let lead = said_folder(&file, &said, held);
        let (got, served) = affine_ranks(rank(&lead), &[rank(&helper)], placed());
        assert_eq!(got.unwrap(), want);
        assert!(
            served
                .into_iter()
                .all(|served| served.unwrap().answered > 0)
        );
    }
    // What the call says counts as the files do.
    let lead = said_folder(&file, &Value::Null, held);
    let tensors = Checkpoint::read(&lead.0).unwrap();
    let (asks, answers) = inproc::link();
    thread::scope(|scope| {
        scope.spawn(|| {
            let tensors = Checkpoint::read(&helper.0).unwrap();
            let served = worker(
                &cores(),
                ServedExperts::of_model::<MadeUpRouted>(
                    Tensors::new(&helper.0, &tensors).stored_as::<Affine>(),
                )
                .cached_in(slots(12)),
            )
            .run_over(answers);
            assert!(served.is_err());
        });
        let built = Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(&lead.0, &tensors).stored_with(Affine::from(four)))
            .on(&cores())
            .with_experts(|experts| {
                (experts.cached_in(slots(12))).provided_by(LinkedExperts::over(asks))
            })
            .build();
        let error = built.map(drop).unwrap_err();
        assert_matches!(&error, BuildError::Rank(Error::Rank { rank: 1, .. }));
        assert_matches!(
            cause(&error),
            MetadataError::Parameters { name, stored, .. }
                if name == "layers.0.experts.4.gate" && *stored == eight
        );
    });
}

#[test]
fn a_rank_that_routes_over_no_links_is_told_to_leave_the_step_out() {
    // Before anything is read.
    let dir = Path::new("nowhere");
    let tensors = weights(&Config::routed());
    let builder = || {
        Engine::for_model::<MadeUpRouted>()
            .with_tensors(Tensors::new(dir, &tensors).stored_as::<Dense>())
            .on(&cores())
            .with_experts(|experts| experts.cached_in(slots(12)))
    };
    let none: [inproc::Requester; 0] = [];
    let array = builder()
        .with_experts(|experts| experts.provided_by(LinkedExperts::over(none)))
        .build();
    let list = builder().with_experts(|experts| {
        experts.provided_by(LinkedExperts::over(Vec::<inproc::Requester>::new()))
    });
    for refused in [array.map(drop), list.build().map(drop)] {
        assert_matches!(refused, Err(BuildError::NoLinks));
    }
}

/// Makes a link that breaks at its `breaks`-th use: 0 is when it is made, and the others are messages sent on it.
struct Frail {
    link: inproc::Requester,
    breaks: Option<usize>,
    uses: AtomicUsize,
}

impl Frail {
    /// Counts a use of it, and fails if it breaks at it.
    fn used(&self) -> Result<()> {
        let at = self.uses.fetch_add(1, Ordering::Relaxed);
        if self.breaks == Some(at) {
            return Err(Error::link_lost(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "the link broke",
            )));
        }
        Ok(())
    }
}

impl MakeLink for Frail {}

impl<B: Backend> MakeRequesting<B> for Frail {
    type Link = Self;

    fn requesting(self, _: &Arc<B>) -> Result<Self> {
        self.used()?;
        Ok(self)
    }
}

impl Requests for Frail {
    type Ticket = <inproc::Requester as Requests>::Ticket;

    fn submit(
        &self,
        tag: u64,
        request: &[u8],
        reply: usize,
        until: Option<Instant>,
    ) -> Result<Self::Ticket> {
        self.used()?;
        self.link.submit(tag, request, reply, until)
    }

    fn wait(&self, ticket: Self::Ticket, into: &mut [u8], until: Option<Instant>) -> Result<usize> {
        self.link.wait(ticket, into, until)
    }

    fn stop(&self, until: Option<Instant>) -> Result<()> {
        self.link.stop(until)
    }

    fn abort(&self, why: &str) {
        self.link.abort(why);
    }

    fn lost(&self) -> Option<Error> {
        self.link.lost()
    }
}

impl<B: Backend> Requesting<B> for Frail {
    type Exchange = Copied;
    type Counts = ();

    fn counts(&self) -> Option<Arc<()>> {
        None
    }

    fn close(self, _: Option<Instant>) -> Result<()> {
        Ok(())
    }
}

/// The serving rank returns the recording path and original file error.
#[test]
fn a_recording_needs_an_existing_parent_folder() {
    let whole = MadeUpRouted::folder();
    let file = whole.0.join("missing").join("recording");

    let recording = rank(&whole).cached_in(slots(12).with_recording(&file));
    let (routing, mut served) = ranks(rank(&whole), &[recording], HelperShare::of(0.5));
    routing.unwrap();
    assert_matches!(served.pop().unwrap().map(drop),Err(BuildError::Store(StoreError::Create{path,source}))
        if path == file && source.kind() == io::ErrorKind::NotFound);
}

#[test]
fn a_link_that_breaks_at_any_message_lets_every_rank_go() {
    let whole = MadeUpRouted::folder();
    // The routing rank asks each for something that it alone holds.
    let (lead, [a, b, c]) = (
        holding([&[0, 1, 2], &[0, 1, 2]]),
        [
            holding([&[3], &[3]]),
            holding([&[4], &[4]]),
            holding([&[5], &[5]]),
        ],
    );
    let helpers = [&a, &b, &c].map(rank);
    for breaking in 1..=3 {
        // When it is made; agreeing; what it has, told and fetched; two asks, each told and fetched; the placement. After that the
        // engine runs.
        for at in 0..=8 {
            let links = |asks: Vec<inproc::Requester>| -> Vec<Frail> {
                (1..)
                    .zip(asks)
                    .map(|(rank, link)| Frail {
                        link,
                        breaks: (rank == breaking).then_some(at),
                        uses: AtomicUsize::new(0),
                    })
                    .collect()
            };
            let error = refused(None, || {
                over_ranks!(Dense, rank(&lead), &helpers, HelperShare::of(0.5), links)
            });
            let BuildError::Rank(Error::Rank {
                rank,
                source,
                operation,
            }) = &error
            else {
                panic!("unexpected link failure: {error:?}");
            };
            assert_eq!(*rank, breaking);
            assert!(source.is_lost());
            if at == 0 {
                assert_eq!(*operation, "connect");
            }
            assert_eq!(cause::<io::Error>(&error).kind(), io::ErrorKind::BrokenPipe);
        }
    }
    // None breaks.
    let want = alone!(Dense, &whole.0);
    let (got, served) = ranks(rank(&lead), &helpers, HelperShare::of(0.5));
    assert_eq!(got.unwrap(), want);
    for served in served {
        assert!(served.unwrap().answered > 0);
    }
}

/// Fails to place anything.
struct Fails;

impl AssignExperts for Fails {
    fn assign<X: Experts>(self, _: &ExpertCatalog<X>, _: &[Target<'_>]) -> Result<Owners> {
        Err(Error::request(FixtureError::Refused))
    }
}

#[test]
fn a_rank_that_fails_at_any_stage_lets_every_other_go() {
    let whole = MadeUpRouted::folder();
    let good = || rank(&whole);
    // The routing rank: opening what it reads experts from, placing them, making its store, and loading its model.
    let unread = || good().cached_in(slots(12).read_by(Disks::of(["nowhere"])));
    let backwards = Faded::new().with_half_lives(-1.0, 1.0);
    let unmade = || good().cached_in(slots(12).evicted_by(backwards));
    let lacks = folder_of(&Config::routed(), ROUTED, |name| name == "norm.weight");
    let failed = |lead| {
        refused(None, || {
            ranks(lead, &[good(), good(), good()], HelperShare::of(0.5))
        })
    };
    assert_eq!(
        cause::<io::Error>(&failed(unread())).kind(),
        io::ErrorKind::NotFound
    );
    assert_matches!(cause(&failed(unmade())), PolicyError::Fading { .. });
    assert_matches!(cause(&failed(rank(&lacks))), TensorError::Missing { name } if name == "norm.weight");
    assert_matches!(
        failed(good().in_chunks(0)),
        BuildError::Scheduler(SettingsError::ZeroChunk)
    );
    let error = refused(None, || ranks(good(), &[good(), good(), good()], Fails));
    assert_matches!(cause(&error), FixtureError::Refused);

    // Each serving rank in turn: before it links, at what it is asked to agree to, and making its store once it is told the placement,
    // when the others may be ready.
    let other = Config {
        top: 3,
        ..Config::routed()
    };
    let other = folder_of(&other, ROUTED, |_| false);
    for at in 1..=3 {
        let fail = |rank, check: fn(&BuildError)| {
            let mut helpers = [good(), good(), good()];
            helpers[at - 1] = rank;
            let error = refused(Some((at, check)), || {
                ranks(good(), &helpers, HelperShare::of(0.5))
            });
            let BuildError::Rank(Error::Rank { rank, source, .. }) = error else {
                panic!("unexpected rank error: {error}")
            };
            assert_eq!(rank, at);
            source
        };
        let lost = fail(unread(), |error| {
            assert_eq!(cause::<io::Error>(error).kind(), io::ErrorKind::NotFound);
        });
        assert!(lost.is_lost());
        let model = fail(rank(&other), |error| {
            assert_matches!(cause(error), AgreementError::Model);
        });
        let policy = fail(unmade(), |error| {
            assert_matches!(cause(error), PolicyError::Fading { .. });
        });
        for error in [model, policy] {
            assert_matches!(
                error.primary(),
                Error::Transport(TransportError::Rejected(_))
            );
        }
    }
    // Two of them: the first to fail is told of, and the other may have been let go before it was told the placement.
    let (got, served) = ranks(good(), &[good(), unmade(), unmade()], HelperShare::of(0.5));
    let got = got.map(drop).unwrap_err();
    let BuildError::Rank(Error::Rank { rank, source, .. }) = got else {
        panic!("unexpected routing error: {got}")
    };
    assert_matches!(rank, 2 | 3);
    assert_matches!(
        source.primary(),
        Error::Transport(TransportError::Rejected(_))
    );
    for (at, result) in (1..).zip(served) {
        match result {
            Ok(served) if at == 1 => assert_eq!(served.answered, 0),
            Err(error) if at == rank => assert_matches!(cause(&error), PolicyError::Fading { .. }),
            Err(error @ BuildError::Component(Error::Transport(_))) => {
                drop(let_go::<Served>(Err(error)));
            }
            Err(error) if at != 1 => assert_matches!(cause(&error), PolicyError::Fading { .. }),
            other => panic!("unexpected result on rank {at}: {:?}", other.map(drop)),
        }
    }
}

#[test]
fn a_report_holds_each_links_counts() {
    let whole = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&whole.0).unwrap();
    // The links' part of a report of a rank that routes to as many others.
    let report = |others: usize| -> (Value, Vec<u64>) {
        let seen: Vec<_> = (0..others).map(|_| Arc::new(Seen::default())).collect();
        let (asks, answers): (Vec<_>, Vec<_>) = (0..others).map(|_| inproc::link()).unzip();
        let report = thread::scope(|scope| {
            for link in answers {
                let tensors = Tensors::new(&whole.0, &tensors).stored_as::<Dense>();
                let experts = ServedExperts::of_model::<MadeUpRouted>(tensors);
                scope.spawn(move || {
                    worker(&cores(), experts.cached_in(slots(12)))
                        .run_over(link)
                        .unwrap()
                });
            }
            let links = asks.into_iter().zip(&seen);
            let links: Vec<_> = links
                .map(|(link, seen)| Watched(link, Arc::clone(seen)))
                .collect();
            let mut ready = Engine::for_model::<MadeUpRouted>()
                .with_tensors(Tensors::new(&whole.0, &tensors).stored_as::<Dense>())
                .on(&cores())
                .with_experts(|experts| {
                    let linked = LinkedExperts::over(links).placed_by(HelperShare::of(0.5));
                    experts.cached_in(slots(12)).provided_by(linked)
                })
                .build()
                .unwrap();
            said(ready.engine(), &PROMPT, NEW);
            assert_eq!(ready.counts().ranks.len(), others);
            Ready::finish(ready, Ok(())).unwrap().1
        });
        let asked = seen.iter().map(|seen| seen.asked.load(Ordering::Relaxed));
        (report, asked.collect())
    };
    // One link's are beside the pass's, as ever.
    let (one, asked) = report(1);
    let want = json!({"exchanges": {"asked": asked[0], "copied_by_policy": 0}});
    assert_eq!(one, want);
    let (three, asked) = report(3);
    assert!(asked.iter().all(|asked| *asked > 0));
    let ranks: BTreeMap<String, Value> = (1..)
        .zip(asked)
        .map(|(rank, asked): (u16, _)| (rank.to_string(), json!({"asked": asked})))
        .collect();
    let want = json!({"exchanges": {"ranks": ranks, "copied_by_policy": 0}});
    assert_eq!(three, want);
}
