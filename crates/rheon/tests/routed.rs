//! Ranks through the builder over routed sets, in one process on the CPU, over `jaccl-rs`'s in-process fabric: however the graph is
//! laid out and whichever path an exchange takes, they give one rank's logits, kept rows, tokens and log probabilities, each serving
//! rank answers exactly the exchanges it was sent, every rank's set closes with success, and a rank that fails lets every other go
//! soon.

#![cfg(unix)]

use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{Arc, atomic::Ordering, mpsc},
    thread,
    time::{Duration, Instant},
};

use jaccl_rs::fake::{Fabric, Stage};
use rheon::{
    Dense, Engine, Error, Result, Sequence,
    builder::{Ready, Served, placement::HelperShare},
    cpu,
    family::Tensors,
    safetensors::Checkpoint,
    sample::{Chooser, Limit, TokenEngine},
    states::{KeptPaired, Paired, Rows, States},
    testing::{
        Config, MadeUpRouted, ROUTED, Written, folder_of,
        forms::{Said, decoded},
        routed_settings as settings,
    },
};
use rheon_testing::{folder::Folder, steps::step_passed};
use rheon_transport_jaccl::{
    Routed,
    builder::{OnFabric, RoutedRdma},
    in_process_ranks,
};

/// The prompt every run reads.
const PROMPT: [u32; 10] = [1, 70, 33, 202, 8, 104, 6, 1, 33, 250];
/// Tokens decoded after it, at most.
const NEW: usize = 12;
/// How long ranks of which one fails may take to end: less than any of them waits for a message.
const SOON: Duration = Duration::from_secs(20);
/// How long any run of ranks may take before the test gives up on it.
const WATCHDOG: Duration = Duration::from_secs(120);
/// Steps taken by hand: the prompt in two cuts, then two tokens decoded.
const STEPS: [&[u32]; 4] = [&[1, 70, 33, 202, 8, 104], &[6, 1, 33, 250], &[14], &[7]];

/// The rows a sequence keeps, by where they start and how many they are, as bytes.
type Kept = Vec<(usize, usize, Vec<u8>)>;

/// The bits of the logits of every row, and what the sequence keeps, after each of [`STEPS`].
type Stepped = Vec<(Vec<u32>, Kept)>;

/// What a rank that routes, or one alone, gives: by hand, and through its engine.
type Gave = (Stepped, Said);

/// What the sequence of `state` keeps of each layer: attention's keys and values.
fn kept(state: &States<cpu::Backend, Paired<Rows>>) -> Kept {
    let mut kept = Vec::new();
    for layer in 0.. {
        let rows = match state.kept(layer) {
            Some(KeptPaired::Plain(rows)) => rows,
            Some(_) => unreachable!("layer {layer}'s rows"),
            None => return kept,
        };
        for tensor in 0..2 {
            let cached = rows.tensor(tensor);
            kept.extend(cached.map(|cached| (cached.start, cached.rows, cached.buffer.to_bytes())));
        }
    }
    kept
}

/// What a rank that routes, or one alone, `$ready`, gives: each of [`STEPS`] taken by its engine's model, its experts run as its engine
/// runs them; then what it says through its engine, as `$run` runs it on `$fabric`.
macro_rules! gave {
    ($ready:expr, $run:expr, $fabric:expr) => {{
        let ready = &mut $ready;
        let engine = ready.engine();
        let (model, passes) = (engine.model(), engine.passes());
        let backend = cpu::Backend::new();
        let mut sequence = Sequence::new(model.state()?);
        let stepped: Stepped = (STEPS.iter())
            .map(|tokens| {
                let scores = step_passed(
                    &backend,
                    (model, model.config()),
                    passes,
                    &mut sequence,
                    tokens,
                );
                let bits = scores.into_iter().map(f32::to_bits).collect();
                (bits, kept(sequence.state()))
            })
            .collect();
        let said = $run(
            &mut |step| match step {
                Step::Read => {
                    TokenEngine::read(ready.engine(), &PROMPT, &Chooser::greedy(), &Limit::None)?;
                    Ok(Said::new())
                }
                Step::Decode(new) => decoded(ready.engine(), new),
            },
            $fabric,
        );
        said.map(|said| (stepped, said))
    }};
}

/// Who runs which expert, as the routing rank is told.
#[derive(Clone)]
enum Place {
    Written(Written),
    /// As the builder places by default.
    Shared,
}

/// What each rank of a graph does.
#[derive(Clone)]
enum Role {
    /// Routes, asking these ranks, numbered by the builder in this order from 1, placing as given, with these setting changes.
    Routes(Vec<usize>, Place, Vec<&'static str>),
    /// Serves the rank that routes, reading this folder if given, with these setting changes.
    Serves(usize, Option<PathBuf>, Vec<&'static str>),
    /// Only forwards.
    Forwards,
}

/// A step of a run through the engine.
enum Step {
    /// Reads the prompt.
    Read,
    /// Decodes up to so many tokens on from where it is.
    Decode(usize),
}

/// What the routing rank does through its engine once it is built, step by step, on a fabric it may break.
type Run = fn(&mut dyn FnMut(Step) -> Result<Said>, &Fabric) -> Result<Said>;

/// What a rank came to.
#[derive(Debug)]
enum Came {
    /// The routing rank: what it gave, and by builder rank, how many requests it sent once it was built (its exchanges).
    Said(Gave, BTreeMap<u16, u64>),
    Served(Served),
    Forwarded,
}

/// What the model gives alone.
fn alone() -> Gave {
    let whole = MadeUpRouted::folder();
    let tensors = Checkpoint::read(&whole.0).unwrap();
    let mut ready = Engine::for_model::<MadeUpRouted>()
        .with_tensors(Tensors::new(&whole.0, &tensors).stored_as::<Dense>())
        .using_backend(cpu::Backend::new())
        .with_settings(settings(&[]))
        .build()
        .unwrap();
    let fabric = Fabric::default();
    let gave: Result<Gave> = (|| gave!(ready, says, &fabric))();
    ready.finish(Ok(())).unwrap();
    gave.unwrap()
}

/// Requests each link of a routing rank `$ready` has sent so far, by builder rank.
macro_rules! asked {
    ($ready:expr) => {{
        let (counts, _) = $ready.exchanges();
        (counts.into_iter())
            .map(|(rank, counts)| (rank, counts.traffic.requests.load(Ordering::Relaxed)))
            .collect::<BTreeMap<u16, u64>>()
    }};
}

/// Runs each rank of the graph of `edges` as `roles` say, in one process over `fabric`, the routing rank's run as `run` says. What
/// each rank came to, in the ranks' order; within [`WATCHDOG`], or the test fails.
fn ranks(
    fabric: &Arc<Fabric>,
    edges: &[(usize, usize)],
    roles: Vec<Role>,
    run: Run,
) -> Vec<Result<Came>> {
    let (fabric, edges) = (Arc::clone(fabric), edges.to_vec());
    let (came, coming) = mpsc::channel();
    thread::spawn(move || {
        let whole = Arc::new(MadeUpRouted::folder());
        let on = OnFabric(Arc::clone(&fabric));
        let ranks = in_process_ranks(&fabric, roles.len(), &edges, move |config| {
            let rank = config.rank();
            match roles[rank].clone() {
                Role::Routes(peers, place, changes) => {
                    let tensors = Checkpoint::read(&whole.0).unwrap();
                    let links = RoutedRdma::peers_by(Routed::new(config, 1, peers), on.clone());
                    let builder = Engine::for_model::<MadeUpRouted>()
                        .with_tensors(Tensors::new(&whole.0, &tensors).stored_as::<Dense>())
                        .using_backend(cpu::Backend::new())
                        .with_settings(settings(&changes));
                    let mut ready = match place {
                        Place::Written(placed) => builder
                            .routing_over(links, |ranks| ranks.placed_by(placed))
                            .build()?,
                        Place::Shared => builder
                            .routing_over(links, |ranks| ranks.placed_by(HelperShare))
                            .build()?,
                    };
                    let built = asked!(ready);
                    let outcome = (|| gave!(ready, run, &on.0))();
                    let after = asked!(ready);
                    let (gave, _) = Ready::finish(ready, outcome)?;
                    let exchanges = (after.into_iter())
                        .map(|(rank, asked)| (rank, asked - built[&rank]))
                        .collect();
                    Ok(Came::Said(gave, exchanges))
                }
                Role::Serves(routing, folder, changes) => {
                    let dir = folder.unwrap_or_else(|| whole.0.clone());
                    let tensors = Checkpoint::read(&dir).unwrap();
                    let mut link =
                        RoutedRdma::peers_by(Routed::new(config, 1, [routing]), on.clone());
                    let served = Engine::for_model::<MadeUpRouted>()
                        .with_tensors(Tensors::new(&dir, &tensors).stored_as::<Dense>())
                        .using_backend(cpu::Backend::new())
                        .serving_over(link.remove(0))
                        .with_settings(settings(&changes))
                        .serve_experts()?;
                    Ok(Came::Served(served))
                }
                Role::Forwards => {
                    Routed::new(config, 1, [])
                        .connect_on(&mut on.0.backend())?
                        .relay()?;
                    Ok(Came::Forwarded)
                }
            }
        });
        drop(came.send(ranks.unwrap()));
    });
    let came = coming.recv_timeout(WATCHDOG);
    came.unwrap_or_else(|error| panic!("ranks that didn't end: {error}"))
}

/// Reads the prompt and decodes.
fn says(step: &mut dyn FnMut(Step) -> Result<Said>, _: &Fabric) -> Result<Said> {
    step(Step::Read)?;
    step(Step::Decode(NEW))
}

/// Reads the prompt and decodes a token, then fails.
fn fails(step: &mut dyn FnMut(Step) -> Result<Said>, _: &Fabric) -> Result<Said> {
    step(Step::Read)?;
    step(Step::Decode(1))?;
    Err(Error::Backend("given up on purpose".into()))
}

/// Reads the prompt and decodes a token, then breaks the fabric's next send and decodes on, which must fail: a link that breaks
/// between two decoded tokens.
fn breaks(step: &mut dyn FnMut(Step) -> Result<Said>, fabric: &Fabric) -> Result<Said> {
    step(Step::Read)?;
    step(Step::Decode(1))?;
    fabric.fail_next(Stage::PostSend);
    let decoding = step(Step::Decode(1));
    assert!(decoding.is_err(), "decoding went on past a broken link");
    decoding
}

/// Two experts for rank 1, six for rank 2, three for rank 3, and one for the routing rank.
fn placed() -> Place {
    Place::Written(Written(vec![
        vec![2, 1, 2, 3, 2, 0],
        vec![2, 2, 3, 1, 3, 2],
    ]))
}

/// Checks that the routing rank said `want`, and that each serving rank answered exactly the exchanges it was sent once ranks were
/// built, mapped through `peers`, the routing rank's peers in the order the builder numbers them. The serving ranks, by builder rank.
#[track_caller]
fn one_ranks(came: Vec<Result<Came>>, peers: &[usize], want: &Gave) -> BTreeMap<u16, Served> {
    let mut exchanges = None;
    let mut served = BTreeMap::new();
    for (rank, came) in came.into_iter().enumerate() {
        match came.unwrap() {
            Came::Said(gave, sent) => {
                assert_eq!(&gave, want);
                exchanges = Some(sent);
            }
            Came::Served(one) => {
                let numbered = (1..).zip(peers).find(|&(_, &peer)| peer == rank);
                served.insert(numbered.unwrap().0, one);
            }
            Came::Forwarded => {}
        }
    }
    let exchanges = exchanges.unwrap();
    assert!(exchanges.keys().eq(served.keys()), "{exchanges:?}");
    for (rank, served) in &served {
        assert_eq!(served.answered as u64, exchanges[rank], "rank {rank}");
    }
    served
}

#[test]
fn ranks_over_routed_sets_give_one_ranks_tokens_however_the_graph_is_laid_out() {
    let want = alone();
    let serves = |changes: &[&'static str]| Role::Serves(0, None, changes.to_vec());
    // Uneven budgets: the last has room for the fewest.
    let budgets: [&[&str]; 3] = [&["store.slots=12"], &["store.slots=8"], &["store.slots=6"]];
    let peers = [1, 2, 3];
    // A star around the routing rank; a line from it, the far serving ranks reached through the others. Placed as written, and as
    // the builder places, every expert of the routing rank's shared out.
    let star = [(0, 1), (0, 2), (0, 3)];
    let line = [(0, 1), (1, 2), (2, 3)];
    for (edges, place) in [(star, placed()), (line, placed()), (line, Place::Shared)] {
        let fabric = Arc::new(Fabric::default());
        let changes = vec!["store.slots=7", "placement.helper_share=1.0"];
        let lead = Role::Routes(peers.to_vec(), place, changes);
        let roles = vec![
            lead,
            serves(budgets[0]),
            serves(budgets[1]),
            serves(budgets[2]),
        ];
        let ends = one_ranks(ranks(&fabric, &edges, roles, says), &peers, &want);
        for ((rank, end), room) in ends.into_iter().zip([12, 8, 6]) {
            assert!(end.answered > 0, "rank {rank}");
            assert_eq!(end.room[0], room, "rank {rank}");
        }
    }
    // The routing rank in the middle of a line, a serving rank on either side, one reached through a rank that only forwards.
    let fabric = Arc::new(Fabric::default());
    let two = Written(vec![vec![1, 2, 1, 2, 0, 1], vec![2, 1, 2, 1, 2, 0]]);
    let roles = vec![
        Role::Serves(1, None, vec![]),
        Role::Routes(vec![0, 3], Place::Written(two), vec![]),
        Role::Forwards,
        Role::Serves(1, None, vec![]),
    ];
    one_ranks(ranks(&fabric, &line, roles, says), &[0, 3], &want);
}

/// On a diamond, the far serving rank's exchanges pass through one serving rank or the other as ranks are numbered: the same tokens and
/// log probabilities. The path is checked by the edge left unused: a send lost there would fail the run.
#[test]
fn the_path_an_exchange_takes_changes_no_byte() {
    let want = alone();
    // By builder rank: 1 and 2 are the diamond's sides, 3 its far end. `jaccl-rs` routes through the lower of two ranks.
    let cases = [
        // Sides 1 and 2, far end 3: through rank 1, so the side numbered 2 never sends to the far end.
        (
            [(0, 1), (0, 2), (1, 3), (2, 3)],
            vec![1, 2, 3],
            ["2/3", "3/2"],
        ),
        // Sides 3 and 2, far end 1: through rank 2, so the side numbered 3 never sends to the far end.
        (
            [(0, 3), (0, 2), (3, 1), (2, 1)],
            vec![3, 2, 1],
            ["3/1", "1/3"],
        ),
    ];
    for (edges, peers, unused) in cases {
        let fabric = Arc::new(Fabric::default());
        for device in unused {
            fabric.drop_send(device, 1);
        }
        let mut roles = vec![Role::Serves(0, None, vec![]); 4];
        roles[0] = Role::Routes(peers.clone(), placed(), vec![]);
        one_ranks(ranks(&fabric, &edges, roles, says), &peers, &want);
        assert_eq!(
            fabric.pending_drops(),
            2,
            "{peers:?}: a send on the path not taken"
        );
    }
}

/// Checks that every rank failed, soon: the rank `failing` with `why`, every other with it or let go.
#[track_caller]
fn all_fail(began: Instant, came: Vec<Result<Came>>, failing: usize, why: &str) {
    assert!(began.elapsed() < SOON, "took {:?}", began.elapsed());
    for (rank, came) in came.into_iter().enumerate() {
        let error = came.map(drop).unwrap_err();
        let said = error.to_string().contains(why);
        if rank == failing {
            assert!(said, "rank {rank}: {error}");
        } else {
            assert!(error.is_lost() || said, "rank {rank}: {error}");
        }
    }
}

/// The model with layer 0's expert 4 missing from its folder.
fn lacking() -> Folder {
    folder_of(&Config::routed(), ROUTED, |name| {
        name.starts_with("layers.0.experts.4.")
    })
}

#[test]
fn a_rank_that_fails_lets_every_other_go_soon() {
    let line = [(0, 1), (1, 2), (2, 3)];
    let serves = || Role::Serves(0, None, vec![]);
    let routes = || Role::Routes(vec![1, 2, 3], placed(), vec![]);

    // A serving rank that can't make its store once it is told the placement.
    let fabric = Arc::new(Fabric::default());
    let unmade = Role::Serves(0, None, vec!["store.fading=[-1.0, 1.0, 0.5]"]);
    let began = Instant::now();
    let came = ranks(
        &fabric,
        &line,
        vec![routes(), serves(), unmade, serves()],
        says,
    );
    all_fail(began, came, 2, "half_lives");

    // A placement the routing rank refuses once the ranks are linked and have said what they hold: an expert given to a rank whose
    // folder lacks it.
    let fabric = Arc::new(Fabric::default());
    let lacks = lacking();
    let wrong = Place::Written(Written(vec![vec![0, 1, 2, 0, 2, 0], vec![0; 6]]));
    let roles = vec![
        Role::Routes(vec![1, 2, 3], wrong, vec![]),
        serves(),
        Role::Serves(0, Some(lacks.0.clone()), vec![]),
        serves(),
    ];
    let began = Instant::now();
    all_fail(
        began,
        ranks(&fabric, &line, roles, says),
        0,
        "isn't among what rank 2 holds",
    );

    // A link that breaks mid-decode, after the first token.
    let fabric = Arc::new(Fabric::default());
    let began = Instant::now();
    let came = ranks(
        &fabric,
        &line,
        vec![routes(), serves(), serves(), serves()],
        breaks,
    );
    assert!(began.elapsed() < SOON, "took {:?}", began.elapsed());
    for (rank, came) in came.into_iter().enumerate() {
        let error = came.map(drop).unwrap_err();
        assert!(
            error.is_lost() || error.to_string().contains("injected"),
            "rank {rank}: {error}"
        );
    }

    // The routing rank failing once it has asked: after the first token, its run fails.
    let fabric = Arc::new(Fabric::default());
    let began = Instant::now();
    let came = ranks(
        &fabric,
        &line,
        vec![routes(), serves(), serves(), serves()],
        fails,
    );
    all_fail(began, came, 0, "given up on purpose");
}
