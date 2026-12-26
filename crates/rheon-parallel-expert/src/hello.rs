//! What the rank that routes and each serving rank settle before any request: that they run the same model ([`agree`]), what the serving
//! rank has of its experts ([`has`]), the tensors of those that the rank that routes lacks ([`described`]), and the placement, with the
//! serving rank's number in it ([`tell`]), so that all agree on who runs what. A serving rank answers them, in this order ([`hear`]).

use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Bound,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use rheon_core::{
    DType, Described, Error, ExpertCatalog, ExpertKey, Experts, LayerNames, Layout as _, Numbers,
    Observing, Result, TensorDesc,
};
use rheon_transport::{Request as _, Requests, Serves};

use crate::{Offer, Placement};

use std::{array::TryFromSliceError, collections::TryReserveError, num::TryFromIntError};

/// A placement or expert description could not be exchanged.
#[derive(Debug, thiserror::Error)]
pub enum HandshakeError {
    /// The response count differs from the request.
    #[error("answers for {actual} experts, not {expected}")]
    Count {
        /// Observed value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
    /// Invalid encoded length.
    #[error("an answer's length that can't be read: {source}")]
    Length {
        /// Original failure.
        source: TryFromSliceError,
    },
    /// The answer length cannot be represented.
    #[error("an answer of {len} bytes: {source}")]
    Size {
        /// Requested length.
        len: u64,
        /// Original failure.
        source: TryFromIntError,
    },
    /// Storage for the answer was refused.
    #[error("an answer of {len} bytes: {source}")]
    Reserve {
        /// Requested length.
        len: usize,
        /// Original failure.
        source: TryReserveError,
    },
    /// A piece of the response was truncated.
    #[error("{actual} bytes of a piece of {piece}")]
    Piece {
        /// Requested piece length in bytes.
        piece: usize,
        /// Observed value.
        actual: usize,
    },
    /// Two ranks describe different quantization.
    #[error("layer {layer}'s expert {expert} is {one:?} on rank {a}, {other:?} on rank {b}")]
    Disagree {
        /// Layer index.
        layer: u16,
        /// Expert index.
        expert: u16,
        /// First reporting rank.
        a: u16,
        /// Second reporting rank.
        b: u16,
        /// Matrix formats reported by the first rank.
        one: Vec<String>,
        /// Matrix formats reported by the second rank.
        other: Vec<String>,
    },
    /// Wrong matrix count.
    #[error("rank {rank} describes {actual} matrices of layer {layer}'s expert {expert}")]
    Matrices {
        /// Rank index.
        rank: u16,
        /// Expert index.
        expert: u16,
        /// Layer index.
        layer: u16,
        /// Observed value.
        actual: usize,
    },
    /// Part names disagree with the catalog.
    #[error("{key:?}'s tensors")]
    Tensors {
        /// Requested key.
        key: ExpertKey,
    },
    /// Unreadable acknowledgement.
    #[error("an acknowledgement of {got} bytes that can't be read")]
    Acknowledgement {
        /// Observed value.
        got: usize,
    },
    /// Unreadable placement.
    #[error("a placement that can't be read")]
    Placement,
    /// Unexpected message tag.
    #[error("a message tagged {tag} out of order")]
    Tag {
        /// Received message tag.
        tag: u64,
    },
    /// Unreadable expert request.
    #[error("an ask that can't be read")]
    Ask,
    /// Unreadable piece request.
    #[error("a fetch that can't be read")]
    Fetch,
    /// A piece lies outside the answer.
    #[error("bytes {at}..+{len} of an answer of {available}")]
    Range {
        /// Stage index.
        at: u64,
        /// Requested length.
        len: u64,
        /// Bytes in the answer.
        available: usize,
    },
    /// Unreadable expert description.
    #[error("an answer that can't be read")]
    Answer,
}

/// How long each message may take.
const PATIENCE: Duration = Duration::from_secs(300);

/// Tags: the placement's, last; what both must share, first; then what a rank has, asks for experts' tensors, and pieces of the answers
/// to these two.
const PLACE: u64 = 0;
const AGREE: u64 = 1;
const ASK: u64 = 2;
const FETCH: u64 = 3;
const HAS: u64 = 4;
/// What a rank asked for what it has is asked besides: all that it offers.
const OFFER: u8 = 1;

/// Bytes of an answer fetched at a time: few enough for any link's slots.
pub const PIECE: usize = 16 << 10;

/// The tensors of one matrix of an expert, as a serving rank's checkpoint has them: the numbers of its quantization, and each tensor, as
/// the format names them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatrixTensors {
    /// Its quantization's numbers.
    pub numbers: Numbers,
    /// Each tensor, in the order of the format's parts.
    pub tensors: Vec<PartTensor>,
}

/// One tensor of a matrix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartTensor {
    /// Its name after its matrix's, such as `weight`: ranks may name a matrix otherwise.
    pub name: String,
    /// Its descriptor, its bytes' if its type has no [`DType`].
    pub desc: TensorDesc,
    /// The name of such a type.
    pub raw: Option<String>,
}

/// An expert's matrices' tensors, in the order of its record.
pub type ExpertTensors = Vec<MatrixTensors>;

/// Experts of one layer, by number: runs of them, each its first and its last, in order.
pub type Runs = Vec<[u16; 2]>;

/// The runs of `ids`, which are in order.
fn runs(ids: impl IntoIterator<Item = u16>) -> Runs {
    let mut runs = Runs::new();
    for id in ids {
        match runs.last_mut() {
            Some([_, last]) if last.checked_add(1) == Some(id) => *last = id,
            _ => runs.push([id, id]),
        }
    }
    runs
}

/// The experts `keys`, in order, by layer.
fn by_layer(keys: BTreeSet<ExpertKey>) -> BTreeMap<u16, Runs> {
    let mut layers = BTreeMap::<_, Vec<u16>>::new();
    for key in keys {
        layers.entry(key.layer).or_default().push(key.expert);
    }
    (layers.into_iter())
        .map(|(layer, ids)| (layer, runs(ids)))
        .collect()
}

/// The experts of `runs`.
fn ids(runs: &[[u16; 2]]) -> impl Iterator<Item = u16> {
    runs.iter().flat_map(|&[first, last]| first..=last)
}

/// How a rank's experts are quantized: of each layer, each way that some are, each matrix's in words, and which are.
pub type Quantized = BTreeMap<u16, Vec<(Vec<String>, Runs)>>;

/// How the experts of `catalog` are quantized.
pub fn quantized<X: Experts>(catalog: &ExpertCatalog<X>) -> Result<Quantized> {
    let mut layers = Quantized::new();
    for (layer, experts) in catalog.layers() {
        let mut ways: Vec<(Vec<String>, Vec<u16>)> = Vec::new();
        for expert in experts.ids() {
            let said = catalog.quantized(ExpertKey { layer, expert })?;
            match ways.iter_mut().find(|(way, _)| *way == said) {
                Some((_, ids)) => ids.push(expert),
                None => ways.push((said, vec![expert])),
            }
        }
        let ways: Vec<_> = (ways.into_iter())
            .map(|(way, ids)| (way, runs(ids)))
            .collect();
        if !ways.is_empty() {
            layers.insert(layer, ways);
        }
    }
    Ok(layers)
}

/// The first expert that both `ours` and `theirs` have, but quantized otherwise, and how each says it is.
pub fn differing<'a>(
    ours: &'a Quantized,
    theirs: &'a Quantized,
) -> Option<(ExpertKey, [&'a [String]; 2])> {
    for (&layer, here) in ours {
        let by_id = |ways: &'a [(Vec<String>, Runs)]| -> BTreeMap<u16, &'a [String]> {
            let each = |(way, runs): &'a (Vec<String>, Runs)| ids(runs).map(move |id| (id, &**way));
            ways.iter().flat_map(each).collect()
        };
        let there = by_id(theirs.get(&layer).map_or(&[], Vec::as_slice));
        let differs = (by_id(here).into_iter()).find_map(|(expert, here)| {
            Some((expert, here, *there.get(&expert)?)).filter(|(_, a, b)| a != b)
        });
        if let Some((expert, here, there)) = differs {
            return Some((ExpertKey { layer, expert }, [here, there]));
        }
    }
    None
}

/// What a rank has of a model's experts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Has {
    /// Those its folder describes, and how they are quantized.
    described: Quantized,
    /// Those that what it reads experts from holds, by layer.
    held: BTreeMap<u16, Runs>,
    /// Those of them that the model runs and it can't, by layer: each reason, and which. Said only by one that was asked for all it offers.
    refused: BTreeMap<u16, Vec<(String, Runs)>>,
    /// The slots of its store, if they are a fixed number and it was asked for all it offers.
    slots: Option<u64>,
}

impl Has {
    /// Those of `catalog`, of which its disks hold those that `holds` says.
    pub fn of<X: Experts>(
        catalog: &ExpertCatalog<X>,
        holds: impl Fn(ExpertKey) -> bool,
    ) -> Result<Self> {
        let held = catalog.layers().map(|(layer, experts)| {
            let held = (experts.ids()).filter(|&expert| holds(ExpertKey { layer, expert }));
            (layer, runs(held))
        });
        Ok(Self {
            described: quantized(catalog)?,
            held: held.filter(|(_, runs)| !runs.is_empty()).collect(),
            ..Self::default()
        })
    }

    /// The same, with all that `offer` says of what the rank could run.
    #[must_use]
    pub fn offering(mut self, offer: &Offer) -> Self {
        self.held = by_layer(offer.holds.iter().copied().collect());
        let mut refused = BTreeMap::<_, BTreeMap<&String, Vec<u16>>>::new();
        for (key, why) in &offer.refused {
            let layer = refused.entry(key.layer).or_default();
            layer.entry(why).or_default().push(key.expert);
        }
        let each = |ways: BTreeMap<&String, Vec<u16>>| {
            let ways = ways.into_iter().map(|(why, ids)| (why.clone(), runs(ids)));
            ways.collect()
        };
        self.refused = (refused.into_iter())
            .map(|(layer, ways)| (layer, each(ways)))
            .collect();
        self.slots = offer.slots.map(|slots| slots as u64);
        self
    }

    /// What the rank could run, as far as it said.
    pub fn offer(&self) -> Offer {
        let refused = self.refused.iter().flat_map(|(&layer, ways)| {
            ways.iter().flat_map(move |(why, runs)| {
                ids(runs).map(move |expert| (ExpertKey { layer, expert }, why.clone()))
            })
        });
        Offer {
            refused: refused.collect(),
            slots: (self.slots).map(|slots| usize::try_from(slots).unwrap_or(usize::MAX)),
            ..Offer::holding(self.held())
        }
    }

    /// The experts that its disks hold, by layer and number.
    pub fn held(&self) -> impl Iterator<Item = ExpertKey> {
        (self.held.iter())
            .flat_map(|(&layer, runs)| ids(runs).map(move |expert| ExpertKey { layer, expert }))
    }
}

/// What the rank that routes tells a serving rank last.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Told {
    /// The serving rank's number.
    pub rank: u16,
    /// Who runs which expert.
    pub placement: Placement,
}

/// What a serving rank acknowledges once it is ready: what its guesser, as made, observes, and the layers the placement gives it whose
/// router's rows its guesser can't score, if it were shown them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Acknowledged {
    /// What its guesser observes; nothing if it has none.
    pub observing: Observing,
    /// The layers whose rows its guesser can't score.
    pub refused: BTreeSet<u16>,
}

impl Acknowledged {
    /// As bytes: what it observes, then a bit for each of `placed`, the layers the placement gives the rank in order, set where it
    /// refuses.
    fn to_bytes(&self, placed: &[u16]) -> Vec<u8> {
        let mut bytes = vec![0; acknowledged_len(placed.len())];
        bytes[0] = self.observing.to_byte();
        for (at, layer) in placed.iter().enumerate() {
            if self.refused.contains(layer) {
                bytes[1 + at / 8] |= 1 << (at % 8);
            }
        }
        bytes
    }

    /// Of `bytes`, as [`to_bytes`](Self::to_bytes) writes them for `placed`; none for any other length or a bit it doesn't write.
    fn from_bytes(bytes: &[u8], placed: &[u16]) -> Option<Self> {
        let (&first, bits) = bytes.split_first()?;
        if bytes.len() != acknowledged_len(placed.len()) {
            return None;
        }
        let set = |at: usize| bits[at / 8] & (1 << (at % 8)) != 0;
        // No bit past the placed layers.
        if (placed.len()..8 * bits.len()).any(set) {
            return None;
        }
        let refused = (placed.iter().enumerate())
            .filter(|&(at, _)| set(at))
            .map(|(_, &layer)| layer);
        Some(Self {
            observing: Observing::from_byte(first)?,
            refused: refused.collect(),
        })
    }
}

/// Bytes of an acknowledgement of a rank that the placement gives `placed` layers.
const fn acknowledged_len(placed: usize) -> usize {
    1 + placed.div_ceil(8)
}

/// What a serving rank answers before it serves.
pub trait Answers {
    /// Checks what the rank that routes says both must share, `agreed`, against its own. Fails, naming the first part that differs.
    fn agree(&self, agreed: &[u8]) -> Result<()>;

    /// What it has of the model's experts.
    fn has(&self) -> Result<Has>;

    /// The same, and what it could run of them ([`Has::offering`]), as far as it can tell.
    fn offer(&self) -> Result<Has>;

    /// The tensors of experts `experts` of layer `layer`, in that order. Fails for an expert that it doesn't describe.
    fn ask(&self, layer: u16, experts: &[u16]) -> Result<Vec<ExpertTensors>>;

    /// Makes itself ready to serve the experts that it is `told` it runs, and says what its guesser observes. Fails, naming the first
    /// it can't serve.
    fn ready(&mut self, told: &Told) -> Result<Acknowledged>;
}

/// The time by which the next message must come.
fn until() -> Instant {
    Instant::now() + PATIENCE
}

/// Sends `request`, tagged `tag`, on `link`, and returns its reply, of at most `room` bytes.
fn exchange<L: Requests>(link: &L, tag: u64, request: &[u8], room: usize) -> Result<Vec<u8>> {
    let until = Some(until());
    let ticket = link.submit(tag, request, room, until)?;
    let mut reply = vec![0; room];
    let len = link.wait(ticket, &mut reply, until)?;
    reply.truncate(len);
    Ok(reply)
}

/// Tells the rank at the other end of `link` what both must share, `agreed`. Fails with its reason if it differs there.
pub fn agree<L: Requests>(link: &L, agreed: &[u8]) -> Result<()> {
    exchange(link, AGREE, agreed, 0).map(drop)
}

/// Asks the rank at the other end of `link` what it has of the model's experts.
pub fn has<L: Requests>(link: &L) -> Result<Has> {
    Reader::whole(&answered(link, HAS, &[])?, Reader::has)
}

/// Asks the same, and what it could run of them: which it can't, and the slots of its store ([`Has::offer`]).
pub fn offered<L: Requests>(link: &L) -> Result<Has> {
    Reader::whole(&answered(link, HAS, &[OFFER])?, Reader::has)
}

/// Asks the rank at the other end of `link` for the tensors of experts `experts` of layer `layer`, in that order.
pub fn ask<L: Requests>(link: &L, layer: u16, experts: &[u16]) -> Result<Vec<ExpertTensors>> {
    let request: Vec<u8> = [layer]
        .iter()
        .chain(experts)
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let answers = decode(&answered(link, ASK, &request)?)?;
    if answers.len() != experts.len() {
        return Err(Error::mismatch(HandshakeError::Count {
            actual: answers.len(),
            expected: experts.len(),
        }));
    }
    Ok(answers)
}

/// The answer to `request`, tagged `tag`, of any length: its length first, then its pieces.
fn answered<L: Requests>(link: &L, tag: u64, request: &[u8]) -> Result<Vec<u8>> {
    let len = exchange(link, tag, request, 8)?;
    let len = <[u8; 8]>::try_from(len.as_slice())
        .map(u64::from_le_bytes)
        .map_err(|source| Error::mismatch(HandshakeError::Length { source }))?;
    let len = usize::try_from(len)
        .map_err(|source| Error::mismatch(HandshakeError::Size { len, source }))?;
    let mut answer = Vec::new();
    answer.try_reserve_exact(len).map_err(|source| {
        let error = HandshakeError::Reserve { len, source };
        // A byte vector cannot represent this length even with unlimited memory.
        if len > isize::MAX as usize {
            Error::mismatch(error)
        } else {
            Error::backend(error)
        }
    })?;
    while answer.len() < len {
        let piece = PIECE.min(len - answer.len());
        let at = u64::try_from(answer.len()).unwrap_or(u64::MAX);
        let place: Vec<u8> = at
            .to_le_bytes()
            .into_iter()
            .chain(u64::try_from(piece).unwrap_or(0).to_le_bytes())
            .collect();
        let got = exchange(link, FETCH, &place, piece)?;
        if got.len() != piece {
            return Err(Error::mismatch(HandshakeError::Piece {
                piece,
                actual: got.len(),
            }));
        }
        answer.extend(got);
    }
    Ok(answer)
}

/// Fails, naming the first, if two of the ranks of which `others` says what each has describe an expert quantized otherwise. That each
/// one's are quantized as this rank's is [agreed](agree) apart.
pub fn peers_agree(others: &BTreeMap<u16, Has>) -> Result<()> {
    for (a, first) in others {
        for (b, second) in others.range((Bound::Excluded(a), Bound::Unbounded)) {
            if let Some((key, [one, other])) = differing(&first.described, &second.described) {
                return Err(Error::request(HandshakeError::Disagree {
                    layer: key.layer,
                    expert: key.expert,
                    a: *a,
                    b: *b,
                    one: one.to_vec(),
                    other: other.to_vec(),
                }));
            }
        }
    }
    Ok(())
}

/// The tensors of the experts of `names` that this rank doesn't describe, `own` being those it does, as the ranks at the other ends of
/// `links`, by number, describe them, of which `others` says what each has: an expert's are the first rank's that has it. One that no
/// rank has is left out. Whether ranks describe an expert alike is [`peers_agree`]'s. All are named as `names` have them, whatever the
/// ranks that have them call them; and which rank described each expert is given too.
pub fn described<L: Requests>(
    links: &BTreeMap<u16, L>,
    own: &Quantized,
    others: &BTreeMap<u16, Has>,
    names: &[LayerNames],
) -> Result<(Described, BTreeMap<ExpertKey, u16>)> {
    let of = |has: &Quantized, layer: u16| -> BTreeSet<u16> {
        let ways = has.get(&layer).into_iter().flatten();
        ways.flat_map(|(_, runs)| ids(runs)).collect()
    };
    let (mut descs, mut raw) = (Vec::new(), Vec::new());
    let (mut numbers, mut by) = (Vec::new(), BTreeMap::new());
    for layer in names {
        let mut known = of(own, layer.layer);
        for (rank, link) in links {
            let there = (others.get(rank))
                .map_or_else(BTreeSet::new, |has| of(&has.described, layer.layer));
            let asked: Vec<u16> = there.difference(&known).copied().collect();
            if asked.is_empty() {
                continue;
            }
            let answers = ask(link, layer.layer, &asked)
                .map_err(|error| of_rank(usize::from(*rank), "describe experts", error))?;
            for (&expert, answer) in asked.iter().zip(answers) {
                let matrices = (layer.experts.get(usize::from(expert)))
                    .filter(|matrices| matrices.len() == answer.len())
                    .ok_or_else(|| {
                        Error::mismatch(HandshakeError::Matrices {
                            rank: *rank,
                            expert,
                            layer: layer.layer,
                            actual: answer.len(),
                        })
                    })?;
                for (name, matrix) in matrices.iter().zip(answer) {
                    if !matrix.numbers.is_empty() {
                        numbers.push((name.clone(), matrix.numbers));
                    }
                    for part in matrix.tensors {
                        let tensor = format!("{name}.{}", part.name);
                        raw.extend(part.raw.map(|raw| (tensor.clone(), raw)));
                        descs.push((tensor, part.desc));
                    }
                }
                let key = ExpertKey {
                    layer: layer.layer,
                    expert,
                };
                by.insert(key, *rank);
            }
            known.extend(asked);
        }
    }
    let described = Described::new(descs).with_raw(raw).with_numbers(numbers);
    Ok((described, by))
}

/// A serving rank's answers from its catalog: what both must share checked by `agree`, and readiness for what it
/// is told by `ready`. It has no guesser.
pub struct FromCatalog<'a, X: Experts, A, R> {
    /// The experts that its folder describes.
    pub catalog: &'a ExpertCatalog<X>,
    /// What it has of them.
    pub has: &'a Has,
    /// Checks what both must share.
    pub agree: A,
    /// Makes it ready for what it is told.
    pub ready: R,
}

impl<X, A, R> Answers for FromCatalog<'_, X, A, R>
where
    X: Experts,
    A: Fn(&[u8]) -> Result<()>,
    R: FnMut(&Told) -> Result<()>,
{
    fn agree(&self, agreed: &[u8]) -> Result<()> {
        (self.agree)(agreed)
    }

    fn has(&self) -> Result<Has> {
        Ok(self.has.clone())
    }

    /// It tells no more than what it has.
    fn offer(&self) -> Result<Has> {
        Ok(self.has.clone())
    }

    fn ask(&self, layer: u16, experts: &[u16]) -> Result<Vec<ExpertTensors>> {
        experts
            .iter()
            .map(|&expert| {
                let key = ExpertKey { layer, expert };
                let (layout, matrices) = (self.catalog.layout(key)?, self.catalog.matrices(key)?);
                let mut tensors =
                    (self.catalog.tensors(key)?.iter()).zip(self.catalog.raw_types(key)?);
                matrices
                    .iter()
                    .zip(layout.matrices())
                    .map(|(name, matrix)| {
                        let parts = (matrix.parts.iter())
                            .map(|part| {
                                let (part_name, raw) = (tensors.next())
                                    .and_then(|(tensor, raw)| {
                                        let part = tensor.strip_prefix(name)?.strip_prefix('.')?;
                                        Some((part, raw))
                                    })
                                    .ok_or_else(|| {
                                        Error::request(HandshakeError::Tensors { key })
                                    })?;
                                Ok(PartTensor {
                                    name: part_name.to_owned(),
                                    desc: part.desc.clone(),
                                    raw: raw.clone(),
                                })
                            })
                            .collect::<Result<_>>()?;
                        Ok(MatrixTensors {
                            numbers: matrix.layout.numbers(),
                            tensors: parts,
                        })
                    })
                    .collect()
            })
            .collect()
    }

    fn ready(&mut self, told: &Told) -> Result<Acknowledged> {
        (self.ready)(told).map(|()| Acknowledged::default())
    }
}

/// Tells the ranks at the other ends of `links` their numbers, each its own, and the placement, all at once, then waits until each is
/// ready to serve, and returns what each acknowledged. At the first failure there is, of a rank that can't be told or can't get ready, every link is
/// [aborted](Requests::abort) and [stopped](Requests::stop); it is returned, naming the rank, once each rank has answered or failed, so one that is getting ready ends
/// that first.
pub fn tell<L: Requests>(
    links: &BTreeMap<u16, L>,
    placement: &Placement,
) -> Result<BTreeMap<u16, Acknowledged>> {
    tell_by(links, placement, until())
}

/// Bytes of what [`tell`] says to `rank` of `placement`, and of what that answers.
pub fn told_lengths(placement: &Placement, rank: u16) -> [usize; 2] {
    let request = size_of::<u16>() + placement.to_bytes().len();
    [request, acknowledged_len(placement.layers_of(rank).count())]
}

/// [`tell`], by `until`.
fn tell_by<L: Requests>(
    links: &BTreeMap<u16, L>,
    placement: &Placement,
    until: Instant,
) -> Result<BTreeMap<u16, Acknowledged>> {
    let (bytes, until) = (&placement.to_bytes(), Some(until));
    // Read where it is sent, so that one that can't be read stops every rank as a failure does.
    let told = |rank: u16, link: &L| {
        let told = [&rank.to_le_bytes()[..], bytes].concat();
        let placed: Vec<u16> = placement.layers_of(rank).collect();
        let mut reply = vec![0; acknowledged_len(placed.len())];
        let ticket = link.submit(PLACE, &told, reply.len(), until)?;
        let got = link.wait(ticket, &mut reply, until)?;
        reply.truncate(got);
        Acknowledged::from_bytes(&reply, &placed)
            .ok_or_else(|| Error::mismatch(HandshakeError::Acknowledgement { got }))
    };
    thread::scope(|scope| {
        let (ended, ends) = mpsc::channel();
        for (&rank, link) in links {
            let (ends, told) = (ended.clone(), &told);
            // The caller listens until every thread has ended.
            let tells = move || drop(ends.send((rank, told(rank, link))));
            if let Err(error) = thread::Builder::new().spawn_scoped(scope, tells) {
                drop(ended.send((rank, Err(error.into()))));
            }
        }
        drop(ended);
        let mut outcome = Ok(BTreeMap::new());
        for (rank, end) in ends {
            match (&mut outcome, end) {
                (Ok(acknowledged), Ok(one)) => {
                    acknowledged.insert(rank, one);
                }
                (Ok(_), Err(error)) => {
                    let error = of_rank(usize::from(rank), "send placement", error);
                    let why = error.to_string();
                    // Every rank ends at once; then each is told to stop, which one that has gone can't be.
                    for link in links.values() {
                        link.abort(&why);
                    }
                    for link in links.values() {
                        drop(link.stop(until));
                    }
                    outcome = Err(error);
                }
                (Err(_), _) => {}
            }
        }
        outcome
    })
}

/// Attaches the peer and operation while preserving the local cause and its effect on the engine.
pub fn of_rank(rank: usize, operation: &'static str, source: Error) -> Error {
    Error::Rank {
        rank,
        operation,
        source: Box::new(source),
    }
}

/// Answers the rank that routes, on `link`, with `answers`, until it tells the placement, in order: what both must share first, then
/// what it has and any asks, then the placement, which it acknowledges once `answers` is ready. `None` if the rank that routes stopped
/// before. A failure fails the request too, so that the rank that routes fails with its reason.
pub fn hear<V: Serves>(link: &V, answers: &mut impl Answers) -> Result<Option<Told>> {
    // The last answer of any length, which fetches read.
    let (mut agreed, mut answer) = (false, None::<Vec<u8>>);
    loop {
        let Some(request) = link.next(Some(until()))? else {
            return Ok(None);
        };
        let (tag, bytes) = (request.tag(), request.bytes());
        let mut long = |done: Vec<u8>| {
            let len = u64::try_from(done.len()).unwrap_or(u64::MAX);
            answer = Some(done);
            len.to_le_bytes().to_vec()
        };
        let outcome = match tag {
            AGREE if !agreed => answers.agree(bytes).map(|()| {
                agreed = true;
                Vec::new()
            }),
            HAS if agreed => match bytes {
                [] => answers.has().map(|has| long(encode_has(&has))),
                [OFFER] => answers.offer().map(|has| long(encode_has(&has))),
                _ => Err(Error::mismatch(HandshakeError::Ask)),
            },
            ASK if agreed => asked(answers, bytes).map(long),
            FETCH if let Some(answer) = &answer => piece(answer, bytes),
            PLACE if agreed => match told(bytes) {
                Some(told) => match answers.ready(&told) {
                    Ok(acknowledged) => {
                        let placed: Vec<u16> = told.placement.layers_of(told.rank).collect();
                        link.reply(request, &acknowledged.to_bytes(&placed))?;
                        return Ok(Some(told));
                    }
                    Err(error) => Err(error),
                },
                None => Err(Error::mismatch(HandshakeError::Placement)),
            },
            _ => Err(Error::mismatch(HandshakeError::Tag { tag })),
        };
        match outcome {
            Ok(reply) => link.reply(request, &reply)?,
            Err(error) => {
                link.fail(request, &error.to_string())?;
                return Err(error);
            }
        }
    }
}

/// What [`tell`] told in `bytes`.
fn told(bytes: &[u8]) -> Option<Told> {
    let (rank, placement) = bytes.split_first_chunk::<2>()?;
    Some(Told {
        rank: u16::from_le_bytes(*rank),
        placement: Placement::from_bytes(placement)?,
    })
}

/// The encoded answer to an ask, `bytes`.
fn asked(answers: &impl Answers, bytes: &[u8]) -> Result<Vec<u8>> {
    let (words, rest) = bytes.as_chunks::<2>();
    let mut words = words.iter().map(|w| u16::from_le_bytes(*w));
    let layer = words.next().filter(|_| rest.is_empty());
    let layer = layer.ok_or_else(|| Error::mismatch(HandshakeError::Ask))?;
    let experts: Vec<u16> = words.collect();
    Ok(encode(&answers.ask(layer, &experts)?))
}

/// The piece of `answer` that `bytes`, its place and length, asks for.
fn piece(answer: &[u8], bytes: &[u8]) -> Result<Vec<u8>> {
    let words = bytes.as_chunks::<8>();
    let [at, len] = match words {
        ([at, len], []) => [*at, *len].map(u64::from_le_bytes),
        _ => return Err(Error::mismatch(HandshakeError::Fetch)),
    };
    let range = usize::try_from(at).ok().zip(usize::try_from(len).ok());
    let piece = range.and_then(|(at, len)| answer.get(at..at.checked_add(len)?));
    piece.map(<[u8]>::to_vec).ok_or_else(|| {
        Error::mismatch(HandshakeError::Range {
            at,
            len,
            available: answer.len(),
        })
    })
}

/// A type's number in an answer.
const fn code(dtype: DType) -> u8 {
    match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 2,
        DType::I32 => 3,
        DType::U32 => 4,
        DType::U8 => 5,
    }
}

const TYPES: [DType; 6] = [
    DType::F32,
    DType::F16,
    DType::BF16,
    DType::I32,
    DType::U32,
    DType::U8,
];

/// Adds `n` to `out`: how many of something follow.
fn count(out: &mut Vec<u8>, n: usize) {
    out.extend(u32::try_from(n).unwrap_or(u32::MAX).to_le_bytes());
}

/// Adds `text` to `out`, after its length.
fn text(out: &mut Vec<u8>, text: &str) {
    count(out, text.len());
    out.extend(text.as_bytes());
}

/// Adds `runs` to `out`, after how many there are.
fn put_runs(out: &mut Vec<u8>, runs: &Runs) {
    count(out, runs.len());
    out.extend(runs.iter().flatten().flat_map(|id| id.to_le_bytes()));
}

/// `has` as bytes: each layer's ways that experts are quantized, each way's matrices and the runs of experts; then each layer's runs of
/// held experts, and why it can't run which; then its slots, if it said them; every count and length before what it counts.
fn encode_has(has: &Has) -> Vec<u8> {
    let mut out = Vec::new();
    count(&mut out, has.described.len());
    for (layer, ways) in &has.described {
        out.extend(layer.to_le_bytes());
        count(&mut out, ways.len());
        for (way, runs) in ways {
            count(&mut out, way.len());
            for said in way {
                text(&mut out, said);
            }
            put_runs(&mut out, runs);
        }
    }
    count(&mut out, has.held.len());
    for (layer, runs) in &has.held {
        out.extend(layer.to_le_bytes());
        put_runs(&mut out, runs);
    }
    count(&mut out, has.refused.len());
    for (layer, ways) in &has.refused {
        out.extend(layer.to_le_bytes());
        count(&mut out, ways.len());
        for (why, runs) in ways {
            text(&mut out, why);
            put_runs(&mut out, runs);
        }
    }
    count(&mut out, usize::from(has.slots.is_some()));
    out.extend(has.slots.into_iter().flat_map(u64::to_le_bytes));
    out
}

/// `answers` as bytes: each expert's matrices, each with its numbers, and its tensors' names, descriptors and raw types
/// (empty for none), every count and length before what it counts.
fn encode(answers: &[ExpertTensors]) -> Vec<u8> {
    let mut out = Vec::new();
    count(&mut out, answers.len());
    for expert in answers {
        count(&mut out, expert.len());
        for matrix in expert {
            count(&mut out, matrix.numbers.len());
            for (name, number) in &matrix.numbers {
                text(&mut out, name);
                text(&mut out, number);
            }
            count(&mut out, matrix.tensors.len());
            for PartTensor { name, desc, raw } in &matrix.tensors {
                text(&mut out, name);
                text(&mut out, raw.as_deref().unwrap_or_default());
                out.push(code(desc.dtype));
                count(&mut out, desc.shape.len());
                out.extend(
                    desc.shape
                        .iter()
                        .flat_map(|&d| u64::try_from(d).unwrap_or(u64::MAX).to_le_bytes()),
                );
            }
        }
    }
    out
}

/// Bytes read from the front.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    /// What `read` reads of `bytes`, which must be all of them.
    fn whole<T>(bytes: &'a [u8], read: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let mut reader = Self(bytes);
        let value = read(&mut reader)?;
        if reader.0.is_empty() {
            Ok(value)
        } else {
            Err(unreadable())
        }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(n).ok_or_else(unreadable)?;
        self.0 = tail;
        Ok(head)
    }

    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn word(&mut self) -> Result<u16> {
        let word = <[u8; 2]>::try_from(self.take(2)?).map_err(|_| unreadable())?;
        Ok(u16::from_le_bytes(word))
    }

    fn long(&mut self) -> Result<u64> {
        let long = <[u8; 8]>::try_from(self.take(8)?).map_err(|_| unreadable())?;
        Ok(u64::from_le_bytes(long))
    }

    fn count(&mut self) -> Result<usize> {
        let word = <[u8; 4]>::try_from(self.take(4)?).map_err(|_| unreadable())?;
        usize::try_from(u32::from_le_bytes(word)).map_err(|_| unreadable())
    }

    /// As many of what `each` reads as a count before them says.
    fn list<T, C: FromIterator<T>>(
        &mut self,
        mut each: impl FnMut(&mut Self) -> Result<T>,
    ) -> Result<C> {
        (0..self.count()?).map(|_| each(self)).collect()
    }

    fn text(&mut self) -> Result<String> {
        let len = self.count()?;
        String::from_utf8(self.take(len)?.to_vec()).map_err(|_| unreadable())
    }

    fn desc(&mut self) -> Result<TensorDesc> {
        let dtype = *TYPES
            .get(usize::from(self.byte()?))
            .ok_or_else(unreadable)?;
        let shape: Vec<usize> = self.list(|read| {
            let dim = <[u8; 8]>::try_from(read.take(8)?).map_err(|_| unreadable())?;
            usize::try_from(u64::from_le_bytes(dim)).map_err(|_| unreadable())
        })?;
        Ok(TensorDesc::new(dtype, shape))
    }

    fn runs(&mut self) -> Result<Runs> {
        self.list(|read| Ok([read.word()?, read.word()?]))
    }

    /// Reads what [`encode_has`] wrote.
    fn has(&mut self) -> Result<Has> {
        Ok(Has {
            described: self.list(|read| {
                let layer = read.word()?;
                let ways = read.list(|read| Ok((read.list(Self::text)?, read.runs()?)))?;
                Ok((layer, ways))
            })?,
            held: self.list(|read| Ok((read.word()?, read.runs()?)))?,
            refused: self.list(|read| {
                let layer = read.word()?;
                let ways = read.list(|read| Ok((read.text()?, read.runs()?)))?;
                Ok((layer, ways))
            })?,
            slots: match self.count()? {
                0 => None,
                1 => Some(self.long()?),
                _ => return Err(unreadable()),
            },
        })
    }

    /// Reads a matrix that [`encode`] wrote.
    fn matrix(&mut self) -> Result<MatrixTensors> {
        Ok(MatrixTensors {
            numbers: self.list(|read| Ok((read.text()?, read.text()?)))?,
            tensors: self.list(|read| {
                let (name, raw) = (read.text()?, read.text()?);
                Ok(PartTensor {
                    name,
                    desc: read.desc()?,
                    raw: (!raw.is_empty()).then_some(raw),
                })
            })?,
        })
    }
}

fn unreadable() -> Error {
    Error::mismatch(HandshakeError::Answer)
}

/// Reads what [`encode`] wrote.
fn decode(bytes: &[u8]) -> Result<Vec<ExpertTensors>> {
    Reader::whole(bytes, |read| read.list(|read| read.list(Reader::matrix)))
}

#[cfg(test)]
mod tests {
    use std::{
        assert_matches, io,
        sync::{
            Arc, Condvar, Mutex, MutexGuard,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use rheon_core::{Faults, Need, TransportError};
    use rheon_transport::inproc;

    use super::*;

    #[test]
    fn answers_read_back_as_written() {
        let matrix = |of: &str, n: usize| MatrixTensors {
            numbers: (0..n).map(|i| (format!("n{i}"), i.to_string())).collect(),
            tensors: (0..n)
                .map(|i| PartTensor {
                    name: format!("{of}.{i}"),
                    desc: TensorDesc::new(TYPES[i % 6], vec![i + 1; i]),
                    raw: (i == 1).then(|| "F8_E4M3".into()),
                })
                .collect(),
        };
        let answers = vec![
            vec![matrix("a.gate", 3), matrix("a.up", 1)],
            vec![matrix("b", 0)],
        ];
        assert_eq!(decode(&encode(&answers)).unwrap(), answers);
        let mut bytes = encode(&answers);
        bytes.push(0);
        assert!(decode(&bytes).is_err());
        assert!(decode(&bytes[..bytes.len() - 3]).is_err());
        assert!(decode(&[]).is_err());
    }

    /// A layer whose experts are quantized so, each way with runs of them.
    fn layer(ways: &[(&str, &[[u16; 2]])]) -> Vec<(Vec<String>, Runs)> {
        let way = |(way, runs): &(&str, &[[u16; 2]])| (vec![(*way).to_owned(); 3], runs.to_vec());
        ways.iter().map(way).collect()
    }

    #[test]
    fn what_a_rank_has_is_told_in_runs() {
        assert_eq!(runs([0, 1, 2, 5, 7, 8]), [[0, 2], [5, 5], [7, 8]]);
        assert_eq!(runs([u16::MAX - 1, u16::MAX]), [[u16::MAX - 1, u16::MAX]]);
        assert_eq!(
            ids(&[[3, 4], [u16::MAX, u16::MAX]]).collect::<Vec<_>>(),
            [3, 4, u16::MAX]
        );
        let has = Has {
            described: [
                (0, layer(&[("four", &[[0, 287]])])),
                (
                    9,
                    layer(&[("four", &[[0, 1], [3, u16::MAX]]), ("plain", &[[2, 2]])]),
                ),
            ]
            .into(),
            held: [(9, vec![[1, 2]])].into(),
            ..Has::default()
        };
        let bytes = encode_has(&has);
        assert!(bytes.len() < 200, "{} bytes", bytes.len());
        assert_eq!(Reader::whole(&bytes, Reader::has).unwrap(), has);
        assert!(Reader::whole(&bytes[..bytes.len() - 1], Reader::has).is_err());
        let held: Vec<_> = has.held().map(|key| (key.layer, key.expert)).collect();
        assert_eq!(held, [(9, 1), (9, 2)]);
    }

    /// What a rank offers comes back whole, and one that says only what it holds offers that.
    #[test]
    fn an_offer_reads_back_as_said() {
        let key = |layer, expert| ExpertKey { layer, expert };
        let offer = Offer {
            refused: [(5, "too wide"), (6, "too wide"), (8, "no kernel")]
                .map(|(expert, why)| (key(9, expert), why.to_owned()))
                .into(),
            slots: Some(3),
            ..Offer::holding([(2, 0), (9, 5), (9, 6), (9, 7), (9, 8)].map(|(l, e)| key(l, e)))
        };
        let has = Has::default().offering(&offer);
        let read = Reader::whole(&encode_has(&has), Reader::has).unwrap();
        assert_eq!(read, has);
        assert_eq!(read.offer(), offer);

        let holds = Offer::holding([key(2, 0)]);
        assert_eq!(Has::default().offering(&holds).offer(), holds);
    }

    #[test]
    fn only_experts_that_both_ranks_have_can_differ() {
        let of = |ways: &[(&str, &[[u16; 2]])]| Quantized::from([(4, layer(ways))]);
        let four = of(&[("four", &[[0, 3]])]);
        assert_eq!(differing(&four, &four), None);
        assert_eq!(differing(&four, &of(&[("eight", &[[4, 9]])])), None);
        assert_eq!(differing(&four, &Quantized::new()), None);
        let mixed = of(&[("four", &[[0, 1], [3, 3]]), ("eight", &[[2, 2], [4, 9]])]);
        let (key, [here, there]) = differing(&four, &mixed).unwrap();
        assert_eq!((key.layer, key.expert), (4, 2));
        assert_eq!((&*here[0], &*there[0]), ("four", "eight"));
    }

    /// Agrees to anything, and answers every ask with one expert of one matrix of one tensor.
    struct One;

    impl Answers for One {
        fn agree(&self, _: &[u8]) -> Result<()> {
            Ok(())
        }

        fn has(&self) -> Result<Has> {
            Ok(Has::default())
        }

        fn offer(&self) -> Result<Has> {
            self.has()
        }

        fn ask(&self, _: u16, _: &[u16]) -> Result<Vec<ExpertTensors>> {
            let tensors = vec![PartTensor {
                name: "t".into(),
                desc: TensorDesc::new(DType::F32, [2]),
                raw: None,
            }];
            Ok(vec![vec![MatrixTensors {
                numbers: Numbers::new(),
                tensors,
            }]])
        }

        fn ready(&mut self, _: &Told) -> Result<Acknowledged> {
            Ok(Acknowledged::default())
        }
    }

    /// What the rank at the other end of a link does when it is told the placement.
    #[derive(Clone, Copy, PartialEq)]
    enum Does {
        /// Gets ready.
        Ready,
        /// Can't be sent to.
        Refuses,
        /// Fails.
        Fails,
        /// Loads until it is stopped, for at most so long, and is ready.
        Loads(Duration),
        /// Never answers.
        Silent,
        /// Can't be sent to until it is stopped, or for so long, and fails then.
        Blocks(Duration),
        /// Acknowledges with a byte too few.
        Garbles,
    }

    /// A link to such a rank: the tickets out, and how often it was stopped.
    struct To {
        does: Does,
        out: AtomicUsize,
        stops: Mutex<usize>,
        stopped: Condvar,
    }

    impl To {
        fn new(does: Does) -> Self {
            Self {
                does,
                out: AtomicUsize::new(0),
                stops: Mutex::new(0),
                stopped: Condvar::new(),
            }
        }

        fn stops(&self) -> MutexGuard<'_, usize> {
            self.stops.lock().unwrap()
        }

        /// Waits until it is stopped, for at most `most`.
        fn loads(&self, most: Duration) {
            let stops = self.stops();
            let waited = self
                .stopped
                .wait_timeout_while(stops, most, |stops| *stops == 0);
            drop(waited.unwrap());
        }
    }

    impl Requests for To {
        type Ticket = ();

        fn submit(&self, _: u64, _: &[u8], _: usize, _: Option<Instant>) -> Result<()> {
            match self.does {
                Does::Refuses => return Err(io::Error::from(io::ErrorKind::BrokenPipe).into()),
                Does::Blocks(most) => {
                    self.loads(most);
                    return Err(io::Error::from(io::ErrorKind::WouldBlock).into());
                }
                _ => {}
            }
            self.out.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        /// Its acknowledgement: of a rank without a guesser, all zeros.
        fn wait(&self, (): (), into: &mut [u8], until: Option<Instant>) -> Result<usize> {
            self.out.fetch_sub(1, Ordering::Relaxed);
            match self.does {
                Does::Fails => return Err(TransportError::Rejected("not ready".into()).into()),
                Does::Loads(most) => self.loads(most),
                Does::Silent => {
                    thread::sleep(until.unwrap().saturating_duration_since(Instant::now()));
                    return Err(io::Error::from(io::ErrorKind::TimedOut).into());
                }
                Does::Garbles => return Ok(into.len() - 1),
                Does::Ready | Does::Refuses | Does::Blocks(_) => {}
            }
            into.fill(0);
            Ok(into.len())
        }

        fn stop(&self, _: Option<Instant>) -> Result<()> {
            *self.stops() += 1;
            self.stopped.notify_all();
            Ok(())
        }

        /// Whoever gives up on it stops it too, which ends its waits.
        fn abort(&self, _: &str) {}

        fn lost(&self) -> Option<Error> {
            None
        }
    }

    /// However the threads run, a rank that fails at once leaves no other's request behind its stop, where it would wait out its time: the
    /// other's serving end stays, though it serves nothing more.
    #[test]
    fn a_rank_that_fails_at_once_leaves_no_request_unanswered() {
        for _ in 0..500 {
            let ((gone, _), (there, serves)) = (inproc::link(), inproc::link());
            let links = BTreeMap::from([(1, gone), (2, there)]);
            let until = Instant::now() + Duration::from_secs(20);
            thread::scope(|scope| {
                // Acknowledges as a rank of no layers and no guesser does.
                scope.spawn(|| {
                    let ended = loop {
                        let next = serves.next(None);
                        match next.and_then(|next| next.ok_or(Error::Abandoned)) {
                            Ok(request) => drop(serves.reply(request, &[0])),
                            Err(error) => break error,
                        }
                    };
                    assert!(ended.is_lost(), "{ended}");
                });
                let got = tell_by(&links, &Placement::default(), until);
                assert!(got.is_err_and(|error| error.is_lost()));
            });
            assert!(Instant::now() < until);
        }
    }

    #[test]
    fn every_failure_of_a_rank_names_it() {
        let original = io::Error::from_raw_os_error(42);
        let error = of_rank(3, "connect", Error::Io(original));
        let Error::Rank {
            rank: 3,
            operation: "connect",
            source,
        } = error
        else {
            panic!("expected a rank and operation")
        };
        assert_matches!(*source, Error::Io(e) if e.raw_os_error() == Some(42));

        let faults = Faults::default();
        let rejected = Error::from(TransportError::Rejected("gone".into()));
        let lost = Error::link_lost(io::Error::other("gone"));
        let wrapped =
            |error: Error| Arc::new(Error::Upstream(Arc::new(of_rank(3, "connect", error))));

        faults.record(&wrapped(rejected));
        faults.health().check().unwrap();

        faults.record(&wrapped(lost));
        let fault = faults.health().fault().unwrap();
        assert!(fault.is_lost());
        assert!(faults.health().check().unwrap_err().is_lost());
        assert_matches!(
            fault.as_ref(),
            Error::Rank {
                rank: 3,
                operation: "connect",
                ..
            }
        );
    }

    /// Less than a rank loads if nobody stops it.
    const PROMPT: Duration = Duration::from_secs(9);

    #[test]
    fn the_first_rank_that_fails_stops_every_other_and_leaves_no_ticket_out() {
        let placement = Placement::by_rule(0, [(0, 4)], |_| 0);
        let (long, ready) = (Duration::from_secs(30), Does::Ready);
        let (loads, blocks) = (Does::Loads(long), Does::Blocks(long));
        for (ranks, expected) in [
            // Sending to the second fails, which leaves the third untold.
            ([Does::Ready, Does::Refuses, Does::Ready], 2),
            ([loads, Does::Refuses, Does::Ready], 2),
            ([Does::Fails, Does::Ready, Does::Ready], 1),
            // A later one fails while those before it load.
            ([loads, Does::Fails, Does::Ready], 2),
            ([loads, loads, Does::Fails], 3),
            // One fails while another is still being told, which stopping it makes fail too.
            ([Does::Fails, blocks, ready], 1),
            ([blocks, ready, Does::Fails], 3),
            ([blocks, Does::Refuses, loads], 2),
            // One whose acknowledgement can't be read fails as one that isn't ready.
            ([Does::Garbles, blocks, ready], 1),
        ] {
            let links: BTreeMap<u16, To> = (1..).zip(ranks.map(To::new)).collect();
            let begun = Instant::now();
            let error = tell(&links, &placement).unwrap_err();
            assert!(begun.elapsed() < PROMPT, "{error}: {:?}", begun.elapsed());
            assert_matches!(&error, Error::Rank { rank, operation: "send placement", .. } if *rank == expected);
            match ranks[expected - 1] {
                Does::Refuses => {
                    assert_matches!(error.primary(), Error::Io(e) if e.kind() == io::ErrorKind::BrokenPipe);
                }
                Does::Fails => assert_matches!(
                    error.primary(),
                    Error::Transport(TransportError::Rejected(_))
                ),
                Does::Garbles => assert_matches!(error.primary(), Error::Mismatch(_)),
                _ => panic!("unexpected rank failure: {error}"),
            }
            for (rank, link) in &links {
                assert_eq!(link.out.load(Ordering::Relaxed), 0, "{error}: rank {rank}");
                assert_eq!(*link.stops(), 1, "{error}: rank {rank}");
            }
        }
        // One that never answers is waited for until the deadline, and no longer; the first reason stays.
        let links = BTreeMap::from([(1, To::new(Does::Fails)), (2, To::new(Does::Silent))]);
        let begun = Instant::now();
        let error = tell_by(&links, &placement, begun + Duration::from_millis(50));
        let error = error.unwrap_err();
        assert_matches!(&error, Error::Rank { rank: 1, .. });
        assert_matches!(
            error.primary(),
            Error::Transport(TransportError::Rejected(_))
        );
        assert!(begun.elapsed() < PROMPT);
        // None fails: none is stopped.
        let links = BTreeMap::from([(1, To::new(Does::Ready)), (2, To::new(Does::Ready))]);
        let acknowledged = tell(&links, &placement).unwrap();
        assert!(links.values().all(|link| *link.stops() == 0));
        // Zeros: no guesser, nothing refused.
        assert_eq!(acknowledged.keys().copied().collect::<Vec<_>>(), [1, 2]);
        assert!(
            acknowledged
                .values()
                .all(|ack| *ack == Acknowledged::default())
        );
    }

    #[test]
    fn an_acknowledgement_says_each_placed_layer_it_refuses_and_nothing_past_them() {
        let placed = [2, 5, 7, 9, 11, 12, 13, 14, 20];
        let acknowledged = Acknowledged {
            observing: Observing {
                router_input: true,
                picks: Need::Optional,
            },
            refused: BTreeSet::from([5, 20]),
        };
        let bytes = acknowledged.to_bytes(&placed);
        assert_eq!(bytes.len(), 3);
        assert_eq!(
            Acknowledged::from_bytes(&bytes, &placed),
            Some(acknowledged)
        );

        // A bit past the placed layers, a byte too few or too many, or a bit of what it observes that isn't written: unread.
        let mut past = bytes.clone();
        past[2] |= 0b10;
        assert_eq!(Acknowledged::from_bytes(&past, &placed), None);
        assert_eq!(Acknowledged::from_bytes(&bytes[..2], &placed), None);
        let long = [&bytes[..], &[0]].concat();
        assert_eq!(Acknowledged::from_bytes(&long, &placed), None);
        assert_eq!(Acknowledged::from_bytes(&[0b1000, 0, 0], &placed), None);

        // Of a rank without a guesser: zeros.
        let zeros = Acknowledged::from_bytes(&[0; 3], &placed);
        assert_eq!(zeros, Some(Acknowledged::default()));
    }

    /// Fetches bytes `at..at + len` of the answer on `link`.
    fn fetch(link: &impl Requests, at: u64, len: u64) -> Result<Vec<u8>> {
        let request: Vec<u8> = [at, len].iter().flat_map(|w| w.to_le_bytes()).collect();
        exchange(link, FETCH, &request, usize::try_from(len).unwrap_or(0))
    }

    #[test]
    fn fetches_read_only_the_last_answer() {
        let start = || {
            let (requester, server) = inproc::link();
            let serving = thread::spawn(move || hear(&server, &mut One));
            agree(&requester, b"").unwrap();
            (requester, serving)
        };
        // Before any ask there is nothing to fetch, not even nothing.
        let (requester, serving) = start();
        assert!(fetch(&requester, 0, 0).is_err());
        assert!(serving.join().unwrap().is_err());
        // Past an answer's end.
        let (requester, serving) = start();
        let len = exchange(&requester, ASK, &[0, 0, 0, 0], 8).unwrap();
        let len = u64::from_le_bytes(len.try_into().unwrap());
        assert_eq!(
            fetch(&requester, 0, len).unwrap().len(),
            usize::try_from(len).unwrap()
        );
        assert!(fetch(&requester, len, 1).is_err());
        assert!(serving.join().unwrap().is_err());
    }
}
