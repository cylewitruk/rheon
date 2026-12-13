//! What the rank that routes and a serving rank settle before any request: that they run the same model, the tensors of the experts
//! the rank that routes lacks, and the placement, so that both agree on who runs what. Each message has its tag, in this order.

use std::time::{Duration, Instant};

use rheon_core::{
    DType, Described, Error, ExpertCatalog, ExpertKey, Experts, LayerNames, QuantFormat, Result,
    TensorDesc, TensorSource,
};
use rheon_transport::{Request as _, Requests, Serves};

use crate::Placement;

/// How long each message may take.
const PATIENCE: Duration = Duration::from_secs(300);

/// Tags: the placement's, last; what both must share, first; then asks for experts' tensors, and pieces of the answers.
const PLACE: u64 = 0;
const AGREE: u64 = 1;
const ASK: u64 = 2;
const FETCH: u64 = 3;

/// Bytes of an answer fetched at a time: few enough for any link's slots.
const PIECE: usize = 16 << 10;

/// The tensors of one matrix of an expert, as a serving rank's checkpoint has them: the name its matrix is stored under, which a
/// format's settings for one matrix go by, and each tensor's name and descriptor, as the format names them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatrixTensors {
    /// The name the matrix is stored under.
    pub stored: String,
    /// Each tensor's name and descriptor, in the order of the format's parts.
    pub tensors: Vec<(String, TensorDesc)>,
}

/// An expert's matrices' tensors, in the order of its record.
pub type ExpertTensors = Vec<MatrixTensors>;

/// What a serving rank answers before it serves.
pub trait Answers {
    /// Checks what the rank that routes says both must share, `agreed`, against its own. Fails, naming the first part that differs.
    fn agree(&self, agreed: &[u8]) -> Result<()>;

    /// The tensors of experts `experts` of layer `layer`, in that order; `None` if it has no experts of that layer. Fails for an expert
    /// that it can't describe.
    fn ask(&self, layer: u16, experts: &[u16]) -> Result<Option<Vec<ExpertTensors>>>;

    /// Makes itself ready to serve the experts that `placement` gives it. Fails, naming the first it can't serve.
    fn ready(&mut self, placement: &Placement) -> Result<()>;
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

/// Asks the rank at the other end of `link` for the tensors of experts `experts` of layer `layer`, in that order; `None` if it has no
/// experts of that layer.
pub fn ask<L: Requests>(
    link: &L,
    layer: u16,
    experts: &[u16],
) -> Result<Option<Vec<ExpertTensors>>> {
    let request: Vec<u8> = [layer]
        .iter()
        .chain(experts)
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let len = exchange(link, ASK, &request, 8)?;
    let len = <[u8; 8]>::try_from(len.as_slice())
        .map(u64::from_le_bytes)
        .map_err(|_| Error::Shape("an answer's length that can't be read".into()))?;
    let len =
        usize::try_from(len).map_err(|_| Error::Shape(format!("an answer of {len} bytes")))?;
    let mut answer = Vec::new();
    answer
        .try_reserve_exact(len)
        .map_err(|e| Error::Shape(format!("an answer of {len} bytes: {e}")))?;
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
            return Err(Error::Shape(format!(
                "{} bytes of a piece of {piece}",
                got.len()
            )));
        }
        answer.extend(got);
    }
    let answers = decode(&answer)?;
    if answers
        .as_ref()
        .is_some_and(|answers| answers.len() != experts.len())
    {
        return Err(Error::Shape(format!(
            "answers for other than {} experts",
            experts.len()
        )));
    }
    Ok(answers)
}

/// The tensors of the experts of `names` none of whose matrices `format` can read from `tensors`, as the rank at the other end of
/// `link` describes them, a layer at a time. Fails for an expert that `tensors` has only some matrices of, and for a layer that the
/// other rank lacks unless a checkpoint may.
pub fn described<L: Requests, Q: QuantFormat>(
    link: &L,
    format: &Q,
    tensors: &impl TensorSource,
    names: &[LayerNames],
) -> Result<Described> {
    let (mut descs, mut stored) = (Vec::new(), Vec::new());
    for layer in names {
        let mut lacked = Vec::new();
        for (index, matrices) in layer.experts.iter().enumerate() {
            let expert = u16::try_from(index).map_err(|_| {
                Error::InvalidConfig(format!("layer {}'s expert {index}", layer.layer))
            })?;
            let held = matrices
                .iter()
                .filter(|name| format.matrix(tensors, name).is_ok());
            match held.count() {
                0 => lacked.push(expert),
                n if n == matrices.len() => {}
                n => {
                    let key = ExpertKey {
                        layer: layer.layer,
                        expert,
                    };
                    return Err(Error::InvalidConfig(format!(
                        "{key:?} has {n} of its {} matrices here",
                        matrices.len()
                    )));
                }
            }
        }
        if lacked.is_empty() {
            continue;
        }
        let Some(answers) = ask(link, layer.layer, &lacked)? else {
            if layer.optional {
                continue;
            }
            return Err(Error::InvalidConfig(format!(
                "layer {}'s experts {lacked:?}: neither host has them",
                layer.layer
            )));
        };
        for (&expert, answer) in lacked.iter().zip(answers) {
            let matrices = &layer.experts[usize::from(expert)];
            if answer.len() != matrices.len() {
                return Err(Error::Shape(format!(
                    "{} matrices for {}",
                    answer.len(),
                    matrices.len()
                )));
            }
            for (name, matrix) in matrices.iter().zip(answer) {
                stored.push((name.clone(), matrix.stored));
                descs.extend(matrix.tensors);
            }
        }
    }
    Ok(Described::new(descs, stored))
}

/// A serving rank's answers from its catalog, with `names` (each layer's experts' matrices), and its own `tensors`: what both must
/// share checked by `agree`, and readiness for a placement by `ready`.
pub struct FromCatalog<'a, X: Experts, T, A, R> {
    /// Its experts.
    pub catalog: &'a ExpertCatalog<X>,
    /// The names of their matrices.
    pub names: &'a [LayerNames],
    /// Its own tensors, which say where each matrix is stored.
    pub tensors: &'a T,
    /// Checks what both must share.
    pub agree: A,
    /// Makes it ready for a placement.
    pub ready: R,
}

impl<X, T, A, R> Answers for FromCatalog<'_, X, T, A, R>
where
    X: Experts,
    T: TensorSource,
    A: Fn(&[u8]) -> Result<()>,
    R: FnMut(&Placement) -> Result<()>,
{
    fn agree(&self, agreed: &[u8]) -> Result<()> {
        (self.agree)(agreed)
    }

    fn ask(&self, layer: u16, experts: &[u16]) -> Result<Option<Vec<ExpertTensors>>> {
        if self.catalog.layer(layer).is_err() {
            return Ok(None);
        }
        let names = self.names.iter().find(|names| names.layer == layer);
        let names =
            names.ok_or_else(|| Error::InvalidConfig(format!("no names for layer {layer}")))?;
        experts
            .iter()
            .map(|&expert| {
                let key = ExpertKey { layer, expert };
                let (layout, tensors) = (self.catalog.layout(key)?, self.catalog.tensors(key)?);
                let matrices = names.experts.get(usize::from(expert));
                let matrices =
                    matrices.ok_or_else(|| Error::InvalidConfig(format!("no {key:?}")))?;
                let mut tensors = tensors.iter();
                matrices
                    .iter()
                    .zip(layout.matrices())
                    .map(|(name, matrix)| {
                        let parts = (matrix.parts.iter())
                            .map(|part| {
                                let name = tensors.next().ok_or_else(|| {
                                    Error::InvalidConfig(format!("{key:?}'s tensors"))
                                })?;
                                Ok((name.clone(), part.desc.clone()))
                            })
                            .collect::<Result<_>>()?;
                        Ok(MatrixTensors {
                            stored: self.tensors.stored(name).into_owned(),
                            tensors: parts,
                        })
                    })
                    .collect()
            })
            .collect::<Result<_>>()
            .map(Some)
    }

    fn ready(&mut self, placement: &Placement) -> Result<()> {
        (self.ready)(placement)
    }
}

/// Tells the rank at the other end of `link` the placement, and waits until it is ready to serve. Fails with its reason if it can't.
pub fn tell<L: Requests>(link: &L, placement: &Placement) -> Result<()> {
    exchange(link, PLACE, &placement.to_bytes(), 0).map(drop)
}

/// Answers the rank that routes, on `link`, with `answers`, until it tells the placement, in order: what both must share first, then
/// any asks, then the placement, which it acknowledges once `answers` is ready. `None` if the rank that routes stopped before. A
/// failure fails the request too, so that the rank that routes fails with its reason.
pub fn hear<V: Serves>(link: &V, answers: &mut impl Answers) -> Result<Option<Placement>> {
    // The answer to the last ask, which fetches read.
    let (mut agreed, mut answer) = (false, None::<Vec<u8>>);
    loop {
        let Some(request) = link.next(Some(until()))? else {
            return Ok(None);
        };
        let (tag, bytes) = (request.tag(), request.bytes());
        let outcome = match tag {
            AGREE if !agreed => answers.agree(bytes).map(|()| {
                agreed = true;
                Vec::new()
            }),
            ASK if agreed => asked(answers, bytes).map(|done| {
                let len = u64::try_from(done.len()).unwrap_or(u64::MAX);
                answer = Some(done);
                len.to_le_bytes().to_vec()
            }),
            FETCH if let Some(answer) = &answer => piece(answer, bytes),
            PLACE if agreed => match Placement::from_bytes(bytes) {
                Some(placement) => match answers.ready(&placement) {
                    Ok(()) => {
                        link.reply(request, &[])?;
                        return Ok(Some(placement));
                    }
                    Err(error) => Err(error),
                },
                None => Err(Error::Shape("a placement that can't be read".into())),
            },
            _ => Err(Error::InvalidConfig(format!(
                "a message tagged {tag} out of order"
            ))),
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

/// The encoded answer to an ask, `bytes`.
fn asked(answers: &impl Answers, bytes: &[u8]) -> Result<Vec<u8>> {
    let (words, rest) = bytes.as_chunks::<2>();
    let mut words = words.iter().map(|w| u16::from_le_bytes(*w));
    let layer = words.next().filter(|_| rest.is_empty());
    let layer = layer.ok_or_else(|| Error::Shape("an ask that can't be read".into()))?;
    let experts: Vec<u16> = words.collect();
    Ok(encode(answers.ask(layer, &experts)?.as_deref()))
}

/// The piece of `answer` that `bytes`, its place and length, asks for.
fn piece(answer: &[u8], bytes: &[u8]) -> Result<Vec<u8>> {
    let words = bytes.as_chunks::<8>();
    let [at, len] = match words {
        ([at, len], []) => [*at, *len].map(u64::from_le_bytes),
        _ => return Err(Error::Shape("a fetch that can't be read".into())),
    };
    let range = usize::try_from(at).ok().zip(usize::try_from(len).ok());
    let piece = range.and_then(|(at, len)| answer.get(at..at.checked_add(len)?));
    piece.map(<[u8]>::to_vec).ok_or_else(|| {
        Error::Shape(format!(
            "bytes {at}..+{len} of an answer of {}",
            answer.len()
        ))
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

/// `answers`, or none for a layer without experts, as bytes: a flag, then each expert's matrices, each with its stored name and its
/// tensors' names and descriptors, every count and length before what it counts.
fn encode(answers: Option<&[ExpertTensors]>) -> Vec<u8> {
    let mut out = Vec::new();
    let count = |out: &mut Vec<u8>, n: usize| {
        out.extend(u32::try_from(n).unwrap_or(u32::MAX).to_le_bytes());
    };
    let text = |out: &mut Vec<u8>, text: &str| {
        count(out, text.len());
        out.extend(text.as_bytes());
    };
    let Some(answers) = answers else {
        out.push(0);
        return out;
    };
    out.push(1);
    count(&mut out, answers.len());
    for expert in answers {
        count(&mut out, expert.len());
        for matrix in expert {
            text(&mut out, &matrix.stored);
            count(&mut out, matrix.tensors.len());
            for (name, desc) in &matrix.tensors {
                text(&mut out, name);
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
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(n).ok_or_else(unreadable)?;
        self.0 = tail;
        Ok(head)
    }

    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn count(&mut self) -> Result<usize> {
        let word = <[u8; 4]>::try_from(self.take(4)?).map_err(|_| unreadable())?;
        usize::try_from(u32::from_le_bytes(word)).map_err(|_| unreadable())
    }

    fn text(&mut self) -> Result<String> {
        let len = self.count()?;
        String::from_utf8(self.take(len)?.to_vec()).map_err(|_| unreadable())
    }

    fn desc(&mut self) -> Result<TensorDesc> {
        let dtype = *TYPES
            .get(usize::from(self.byte()?))
            .ok_or_else(unreadable)?;
        let rank = self.count()?;
        let shape = (0..rank)
            .map(|_| {
                let dim = u64::from_le_bytes(
                    <[u8; 8]>::try_from(self.take(8)?).map_err(|_| unreadable())?,
                );
                usize::try_from(dim).map_err(|_| unreadable())
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(TensorDesc::new(dtype, shape))
    }
}

fn unreadable() -> Error {
    Error::Shape("an answer that can't be read".into())
}

/// Reads what [`encode`] wrote.
fn decode(bytes: &[u8]) -> Result<Option<Vec<ExpertTensors>>> {
    let mut read = Reader(bytes);
    let answers = match read.byte()? {
        0 => None,
        1 => {
            let experts = read.count()?;
            let expert = |read: &mut Reader<'_>| -> Result<ExpertTensors> {
                let matrices = read.count()?;
                (0..matrices)
                    .map(|_| {
                        let stored = read.text()?;
                        let tensors = read.count()?;
                        let tensors = (0..tensors)
                            .map(|_| Ok((read.text()?, read.desc()?)))
                            .collect::<Result<_>>()?;
                        Ok(MatrixTensors { stored, tensors })
                    })
                    .collect()
            };
            Some(
                (0..experts)
                    .map(|_| expert(&mut read))
                    .collect::<Result<_>>()?,
            )
        }
        _ => return Err(unreadable()),
    };
    if read.0.is_empty() {
        Ok(answers)
    } else {
        Err(unreadable())
    }
}

#[cfg(test)]
mod tests {
    use rheon_transport::inproc;

    use super::*;

    #[test]
    fn answers_read_back_as_written() {
        let matrix = |stored: &str, n: usize| MatrixTensors {
            stored: stored.into(),
            tensors: (0..n)
                .map(|i| {
                    (
                        format!("{stored}.{i}"),
                        TensorDesc::new(TYPES[i % 6], vec![i + 1; i]),
                    )
                })
                .collect(),
        };
        let answers = vec![
            vec![matrix("a.gate", 3), matrix("a.up", 1)],
            vec![matrix("b", 0)],
        ];
        assert_eq!(
            decode(&encode(Some(&answers))).unwrap(),
            Some(answers.clone())
        );
        assert_eq!(decode(&encode(None)).unwrap(), None);
        let mut bytes = encode(Some(&answers));
        bytes.push(0);
        assert!(decode(&bytes).is_err());
        assert!(decode(&bytes[..bytes.len() - 3]).is_err());
        assert!(decode(&[]).is_err());
    }

    /// Agrees to anything, and answers every ask with one expert of one matrix of one tensor.
    struct One;

    impl Answers for One {
        fn agree(&self, _: &[u8]) -> Result<()> {
            Ok(())
        }

        fn ask(&self, _: u16, _: &[u16]) -> Result<Option<Vec<ExpertTensors>>> {
            let tensors = vec![("t".into(), TensorDesc::new(DType::F32, [2]))];
            Ok(Some(vec![vec![MatrixTensors {
                stored: "t".into(),
                tensors,
            }]]))
        }

        fn ready(&mut self, _: &Placement) -> Result<()> {
            Ok(())
        }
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
            let serving = std::thread::spawn(move || hear(&server, &mut One));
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
