//! Records read as if they were of other sizes, as experts of unlike widths are.

use std::{
    borrow::Cow,
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

use rheon_bench::stats::Draws;
use rheon_core::{ExpertKey, Result, records::COPY_BLOCK};
use rheon_experts::{
    Reader,
    recording::{Call, Event, Line},
};

/// Pages of [`COPY_BLOCK`] bytes of an expert of 2, 3, 4, 6 and 8 bits a weight, with half a bit of scales.
pub const WIDTHS: [usize; 5] = [480, 672, 864, 1_248, 1_632];

/// How experts' records are resized.
#[derive(Clone, Debug)]
pub enum Mix {
    /// The half of each layer's needed experts that a recording uses least end after a share of their bytes.
    Rare(BTreeSet<ExpertKey>, f64),
    /// All are as short as the shortest.
    Constant,
    /// As many of each of [`WIDTHS`] in every layer, by chance: by its number, the same for the same experts.
    Random(u64),
    /// As many of each, the widest for the experts used most.
    HotWide(BTreeMap<ExpertKey, usize>),
    /// As many of each, the narrowest for the experts used most.
    HotNarrow(BTreeMap<ExpertKey, usize>),
    /// Any number of pages between half and one and a half times that of 4 bits, by chance: by its number.
    Any(u64),
}

/// Another reader's records at other sizes, for timing a store of unlike records from a copy whose records are alike. One that is shorter
/// ends early. One that is longer goes on with the next experts' records, so that every byte is read from where the reader reads. What is
/// read is no expert.
#[derive(Debug)]
pub struct Resized<R> {
    reader: R,
    records: BTreeMap<ExpertKey, Record>,
    /// Bytes of the largest.
    size: usize,
}

/// Where a record's bytes come from.
#[derive(Debug, Default)]
struct Record {
    parts: Joined,
    runs: Joined,
}

/// Ranges of a record, those of each expert whose bytes it has behind the ones before.
#[derive(Debug, Default)]
struct Joined {
    ranges: Vec<Range<usize>>,
    /// Whose each is, and its number there.
    from: Vec<(ExpertKey, usize)>,
}

impl Joined {
    /// `ranges` of `key`'s record from byte `start` of this one on, as far as byte `end`.
    fn add(&mut self, key: ExpertKey, ranges: Vec<Range<usize>>, (start, end): (usize, usize)) {
        for (at, range) in ranges.into_iter().enumerate() {
            let [from, to] = [range.start, range.end].map(|at| (start + at).min(end));
            if from < to {
                self.ranges.push(from..to);
                self.from.push((key, at));
            }
        }
    }
}

/// Where the last of `ranges` ends, as the next record would begin.
fn pages_of(ranges: &[Range<usize>]) -> usize {
    let end = ranges.iter().map(|range| range.end).max().unwrap_or(0);
    end.div_ceil(COPY_BLOCK)
}

/// The pages of each expert of `own`, which has theirs as they are, by `mix`.
fn sizes(own: &BTreeMap<ExpertKey, usize>, mix: &Mix) -> BTreeMap<ExpertKey, usize> {
    let each = |pages: &dyn Fn(&ExpertKey, usize) -> usize| {
        own.iter()
            .map(|(key, &whole)| (*key, pages(key, whole)))
            .collect()
    };
    match mix {
        Mix::Rare(rare, share) => each(&|key, whole| {
            if rare.contains(key) {
                ((whole as f64 * share).ceil() as usize).clamp(1, whole)
            } else {
                whole
            }
        }),
        Mix::Constant => {
            let least = own.values().copied().min().unwrap_or(1);
            each(&|_, _| least)
        }
        Mix::Random(seed) => widths(own, |layer, keys| {
            Draws::new(seed.wrapping_mul(1 << 16) + u64::from(layer)).shuffle(keys);
        }),
        Mix::Any(seed) => {
            let mut draws = Draws::new(*seed);
            let any = |key: &ExpertKey| (*key, 432 + draws.below(865));
            own.keys().map(any).collect()
        }
        Mix::HotWide(uses) => widths(own, |_, keys| {
            keys.sort_by_key(|key| (uses.get(key).copied().unwrap_or(0), *key));
        }),
        Mix::HotNarrow(uses) => widths(own, |_, keys| {
            keys.sort_by_key(|key| Reverse((uses.get(key).copied().unwrap_or(0), *key)));
        }),
    }
}

/// As many of each of [`WIDTHS`] for each layer's experts, ever wider in the order that `order` puts them in.
fn widths(
    own: &BTreeMap<ExpertKey, usize>,
    order: impl Fn(u16, &mut [ExpertKey]),
) -> BTreeMap<ExpertKey, usize> {
    let mut layers: BTreeMap<u16, Vec<ExpertKey>> = BTreeMap::new();
    for key in own.keys() {
        layers.entry(key.layer).or_default().push(*key);
    }
    for (layer, keys) in &mut layers {
        order(*layer, keys);
    }

    let sizes = layers.values().flat_map(|keys| {
        let width = |(at, key): (usize, &ExpertKey)| (*key, WIDTHS[at * WIDTHS.len() / keys.len()]);
        keys.iter().enumerate().map(width)
    });
    sizes.collect()
}

impl Record {
    /// `key`'s of `pages`: its own bytes, then those of the experts behind it among `own`, which has the pages of each as they are.
    fn new(
        reader: &impl Reader,
        own: &BTreeMap<ExpertKey, usize>,
        (key, pages): (ExpertKey, usize),
    ) -> Result<Self> {
        let end = pages * COPY_BLOCK;
        let mut record = Self::default();
        let mut start = 0;
        for (&from, &pages) in own.range(key..).chain(own.iter().cycle()) {
            if start >= end {
                break;
            }
            record.parts.add(from, reader.parts(from)?, (start, end));
            record.runs.add(from, reader.runs(from)?, (start, end));
            start += pages.max(1) * COPY_BLOCK;
        }
        Ok(record)
    }
}

impl<R: Reader> Resized<R> {
    /// `reader`'s records of `keys`, resized by `mix`, or as they are.
    pub fn new(reader: R, keys: &[ExpertKey], mix: Option<&Mix>) -> Result<Self> {
        let mut own = BTreeMap::new();
        for key in keys.iter().filter(|key| reader.has(**key)) {
            own.insert(*key, pages_of(&reader.parts(*key)?));
        }
        let sizes = mix.map(|mix| sizes(&own, mix)).unwrap_or_default();
        let size = sizes.values().max().map(|pages| pages * COPY_BLOCK);

        let records = (sizes.into_iter())
            .map(|(key, pages)| Ok((key, Record::new(&reader, &own, (key, pages))?)))
            .collect::<Result<_>>()?;
        Ok(Self {
            size: size.unwrap_or_else(|| reader.size()),
            reader,
            records,
        })
    }

    /// The pages of `key`'s record.
    pub fn pages(&self, key: ExpertKey) -> Result<usize> {
        Ok(pages_of(&self.parts(key)?))
    }

    /// The reader whose records these are.
    pub const fn inner(&self) -> &R {
        &self.reader
    }
}

impl<R: Reader> Reader for Resized<R> {
    fn size(&self) -> usize {
        self.size
    }

    fn has(&self, key: ExpertKey) -> bool {
        self.reader.has(key)
    }

    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        match self.records.get(&key) {
            Some(record) => Ok(record.parts.ranges.clone()),
            None => self.reader.parts(key),
        }
    }

    fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
        let Some(record) = self.records.get(&key) else {
            return self.reader.read(key, part);
        };
        let (from, at) = record.parts.from[part];
        let mut bytes = self.reader.read(from, at)?.into_owned();
        bytes.truncate(record.parts.ranges[part].len());
        Ok(Cow::Owned(bytes))
    }

    fn read_into(&self, key: ExpertKey, part: usize, at: usize, to: &mut [u8]) -> Result<()> {
        let from = self.records.get(&key).map(|record| record.parts.from[part]);
        let (key, part) = from.unwrap_or((key, part));
        self.reader.read_into(key, part, at, to)
    }

    fn runs(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        match self.records.get(&key) {
            Some(record) => Ok(record.runs.ranges.clone()),
            None => self.reader.runs(key),
        }
    }

    fn read_run_into(&self, key: ExpertKey, run: usize, at: usize, to: &mut [u8]) -> Result<()> {
        let from = self.records.get(&key).map(|record| record.runs.from[run]);
        let (key, run) = from.unwrap_or((key, run));
        self.reader.read_run_into(key, run, at, to)
    }
}

/// How many rows of the requests in `lines` need each expert. Experts that are only guessed, or never asked for, aren't among them.
pub fn uses(lines: &[Line]) -> BTreeMap<ExpertKey, usize> {
    let mut uses = BTreeMap::new();
    for line in lines {
        let Event::Call {
            call:
                Call::Request {
                    layer,
                    ids,
                    used,
                    demand: true,
                    ..
                },
            leases: Some(_),
            ..
        } = &line.event
        else {
            continue;
        };
        for (&expert, rows) in ids.iter().zip(used) {
            let key = ExpertKey {
                layer: *layer,
                expert,
            };
            *uses.entry(key).or_default() += rows;
        }
    }
    uses
}

/// Of each layer's experts in `uses`, the half that is used least, of equal ones the first by number.
pub fn least_used(uses: &BTreeMap<ExpertKey, usize>) -> BTreeSet<ExpertKey> {
    let mut layers: BTreeMap<u16, Vec<(usize, ExpertKey)>> = BTreeMap::new();
    for (key, rows) in uses {
        layers.entry(key.layer).or_default().push((*rows, *key));
    }
    let halves = layers.into_values().flat_map(|mut uses| {
        uses.sort_unstable();
        uses.truncate(uses.len() / 2);
        uses
    });
    halves.map(|(_, key)| key).collect()
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, sync::Arc};

    use rheon_backend_cpu::Backend;
    use rheon_core::{ExpertKey, ExpertStore as _, Priority, Result, records::COPY_BLOCK};
    use rheon_experts::{ArenaSlots, Clearing, Faded, Fading, OnDemand, Reader};

    use super::{Cow, Mix, Range, Record, Resized, WIDTHS, sizes};

    /// Four experts of a layer, records of three parts, of one page, two and one, each full of its part's number and its expert's.
    struct Threes;

    impl Reader for Threes {
        fn size(&self) -> usize {
            4 * COPY_BLOCK
        }

        fn parts(&self, _: ExpertKey) -> Result<Vec<Range<usize>>> {
            let ends = [(0, 1), (1, 3), (3, 4)];
            Ok(ends
                .map(|(start, end)| start * COPY_BLOCK..end * COPY_BLOCK)
                .into())
        }

        fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
            let byte = (10 * key.expert) as u8 + part as u8;
            Ok(Cow::Owned(vec![byte; self.parts(key)?[part].len()]))
        }

        /// Any piece, also of a part that ends early elsewhere.
        fn read_into(&self, key: ExpertKey, part: usize, at: usize, to: &mut [u8]) -> Result<()> {
            assert!(at + to.len() <= self.parts(key)?[part].len());
            to.fill((10 * key.expert) as u8 + part as u8);
            Ok(())
        }
    }

    const fn key(expert: u16) -> ExpertKey {
        ExpertKey { layer: 0, expert }
    }

    /// Short records end inside a part, and long ones go on with the next experts', the last with the first's: as read, and in a store of
    /// packed slots, whose room they take as much of.
    #[test]
    fn records_end_early_or_go_on_with_the_next() {
        let keys = [0, 1, 2, 3].map(key);
        let own: BTreeMap<_, _> = keys.map(|key| (key, 4)).into();
        let mut resized = Resized::new(Threes, &keys, Some(&Mix::Constant)).unwrap();
        for wanted in [(key(0), 2), (key(3), 10)] {
            let record = Record::new(&Threes, &own, wanted).unwrap();
            resized.records.insert(wanted.0, record);
        }
        resized.size = 10 * COPY_BLOCK;

        let backend = Arc::new(Backend::new());
        let room = ArenaSlots::new(&*backend, 16 * COPY_BLOCK, Clearing::default()).unwrap();
        let rule = Faded::new(Fading::once(8.0)).unwrap();
        let store = OnDemand::in_arena(backend, room, resized, rule);
        let leases = store.request(0, &[0, 1, 3], Priority::Demand).unwrap();
        let want = [
            &[0, 1][..],
            &[10, 11, 11, 12],
            &[30, 31, 31, 32, 0, 1, 1, 2, 10, 11],
        ];
        for (lease, pages) in leases.iter().zip(want) {
            let bytes = lease.buffer().to_bytes();
            let got: Vec<u8> = bytes.chunks(COPY_BLOCK).map(|page| page[0]).collect();
            assert_eq!(got, pages);
            assert!(
                bytes
                    .chunks(COPY_BLOCK)
                    .all(|page| page.iter().all(|&byte| byte == page[0]))
            );
        }
    }

    /// Every way of giving widths has as many of each in each layer; by use, the widest go to those used most, or least.
    #[test]
    fn mixes_differ_only_in_who_is_wide() {
        let keys = (0..2).flat_map(|layer| (0..10).map(move |expert| ExpertKey { layer, expert }));
        let own: BTreeMap<ExpertKey, usize> = keys.map(|key| (key, 800)).collect();
        let uses: BTreeMap<_, _> = (own.keys())
            .map(|key| (*key, usize::from(key.expert)))
            .collect();
        let of = |mix: &Mix| sizes(&own, mix);

        let [hot, cold] = [Mix::HotWide(uses.clone()), Mix::HotNarrow(uses)].map(|mix| of(&mix));
        for (key, pages) in &hot {
            assert_eq!(*pages, WIDTHS[usize::from(key.expert) / 2]);
            assert_eq!(cold[key], WIDTHS[4 - usize::from(key.expert) / 2]);
        }
        let random = of(&Mix::Random(1));
        assert_eq!(random, of(&Mix::Random(1)));
        assert_ne!(random, of(&Mix::Random(2)));
        for layer in 0..2 {
            let mut pages: Vec<usize> = (random.iter())
                .filter(|(key, _)| key.layer == layer)
                .map(|(_, pages)| *pages)
                .collect();
            pages.sort_unstable();
            assert_eq!(pages, WIDTHS.map(|width| [width; 2]).concat());
        }
    }
}
