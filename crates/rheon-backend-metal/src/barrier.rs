//! Which launches have to wait for those before them.

use std::ops::Range;

use crate::access::Use;

/// Bytes of an allocation that a launch uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Span {
    /// The allocation's id.
    pub allocation: u64,
    /// The bytes. A kernel stays within them.
    pub bytes: Range<usize>,
    /// What it does with them.
    pub mode: Use,
}

impl Span {
    /// Whether one of two launches has to wait for the other.
    fn conflicts(&self, other: &Self) -> bool {
        let start = self.bytes.start.max(other.bytes.start);
        let overlaps = start < self.bytes.end.min(other.bytes.end);
        self.allocation == other.allocation && overlaps && self.mode.max(other.mode) == Use::Write
    }
}

/// What launches use that may still run.
#[derive(Debug, Default)]
pub struct Running(Vec<Span>);

impl Running {
    /// Adds a launch that uses `spans`. Returns whether a barrier has to come before it: then nothing else runs any more.
    pub fn add(&mut self, spans: Vec<Span>) -> bool {
        let waits = spans
            .iter()
            .any(|span| self.0.iter().any(|other| span.conflicts(other)));
        if waits {
            self.0.clear();
        }
        self.0.extend(spans);
        waits
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Range, Running, Span,
        Use::{self, Read, Write},
    };

    fn span(allocation: u64, bytes: Range<usize>, mode: Use) -> Span {
        Span {
            allocation,
            bytes,
            mode,
        }
    }

    /// For each launch, whether a barrier comes before it.
    fn barriers(launches: &[Vec<Span>]) -> Vec<bool> {
        let mut running = Running::default();
        launches.iter().map(|l| running.add(l.clone())).collect()
    }

    #[test]
    fn a_launch_waits_for_writes_of_what_it_uses_and_uses_of_what_it_writes() {
        for (first, second, waits) in [
            (span(1, 0..4, Read), span(1, 0..4, Read), false),
            (span(1, 0..4, Write), span(1, 0..4, Read), true),
            (span(1, 0..4, Read), span(1, 0..4, Write), true),
            (span(1, 0..4, Write), span(1, 0..4, Write), true),
            (span(1, 0..4, Write), span(2, 0..4, Write), false),
            // Ranges that only touch.
            (span(1, 0..4, Write), span(1, 4..8, Write), false),
            (span(1, 4..8, Write), span(1, 0..4, Read), false),
            (span(1, 0..5, Write), span(1, 4..8, Read), true),
            (span(1, 2..3, Write), span(1, 0..8, Read), true),
            (span(1, 0..8, Read), span(1, 2..3, Write), true),
            (span(1, 3..3, Write), span(1, 0..8, Write), false),
        ] {
            let got = barriers(&[vec![first.clone()], vec![second.clone()]]);
            assert_eq!(got, [false, waits], "{first:?} {second:?}");
        }
    }

    #[test]
    fn a_barrier_is_for_all_that_came_before_it() {
        let launches = [
            vec![span(1, 0..4, Write)],
            vec![span(2, 0..4, Write)],
            vec![span(1, 0..4, Read), span(3, 0..4, Write)],
            // The second launch has ended, too.
            vec![span(2, 0..4, Read), span(4, 0..4, Write)],
            vec![span(3, 0..4, Read)],
        ];
        assert_eq!(barriers(&launches), [false, false, true, false, true]);
        // What it reads and writes itself is no reason.
        let own = [vec![span(1, 0..4, Read), span(1, 0..4, Write)]];
        assert_eq!(barriers(&own), [false]);
    }

    /// Experts: a gather, gates and ups, an activation, downs, a sum.
    #[test]
    fn experts_have_four_barriers() {
        let experts = 8;
        let part = |expert: usize| expert * 16..(expert + 1) * 16;
        let mut launches = vec![vec![span(0, 0..64, Read), span(1, 0..256, Write)]];
        for expert in 0..experts {
            let record = span(100 + expert as u64, 0..999, Read);
            for out in [2, 3] {
                let read = span(1, 0..256, Read);
                launches.push(vec![record.clone(), read, span(out, part(expert), Write)]);
            }
        }
        let whole = |id, mode| span(id, 0..128, mode);
        launches.push(vec![whole(2, Read), whole(3, Read), whole(4, Write)]);
        for expert in 0..experts {
            let record = span(100 + expert as u64, 0..999, Read);
            launches.push(vec![record, whole(4, Read), span(5, part(expert), Write)]);
        }
        launches.push(vec![whole(5, Read), span(6, 0..16, Write)]);
        let got = barriers(&launches);
        let at: Vec<usize> = (0..got.len()).filter(|&at| got[at]).collect();
        assert_eq!((got.len(), at), (27, vec![1, 17, 18, 26]));
    }

    /// Made-up launches, against every pair of them.
    #[test]
    fn no_launch_runs_beside_one_that_it_depends_on() {
        let mut state = 7_u64;
        let mut draw = move |below: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            usize::try_from((state >> 33) % below).unwrap()
        };
        let mut seen = [0_usize; 2];
        for _ in 0..400 {
            let launches: Vec<Vec<Span>> = (0..12)
                .map(|_| {
                    (0..=draw(3))
                        .map(|_| {
                            let start = draw(12);
                            let bytes = start..start + draw(6);
                            span(
                                draw(4) as u64,
                                bytes,
                                if draw(3) == 0 { Write } else { Read },
                            )
                        })
                        .collect()
                })
                .collect();
            let barriers = barriers(&launches);
            for (at, barrier) in barriers.iter().enumerate() {
                seen[usize::from(*barrier)] += 1;
                // Those since the last barrier run beside this one.
                let from = (0..=at).rev().find(|&b| barriers[b]).unwrap_or(0);
                for before in from..at {
                    let pairs = launches[before].iter();
                    let depends = pairs
                        .flat_map(|a| launches[at].iter().map(move |b| (a, b)))
                        .any(|(a, b)| {
                            let common = a.bytes.clone().any(|byte| b.bytes.contains(&byte));
                            a.allocation == b.allocation
                                && common
                                && (a.mode, b.mode) != (Read, Read)
                        });
                    assert!(!depends, "{before} and {at} of {launches:?}");
                }
            }
        }
        assert!(seen[0] > 500 && seen[1] > 500, "{seen:?}");
    }
}
