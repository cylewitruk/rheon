//! Which rows of its sequence a row reads.

use std::{fmt, num::NonZeroUsize, ops::Range};

/// Which rows of its sequence a row reads.
pub trait Sources: 'static {
    /// Settings.
    type Params: Clone + fmt::Debug + PartialEq + Send + Sync;

    /// Adds the places that the row at `place` reads to `out`, in the order in which it reads them. There is a place after `place`.
    fn reads(params: &Self::Params, place: usize, out: &mut Vec<Range<usize>>);

    /// How many rows through itself a row reads at most, counted from the first one; `None` if there is no limit.
    fn window(params: &Self::Params) -> Option<NonZeroUsize>;

    /// Whether any row reads itself, or another of its step.
    fn read_the_step(params: &Self::Params) -> bool;
}

/// Every row through itself.
#[derive(Clone, Copy, Debug)]
pub struct All;

impl Sources for All {
    type Params = ();

    fn reads((): &(), place: usize, out: &mut Vec<Range<usize>>) {
        out.push(0..place + 1);
    }

    fn window((): &()) -> Option<NonZeroUsize> {
        None
    }

    fn read_the_step((): &()) -> bool {
        true
    }
}

/// The last rows through itself, at most as many as the window is long.
#[derive(Clone, Copy, Debug)]
pub struct Window;

impl Sources for Window {
    type Params = usize;

    fn reads(&window: &usize, place: usize, out: &mut Vec<Range<usize>>) {
        out.push((place + 1).saturating_sub(window)..place + 1);
    }

    fn window(&window: &usize) -> Option<NonZeroUsize> {
        // One that reads nothing needs no row either.
        NonZeroUsize::new(window.max(1))
    }

    fn read_the_step(&window: &usize) -> bool {
        window > 0
    }
}

/// The rows of its own chunk through itself. A sequence is cut into chunks of one length.
#[derive(Clone, Copy, Debug)]
pub struct Chunk;

impl Sources for Chunk {
    type Params = NonZeroUsize;

    fn reads(&length: &NonZeroUsize, place: usize, out: &mut Vec<Range<usize>>) {
        out.push(place - place % length..place + 1);
    }

    fn window(&length: &NonZeroUsize) -> Option<NonZeroUsize> {
        Some(length)
    }

    fn read_the_step(_: &NonZeroUsize) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const THREE: NonZeroUsize = NonZeroUsize::new(3).unwrap();

    fn places<S: Sources>(params: &S::Params, place: usize) -> Vec<usize> {
        let mut out = Vec::new();
        S::reads(params, place, &mut out);
        out.into_iter().flatten().collect()
    }

    #[test]
    fn a_row_reads_through_itself() {
        for place in 0..9 {
            assert_eq!(places::<All>(&(), place), Vec::from_iter(0..=place));
        }
        assert_eq!(places::<Window>(&3, 1), [0, 1]);
        assert_eq!(places::<Window>(&3, 2), [0, 1, 2]);
        assert_eq!(places::<Window>(&3, 3), [1, 2, 3]);
        assert_eq!(places::<Window>(&1, 7), [7]);
        assert_eq!(places::<Chunk>(&THREE, 2), [0, 1, 2]);
        assert_eq!(places::<Chunk>(&THREE, 3), [3]);
        assert_eq!(places::<Chunk>(&THREE, 7), [6, 7]);
        assert_eq!(
            (All::window(&()), Chunk::window(&THREE)),
            (None, Some(THREE))
        );
        assert_eq!(Window::window(&3), Some(THREE));
        assert_eq!(Window::window(&0), Some(NonZeroUsize::MIN));
        let own = [0, 1].map(|window| Window::read_the_step(&window));
        assert_eq!(own, [false, true]);
        assert!(All::read_the_step(&()) && Chunk::read_the_step(&THREE));
    }
}
