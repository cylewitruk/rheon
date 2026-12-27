//! A measurement, not a check: the peak heap above a warmed baseline of an update of `stacked_measure`'s made-up Llama, and of one of
//! three times its layers, in each arm, by a counting allocator, which that measurement's timing doesn't run under. Run it alone, in
//! release: `cargo nextest run --release -p rheon-arch-llama --test stacked_heap --run-ignored only --no-capture`.

#[path = "measure/mod.rs"]
mod measure;

use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicUsize, Ordering},
};

use measure::{Arms, LAYERS, update};

/// The heap's bytes in use, and the most since it was last reset.
struct Counting;

static NOW: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call is the system allocator's, with its own arguments; the counts are only read.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's layout, as `GlobalAlloc::alloc` asks.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = NOW.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        // SAFETY: a pointer this allocator gave, with its layout.
        unsafe { System.dealloc(p, layout) };
        NOW.fetch_sub(layout.size(), Ordering::Relaxed);
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
#[ignore = "a measurement, in release"]
fn stacked_as_peak_heap() {
    let data = update();
    for layers in [LAYERS, 3 * LAYERS] {
        let mut arms = Arms::new(layers);
        for (n, name) in Arms::NAMES.into_iter().enumerate() {
            // Warmed: its states and buffers made once.
            let _ = arms.update(n, &data);
            let base = NOW.load(Ordering::Relaxed);
            PEAK.store(base, Ordering::Relaxed);
            let _ = arms.update(n, &data);
            #[expect(clippy::cast_precision_loss, reason = "for display")]
            let mib = (PEAK.load(Ordering::Relaxed) - base) as f64 / f64::from(1 << 20);
            eprintln!("{layers} layers, {name}: peak heap {mib:.2} MiB above its warmed baseline");
        }
    }
}
