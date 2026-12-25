//! How long a crossing takes from a GPU to its host's cores and back, for `docs/benchmarks/backends/crossings.md`:
//!
//! ```text
//! cargo test --release -p rheon-elsewhere --test measure -- --ignored --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::{sync::Arc, time::Instant};

use rheon_backend_metal::Backend as Gpu;
use rheon_core::{Backend as _, Completion as _, Queue as _};
use rheon_devices::Works as _;
use rheon_elsewhere::{Crossing, Sent, There};
use rheon_layers::base::CopyRows as _;
use rheon_testing::device::{byte_desc, upload_bytes};

/// Bytes of a row: 4,096 values of two bytes.
const ROW: usize = 8192;
/// Batches timed of each kind, after as many that aren't.
const TIMES: usize = 200;

/// Each batch is committed alone, and waited for: the rows cross, the cores copy them, and they cross back; or the GPU copies them twice,
/// in one batch. The two kinds take turns.
#[test]
#[ignore = "measures time, on a GPU"]
fn rows_cross_and_come_back() {
    let gpu = Arc::new(Gpu::new().unwrap());
    let cores = Arc::new(rheon_backend_cpu::Backend::new());
    let crossing = Crossing::<_, _>::new(Arc::clone(&gpu), cores).unwrap();
    let queue = gpu.new_queue().unwrap();

    println!(
        "| Rows | Crossing, µs: median, 10th and 90th percentile | Two copies on the GPU, µs: the same |"
    );
    println!("| ---- | ---- | ---- |");
    for rows in [1, 16, 128, 512] {
        let x = upload_bytes(&*gpu, &vec![7; rows * ROW]);
        let [mut between, mut out] = [0; 2].map(|_| gpu.alloc(&byte_desc(rows * ROW)).unwrap());
        let (mut crossed, mut copied) = (Vec::new(), Vec::new());
        for _ in 0..2 * TIMES {
            let mut batch = queue.batch();
            let there = |there: There<'_, rheon_backend_cpu::Backend>| {
                let from = Sent::<rheon_backend_cpu::Backend>::whole(&there.sent[0]);
                let out = &mut there.out[0];
                there
                    .backend
                    .copy_rows(there.batch, from.width, &from.rows, out)?;
                Ok(Vec::new())
            };
            crossing
                .cross(
                    &mut batch,
                    &[Sent::whole(&x)],
                    &mut [&mut out],
                    there,
                    |_| Ok(()),
                )
                .unwrap();
            let start = Instant::now();
            queue.commit(batch).wait_host().unwrap();
            crossed.push(start.elapsed());

            let mut batch = queue.batch();
            let from = Sent::<Gpu>::whole(&x);
            gpu.copy_rows(&mut batch, from.width, &from.rows, &mut between)
                .unwrap();
            let from = Sent::<Gpu>::whole(&between);
            gpu.copy_rows(&mut batch, from.width, &from.rows, &mut out)
                .unwrap();
            let start = Instant::now();
            queue.commit(batch).wait_host().unwrap();
            copied.push(start.elapsed());
        }

        let [crossed, copied] = [crossed, copied].map(|all| {
            let mut timed = all[TIMES..].to_vec();
            timed.sort_unstable();
            let at = |part: usize| timed[TIMES * part / 10].as_secs_f64() * 1e6;
            format!("{:.0} ({:.0} to {:.0})", at(5), at(1), at(9))
        });
        println!("| {rows} | {crossed} | {copied} |");
    }
    crossing.end().unwrap();
}
