//! Times what an arena would do to memory on Metal, against slots that stay and a buffer made for each load:
//!
//! `arena_memory [--rounds N] [--block-mib M]`
//!
//! For each round and in turn, a record of 13 MB goes to: a buffer that stays (`slot`), a part taken of one large block (`part`), and a
//! new buffer that is let go of after (`fresh`). Prints one JSON line a way: median and 95th percentile of µs to get the memory, to fill
//! it from warm memory with one thread and with eight (which is also a move by the host), and for the GPU to copy it all to another
//! buffer (its first use of it, and also a move by the GPU) and to do so again.

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("needs Metal");
}

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    macos::main()
}

#[cfg(target_os = "macos")]
mod macos {
    use std::{collections::BTreeMap, error, thread, time::Instant};

    use clap::Parser;
    use rheon_backend_metal::{Backend, Buffer};
    use rheon_bench::stats::{self, Draws};
    use rheon_core::{
        Backend as _, Blocks as _, BufferWriter as _, CacheRows, Completion as _, DType,
        DeviceBuffer as _, Queue as _, Result, TensorDesc, records::COPY_BLOCK,
    };
    use rheon_layers::base::CopyRows as _;

    /// Pages of a record.
    const PAGES: usize = 798;
    const BYTES: usize = PAGES * COPY_BLOCK;
    const THREADS: usize = 8;

    /// Times memory for records of experts on Metal.
    #[derive(Parser)]
    #[command(name = env!("CARGO_BIN_NAME"), version)]
    struct Args {
        /// Rounds of every way.
        #[arg(long, default_value_t = 200)]
        rounds: usize,
        /// The block that parts are taken of.
        #[arg(long, default_value_t = 2048)]
        block_mib: usize,
    }

    fn fill(buffer: &mut Buffer, from: &[u8], threads: usize) -> Result<()> {
        let writer = buffer.writer();
        let piece = BYTES / threads;
        let write = |at: usize| {
            writer.write_with(at * piece, piece, |to| {
                to.copy_from_slice(&from[at * piece..][..piece]);
                Ok(())
            })
        };
        thread::scope(|scope| {
            let others: Vec<_> = (1..threads)
                .map(|at| scope.spawn(move || write(at)))
                .collect();
            write(0)?;
            others
                .into_iter()
                .try_for_each(|other| other.join().expect("a thread that writes"))
        })
    }

    pub fn main() -> std::result::Result<(), Box<dyn error::Error>> {
        let args = Args::parse();
        let backend = Backend::new()?;
        let queue = backend.new_queue()?;
        let desc = TensorDesc::new(DType::U8, [BYTES]);
        let from: Vec<u8> = (0..BYTES).map(|at| at as u8).collect();
        let mut out = backend.alloc(&desc)?;
        let mut copy = |buffer: &Buffer| -> Result<()> {
            let mut batch = queue.batch();
            let rows = [CacheRows {
                buffer,
                start: 0,
                rows: PAGES,
            }];
            backend.copy_rows(&mut batch, COPY_BLOCK, &rows, &mut out)?;
            queue.commit(batch).wait_host()
        };

        // Everything that stays is used once.
        let block = backend.block(args.block_mib << 20)?;
        let places = (args.block_mib << 20) / BYTES;
        if places == 0 {
            return Err("a block of less than a record".into());
        }
        for at in 0..places {
            let mut part = Backend::take(&block, at * BYTES..(at + 1) * BYTES)?;
            fill(&mut part, &from, THREADS)?;
            copy(&part)?;
        }
        let mut slots: Vec<Buffer> = (0..places.min(32))
            .map(|_| backend.alloc(&desc))
            .collect::<Result<_>>()?;
        for slot in &mut slots {
            fill(slot, &from, THREADS)?;
            copy(slot)?;
        }

        let mut draws = Draws::new(1);
        let mut times: BTreeMap<&str, [Vec<f64>; 5]> = BTreeMap::new();
        for round in 0..args.rounds {
            for turn in 0..3 {
                let way = ["slot", "part", "fresh"][(round + turn) % 3];
                let threads = if round % 2 == 0 { 1 } else { THREADS };
                let start = Instant::now();
                let mut made;
                let buffer = match way {
                    "slot" => {
                        let at = draws.below(slots.len());
                        &mut slots[at]
                    }
                    "part" => {
                        // Anywhere: parts start on any page.
                        let start = draws.below((args.block_mib << 20) / COPY_BLOCK - PAGES + 1);
                        let start = start * COPY_BLOCK;
                        made = Backend::take(&block, start..start + BYTES)?;
                        &mut made
                    }
                    _ => {
                        made = backend.alloc_unset(&desc)?;
                        &mut made
                    }
                };
                let got = start.elapsed();
                fill(buffer, &from, threads)?;
                let filled = start.elapsed();
                copy(buffer)?;
                let copied = start.elapsed();
                copy(buffer)?;
                let again = start.elapsed();

                let of = times.entry(way).or_default();
                let us = |time: std::time::Duration| time.as_secs_f64() * 1e6;
                of[0].push(us(got));
                of[if threads == 1 { 1 } else { 2 }].push(us(filled - got));
                of[3].push(us(copied - filled));
                of[4].push(us(again - copied));
            }
        }

        for (way, of) in &times {
            let at = |times: &[f64]| {
                [0.5, 0.95].map(|share| stats::quantile(times, share).unwrap_or(f64::NAN))
            };
            let line = serde_json::json!({
                "way": way,
                "bytes": BYTES,
                "get_us": at(&of[0]),
                "fill_1_us": at(&of[1]),
                "fill_8_us": at(&of[2]),
                "gpu_first_us": at(&of[3]),
                "gpu_again_us": at(&of[4]),
            });
            println!("{line}");
        }
        Ok(())
    }
}
