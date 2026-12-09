//! Decoding paletted experts before their products, on Metal: made-up experts of Qwen4's shapes (2048 wide, 512 inside, 4 bits in
//! groups of 64, `bf16`), each matrix's groups drawn from `--pairs` distinct (scale, bias) pairs, against the same experts plain, through
//! production dispatch with stored weights.
//!
//! `decoding [--experts 256] [--pairs 12000] [--rounds 9] [--long 2048]`
//!
//! Selections: one row of 8 picks; two rows of 8 sharing 4 experts; 4, 16 and 64 rows and a prompt of `--long`, 8 picks each, of random
//! experts, so ids repeat. Each through `moe_experts` (picks read on the host) and `moe_routed` (picks the device reads), plain and
//! paletted alternating, `--rounds` times each. Prints a line of JSON for each: launches, the paletted call's scratch, GPU time (plain;
//! paletted; paletted without its decode launches, as products of experts decoded beforehand; the decode alone), and time end to end.
//! Fails if outputs differ. On macOS.
//!
//! `decoding embedding [--vocab 151936] [--pairs 6000] [--rounds 9]`
//!
//! A `bf16` embedding table of `--vocab` rows, 2048 wide, plain and paletted: one token's embedding and 64 tokens', plain and paletted
//! alternating; their GPU time and time end to end, and the launches. Fails if outputs differ.

#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    macos::main()
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("Metal runs on macOS");
    std::process::exit(2);
}

#[cfg(target_os = "macos")]
mod macos {
    use std::{
        collections::{BTreeMap, HashMap},
        env,
        error::Error,
        sync::Arc,
        time::Instant,
    };

    use rheon::{
        Backend as _, Batch as _, CombineOrder, Completion as _, DType, ExpertCatalog, ExpertKey,
        ExpertStore as _, PickId, Priority, Queue as _, RecordArithmetic, Set, TensorDesc,
        TensorSource, TensorView, WeightArithmetic,
        experts_store::{Resident, SourceReader},
        ffn::{SwigluArithmetic, SwigluParams},
        metal::{Backend, Buffer, Queue},
        moe::{ExpertRows, MoeExperts, MoeRouted, Normalize, Own, RouterParams, Swiglu},
        quant_mlx::{Affine, AffineParams, palette::Palette},
    };
    use rheon_bench::stats::{Draws, quantile};
    use serde_json::json;

    type Result<T> = std::result::Result<T, Box<dyn Error>>;
    type Experts = Set<Swiglu, Affine, Own>;
    type List = <Backend as MoeRouted<Swiglu, Affine>>::List;

    const STORED: WeightArithmetic = WeightArithmetic::Stored;
    const HIDDEN: usize = 2048;
    const INNER: usize = 512;
    const TOP: usize = 8;

    /// Tensors in memory.
    #[derive(Default)]
    struct Source(HashMap<String, (TensorDesc, Vec<u8>)>);

    impl TensorSource for Source {
        fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
            let (desc, bytes) = self.0.get(name)?;
            TensorView::new(desc.clone(), bytes).ok()
        }
    }

    impl Source {
        /// Matrix `q{expert}.{name}` of `shape`, made up, its groups taking `pairs` pairs, and the same as `p{expert}.{name}` with a
        /// palette.
        fn add(
            &mut self,
            name: &str,
            [rows, cols]: [usize; 2],
            pairs: usize,
            draws: &mut Draws,
        ) -> Result<()> {
            let words: Vec<u8> = (0..rows * cols / 8)
                .flat_map(|_| (draws.next() as u32).to_le_bytes())
                .collect();
            // Distinct bits: a scale near 0.004 and a bias near -0.03 for each.
            let pool: Vec<[u16; 2]> = (0..pairs)
                .map(|at| {
                    let at = u16::try_from(at).unwrap_or(u16::MAX);
                    [0x3B80 + at % 128, 0xBCF0 + at / 128]
                })
                .collect();
            let groups = rows * cols / 64;
            let picked: Vec<[u16; 2]> = (0..groups).map(|_| pool[draws.below(pairs)]).collect();
            let [scales, biases] = [0, 1].map(|at| -> Vec<u8> {
                picked
                    .iter()
                    .flat_map(|pair| pair[at].to_le_bytes())
                    .collect()
            });
            let desc = TensorDesc::new(DType::BF16, [rows, cols / 64]);
            let palette = Palette::new(
                &TensorView::new(desc.clone(), &scales)?,
                &TensorView::new(desc.clone(), &biases)?,
                words.len(),
            )?;
            let weight = TensorDesc::new(DType::U32, [rows, cols / 8]);
            for (part, desc, bytes) in [
                ("weight", weight.clone(), words.clone()),
                ("scales", desc.clone(), scales),
                ("biases", desc, biases),
            ] {
                self.0.insert(format!("q{name}.{part}"), (desc, bytes));
            }
            for (part, desc, bytes) in [
                ("weight", weight, words),
                (
                    "palette",
                    Palette::palette_desc(DType::BF16, palette.width),
                    palette.palette,
                ),
                (
                    "indices",
                    TensorDesc::new(DType::U8, [palette.indices.len()]),
                    palette.indices,
                ),
            ] {
                self.0.insert(format!("p{name}.{part}"), (desc, bytes));
            }
            Ok(())
        }
    }

    /// A layer's experts, plain and paletted, all held.
    struct Layer {
        params: SwigluParams,
        catalogs: [Arc<ExpertCatalog<Experts>>; 2],
        stores: [Resident<Backend>; 2],
        widths: Vec<u8>,
    }

    impl Layer {
        fn new(backend: &Backend, experts: usize, pairs: usize) -> Result<Self> {
            let params = SwigluParams {
                dtype: DType::BF16,
                hidden: HIDDEN,
                intermediate: INNER,
                clamp: None,
                stacked: false,
                arithmetic: SwigluArithmetic::DEFAULT,
            };
            let mut source = Source::default();
            let mut draws = Draws::new(7);
            let matrices = [
                ("gate", [INNER, HIDDEN]),
                ("up", [INNER, HIDDEN]),
                ("down", [HIDDEN, INNER]),
            ];
            for expert in 0..experts {
                for (name, shape) in matrices {
                    source.add(&format!("{expert}.{name}"), shape, pairs, &mut draws)?;
                }
            }
            let format = Affine {
                default: Some(AffineParams::new(4, 64)?),
                overrides: BTreeMap::new(),
            };
            let source = Arc::new(source);
            let catalog = |kind: &str| -> Result<Arc<ExpertCatalog<Experts>>> {
                let names: Vec<Vec<String>> = (0..experts)
                    .map(|e| {
                        matrices
                            .iter()
                            .map(|(m, _)| format!("{kind}{e}.{m}"))
                            .collect()
                    })
                    .collect();
                let mut catalog = ExpertCatalog::default();
                catalog.add(&format, &*source, 0, params, &names)?;
                Ok(Arc::new(catalog))
            };
            let catalogs = [catalog("q")?, catalog("p")?];
            let widths = (catalogs[1]
                .layout(ExpertKey {
                    layer: 0,
                    expert: 0,
                })?
                .matrices())
            .iter()
            .filter_map(|m| match m.layout {
                rheon::quant_mlx::AffineLayout::Paletted { width, .. } => Some(width),
                _ => None,
            })
            .collect();
            let keys = (0..u16::try_from(experts)?).map(|expert| ExpertKey { layer: 0, expert });
            let load = |catalog: &Arc<ExpertCatalog<Experts>>| {
                let reader = SourceReader::new(Arc::clone(catalog), Arc::clone(&source));
                Resident::load(backend, &reader, keys.clone())
            };
            let stores = [load(&catalogs[0])?, load(&catalogs[1])?];
            Ok(Self {
                params,
                catalogs,
                stores,
                widths,
            })
        }
    }

    /// Picks: for each row, its experts.
    type Selection = Vec<Vec<u16>>;

    /// What one call took.
    #[derive(Default)]
    struct Took {
        /// GPU seconds over its command buffers.
        gpu: f64,
        /// Of those, its decode launches', when launches run apart.
        decode: f64,
        /// Seconds from encoding until the host saw it complete.
        end_to_end: f64,
        launches: Vec<&'static str>,
        out: Vec<u8>,
    }

    /// Commits `batch` on a timed `queue` and waits, `started` being when encoding began.
    fn finish(queue: &Queue, batch: rheon::metal::Batch, started: Instant) -> Result<Took> {
        let id = batch.id();
        queue.commit(batch).wait_host()?;
        let end_to_end = started.elapsed().as_secs_f64();
        let ran = queue.take_times(id);
        let mut took = Took {
            end_to_end,
            ..Took::default()
        };
        for ran in ran {
            let gpu = ran.gpu.map_or(0.0, |[start, end]| end - start);
            took.gpu += gpu;
            if ran
                .launches
                .iter()
                .any(|l| l.starts_with("decode") || *l == "list_picked")
            {
                took.decode += gpu;
            }
            took.launches.extend(ran.launches);
        }
        Ok(took)
    }

    /// Made-up rows.
    fn rows(backend: &Backend, rows: usize, seed: u64) -> Result<Buffer> {
        let mut draws = Draws::new(seed);
        let bytes: Vec<u8> = (0..rows * HIDDEN)
            .flat_map(|_| {
                half::bf16::from_f32(draws.below(2001) as f32 / 1000.0 - 1.0).to_le_bytes()
            })
            .collect();
        Ok(backend.upload(&TensorView::new(
            TensorDesc::new(DType::BF16, [rows, HIDDEN]),
            &bytes,
        )?)?)
    }

    /// The selection through `moe_experts`, its experts of kind `at` (plain, paletted).
    fn picked(
        backend: &Backend,
        queue: &Queue,
        layer: &Layer,
        at: usize,
        selection: &Selection,
        x: &Buffer,
    ) -> Result<Took> {
        let mut experts: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
        for (row, ids) in selection.iter().enumerate() {
            for &id in ids {
                experts.entry(id).or_default().push(row);
            }
        }
        let ids: Vec<u16> = experts.keys().copied().collect();
        let started = Instant::now();
        let leases = layer.stores[at].request(0, &ids, Priority::Demand)?;
        let leased: Vec<ExpertRows<Backend>> = (experts.values().zip(leases).enumerate())
            .map(|(position, (rows, lease))| ExpertRows {
                lease,
                picks: rows.iter().map(|&row| PickId { row, position }).collect(),
                weights: Vec::new(),
            })
            .collect();
        let total = leased.iter().map(|e| e.picks.len()).sum();
        let mut out = backend.alloc(&layer.params.rows(total))?;
        let mut batch = queue.batch();
        MoeExperts::<Swiglu, Affine>::moe_experts(
            backend,
            &mut batch,
            &layer.params,
            layer.catalogs[at].layer(0)?,
            &RecordArithmetic::from([STORED; 3]),
            x,
            leased,
            &mut out,
        )?;
        let mut took = finish(queue, batch, started)?;
        took.out = out.to_bytes();
        Ok(took)
    }

    /// The same through `moe_routed`, its route on the device, with every expert listed.
    fn routed(
        backend: &Backend,
        queue: &Queue,
        (layer, list): (&Layer, &Arc<List>),
        selection: &Selection,
        x: &Buffer,
    ) -> Result<Took> {
        let route: Vec<u8> = selection
            .iter()
            .flat_map(|ids| {
                let weights = ids.iter().map(|_| 1.0_f32 / TOP as f32);
                let ids: Vec<u8> = ids
                    .iter()
                    .flat_map(|&id| u32::from(id).to_le_bytes())
                    .collect();
                ids.into_iter().chain(weights.flat_map(f32::to_le_bytes))
            })
            .collect();
        let picks = backend.upload(&TensorView::new(
            TensorDesc::new(DType::U32, [route.len() / 4]),
            &route,
        )?)?;
        let router = RouterParams {
            dtype: DType::BF16,
            hidden: HIDDEN,
            experts: layer.catalogs[0].layer(0)?.count(),
            top: TOP,
            normalize: Normalize::Several,
            scale: 1.0,
            order: CombineOrder::ExpertId,
        };
        let started = Instant::now();
        let mut out = backend.alloc(&layer.params.rows(selection.len()))?;
        let mut batch = queue.batch();
        MoeRouted::<Swiglu, Affine>::moe_routed(
            backend,
            &mut batch,
            &layer.params,
            list,
            &RecordArithmetic::from([STORED; 3]),
            &router,
            &picks,
            x,
            &mut out,
        )?;
        let mut took = finish(queue, batch, started)?;
        took.out = out.to_bytes();
        Ok(took)
    }

    /// Bytes of scratch that decoding `experts` distinct experts' matrices takes, in slots of `slots`.
    fn scratch(slots: usize) -> usize {
        let groups = INNER * HIDDEN / 64;
        3 * slots * (2 * groups * 2).next_multiple_of(16)
    }

    fn number(args: &[String], name: &str, default: usize) -> Result<usize> {
        match args.iter().position(|a| a == name) {
            Some(at) => Ok(args.get(at + 1).ok_or(format!("{name} N"))?.parse()?),
            None => Ok(default),
        }
    }

    fn median(values: &[f64]) -> f64 {
        quantile(values, 0.5).unwrap_or(f64::NAN) * 1e6
    }

    /// One token's embedding and 64 tokens' from a table of `vocab` rows, plain and paletted.
    fn embedding(backend: &Backend, vocab: usize, pairs: usize, rounds: usize) -> Result<()> {
        let mut source = Source::default();
        source.add("table", [vocab, HIDDEN], pairs, &mut Draws::new(5))?;
        let format = Affine {
            default: Some(AffineParams::new(4, 64)?),
            overrides: BTreeMap::new(),
        };
        let tables = ["qtable", "ptable"].map(|name| -> Result<_> {
            let tensors = rheon::QuantFormat::matrix(&format, &source, name)?;
            Ok(rheon::base::Linear::<Affine>::matrix(backend, &tensors)?)
        });
        let [plain, paletted] = tables;
        let tables = [plain?, paletted?];
        let queue = backend.new_timed_queue()?;
        for count in [1, 64] {
            let mut draws = Draws::new(9);
            let ids: Vec<u8> = (0..count)
                .flat_map(|_| u32::try_from(draws.below(vocab)).unwrap_or(0).to_le_bytes())
                .collect();
            let tokens = backend.upload(&TensorView::new(
                TensorDesc::new(DType::U32, [count]),
                &ids,
            )?)?;
            let run = |at: usize| -> Result<Took> {
                let started = Instant::now();
                let mut out = backend.alloc(&TensorDesc::new(DType::BF16, [count, HIDDEN]))?;
                let mut batch = queue.batch();
                rheon::base::Embedding::<Affine>::embed(
                    backend,
                    &mut batch,
                    DType::BF16,
                    &tables[at],
                    &tokens,
                    &mut out,
                )?;
                let mut took = finish(&queue, batch, started)?;
                took.out = out.to_bytes();
                Ok(took)
            };
            for at in [0, 1, 0, 1] {
                run(at)?;
            }
            let (mut gpu, mut end_to_end, mut launches) =
                ([vec![], vec![]], [vec![], vec![]], [0, 0]);
            for round in 0..rounds {
                let order = if round % 2 == 0 { [0, 1] } else { [1, 0] };
                let mut outs: [Vec<u8>; 2] = Default::default();
                for at in order {
                    let took = run(at)?;
                    gpu[at].push(took.gpu);
                    end_to_end[at].push(took.end_to_end);
                    launches[at] = took.launches.len();
                    outs[at] = took.out;
                }
                if outs[0] != outs[1] {
                    return Err(format!("{count} tokens: paletted embeddings differ").into());
                }
            }
            let report = json!({
                "embedding_tokens": count,
                "vocab": vocab,
                "launches_plain": launches[0],
                "launches_paletted": launches[1],
                "gpu_us_plain": median(&gpu[0]),
                "gpu_us_paletted": median(&gpu[1]),
                "end_to_end_us_plain": median(&end_to_end[0]),
                "end_to_end_us_paletted": median(&end_to_end[1]),
                "rounds": rounds,
            });
            println!("{report}");
        }
        Ok(())
    }

    pub fn main() -> Result<()> {
        let args: Vec<String> = env::args().skip(1).collect();
        if args.first().map(String::as_str) == Some("embedding") {
            let backend = Backend::new()?;
            let _awake = backend.keep_awake()?;
            backend.keep_freed(1 << 30);
            let vocab = number(&args, "--vocab", 151_936)?;
            let pairs = number(&args, "--pairs", 6_000)?;
            return embedding(&backend, vocab, pairs, number(&args, "--rounds", 9)?);
        }
        let experts = number(&args, "--experts", 256)?;
        let pairs = number(&args, "--pairs", 12_000)?;
        let rounds = number(&args, "--rounds", 9)?;
        let long = number(&args, "--long", 2048)?;
        let backend = Backend::new()?;
        // At its working clock, and with 1 GiB of freed memory kept for reuse, as the Qwen4 preset keeps them.
        let _awake = backend.keep_awake()?;
        backend.keep_freed(1 << 30);
        let apart = backend.clone().with_launches_apart(true);
        let layer = Layer::new(&backend, experts, pairs)?;
        eprintln!("experts held; palettes of {:?} bits", layer.widths);
        let mut draws = Draws::new(11);
        let distinct = |draws: &mut Draws, n: usize| {
            let mut all: Vec<u16> = (0..u16::try_from(experts).unwrap_or(u16::MAX)).collect();
            draws.shuffle(&mut all);
            all.truncate(n);
            all
        };
        let one = distinct(&mut draws, TOP);
        let mut two = vec![one.clone(), one[..TOP / 2].to_vec()];
        two[1].extend(
            distinct(&mut draws, experts)
                .into_iter()
                .filter(|id| !one.contains(id))
                .take(TOP / 2),
        );
        let prompt = |draws: &mut Draws, rows: usize| -> Selection {
            (0..rows).map(|_| distinct(draws, TOP)).collect()
        };
        let selections: Vec<(&str, Selection)> = vec![
            ("one row", vec![one.clone()]),
            ("two rows sharing 4 experts", two),
            ("4 rows", prompt(&mut draws, 4)),
            ("16 rows", prompt(&mut draws, 16)),
            ("prompt of 64", prompt(&mut draws, 64)),
            ("long prompt", prompt(&mut draws, long)),
        ];
        let lists: Vec<Arc<List>> = (0..2)
            .map(|at| -> Result<_> {
                let records = layer.catalogs[at].layer(0)?;
                let held = layer.stores[at].stay(0)?;
                let list = MoeRouted::<Swiglu, Affine>::list(
                    &backend,
                    &layer.params,
                    records,
                    records.count(),
                    held,
                    None,
                )?;
                Ok(Arc::new(list))
            })
            .collect::<Result<_>>()?;
        for (name, selection) in &selections {
            let x = rows(&backend, selection.len(), 3)?;
            let mut counts: BTreeMap<u16, usize> = BTreeMap::new();
            for id in selection.iter().flatten() {
                *counts.entry(*id).or_default() += 1;
            }
            let picks = selection.len() * TOP;
            for path in ["picked", "routed"] {
                let run = |backend: &Backend, queue: &Queue, at: usize| -> Result<Took> {
                    match path {
                        "picked" => picked(backend, queue, &layer, at, selection, &x),
                        _ => routed(backend, queue, (&layer, &lists[at]), selection, &x),
                    }
                };
                let (queue, queue_apart) = (backend.new_timed_queue()?, apart.new_timed_queue()?);
                // Warm: kernels compiled, memory touched.
                for at in 0..2 {
                    run(&backend, &queue, at)?;
                    run(&apart, &queue_apart, at)?;
                }
                let (mut gpu, mut end_to_end, mut product, mut decode) =
                    ([vec![], vec![]], [vec![], vec![]], [vec![], vec![]], vec![]);
                let mut launches = [0, 0];
                for round in 0..rounds {
                    let order = if round % 2 == 0 { [0, 1] } else { [1, 0] };
                    let mut outs: [Vec<u8>; 2] = Default::default();
                    for at in order {
                        let took = run(&backend, &queue, at)?;
                        gpu[at].push(took.gpu);
                        end_to_end[at].push(took.end_to_end);
                        outs[at] = took.out;
                        let split = run(&apart, &queue_apart, at)?;
                        product[at].push(split.gpu - split.decode);
                        if at == 1 {
                            decode.push(split.decode);
                        }
                        launches[at] = split.launches.len();
                    }
                    if outs[0] != outs[1] {
                        return Err(format!("{name}, {path}: paletted outputs differ").into());
                    }
                }
                let slots = if path == "routed" {
                    picks.min(experts)
                } else {
                    counts.len()
                };
                let report = json!({
                    "selection": name,
                    "path": path,
                    "rows": selection.len(),
                    "picks": picks,
                    "distinct_experts": counts.len(),
                    "launches_plain": launches[0],
                    "launches_paletted": launches[1],
                    "scratch_mib": scratch(slots) as f64 / f64::from(1 << 20),
                    "gpu_us_plain": median(&gpu[0]),
                    "gpu_us_paletted": median(&gpu[1]),
                    "product_us_plain_apart": median(&product[0]),
                    "product_us_decoded_beforehand_apart": median(&product[1]),
                    "decode_us_apart": median(&decode),
                    "end_to_end_us_plain": median(&end_to_end[0]),
                    "end_to_end_us_paletted": median(&end_to_end[1]),
                    "rounds": rounds,
                });
                println!("{report}");
            }
        }
        Ok(())
    }
}
