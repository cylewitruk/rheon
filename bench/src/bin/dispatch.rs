//! What plain products cost to dispatch on Metal, for comparing builds: made-up plain experts of Qwen4's shapes (2048 wide, 512 inside,
//! 4 bits in groups of 64, `bf16`), a quantized matrix of `[4096, 2048]` and an embedding table of `[32768, 2048]`, with stored weights.
//!
//! `dispatch [--rounds 25]`
//!
//! Cases: experts through `moe_experts` and `moe_routed` for one row, two rows and 64 rows of 8 picks; the matrix's product for one row
//! and for 9; one token's embedding. Prints a line of JSON for each: the medians of the encoding's CPU time (the call that records it)
//! and of the GPU's, in µs, and a hash of the outputs, which builds that compute the same give alike. On macOS.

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
        ExpertStore as _, PickId, Priority, QuantFormat as _, Queue as _, RecordArithmetic, Set,
        TensorDesc, TensorSource, TensorView, WeightArithmetic,
        base::{Embedding, Linear},
        experts_store::{Resident, SourceReader},
        ffn::{SwigluArithmetic, SwigluParams},
        metal::{Backend, Batch, Buffer, Queue},
        moe::{ExpertRows, MoeExperts, MoeRouted, Normalize, Own, RouterParams, Swiglu},
        quant_mlx::{Affine, AffineParams},
    };
    use rheon_bench::stats::{Draws, quantile};
    use serde_json::json;

    type Result<T> = std::result::Result<T, Box<dyn Error>>;
    type Experts = Set<Swiglu, Affine, Own>;
    type List = <Backend as MoeRouted<Swiglu, Affine>>::List;
    /// A case's name, and what runs it once.
    type Case<'a> = (String, Box<dyn Fn() -> Result<Took> + 'a>);

    const STORED: WeightArithmetic = WeightArithmetic::Stored;
    const HIDDEN: usize = 2048;
    const INNER: usize = 512;
    const TOP: usize = 8;
    const EXPERTS: usize = 256;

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
        /// A made-up matrix `name` of `[rows, cols]`, 4 bits in groups of 64, `bf16` scales.
        fn add(&mut self, name: &str, [rows, cols]: [usize; 2], draws: &mut Draws) {
            let words: Vec<u8> = (0..rows * cols / 8)
                .flat_map(|_| (draws.next() as u32).to_le_bytes())
                .collect();
            let groups = rows * cols / 64;
            let values = |draws: &mut Draws, base: u16| -> Vec<u8> {
                let at = |draws: &mut Draws| u16::try_from(draws.below(128)).unwrap_or(0);
                (0..groups)
                    .flat_map(|_| (base + at(draws)).to_le_bytes())
                    .collect()
            };
            let (scales, biases) = (values(draws, 0x3B80), values(draws, 0xBCF0));
            let groups = TensorDesc::new(DType::BF16, [rows, cols / 64]);
            for (part, desc, bytes) in [
                (
                    "weight",
                    TensorDesc::new(DType::U32, [rows, cols / 8]),
                    words,
                ),
                ("scales", groups.clone(), scales),
                ("biases", groups, biases),
            ] {
                self.0.insert(format!("{name}.{part}"), (desc, bytes));
            }
        }
    }

    /// One case's times: encoding, then GPU, in seconds; and the outputs.
    struct Took {
        encode: f64,
        gpu: f64,
        out: Vec<u8>,
    }

    /// Records with `encode` into `out` on a timed `queue`, commits and waits.
    fn timed(
        queue: &Queue,
        mut out: Buffer,
        encode: impl FnOnce(&mut Batch, &mut Buffer) -> rheon::Result<()>,
    ) -> Result<Took> {
        let mut batch = queue.batch();
        let id = batch.id();
        let started = Instant::now();
        encode(&mut batch, &mut out)?;
        let encode = started.elapsed().as_secs_f64();
        queue.commit(batch).wait_host()?;
        let gpu = (queue.take_times(id).into_iter())
            .map(|ran| ran.gpu.map_or(0.0, |[start, end]| end - start))
            .sum();
        Ok(Took {
            encode,
            gpu,
            out: out.to_bytes(),
        })
    }

    fn rows(backend: &Backend, rows: usize, width: usize, seed: u64) -> Result<Buffer> {
        let mut draws = Draws::new(seed);
        let bytes: Vec<u8> = (0..rows * width)
            .flat_map(|_| {
                half::bf16::from_f32(draws.below(2001) as f32 / 1000.0 - 1.0).to_le_bytes()
            })
            .collect();
        Ok(backend.upload(&TensorView::new(
            TensorDesc::new(DType::BF16, [rows, width]),
            &bytes,
        )?)?)
    }

    /// FNV-1a of `bytes`.
    fn hash(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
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

    #[expect(clippy::too_many_lines, reason = "one run of every case")]
    pub fn main() -> Result<()> {
        let args: Vec<String> = env::args().skip(1).collect();
        let rounds = number(&args, "--rounds", 25)?;
        let backend = Backend::new()?;
        let _awake = backend.keep_awake()?;
        backend.keep_freed(1 << 30);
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
        for expert in 0..EXPERTS {
            for (name, shape) in matrices {
                source.add(&format!("e{expert}.{name}"), shape, &mut draws);
            }
        }
        source.add("linear", [4096, HIDDEN], &mut draws);
        source.add("embedding", [32_768, HIDDEN], &mut draws);
        let format = Affine {
            default: Some(AffineParams::new(4, 64)?),
            overrides: BTreeMap::new(),
        };
        let source = Arc::new(source);
        let names: Vec<Vec<String>> = (0..EXPERTS)
            .map(|e| matrices.iter().map(|(m, _)| format!("e{e}.{m}")).collect())
            .collect();
        let mut catalog = ExpertCatalog::<Experts>::default();
        catalog.add(&format, &*source, 0, params, &names)?;
        let catalog = Arc::new(catalog);
        let reader = SourceReader::new(Arc::clone(&catalog), Arc::clone(&source));
        let keys = (0..u16::try_from(EXPERTS)?).map(|expert| ExpertKey { layer: 0, expert });
        let store = Resident::load(&backend, &reader, keys)?;
        let records = catalog.layer(0)?;
        let list: Arc<List> = Arc::new(MoeRouted::<Swiglu, Affine>::list(
            &backend,
            &params,
            records,
            records.count(),
            store.stay(0)?,
            None,
        )?);
        let linear = Linear::<Affine>::matrix(&backend, &format.matrix(&*source, "linear")?)?;
        let embedding = Linear::<Affine>::matrix(&backend, &format.matrix(&*source, "embedding")?)?;
        let mut draws = Draws::new(11);
        let mut distinct = |n: usize| {
            let mut all: Vec<u16> = (0..u16::try_from(EXPERTS).unwrap_or(0)).collect();
            draws.shuffle(&mut all);
            all.truncate(n);
            all
        };
        let one = distinct(TOP);
        let mut two = vec![one.clone(), one[..TOP / 2].to_vec()];
        two[1].extend(
            distinct(EXPERTS)
                .into_iter()
                .filter(|id| !one.contains(id))
                .take(TOP / 2),
        );
        let prompt: Vec<Vec<u16>> = (0..64).map(|_| distinct(TOP)).collect();
        let selections = [
            ("one row", vec![one]),
            ("two rows", two),
            ("64 rows", prompt),
        ];
        let queue = backend.new_timed_queue()?;
        let arithmetic = RecordArithmetic::from([STORED; 3]);
        let mut cases: Vec<Case<'_>> = Vec::new();
        for (name, selection) in &selections {
            let x = rows(&backend, selection.len(), HIDDEN, 3)?;
            let mut experts: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
            for (row, ids) in selection.iter().enumerate() {
                for &id in ids {
                    experts.entry(id).or_default().push(row);
                }
            }
            let total = selection.len() * TOP;
            let (x_, store_, queue_, arithmetic_) = (x, &store, &queue, &arithmetic);
            let x = Arc::new(x_);
            let picked_x = Arc::clone(&x);
            let backend_ = &backend;
            cases.push((
                format!("{name}, picked"),
                Box::new(move || {
                    let ids: Vec<u16> = experts.keys().copied().collect();
                    let leases = store_.request(0, &ids, Priority::Demand)?;
                    let leased: Vec<ExpertRows<Backend>> = (experts.values().zip(leases))
                        .enumerate()
                        .map(|(position, (rows, lease))| ExpertRows {
                            lease,
                            picks: rows.iter().map(|&row| PickId { row, position }).collect(),
                            weights: Vec::new(),
                        })
                        .collect();
                    let out = backend_.alloc(&params.rows(total))?;
                    timed(queue_, out, |batch, out| {
                        MoeExperts::<Swiglu, Affine>::moe_experts(
                            backend_,
                            batch,
                            &params,
                            records,
                            arithmetic_,
                            &picked_x,
                            leased,
                            out,
                        )
                    })
                }),
            ));
            let route: Vec<u8> = selection
                .iter()
                .flat_map(|ids| {
                    let ids_: Vec<u8> = ids
                        .iter()
                        .flat_map(|&id| u32::from(id).to_le_bytes())
                        .collect();
                    let weights = ids.iter().flat_map(|_| (1.0_f32 / 8.0).to_le_bytes());
                    ids_.into_iter().chain(weights)
                })
                .collect();
            let picks = backend.upload(&TensorView::new(
                TensorDesc::new(DType::U32, [route.len() / 4]),
                &route,
            )?)?;
            let router = RouterParams {
                dtype: DType::BF16,
                hidden: HIDDEN,
                experts: EXPERTS,
                top: TOP,
                normalize: Normalize::Several,
                scale: 1.0,
                order: CombineOrder::ExpertId,
            };
            let (list_, rows_) = (&list, selection.len());
            cases.push((
                format!("{name}, routed"),
                Box::new(move || {
                    let out = backend_.alloc(&params.rows(rows_))?;
                    timed(queue_, out, |batch, out| {
                        MoeRouted::<Swiglu, Affine>::moe_routed(
                            backend_,
                            batch,
                            &params,
                            list_,
                            arithmetic_,
                            &router,
                            &picks,
                            &x,
                            out,
                        )
                    })
                }),
            ));
        }
        for count in [1, 9] {
            let x = rows(&backend, count, HIDDEN, 5)?;
            let (backend_, queue_, linear_) = (&backend, &queue, &linear);
            cases.push((
                format!("linear, {count} rows"),
                Box::new(move || {
                    let out = backend_.alloc(&TensorDesc::new(DType::BF16, [count, 4096]))?;
                    timed(queue_, out, |batch, out| {
                        Linear::<Affine>::matmul(
                            backend_,
                            batch,
                            DType::BF16,
                            STORED,
                            linear_,
                            &x,
                            out,
                        )
                    })
                }),
            ));
        }
        let tokens = backend.upload(&TensorView::new(
            TensorDesc::new(DType::U32, [1]),
            &77_u32.to_le_bytes(),
        )?)?;
        let (backend_, queue_, embedding_) = (&backend, &queue, &embedding);
        cases.push((
            "embedding, 1 token".into(),
            Box::new(move || {
                let out = backend_.alloc(&TensorDesc::new(DType::BF16, [1, HIDDEN]))?;
                timed(queue_, out, |batch, out| {
                    Embedding::<Affine>::embed(
                        backend_,
                        batch,
                        DType::BF16,
                        embedding_,
                        &tokens,
                        out,
                    )
                })
            }),
        ));
        for (name, run) in &cases {
            // Warm: kernels compiled, memory touched.
            run()?;
            run()?;
            let (mut encode, mut gpu, mut out) = (Vec::new(), Vec::new(), 0);
            for _ in 0..rounds {
                let took = run()?;
                encode.push(took.encode);
                gpu.push(took.gpu);
                out = hash(&took.out);
            }
            let report = json!({
                "case": name,
                "encode_us": median(&encode),
                "gpu_us": median(&gpu),
                "outputs": format!("{out:016x}"),
                "rounds": rounds,
            });
            println!("{report}");
        }
        Ok(())
    }
}
