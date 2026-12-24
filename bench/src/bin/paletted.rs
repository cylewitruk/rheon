//! A paletted GLM-5 copy's experts against the same experts plain, through Metal's production dispatch. Each paletted matrix's plain
//! scales and biases are rebuilt from its palette in memory, so they are the bytes the copy was made from; other tensors are read as
//! they are ([design](../../../docs/design/experts.md#palettes)).
//!
//! `paletted sweep --model DIR [--batch EXPERTS]`
//!
//! Every expert the folder holds: each matrix alone, as `moe_experts` launches it, and the whole expert, on fixed rows of one and two.
//! Prints what it compared, and the first byte that differs, if one does; fails if one does, or if nothing was compared.
//!
//! `paletted timing --model DIR --recording FILE... [--selections N] [--rounds N]`
//!
//! Each store recording's decoded steps, whole, from where decoding starts until they hold at least `N` selections: a selection is a
//! request for a layer's experts whose last attempt succeeded. Each expert is mapped onto one the folder holds in its layer, and each
//! selection run as the engine runs it (`moe_experts`, fused), plain and paletted alternating: GPU and encoding times, per selection
//! and per step, split by whether an expert serves both rows of a step. Fails if outputs differ, or if nothing was compared. On macOS.
//!
//! `paletted steps --recording FILE... [--selections N]`
//!
//! What `timing` would run of each recording, without a model: its steps and selections, split as `timing` splits them.

#[cfg(not(target_os = "macos"))]
use std::process;
use std::{num::NonZeroUsize, path::PathBuf};

use clap::{Args, Parser};

/// Compare plain and paletted GLM-5 experts on Metal.
#[derive(Parser)]
#[command(name = env!("CARGO_BIN_NAME"), version, propagate_version = true)]
enum Command {
    /// Check every expert in the checkpoint.
    Sweep {
        /// Checkpoint folder.
        #[arg(long, value_name = "DIR")]
        model: PathBuf,
        /// Experts per batch.
        #[arg(long, default_value = "8")]
        batch: NonZeroUsize,
    },
    /// Compare dispatch timings for the recorded selections.
    Timing {
        /// Checkpoint folder.
        #[arg(long, value_name = "DIR")]
        model: PathBuf,
        /// Alternating timing rounds per recording.
        #[arg(long, default_value = "9")]
        rounds: NonZeroUsize,
        /// Recorded inputs to replay.
        #[command(flatten)]
        inputs: Recordings,
    },
    /// Summarize recorded steps without opening a model.
    Steps(Recordings),
}

/// Recordings in command-line order and how much of each to read.
#[derive(Args)]
struct Recordings {
    /// Store recording. Repeat for multiple files.
    #[arg(long = "recording", required = true, value_name = "FILE")]
    files: Vec<PathBuf>,
    /// Minimum selections to include, keeping steps whole.
    #[arg(long, default_value_t = 300)]
    selections: usize,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let command = Command::parse();
    #[cfg(target_os = "macos")]
    return macos::run(command);
    #[cfg(not(target_os = "macos"))]
    {
        drop(command);
        eprintln!("Metal runs on macOS");
        process::exit(2);
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use std::{
        borrow::Cow,
        collections::{BTreeMap, BTreeSet, HashMap, HashSet},
        error::Error,
        fs::{self, File},
        io::BufReader,
        path::Path,
        sync::Arc,
        time::Instant,
    };

    use super::{Command, Recordings};
    use bench_experts::{
        Timed,
        reads::{Boundary, requests},
    };
    use rheon::{
        Backend as _, Batch as _, Completion as _, DType, ExpertCatalog, ExpertKey,
        ExpertStore as _, Layout as _, PickId, Priority, QuantFormat as _, Queue as _,
        RecordArithmetic, TensorDesc, TensorSource, TensorView, WeightArithmetic,
        experts_ssd::contiguous,
        experts_store::{
            Resident, SourceReader,
            recording::{self, Call},
        },
        layers::{
            ffn::SwigluParams,
            moe::{ExpertRows, MoeExperts, Swiglu},
        },
        metal::{Backend, Buffer, Queue},
        quant_mlx::{Affine, palette},
        safetensors::{Checkpoint, Mmap},
    };
    use rheon_arch_glm5::{Config, GlmExperts, expert_names, family};
    use rheon_bench::{protocol::Device, stats};
    use serde_json::{Value, json};

    /// A palette comparison failed.
    #[derive(Debug, thiserror::Error)]
    enum PaletteError {
        /// Manifest names a missing expert.
        #[error("the manifest lists expert {1} of layer {0}, which the model hasn't")]
        Absent(u16, u16),
        /// Missing expert layer.
        #[error("no held experts in layer {0}")]
        Layer(u16),
        /// The device returned no time.
        #[error("the GPU's times: {0:?}")]
        Timing(Device),
        /// Mismatched matrix products.
        #[error("{0} products differ")]
        Products(usize),
        /// No comparison ran.
        #[error("nothing was compared")]
        Empty,
        /// No matrix used the selected encoding.
        #[error("no matrix compared has a palette")]
        Palette,
        /// Expert and use counts differ.
        #[error("layer {0}: {1} experts but {2} counts of their rows")]
        Counts(u16, usize, usize),
        /// Expert count exceeds row count.
        #[error("layer {0}: expert {1} used by {2} of {3} rows")]
        Usage(u16, u16, usize, usize),
        /// Mismatched selection outputs.
        #[error("{0} selections' outputs differ")]
        Selections(usize),
        /// Invalid decoded request.
        #[error("the request at {0} s: {1}")]
        Request(f64, #[source] Box<dyn Error>),
    }

    /// Every recording that failed in a multi-file timing command.
    #[derive(Debug)]
    struct Failures(Vec<(std::path::PathBuf, Box<dyn Error>)>);

    impl std::fmt::Display for Failures {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            for (i, (path, error)) in self.0.iter().enumerate() {
                if i > 0 {
                    f.write_str("; ")?;
                }
                write!(f, "{}: {error}", path.display())?;
            }
            Ok(())
        }
    }
    impl Error for Failures {
        fn source(&self) -> Option<&(dyn Error + 'static)> {
            self.0.first().map(|(_, error)| error.as_ref())
        }
    }

    type Result<T> = std::result::Result<T, Box<dyn Error>>;

    const FUSED: WeightArithmetic = WeightArithmetic::Fused;

    /// Seconds of untimed work after a layer's experts are read.
    const WARM: f64 = 0.3;

    /// The most rows of a decoded step: a token and its check.
    const DECODED: usize = 2;

    /// Open only the resources required by this operation.
    pub fn run(command: Command) -> Result<()> {
        match command {
            Command::Sweep { model, batch } => sweep(&open(&model)?, batch.get()),
            Command::Steps(inputs) => summarize(&inputs),
            Command::Timing {
                model,
                inputs,
                rounds,
            } => {
                let copy = open(&model)?;
                let mut failed = Vec::new();
                for recording in inputs.files {
                    if let Err(error) = timing(&copy, &recording, inputs.selections, rounds.get()) {
                        failed.push((recording, error));
                    }
                }
                if failed.is_empty() {
                    Ok(())
                } else {
                    Err(Failures(failed).into())
                }
            }
        }
    }

    /// Map the model used by the sweep and timing modes.
    fn open(model: &Path) -> Result<Copy<Checkpoint<Mmap>>> {
        // SAFETY: nothing changes the model's files while this runs.
        let checkpoint = Arc::new(unsafe { Checkpoint::map(model) }?);
        Copy::open(model, checkpoint)
    }

    /// Print the steps that a timing run would use.
    fn summarize(inputs: &Recordings) -> Result<()> {
        for recording in &inputs.files {
            let Steps {
                steps,
                last_complete,
            } = steps(recording, inputs.selections)?;
            let all: Vec<&Selection> = steps.iter().flatten().collect();
            let split =
                |filter: &dyn Fn(&Selection) -> bool| all.iter().filter(|s| filter(s)).count();
            let report = json!({
                "recording": recording.display().to_string(),
                "steps": steps.len(),
                "last_step_complete": last_complete,
                "selections": all.len(),
                "one_row": split(&|s| s.rows == 1),
                "two_rows_reused": split(&|s| s.rows == DECODED && s.reuses()),
                "two_rows_apart": split(&|s| s.rows == DECODED && !s.reuses()),
            });
            println!("{report}");
        }
        Ok(())
    }

    /// The checkpoint's experts.
    type Experts = family::Experts<Affine>;

    /// A folder's experts: those it holds, by layer, in a catalog of their own.
    struct Copy<T> {
        backend: Backend,
        format: Affine,
        checkpoint: Arc<T>,
        catalog: Arc<ExpertCatalog<Experts>>,
        /// Each layer's held experts' ids, by their place in the catalog, and their matrices' names.
        held: BTreeMap<u16, (Vec<u16>, Vec<Vec<String>>)>,
        params: BTreeMap<u16, SwigluParams>,
    }

    /// A layer's experts as they are stored, and plain.
    struct Layer<T> {
        layer: u16,
        stored: SourceReader<Experts, Arc<T>>,
        plain: SourceReader<Experts, Rebuilt<T>>,
        /// The plain experts' catalog, whose places are those of the copy's.
        plain_catalog: Arc<ExpertCatalog<Experts>>,
    }

    /// Tensors with each paletted matrix's scales and biases rebuilt from its palette, byte for byte, in place of its palette and
    /// indices; others as a checkpoint holds them.
    struct Rebuilt<T> {
        checkpoint: Arc<T>,
        groups: HashMap<String, (TensorDesc, Vec<u8>)>,
        /// The matrices whose palettes are rebuilt.
        rebuilt: HashSet<String>,
    }

    impl<T: TensorSource> TensorSource for Rebuilt<T> {
        fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
            if let Some((desc, bytes)) = self.groups.get(name) {
                return TensorView::new(desc.clone(), bytes).ok();
            }
            let hidden = name.rsplit_once('.').is_some_and(|(matrix, part)| {
                matches!(part, "palette" | "indices") && self.rebuilt.contains(matrix)
            });
            if hidden {
                return None;
            }
            self.checkpoint.tensor(name)
        }

        fn stored<'n>(&self, name: &'n str) -> Cow<'n, str> {
            self.checkpoint.stored(name)
        }
    }

    impl<T: TensorSource + Send + Sync + 'static> Copy<T> {
        fn open(dir: &Path, checkpoint: Arc<T>) -> Result<Self> {
            let document = fs::read_to_string(dir.join("config.json"))?;
            let config: Config = serde_json::from_str(&document)?;
            let whole: Value = serde_json::from_str(&document)?;
            let format: Affine = serde_json::from_value(whole["quantization"].clone())?;
            // The experts it holds are those its manifest lists: each must be there, whole.
            let mut listed: BTreeSet<[u16; 2]> =
                contiguous::manifest(dir)?.experts.into_iter().collect();
            let (mut catalog, mut held, mut params) =
                (ExpertCatalog::default(), BTreeMap::new(), BTreeMap::new());
            for layer in expert_names::<Experts>(&config)? {
                let mut names = Vec::new();
                let mut ids = Vec::new();
                for (id, matrices) in (0..).zip(&layer.experts) {
                    if listed.remove(&[layer.layer, id]) {
                        names.push(matrices.clone());
                        ids.push(id);
                    }
                }
                if names.is_empty() {
                    continue;
                }
                let p = <Experts as GlmExperts>::params(&config, usize::from(layer.layer))?;
                catalog.add(&format, &*checkpoint, layer.layer, p, &names)?;
                held.insert(layer.layer, (ids, names));
                params.insert(layer.layer, p);
            }
            if let Some([layer, expert]) = listed.first() {
                return Err(PaletteError::Absent(*layer, *expert).into());
            }
            Ok(Self {
                backend: Backend::new()?,
                format,
                checkpoint,
                catalog: Arc::new(catalog),
                held,
                params,
            })
        }

        /// Layer `layer`'s held experts, as they are stored and plain: each matrix with a palette has its scales and biases rebuilt;
        /// others, such as unquantized ones, are as they are.
        fn layer(&self, layer: u16) -> Result<Layer<T>> {
            let (_, names) = self.held.get(&layer).ok_or(PaletteError::Layer(layer))?;
            let (mut groups, mut rebuilt) = (HashMap::new(), HashSet::new());
            for name in names.iter().flatten() {
                let Some(decoded) = self
                    .format
                    .matrix(&*self.checkpoint, name, None)?
                    .decoded()?
                else {
                    continue;
                };
                let [scales, biases] = decoded.groups()?;
                for (part, view) in [("scales", scales), ("biases", biases)] {
                    let tensor = (view.desc().clone(), view.bytes().to_vec());
                    groups.insert(format!("{name}.{part}"), tensor);
                }
                rebuilt.insert(name.clone());
            }
            let source = Rebuilt {
                checkpoint: Arc::clone(&self.checkpoint),
                groups,
                rebuilt,
            };
            let mut plain = ExpertCatalog::default();
            plain.add(&self.format, &source, layer, self.params[&layer], names)?;
            let plain = Arc::new(plain);
            Ok(Layer {
                layer,
                stored: SourceReader::new(Arc::clone(&self.catalog), Arc::clone(&self.checkpoint)),
                plain: SourceReader::new(Arc::clone(&plain), source),
                plain_catalog: plain,
            })
        }

        /// Experts `experts` of a layer, by their places, loaded as they are and plain.
        fn load(
            &self,
            layer: &Layer<T>,
            experts: &[u16],
        ) -> Result<(Resident<Backend>, Resident<Backend>)> {
            let keys = experts.iter().map(|&expert| ExpertKey {
                layer: layer.layer,
                expert,
            });
            let stored = Resident::load(&self.backend, &layer.stored, keys.clone())?;
            let plain = Resident::load(&self.backend, &layer.plain, keys)?;
            Ok((stored, plain))
        }

        /// Made-up rows of `width` values of `dtype`, the same for a `seed`.
        fn rows(&self, dtype: DType, rows: usize, width: usize, seed: usize) -> Result<Buffer> {
            let values: Vec<f32> = (0..rows * width)
                .map(|i| ((i * 7919 + seed * 104_729) % 2003) as f32 / 1001.0 - 1.0)
                .collect();
            let bytes: Vec<u8> = match dtype {
                DType::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                _ => values
                    .iter()
                    .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                    .collect(),
            };
            Ok(self.backend.upload(&TensorView::new(
                TensorDesc::new(dtype, [rows, width]),
                &bytes,
            )?)?)
        }
    }

    /// Experts by their places, each with the rows it serves.
    type Served = Vec<(u16, Vec<usize>)>;

    /// Each held expert's rows, as `ExpertRows`, leased from `store`.
    fn leased(
        store: &Resident<Backend>,
        layer: u16,
        experts: &[(u16, Vec<usize>)],
    ) -> Result<Vec<ExpertRows<Backend>>> {
        let ids: Vec<u16> = experts.iter().map(|(id, _)| *id).collect();
        let leases = store.request(layer, &ids, Priority::Demand)?;
        Ok((experts.iter().zip(leases).enumerate())
            .map(|(position, ((_, rows), lease))| ExpertRows {
                lease,
                picks: rows.iter().map(|&row| PickId { row, position }).collect(),
                weights: Vec::new(),
            })
            .collect())
    }

    /// Commits `batch` on `queue`, a timed one, and waits: the GPU's seconds, added up over the batch's pieces.
    fn ran(queue: &Queue, batch: rheon::metal::Batch) -> Result<f64> {
        let id = batch.id();
        queue.commit(batch).wait_host()?;
        match <Backend as Timed>::ran(queue, id) {
            Device::Timed { sum_ns, .. } => Ok(sum_ns as f64 * 1e-9),
            other => Err(PaletteError::Timing(other).into()),
        }
    }

    /// Runs `experts` of `layer` on `x` through `moe_experts`, fused, as the engine does: the GPU's seconds, the encoding's, and the
    /// outputs.
    fn experts<T>(
        copy: &Copy<T>,
        queue: &Queue,
        (layer, plain): (&Layer<T>, bool),
        store: &Resident<Backend>,
        experts: &[(u16, Vec<usize>)],
        x: &Buffer,
    ) -> Result<(f64, f64, Buffer)> {
        let p = copy.params[&layer.layer];
        let total = experts.iter().map(|(_, rows)| rows.len()).sum();
        let mut out = copy.backend.alloc(&p.rows(total))?;
        let mut batch = queue.batch();
        let leased = leased(store, layer.layer, experts)?;
        let arithmetic = RecordArithmetic::from([FUSED; 3]);
        let catalog = if plain {
            &layer.plain_catalog
        } else {
            &copy.catalog
        };
        let records = catalog.layer(layer.layer)?;
        let start = Instant::now();
        MoeExperts::<Swiglu, Affine>::moe_experts(
            &copy.backend,
            &mut batch,
            &p,
            records,
            &arithmetic,
            x,
            leased,
            &mut out,
        )?;
        let encoded = start.elapsed().as_secs_f64();
        Ok((ran(queue, batch)?, encoded, out))
    }

    fn sweep<T: TensorSource + Send + Sync + 'static>(copy: &Copy<T>, batch: usize) -> Result<()> {
        let backend = &copy.backend;
        let queue = backend.timed_queue()?;
        let started = Instant::now();
        let (mut experts_seen, mut products, mut wholes, mut bytes, mut mismatches) =
            (0, 0, 0, 0_u64, 0);
        // Of the experts' matrices compared, those stored with a palette.
        let (mut matrices, mut paletted) = (0, 0);
        let mut first: Option<Value> = None;
        for (&layer, (ids, _)) in &copy.held {
            let p = copy.params[&layer];
            let held = copy.layer(layer)?;
            let places: Vec<u16> = (0..u16::try_from(ids.len())?).collect();
            for chunk in places.chunks(batch) {
                let (stored, plain) = copy.load(&held, chunk)?;
                experts_seen += chunk.len();
                let [all, with] = counted(&copy.catalog, layer, chunk.iter().copied())?;
                matrices += all;
                paletted += with;
                for rows in [1, DECODED] {
                    let picks: Served = chunk.iter().map(|&e| (e, (0..rows).collect())).collect();
                    let total = chunk.len() * rows;
                    let mut compare = |what: String, got: &[u8], want: &[u8]| {
                        bytes += want.len() as u64;
                        let differs = got.iter().zip(want).position(|(g, w)| g != w);
                        if let Some(at) = differs.or((got.len() != want.len()).then_some(0)) {
                            mismatches += 1;
                            // The pick's expert, from the row the byte is in.
                            let row = at / (want.len() / total).max(1);
                            let expert = chunk[(row / rows).min(chunk.len() - 1)];
                            let expert = ids[usize::from(expert)];
                            first.get_or_insert(
                                json!({"layer": layer, "expert": expert, "what": what, "byte": at}),
                            );
                        }
                    };
                    for (matrix, inputs, outputs) in [
                        (0, p.hidden, p.intermediate),
                        (1, p.hidden, p.intermediate),
                        (2, p.intermediate, p.hidden),
                    ] {
                        let x = copy.rows(p.dtype, total, inputs, matrix * 10 + rows)?;
                        let product = |store: &Resident<Backend>, plain: bool| -> Result<Vec<u8>> {
                            let mut out =
                                backend.alloc(&TensorDesc::new(p.dtype, [total, outputs]))?;
                            let mut batch = queue.batch();
                            let experts = leased(store, layer, &picks)?;
                            let catalog = if plain {
                                &held.plain_catalog
                            } else {
                                &copy.catalog
                            };
                            let records = catalog.layer(layer)?;
                            backend.experts_matrix_product(
                                &mut batch, p.dtype, FUSED, records, experts, matrix, &x, &mut out,
                            )?;
                            ran(&queue, batch)?;
                            Ok(out.to_bytes())
                        };
                        let (want, got) = (product(&plain, true)?, product(&stored, false)?);
                        products += chunk.len();
                        compare(format!("matrix {matrix}, {rows} rows"), &got, &want);
                    }
                    // The whole expert: gate, up, activation and down.
                    let x = copy.rows(p.dtype, rows, p.hidden, 100 + rows)?;
                    let (_, _, want) = experts(copy, &queue, (&held, true), &plain, &picks, &x)?;
                    let (_, _, got) = experts(copy, &queue, (&held, false), &stored, &picks, &x)?;
                    wholes += chunk.len();
                    compare(
                        format!("whole expert, {rows} rows"),
                        &got.to_bytes(),
                        &want.to_bytes(),
                    );
                }
            }
            eprintln!(
                "layer {layer}: {experts_seen} experts so far, {mismatches} mismatches, {:.0} s",
                started.elapsed().as_secs_f64()
            );
        }
        let report = json!({
            "experts": experts_seen,
            "matrices": matrices,
            "paletted_matrices": paletted,
            "matrix_products": products,
            "expert_products": wholes,
            "bytes_compared": bytes,
            "mismatches": mismatches,
            "first_mismatch": first,
            "seconds": started.elapsed().as_secs_f64(),
        });
        println!("{report}");
        if mismatches > 0 {
            return Err(PaletteError::Products(mismatches).into());
        }
        if bytes == 0 {
            return Err(PaletteError::Empty.into());
        }
        if paletted == 0 {
            return Err(PaletteError::Palette.into());
        }
        Ok(())
    }

    /// Of `experts` of `layer`, by their places in `catalog`: how many matrices they have, and how many of those have a palette.
    fn counted(
        catalog: &ExpertCatalog<Experts>,
        layer: u16,
        experts: impl IntoIterator<Item = u16>,
    ) -> Result<[usize; 2]> {
        let mut counts = [0, 0];
        for expert in experts {
            let layout = catalog.layout(ExpertKey { layer, expert })?;
            counts[0] += layout.matrices().len();
            counts[1] += (layout.matrices().iter())
                .filter(|m| m.layout.encoding() == Some(palette::ENCODING))
                .count();
        }
        Ok(counts)
    }

    /// A decoded request for a layer's experts that succeeded: its layer, rows, and each expert's id with the rows it serves.
    struct Selection {
        layer: u16,
        rows: usize,
        experts: Vec<(u16, usize)>,
    }

    impl Selection {
        /// The experts `ids` of `layer` that a step of `rows` rows asks for, each used by as many rows as `used` says; those that no
        /// row uses are left out. Fails unless each has a count, of at most `rows`.
        fn new(layer: u16, ids: &[u16], rows: usize, used: &[usize]) -> Result<Self> {
            if ids.len() != used.len() {
                return Err(PaletteError::Counts(layer, ids.len(), used.len()).into());
            }
            if let Some((id, count)) = ids.iter().zip(used).find(|(_, used)| **used > rows) {
                return Err(PaletteError::Usage(layer, *id, *count, rows).into());
            }
            let experts = (ids.iter().copied().zip(used.iter().copied()))
                .filter(|(_, used)| *used > 0)
                .collect();
            Ok(Self {
                layer,
                rows,
                experts,
            })
        }

        /// Whether an expert serves both rows of a step of two.
        fn reuses(&self) -> bool {
            self.experts.iter().any(|(_, used)| *used > 1)
        }
    }

    /// Decoded steps, each its selections in order.
    struct Steps {
        steps: Vec<Vec<Selection>>,
        /// Whether the last step is known to be whole: a later request began the next one.
        last_complete: bool,
    }

    /// A recording's decoded steps, from where decoding starts, until they hold at least `count` selections.
    fn steps(path: &Path, count: usize) -> Result<Steps> {
        let lines = recording::read(BufReader::new(File::open(path)?))?;
        let requests = requests(&lines);
        let decoding = Boundary::of(&lines, &requests);
        let mut selections = Vec::new();
        for request in &requests {
            let Call::Request {
                layer,
                ids,
                rows,
                used,
                demand: true,
            } = &request.call
            else {
                continue;
            };
            if request.leases().is_none() || !decoding.after(request.first) || *rows > DECODED {
                continue;
            }
            let selection = Selection::new(*layer, ids, *rows, used)
                .map_err(|e| PaletteError::Request(request.first, e))?;
            selections.push(selection);
        }
        Ok(grouped(selections, count))
    }

    /// `selections` as steps, until they hold at least `count`. A step is the requests from one for a layer up to the next for the same
    /// or a lower layer, the way a step asks for its layers in order.
    fn grouped(selections: impl IntoIterator<Item = Selection>, count: usize) -> Steps {
        let mut steps: Vec<Vec<Selection>> = Vec::new();
        for (total, selection) in selections.into_iter().enumerate() {
            let new_step = (steps.last().and_then(|step| step.last()))
                .is_none_or(|last| selection.layer <= last.layer);
            if new_step {
                if total >= count {
                    return Steps {
                        steps,
                        last_complete: true,
                    };
                }
                steps.push(Vec::new());
            }
            if let Some(step) = steps.last_mut() {
                step.push(selection);
            }
        }
        // The recording ended: whether its last step did isn't known.
        Steps {
            steps,
            last_complete: false,
        }
    }

    /// Each expert of `selection` at a place among those held in its layer: its own if held, else a substitute, each place once. All
    /// exact matches are placed first. `None` if the layer holds fewer experts than the selection has.
    fn mapped(held: &[u16], selection: &Selection) -> Option<Served> {
        let experts = &selection.experts;
        if experts.len() > held.len() {
            return None;
        }
        let mut taken = BTreeSet::new();
        let mut places: Vec<Option<usize>> = (experts.iter())
            .map(|(id, _)| {
                held.iter()
                    .position(|h| h == id)
                    .filter(|at| taken.insert(*at))
            })
            .collect();
        for (place, (id, _)) in places.iter_mut().zip(experts) {
            if place.is_none() {
                let from = usize::from(*id).wrapping_mul(2_654_435_761) % held.len();
                let free = (0..held.len())
                    .map(|k| (from + k) % held.len())
                    .find(|at| !taken.contains(at))?;
                taken.insert(free);
                *place = Some(free);
            }
        }
        // An expert that serves one row of two serves the one its place in the request gives.
        let mut out: Served = (places.into_iter().zip(experts).enumerate())
            .map(|(n, (place, &(_, used)))| {
                let rows = if used >= selection.rows {
                    (0..selection.rows).collect()
                } else {
                    vec![n % selection.rows]
                };
                Some((u16::try_from(place?).ok()?, rows))
            })
            .collect::<Option<_>>()?;
        out.sort_unstable();
        Some(out)
    }

    /// The mean of `values`; none without any.
    fn mean(values: &[f64]) -> Option<f64> {
        (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
    }

    /// The median of `values`; NaN, which a report writes as null, without any.
    fn median(values: &[f64]) -> f64 {
        quantile(values, 0.5)
    }

    fn quantile(values: &[f64], share: f64) -> f64 {
        stats::quantile(values, share).unwrap_or(f64::NAN)
    }

    /// A selection's times: GPU then encoding, each plain then paletted, one per round.
    type Samples = [[Vec<f64>; 2]; 2];

    fn timing<T: TensorSource + Send + Sync + 'static>(
        copy: &Copy<T>,
        recording: &Path,
        count: usize,
        rounds: usize,
    ) -> Result<()> {
        let queue = copy.backend.timed_queue()?;
        let Steps {
            steps,
            last_complete,
        } = steps(recording, count)?;
        let all: Vec<(usize, &Selection)> = (steps.iter().enumerate())
            .flat_map(|(step, selections)| selections.iter().map(move |s| (step, s)))
            .collect();
        let mut times: Vec<Option<Samples>> = all.iter().map(|_| None).collect();
        let (mut equal, mut differ, mut infeasible) = (0, 0, 0);
        // Of the stored experts' matrices that measured selections run, those with a palette.
        let (mut matrices, mut paletted) = (0, 0);
        let layers: BTreeSet<u16> = all.iter().map(|(_, s)| s.layer).collect();
        for layer in layers {
            let Some((held, _)) = copy.held.get(&layer) else {
                infeasible += all.iter().filter(|(_, s)| s.layer == layer).count();
                continue;
            };
            let mut work: Vec<(usize, Served, Buffer)> = Vec::new();
            for (at, (_, selection)) in all.iter().enumerate() {
                if selection.layer != layer {
                    continue;
                }
                let Some(served) = mapped(held, selection) else {
                    infeasible += 1;
                    continue;
                };
                let p = copy.params[&layer];
                work.push((
                    at,
                    served,
                    copy.rows(p.dtype, selection.rows, p.hidden, at)?,
                ));
            }
            if work.is_empty() {
                continue;
            }
            let union: BTreeSet<u16> = (work.iter())
                .flat_map(|(_, served, _)| served.iter().map(|(e, _)| *e))
                .collect();
            let union: Vec<u16> = union.into_iter().collect();
            let [all, with] = counted(&copy.catalog, layer, union.iter().copied())?;
            matrices += all;
            paletted += with;
            let held = copy.layer(layer)?;
            let (stored, plain) = copy.load(&held, &union)?;
            let run = |paletted: bool, served: &Served, x: &Buffer| {
                let store = if paletted { &stored } else { &plain };
                experts(copy, &queue, (&held, !paletted), store, served, x)
            };
            // The GPU idled while experts were read: it runs everything first, untimed, until its clocks are up.
            let warm = Instant::now();
            while warm.elapsed().as_secs_f64() < WARM {
                for (_, served, x) in &work {
                    for paletted in [false, true] {
                        run(paletted, served, x)?;
                    }
                }
            }
            let mut samples: Vec<Samples> = work.iter().map(|_| Default::default()).collect();
            for round in 0..=rounds {
                for ((at, served, x), samples) in work.iter().zip(&mut samples) {
                    let mut outputs: [Vec<u8>; 2] = Default::default();
                    let order = if (round + at) % 2 == 0 {
                        [0, 1]
                    } else {
                        [1, 0]
                    };
                    for kind in order {
                        let (gpu, encoded, out) = run(kind == 1, served, x)?;
                        if round == 0 {
                            outputs[kind] = out.to_bytes();
                        } else {
                            samples[0][kind].push(gpu);
                            samples[1][kind].push(encoded);
                        }
                    }
                    if round == 0 {
                        if outputs[0] == outputs[1] {
                            equal += 1;
                        } else {
                            differ += 1;
                        }
                    }
                }
            }
            for ((at, _, _), samples) in work.iter().zip(samples) {
                times[*at] = Some(samples);
            }
        }
        // Each measured selection's median times, in µs: [GPU, encoding] × [plain, paletted].
        let medians: Vec<Option<[[f64; 2]; 2]>> = (times.iter())
            .map(|t| {
                let t = t.as_ref()?;
                Some([0, 1].map(|which| [0, 1].map(|kind| median(&t[which][kind]) * 1e6)))
            })
            .collect();
        let selections = |filter: &dyn Fn(&Selection) -> bool, which: usize| {
            let of: Vec<[f64; 2]> = (all.iter().zip(&medians))
                .filter(|((_, s), _)| filter(s))
                .filter_map(|(_, m)| m.map(|m| m[which]))
                .collect();
            let [plain, paletted] =
                [0, 1].map(|kind| of.iter().map(|m| m[kind]).collect::<Vec<_>>());
            let differences: Vec<f64> = plain.iter().zip(&paletted).map(|(a, b)| b - a).collect();
            json!({
                "selections": of.len(),
                "plain_us_median": median(&plain),
                "paletted_us_median": median(&paletted),
                "plain_us_mean": mean(&plain),
                "paletted_us_mean": mean(&paletted),
                "difference_us_median": median(&differences),
                "difference_us_p10_p90": [quantile(&differences, 0.1), quantile(&differences, 0.9)],
            })
        };
        // Steps known to be whole, all of whose selections were measured: each one's sum, per kind. The last is only if a later
        // request began the next.
        let whole = if last_complete {
            steps.len()
        } else {
            steps.len().saturating_sub(1)
        };
        let complete: Vec<[[f64; 2]; 2]> = (0..whole)
            .filter_map(|step| {
                let of: Vec<_> = (all.iter().zip(&medians))
                    .filter(|((s, _), _)| *s == step)
                    .map(|(_, m)| *m)
                    .collect::<Option<_>>()?;
                Some([0, 1].map(|which| [0, 1].map(|kind| of.iter().map(|m| m[which][kind]).sum())))
            })
            .collect();
        let per_step = |which: usize| {
            let [plain, paletted] =
                [0, 1].map(|kind| complete.iter().map(|s| s[which][kind]).collect::<Vec<_>>());
            json!({
                "steps": complete.len(),
                "plain_us_median": median(&plain),
                "paletted_us_median": median(&paletted),
                "plain_us_mean": mean(&plain),
                "paletted_us_mean": mean(&paletted),
            })
        };
        let report = json!({
            "recording": recording.display().to_string(),
            "steps": steps.len(),
            "last_step_complete": last_complete,
            "selections": all.len(),
            "infeasible": infeasible,
            "rounds": rounds,
            "outputs_equal": equal,
            "outputs_differ": differ,
            "matrices": matrices,
            "paletted_matrices": paletted,
            "gpu_per_step": per_step(0),
            "gpu": selections(&|_| true, 0),
            "gpu_one_row": selections(&|s| s.rows == 1, 0),
            "gpu_two_rows_reused": selections(&|s| s.rows == DECODED && s.reuses(), 0),
            "gpu_two_rows_apart": selections(&|s| s.rows == DECODED && !s.reuses(), 0),
            "encoding_per_step": per_step(1),
            "encoding": selections(&|_| true, 1),
        });
        println!("{report}");
        if differ > 0 {
            return Err(PaletteError::Selections(differ).into());
        }
        if equal == 0 {
            return Err(PaletteError::Empty.into());
        }
        if paletted == 0 {
            return Err(PaletteError::Palette.into());
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use std::collections::BTreeMap;

        use rheon::{
            DType, ExpertCatalog, TensorDesc, TensorSource, TensorView,
            layers::ffn::{SwigluArithmetic, SwigluParams},
            quant_mlx::{Affine, AffineParams, palette::Palette},
        };
        use serde_json::json;

        use super::{Experts, Selection, Steps, counted, grouped, mapped, mean, median};

        fn selection(rows: usize, experts: &[(u16, usize)]) -> Selection {
            Selection {
                layer: 3,
                rows,
                experts: experts.to_vec(),
            }
        }

        /// Exact matches keep their places though a substitute would land there first; every place once.
        #[test]
        fn exact_matches_are_placed_before_substitutes() {
            let held = [4, 9, 12, 30];
            for missing in (0..200).filter(|id| !held.contains(id)) {
                let got = mapped(&held, &selection(2, &[(missing, 1), (12, 2), (4, 1)])).unwrap();
                let mut places: Vec<u16> = got.iter().map(|(at, _)| *at).collect();
                assert!(got.contains(&(2, vec![0, 1])), "{missing}: {got:?}");
                assert!(places.contains(&0), "{missing}: {got:?}");
                places.dedup();
                assert_eq!(places.len(), 3, "{missing}: {got:?}");
            }
        }

        /// A selection of more experts than the layer holds has no places.
        #[test]
        fn a_selection_larger_than_the_layer_is_infeasible() {
            let held = [4, 9];
            assert!(mapped(&held, &selection(1, &[(1, 1), (2, 1), (3, 1)])).is_none());
            assert_eq!(
                mapped(&held, &selection(1, &[(1, 1), (2, 1)])).map(|m| m.len()),
                Some(2)
            );
        }

        fn at(layer: u16) -> Selection {
            selection(1, &[(0, 1)]).with_layer(layer)
        }

        impl Selection {
            fn with_layer(mut self, layer: u16) -> Self {
                self.layer = layer;
                self
            }
        }

        fn layers(steps: &Steps) -> Vec<Vec<u16>> {
            (steps.steps.iter())
                .map(|step| step.iter().map(|s| s.layer).collect())
                .collect()
        }

        /// A step ends where a request for the same or a lower layer begins the next; one the recording ends in isn't known to be whole.
        #[test]
        fn only_a_step_that_another_follows_is_known_whole() {
            let ended = grouped([3, 4, 5, 3].map(at), 100);
            assert_eq!(layers(&ended), [vec![3, 4, 5], vec![3]]);
            assert!(!ended.last_complete);
            let followed = grouped([3, 4, 5, 3, 4, 5, 3, 4].map(at), 4);
            assert_eq!(layers(&followed), [vec![3, 4, 5], vec![3, 4, 5]]);
            assert!(followed.last_complete);
            let repeated = grouped([3, 3, 4].map(at), 1);
            assert_eq!(layers(&repeated), [vec![3]]);
            assert!(repeated.last_complete);
        }

        /// A request's counts must match its experts, and none may exceed its rows; experts no row uses are left out.
        #[test]
        fn malformed_requests_are_refused() {
            assert!(Selection::new(3, &[1, 2], 2, &[1]).is_err());
            assert!(Selection::new(3, &[1], 2, &[1, 1]).is_err());
            assert!(Selection::new(3, &[1, 2], 1, &[1, 2]).is_err());
            let good = Selection::new(3, &[1, 2, 5], 2, &[2, 0, 1]).unwrap();
            assert_eq!(good.experts, [(1, 2), (5, 1)]);
            assert!(good.reuses());
        }

        /// Aggregates of nothing are null in a report, not zero.
        #[test]
        fn empty_aggregates_are_null() {
            assert_eq!(
                json!({"mean": mean(&[]), "median": median(&[])}),
                json!({"mean": null, "median": null})
            );
            assert_eq!(mean(&[2.0, 4.0]), Some(3.0));
        }

        /// Tensors in memory.
        struct Tensors(BTreeMap<String, (TensorDesc, Vec<u8>)>);

        impl TensorSource for Tensors {
            fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
                let (desc, bytes) = self.0.get(name)?;
                TensorView::new(desc.clone(), bytes).ok()
            }
        }

        /// Only matrices stored with a palette count as paletted: none of a plain expert's, all three of a paletted one's.
        #[test]
        fn paletted_matrices_are_counted() {
            let mut tensors = BTreeMap::new();
            let names: Vec<Vec<String>> = (0..2)
                .map(|e| ["gate", "up", "down"].map(|m| format!("e{e}.{m}")).into())
                .collect();
            let groups = TensorDesc::new(DType::BF16, [32, 1]);
            for (at, name) in names.iter().flatten().enumerate() {
                let weight = (TensorDesc::new(DType::U32, [32, 4]), vec![0x5a; 512]);
                let values = |seed: usize| -> Vec<u8> {
                    let value = |i: usize| u8::try_from((i * 7 + seed) % 9).unwrap();
                    (0..32).flat_map(|i| [value(i), 0x3c]).collect()
                };
                let (scales, biases) = (values(at), values(at + 1));
                if name.starts_with("e1") {
                    let view = |bytes| TensorView::new(groups.clone(), bytes).unwrap();
                    let p = Palette::new(&view(&scales), &view(&biases), weight.1.len()).unwrap();
                    let palette = (Palette::palette_desc(DType::BF16, p.width), p.palette);
                    let indices = (TensorDesc::new(DType::U8, [p.indices.len()]), p.indices);
                    tensors.insert(format!("{name}.palette"), palette);
                    tensors.insert(format!("{name}.indices"), indices);
                } else {
                    tensors.insert(format!("{name}.scales"), (groups.clone(), scales));
                    tensors.insert(format!("{name}.biases"), (groups.clone(), biases));
                }
                tensors.insert(format!("{name}.weight"), weight);
            }
            let params = SwigluParams {
                dtype: DType::BF16,
                hidden: 32,
                intermediate: 32,
                clamp: None,
                stacked: false,
                arithmetic: SwigluArithmetic::DEFAULT,
            };
            let format = Affine {
                default: Some(AffineParams::new(4, 32).unwrap()),
                overrides: BTreeMap::new(),
            };
            let mut catalog = ExpertCatalog::<Experts>::default();
            catalog
                .add(&format, &Tensors(tensors), 3, params, &names)
                .unwrap();
            assert_eq!(counted(&catalog, 3, [0]).unwrap(), [3, 0]);
            assert_eq!(counted(&catalog, 3, [1]).unwrap(), [3, 3]);
            assert_eq!(counted(&catalog, 3, [0, 1]).unwrap(), [6, 3]);
            assert!(counted(&catalog, 3, [2]).is_err());
        }
    }
}

#[cfg(test)]
mod cli_tests {
    use clap::Parser as _;

    use super::Command;

    #[test]
    fn batch_and_rounds_are_positive() {
        let sweep = ["paletted", "sweep", "--model", "m"];
        let timing = ["paletted", "timing", "--model", "m", "--recording", "a"];
        assert!(Command::try_parse_from(sweep.into_iter().chain(["--batch", "0"])).is_err());
        assert!(Command::try_parse_from(timing.into_iter().chain(["--rounds", "0"])).is_err());
        assert!(Command::try_parse_from(sweep.into_iter().chain(["--batc", "3"])).is_err());
        let Command::Sweep { batch, .. } = Command::try_parse_from(sweep).unwrap() else {
            panic!()
        };
        assert_eq!(batch.get(), 8);
        let Command::Timing { rounds, inputs, .. } =
            Command::try_parse_from(timing.into_iter().chain(["--recording", "b"])).unwrap()
        else {
            panic!()
        };
        assert_eq!(rounds.get(), 9);
        assert_eq!(inputs.files.len(), 2);
        assert!(Command::try_parse_from(["paletted", "steps", "--recording"]).is_err());
    }
}
