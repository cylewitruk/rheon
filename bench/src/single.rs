//! rheon's engines of single parts: the mixer of gated streams and the index of pooled keys on Metal, and reads of table rows.

use std::{
    collections::BTreeMap,
    fs::File,
    os::unix::fs::FileExt as _,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread,
};

use rheon_bench::{
    Engine, Error, Result, Times,
    protocol::{self, Hello, NotRun, Prepared},
};
use rheon_weights_safetensors::write;
use serde::de::DeserializeOwned;
use serde_json::json;

use crate::{
    files::told,
    parts::said,
    table::{self, skip_cache},
};

/// Who an engine is.
fn hello(name: &str, device: &str) -> Hello {
    Hello {
        name: name.into(),
        versions: BTreeMap::from([("rheon".into(), env!("CARGO_PKG_VERSION").to_owned())]),
        device: device.into(),
    }
}

/// What `case` says, if it is of `kind` and has inputs.
fn case_of<C: DeserializeOwned>(
    case: &protocol::Case,
    kind: &str,
) -> std::result::Result<(C, std::path::PathBuf), NotRun> {
    let not = |why: String| NotRun { why };
    if case.kind != kind {
        return Err(not(format!("this engine runs {kind}, not {}", case.kind)));
    }
    let folder = case.inputs.clone().ok_or_else(|| not("no inputs".into()))?;
    Ok((said(case).map_err(|e| not(e.to_string()))?, folder))
}

/// Writes `tensors`, each a name, a type, a shape and bytes, to `to`.
fn output(to: &Path, tensors: &[(&str, rheon_core::DType, Vec<usize>, Vec<u8>)]) -> Result<()> {
    let views = (tensors.iter())
        .map(|(name, dtype, shape, bytes)| {
            let desc = rheon_core::TensorDesc::new(*dtype, shape.as_slice());
            rheon_core::TensorView::new(desc, bytes)
                .map(|view| (*name, view))
                .map_err(told)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(std::fs::write(
        to,
        write(views, &BTreeMap::new()).map_err(told)?,
    )?)
}

#[cfg(target_os = "macos")]
pub use metal::{Flags, Grouping, IndexArm, RheonFp, RheonIndex, RheonMix, RheonRead, RheonScan};

#[cfg(target_os = "macos")]
mod metal {
    use std::{path::Path, time::Duration};

    use rheon_arch_deepseek4::{CandidateParams, Picked, candidates};
    use rheon_backend_metal::{
        Awake, Backend, Buffer, Form, Matrix, PickForm, Queue, ReadForm, attend_picked_in,
        pick_best_in, product_in,
    };
    use rheon_bench::{
        Engine, Error, Result, Times,
        protocol::{self, Hello, NotRun, Prepared},
    };
    use rheon_core::{
        Backend as _, Batch as _, CacheRows, Completion as _, DType, DeviceBuffer as _,
        HostMatrix as _, Queue as _, TensorDesc, TensorView, WeightArithmetic, ir::Mix,
    };
    use rheon_layers::{
        attn::{
            AttendParams, BlockOrder, Combining, DotOrder, HeadSum, IndexScores as _, KeyedRows,
            PickParams, PickedSource, PoolGated as _, PoolParams, PooledIndex, ScoreParams,
            ScoredRows, Span, SumFrom, Weighting,
        },
        base::{CopyRows as _, GroupedLinear, Linear},
        residual::{GatedParams, GatedStreams, GatedWeights, Residual, Streams as _},
    };
    use rheon_mixers::{IndexedRows, pick_places};
    use rheon_quant_fp::{BlockFloat, BlockLayout, BlockTensors};
    use rheon_states::Place;
    use serde_json::json;

    use super::{case_of, hello, output};
    use crate::{
        engine::device,
        files::told,
        fp, mix,
        parts::{BATCHES, launch_times, open},
        read, scan, weighted,
    };

    /// How an engine on Metal runs: whether it notes what the GPU ran, each launch apart, and keeps the GPU awake, with launches
    /// of what length.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Flags {
        pub timed: bool,
        pub apart: bool,
        pub awake: Option<Duration>,
        pub kept: bool,
    }

    impl Flags {
        /// From words: `times`, `apart`, `awake` (launches of the backend's length) or `awake=<µs>`, `kept` (1 GiB of freed memory
        /// kept, to be used again).
        pub fn new(words: &[&str]) -> Result<Self> {
            let mut flags = Self::default();
            for word in words {
                match *word {
                    "times" => flags.timed = true,
                    "apart" => flags.apart = true,
                    "awake" => flags.awake = Some(Awake::LAUNCH),
                    "kept" => flags.kept = true,
                    other => {
                        let micros = (other.strip_prefix("awake="))
                            .ok_or_else(|| Error::new(format!("no flag {other}")))?;
                        let micros = micros
                            .parse()
                            .map_err(|e| Error::new(format!("{other}: {e}")))?;
                        flags.awake = Some(Duration::from_micros(micros));
                    }
                }
            }
            Ok(flags)
        }

        /// Keeps `backend`'s GPU awake, if they ask.
        pub fn keep_awake(&self, backend: &Backend) -> Result<Option<Awake>> {
            (self.awake)
                .map(|launch| backend.keep_awake(launch))
                .transpose()
                .map_err(told)
        }

        /// How long the launches that keep the GPU awake are meant to take, in µs; none if it isn't kept awake.
        pub fn awake_launch_us(&self) -> Option<u128> {
            self.awake.map(|launch| launch.as_micros())
        }
    }

    /// A Metal backend and its queue, which note what the GPU ran if `timed`, as each launch apart is.
    struct Device {
        backend: Backend,
        flags: Flags,
        _awake: Option<Awake>,
    }

    impl Device {
        fn new(backend: Backend, flags: Flags) -> Result<Self> {
            if flags.kept {
                backend.keep_freed(1 << 30);
            }
            let awake = flags.keep_awake(&backend)?;
            Ok(Self {
                backend: backend.with_launches_apart(flags.apart),
                flags: Flags {
                    timed: flags.timed || flags.apart,
                    ..flags
                },
                _awake: awake,
            })
        }

        fn flags(&self) -> serde_json::Value {
            json!({
                "launches_apart": self.flags.apart,
                "device_times": self.flags.timed,
                "awake": self.flags.awake.is_some(),
                "awake_launch_us": self.flags.awake_launch_us(),
                "freed_memory_kept": self.flags.kept,
            })
        }

        fn queue(&self) -> Result<Queue> {
            let queue = if self.flags.timed {
                self.backend.new_timed_queue()
            } else {
                self.backend.new_queue()
            };
            queue.map_err(told)
        }

        fn upload(&self, dtype: DType, shape: &[usize], bytes: &[u8]) -> Result<Buffer> {
            let view = TensorView::new(TensorDesc::new(dtype, shape), bytes).map_err(told)?;
            self.backend.upload(&view).map_err(told)
        }

        /// Records with `record`, commits, waits, and notes what the GPU ran.
        fn run<T>(
            &self,
            queue: &Queue,
            times: &mut Times,
            record: impl FnOnce(&mut rheon_backend_metal::Batch) -> rheon_core::Result<T>,
        ) -> Result<T> {
            let mut batch = queue.batch();
            let id = batch.id();
            let made = record(&mut batch).map_err(told)?;
            queue.commit(batch).wait_host().map_err(told)?;
            if self.flags.timed {
                let ran = queue.take_times(id);
                times.device(device(&ran.iter().map(|r| r.gpu).collect::<Vec<_>>()));
                if self.flags.apart {
                    for (name, nanos) in launch_times(&ran) {
                        times.add(&name, nanos);
                    }
                }
            }
            Ok(made)
        }
    }

    /// The mixer of gated streams on Metal.
    pub struct RheonMix {
        name: &'static str,
        device: Device,
        ready: Option<MixReady>,
    }

    struct MixReady {
        params: GatedParams,
        mixers: Vec<GatedWeights<Backend>>,
        sets: Vec<Buffer>,
        queue: Queue,
        out: Option<(usize, Buffer, Buffer)>,
    }

    impl RheonMix {
        /// The engine `name`, which runs as `flags` say.
        pub fn new(name: &'static str, flags: Flags) -> Result<Self> {
            Ok(Self {
                name,
                device: Device::new(Backend::new().map_err(told)?, flags)?,
                ready: None,
            })
        }

        fn load(&self, case: &mix::Case, folder: &Path) -> Result<MixReady> {
            let s = case.sizes;
            let width = s.width();
            let file = open(&folder.join("weights.safetensors"))?;
            let get = |name: &str| {
                file.get(name)
                    .ok_or_else(|| Error::new(format!("no {name}")))
            };
            let mut mixers = Vec::new();
            for m in 0..case.mixers.max(1) {
                let tensor = |part: &str| -> Result<Buffer> {
                    let view = get(&format!("{m}.{part}"))?;
                    self.device
                        .upload(view.desc().dtype, &view.desc().shape, view.bytes())
                };
                mixers.push(GatedWeights {
                    stored: case.weights.dtype(),
                    norm: tensor("norm")?,
                    down: tensor("down")?,
                    up: tensor("up")?,
                    inject: Some(tensor("inject")?),
                });
            }
            let rows = open(&folder.join("rows.safetensors"))?;
            let streams = rows
                .get("streams")
                .ok_or_else(|| Error::new("no streams"))?;
            let dtype = case.activations.dtype();
            let set = s.rows * width * dtype.size_bytes();
            let sets = (0..BATCHES)
                .map(|b| {
                    self.device.upload(
                        dtype,
                        &[s.rows, width],
                        &streams.bytes()[b * set..(b + 1) * set],
                    )
                })
                .collect::<Result<_>>()?;
            Ok(MixReady {
                params: GatedParams {
                    dtype,
                    hidden: s.hidden,
                    streams: s.streams,
                    rank: s.rank,
                    norm_eps: case.eps,
                },
                mixers,
                sets,
                queue: self.device.queue()?,
                out: None,
            })
        }
    }

    impl Engine for RheonMix {
        fn hello(&self) -> Hello {
            hello(self.name, "Metal")
        }

        fn prepare(&mut self, case: &protocol::Case) -> Result<Prepared, NotRun> {
            let (said, folder): (mix::Case, _) = case_of(case, mix::KIND)?;
            let ready = self
                .load(&said, &folder)
                .map_err(|e| NotRun { why: e.to_string() })?;
            self.ready = Some(ready);
            Ok(Prepared {
                what: json!({ "runs": self.device.flags(), "language": "Rust" }),
            })
        }

        fn clear(&mut self) {
            if let Some(ready) = &mut self.ready {
                ready.out = None;
            }
        }

        fn sample(&mut self, id: usize, times: &mut Times) -> Result<()> {
            let ready = self.ready.as_ref().ok_or_else(|| Error::new("not ready"))?;
            let (p, rows) = (&ready.params, ready.sets[0].byte_len_rows(&ready.params));
            let weights = &ready.mixers[id % ready.mixers.len()];
            let streams = &ready.sets[id % BATCHES];
            let mut input = self.device.backend.alloc(&p.rows(rows)).map_err(told)?;
            let mix = self.device.run(&ready.queue, times, |batch| {
                Residual::<GatedStreams>::enter(
                    &self.device.backend,
                    batch,
                    p,
                    weights,
                    streams,
                    None,
                    &mut input,
                )
            })?;
            let Mix::Buffers(mut mix) = mix else {
                return Err(Error::new("a gated mix"));
            };
            let inject = mix.remove(0);
            if let Some(ready) = &mut self.ready {
                ready.out = Some((id, input, inject));
            }
            Ok(())
        }

        fn output(&mut self, id: usize, to: &Path) -> Result<()> {
            let ready = self.ready.as_ref().ok_or_else(|| Error::new("not ready"))?;
            let Some((_, input, inject)) = ready.out.as_ref().filter(|out| out.0 == id) else {
                return Err(Error::new(format!("sample {id} wasn't the last")));
            };
            let p = &ready.params;
            let rows = input.byte_len() / (p.hidden * p.dtype.size_bytes());
            output(
                to,
                &[
                    ("input", p.dtype, vec![rows, p.hidden], input.to_bytes()),
                    ("inject", p.dtype, vec![rows, p.streams], inject.to_bytes()),
                ],
            )
        }
    }

    /// Rows of a call, from the buffer of one set.
    trait Rows {
        fn byte_len_rows(&self, params: &GatedParams) -> usize;
    }

    impl Rows for Buffer {
        fn byte_len_rows(&self, p: &GatedParams) -> usize {
            self.byte_len() / (p.streams * p.hidden * p.dtype.size_bytes())
        }
    }

    /// The index of pooled keys on Metal.
    /// How products of groups that take turns are computed.
    #[derive(Clone, Copy, Debug)]
    pub enum Grouping {
        /// One call of [`GroupedLinear`].
        Grouped,
        /// Each group's rows copied out, its own product, and the products copied together, as a model without grouped calls does.
        Copied,
    }

    /// Products with a matrix of small floats on Metal, in one form; with several, a group each, as `grouping` says.
    pub struct RheonFp {
        name: &'static str,
        form: Form,
        grouping: Grouping,
        device: Device,
        ready: Option<FpReady>,
    }

    struct FpReady {
        case: fp::Case,
        /// A group's each.
        matrices: Vec<Matrix>,
        sets: Vec<Buffer>,
        queue: Queue,
        out: Option<(usize, Buffer)>,
    }

    impl RheonFp {
        /// The engine `name`, which computes in `form` and groups as `grouping` says, and runs as `flags` say.
        pub fn new(
            name: &'static str,
            form: Form,
            grouping: Grouping,
            flags: Flags,
        ) -> Result<Self> {
            Ok(Self {
                name,
                form,
                grouping,
                device: Device::new(Backend::new().map_err(told)?, flags)?,
                ready: None,
            })
        }

        fn load(&self, case: &fp::Case, folder: &Path) -> Result<FpReady> {
            let file = open(&folder.join("product.safetensors"))?;
            let get = |name: &str| {
                file.get(name)
                    .ok_or_else(|| Error::new(format!("no {name}")))
            };
            let inputs = Some(fp::inputs());
            let layout = match case.weights {
                fp::Weights::E4m3 => BlockLayout::Fp8 {
                    block: [1, fp::RUN],
                    offset: 0,
                    inputs,
                },
                fp::Weights::E2m1 => BlockLayout::Fp4 {
                    block: fp::RUN,
                    inputs,
                },
            };
            let parts = [get("codes")?.clone(), get("scales")?.clone()];
            let whole = [case.groups * case.outputs, case.inputs];
            let tensors = BlockTensors::new(layout, whole, &parts).map_err(told)?;
            let matrices = (0..case.groups)
                .map(|g| {
                    let own = tensors
                        .rows(g * case.outputs..(g + 1) * case.outputs)
                        .map_err(told)?;
                    Linear::<BlockFloat>::matrix(&self.device.backend, &own).map_err(told)
                })
                .collect::<Result<_>>()?;
            let dtype = case.activations.dtype();
            let x = get("x")?;
            let width = case.groups * case.inputs;
            let set = case.rows * width * dtype.size_bytes();
            let sets = (0..BATCHES)
                .map(|b| {
                    self.device.upload(
                        dtype,
                        &[case.rows, width],
                        &x.bytes()[b * set..(b + 1) * set],
                    )
                })
                .collect::<Result<_>>()?;
            Ok(FpReady {
                case: case.clone(),
                matrices,
                sets,
                queue: self.device.queue()?,
                out: None,
            })
        }
    }

    impl Engine for RheonFp {
        fn hello(&self) -> Hello {
            hello(self.name, "Metal")
        }

        fn prepare(&mut self, case: &protocol::Case) -> Result<Prepared, NotRun> {
            let (said, folder): (fp::Case, _) = case_of(case, fp::KIND)?;
            let ready = self
                .load(&said, &folder)
                .map_err(|e| NotRun { why: e.to_string() })?;
            // What the form allocates beside the output: the input packed, or rounded; and copied, each group's rows and products.
            let rows = said.rows * said.groups;
            let packed = rows * (said.inputs + said.inputs / fp::RUN);
            let mut scratch = match self.form {
                Form::Packed => packed,
                Form::Mlx => rows * said.inputs * said.activations.dtype().size_bytes(),
            };
            // Grouped calls take the packed form alone.
            if said.groups > 1
                && matches!(self.grouping, Grouping::Grouped)
                && self.form != Form::Packed
            {
                return Err(NotRun {
                    why: format!("grouped products in form {:?}", self.form),
                });
            }
            if said.groups > 1 && matches!(self.grouping, Grouping::Copied) {
                let size = said.activations.dtype().size_bytes();
                scratch += rows * (said.inputs + said.outputs) * size;
            }
            self.ready = Some(ready);
            Ok(Prepared {
                what: json!({
                    "form": format!("{:?}", self.form),
                    "grouping": format!("{:?}", self.grouping),
                    "scratch_bytes": scratch,
                    "runs": self.device.flags(),
                    "language": "Rust",
                }),
            })
        }

        fn clear(&mut self) {
            if let Some(ready) = &mut self.ready {
                ready.out = None;
            }
        }

        fn sample(&mut self, id: usize, times: &mut Times) -> Result<()> {
            let ready = self.ready.as_ref().ok_or_else(|| Error::new("not ready"))?;
            let case = &ready.case;
            let dtype = case.activations.dtype();
            let desc = TensorDesc::new(dtype, [case.rows, case.groups * case.outputs]);
            let mut out = self.device.backend.alloc_unset(&desc).map_err(told)?;
            let x = &ready.sets[id % BATCHES];
            let backend = &self.device.backend;
            self.device.run(&ready.queue, times, |batch| {
                match (&ready.matrices[..], self.grouping) {
                    ([matrix], _) => {
                        product_in(backend, batch, self.form, dtype, matrix, x, &mut out)
                    }
                    (matrices, Grouping::Grouped) => GroupedLinear::<BlockFloat>::matmul_grouped(
                        backend,
                        batch,
                        dtype,
                        WeightArithmetic::Stored,
                        matrices,
                        x,
                        &mut out,
                    ),
                    (matrices, Grouping::Copied) => copied(
                        backend,
                        batch,
                        (self.form, dtype),
                        case,
                        matrices,
                        x,
                        &mut out,
                    ),
                }
            })?;
            if let Some(ready) = &mut self.ready {
                ready.out = Some((id, out));
            }
            Ok(())
        }

        fn output(&mut self, id: usize, to: &Path) -> Result<()> {
            let ready = self.ready.as_ref().ok_or_else(|| Error::new("not ready"))?;
            let Some((_, out)) = ready.out.as_ref().filter(|out| out.0 == id) else {
                return Err(Error::new(format!("sample {id} wasn't the last")));
            };
            let shape = vec![ready.case.rows, ready.case.groups * ready.case.outputs];
            output(
                to,
                &[("y", ready.case.activations.dtype(), shape, out.to_bytes())],
            )
        }
    }

    /// Products of groups that take turns, as a model without grouped calls computes them: each group's rows copied out, its product in
    /// `form`, and the products copied together.
    fn copied(
        backend: &Backend,
        batch: &mut rheon_backend_metal::Batch,
        (form, dtype): (Form, DType),
        case: &fp::Case,
        matrices: &[Matrix],
        x: &Buffer,
        out: &mut Buffer,
    ) -> rheon_core::Result<()> {
        let (rows, groups, size) = (case.rows, case.groups, dtype.size_bytes());
        let row_of = |buffer, start| CacheRows {
            buffer,
            start,
            rows: 1,
        };
        let mut products = Vec::with_capacity(groups);
        for (group, matrix) in matrices.iter().enumerate() {
            let picked: Vec<_> = (0..rows)
                .map(|row| row_of(x, row * groups + group))
                .collect();
            let mut own = backend.alloc_unset(&TensorDesc::new(dtype, [rows, case.inputs]))?;
            backend.copy_rows(batch, case.inputs * size, &picked, &mut own)?;
            let mut product = backend.alloc_unset(&TensorDesc::new(dtype, [rows, case.outputs]))?;
            product_in(backend, batch, form, dtype, matrix, &own, &mut product)?;
            products.push(product);
        }
        let beside: Vec<_> = (0..rows)
            .flat_map(|row| products.iter().map(move |product| row_of(product, row)))
            .collect();
        backend.copy_rows(batch, case.outputs * size, &beside, out)
    }

    /// Rows reading by picks on Metal, in one form, or each sequence in the form chosen for it.
    pub struct RheonRead {
        name: &'static str,
        form: Option<ReadForm>,
        device: Device,
        ready: Option<ReadReady>,
    }

    /// A sequence's cache: its segments' buffers, each a number of rows.
    type Cache = Vec<(Buffer, usize)>;

    struct ReadReady {
        case: read::Case,
        params: AttendParams,
        /// Each sequence's window and entries.
        windows: Vec<Cache>,
        entries: Vec<Cache>,
        /// Each set's queries, window picks and entry picks.
        sets: Vec<[Buffer; 3]>,
        sink: Buffer,
        queue: Queue,
        out: Option<(usize, Buffer)>,
    }

    impl RheonRead {
        /// The engine `name`, which reads in `form`, or as chosen, and runs as `flags` say.
        pub fn new(name: &'static str, form: Option<ReadForm>, flags: Flags) -> Result<Self> {
            Ok(Self {
                name,
                form,
                device: Device::new(Backend::new().map_err(told)?, flags)?,
                ready: None,
            })
        }

        /// A sequence's `rows` rows of `all`, `dim` wide, from row `first`, as the layout holds them.
        fn cache(
            &self,
            case: &read::Case,
            bytes: &[u8],
            (first, rows): (usize, usize),
        ) -> Result<Cache> {
            let (dtype, dim) = (case.activations.dtype(), case.dim);
            let row = dim * dtype.size_bytes();
            let own = &bytes[first * row..(first + rows) * row];
            let segment = match case.layout {
                read::Layout::Contiguous => rows.max(1),
                read::Layout::Grown => read::SEGMENT,
            };
            own.chunks(segment * row)
                .map(|part| {
                    let buffer = self.device.upload(dtype, &[part.len() / row, dim], part)?;
                    Ok((buffer, part.len() / row))
                })
                .collect()
        }

        fn load(&self, case: &read::Case, folder: &Path) -> Result<ReadReady> {
            let file = open(&folder.join("read.safetensors"))?;
            let get = |name: &str| {
                file.get(name)
                    .ok_or_else(|| Error::new(format!("no {name}")))
            };
            let dtype = case.activations.dtype();
            #[expect(clippy::cast_precision_loss, reason = "small")]
            let scale = (case.dim as f32).sqrt().recip();
            let params = AttendParams {
                dtype,
                heads: case.heads,
                key_heads: 1,
                key: case.dim,
                value: case.dim,
                scale,
            };
            let window = get("window")?;
            let windows = (0..case.sequences)
                .map(|s| self.cache(case, window.bytes(), (s * case.held(), case.held())))
                .collect::<Result<_>>()?;
            let entries = if case.entries == 0 {
                Vec::new()
            } else {
                let entries = get("entries")?;
                (0..case.sequences)
                    .map(|s| self.cache(case, entries.bytes(), (s * case.entries, case.entries)))
                    .collect::<Result<_>>()?
            };
            // Each set's rows of `name`, `width` values of `dtype` a row; none if `width` is 0, a word a row standing in.
            let set = |name: &str, width: usize, dtype: DType| -> Result<Vec<Buffer>> {
                let all = (width > 0).then(|| get(name)).transpose()?;
                let size = case.rows * width * dtype.size_bytes();
                (0..BATCHES)
                    .map(|b| match &all {
                        Some(all) => {
                            let bytes = &all.bytes()[b * size..][..size];
                            self.device.upload(dtype, &[case.rows, width], bytes)
                        }
                        None => {
                            self.device
                                .upload(DType::U32, &[case.rows, 1], &vec![0; case.rows * 4])
                        }
                    })
                    .collect()
            };
            let width = case.heads * case.dim;
            let queries = set("queries", width, dtype)?;
            let window_picks = set("window_picks", case.window, DType::U32)?;
            let topk = if case.entries == 0 { 0 } else { case.topk };
            let entry_picks = set("entry_picks", topk, DType::U32)?;
            let sets = (queries.into_iter().zip(window_picks).zip(entry_picks))
                .map(|((q, w), e)| [q, w, e])
                .collect();
            let sink = get("sink")?;
            Ok(ReadReady {
                case: case.clone(),
                params,
                windows,
                entries,
                sets,
                sink: self
                    .device
                    .upload(DType::F32, &[case.heads], sink.bytes())?,
                queue: self.device.queue()?,
                out: None,
            })
        }
    }

    /// Each sequence's rows of the call and its keys and values in `caches`, its first at `first`.
    fn keyed<'a>(
        case: &read::Case,
        caches: &'a [Cache],
        first: usize,
    ) -> Vec<KeyedRows<'a, Backend>> {
        let rows = |cache: &'a Cache| -> Vec<CacheRows<'a, Backend>> {
            (cache.iter())
                .map(|(buffer, rows)| CacheRows {
                    buffer,
                    start: 0,
                    rows: *rows,
                })
                .collect()
        };
        (caches.iter())
            .map(|cache| KeyedRows {
                start: case.start(),
                rows: case.own_rows(),
                first,
                keys: rows(cache),
                values: rows(cache),
            })
            .collect()
    }

    /// How a case's reads weigh.
    const fn weighting(weigh: read::Weigh) -> Weighting {
        match weigh {
            read::Weigh::Wide => Weighting::Wide,
            read::Weigh::Blocks => Weighting::Blocks {
                slots: read::BLOCK,
                rounded: DType::BF16,
            },
        }
    }

    impl Engine for RheonRead {
        fn hello(&self) -> Hello {
            hello(self.name, "Metal")
        }

        fn prepare(&mut self, case: &protocol::Case) -> Result<Prepared, NotRun> {
            let (said, folder): (read::Case, _) = case_of(case, read::KIND)?;
            if self.form == Some(ReadForm::Tree) && said.weighting == read::Weigh::Blocks {
                return Err(NotRun {
                    why: "weights in blocks, as a tree".into(),
                });
            }
            let ready = self
                .load(&said, &folder)
                .map_err(|e| NotRun { why: e.to_string() })?;
            // What the read allocates beside the output: a cut cache joined, once for its keys and values; scores made once.
            let grown = said.layout == read::Layout::Grown;
            let joined = |rows: usize| {
                if grown && rows > read::SEGMENT {
                    rows
                } else {
                    0
                }
            };
            let mut scratch = said.sequences
                * (joined(said.held()) + joined(said.entries))
                * said.dim
                * said.activations.dtype().size_bytes();
            // Scores once, asked for or chosen.
            let combining = Combining {
                steps: Vec::new(),
                sink: None,
                weighting: weighting(said.weighting),
            };
            let sources = if said.entries > 0 { 2 } else { 1 };
            let rows = [said.own_rows(), said.rows];
            let form = match self.form {
                Some(form) => form,
                None => ReadForm::chosen(
                    &self.device.backend,
                    &ready.params,
                    &combining,
                    sources,
                    rows,
                )
                .map_err(|e| NotRun { why: e.to_string() })?,
            };
            let once = matches!(form, ReadForm::ScoresOnce { .. });
            if once {
                let room = said.window + if said.entries > 0 { said.topk } else { 0 };
                scratch += said.rows * said.heads * (room + room.div_ceil(read::BLOCK) + 2) * 4;
            }
            self.ready = Some(ready);
            Ok(Prepared {
                what: json!({
                    "form": format!("{:?}", self.form),
                    "scratch_bytes": scratch,
                    "runs": self.device.flags(),
                    "language": "Rust",
                }),
            })
        }

        fn clear(&mut self) {
            if let Some(ready) = &mut self.ready {
                ready.out = None;
            }
        }

        fn sample(&mut self, id: usize, times: &mut Times) -> Result<()> {
            let ready = self.ready.as_ref().ok_or_else(|| Error::new("not ready"))?;
            let case = &ready.case;
            let p = &ready.params;
            let desc = TensorDesc::new(p.dtype, [case.rows, case.heads * case.dim]);
            let mut out = self.device.backend.alloc_unset(&desc).map_err(told)?;
            let [queries, window_picks, entry_picks] = &ready.sets[id % BATCHES];
            let window = keyed(case, &ready.windows, case.first());
            let entries = keyed(case, &ready.entries, 0);
            let mut sources = vec![PickedSource::ascending(
                &window,
                (window_picks, case.window),
            )];
            if case.entries > 0 {
                sources.push(PickedSource::ascending(&entries, (entry_picks, case.topk)));
            }
            let combining = Combining {
                steps: Vec::new(),
                sink: Some(&ready.sink),
                weighting: weighting(case.weighting),
            };
            let backend = &self.device.backend;
            self.device.run(&ready.queue, times, |batch| {
                let queries = CacheRows {
                    buffer: queries,
                    start: 0,
                    rows: case.rows,
                };
                attend_picked_in(
                    backend, batch, self.form, p, &combining, &queries, &sources, &mut out,
                )
            })?;
            if let Some(ready) = &mut self.ready {
                ready.out = Some((id, out));
            }
            Ok(())
        }

        fn output(&mut self, id: usize, to: &Path) -> Result<()> {
            let ready = self.ready.as_ref().ok_or_else(|| Error::new("not ready"))?;
            let Some((_, out)) = ready.out.as_ref().filter(|out| out.0 == id) else {
                return Err(Error::new(format!("sample {id} wasn't the last")));
            };
            let case = &ready.case;
            let shape = vec![case.rows, case.heads * case.dim];
            output(
                to,
                &[("y", case.activations.dtype(), shape, out.to_bytes())],
            )
        }
    }

    /// The form an index engine runs its piece in: as chosen, or one asked for.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum IndexArm {
        Chosen,
        Pick(PickForm),
    }

    /// The pieces of an index of weighted heads on Metal, each alone.
    pub struct RheonIndex {
        name: &'static str,
        arm: IndexArm,
        device: Device,
        ready: Option<IndexReady>,
    }

    struct IndexReady {
        case: weighted::Case,
        /// Each set's inputs: queries and weights; scores and the mask; held and step values and gates.
        sets: Vec<Vec<Buffer>>,
        /// Each sequence's keys, in segments.
        keys: Vec<Cache>,
        /// Each set's scores for candidates, with each row's count.
        picked: Vec<Picked<Backend>>,
        counts: Buffer,
        queue: Queue,
        out: Option<(usize, Buffer)>,
    }

    impl RheonIndex {
        /// The engine `name`, which runs in `arm`, and as `flags` say.
        pub fn new(name: &'static str, arm: IndexArm, flags: Flags) -> Result<Self> {
            Ok(Self {
                name,
                arm,
                device: Device::new(Backend::new().map_err(told)?, flags)?,
                ready: None,
            })
        }

        fn load(&self, case: &weighted::Case, folder: &Path) -> Result<IndexReady> {
            let file = open(&folder.join("index.safetensors"))?;
            let get = |name: &str| {
                file.get(name)
                    .ok_or_else(|| Error::new(format!("no {name}")))
            };
            let dtype = case.activations.dtype();
            // Set `b` of `name`, `rows` rows of `width` values of `dtype` a set.
            let set =
                |name: &str, b: usize, rows: usize, width: usize, dtype: DType| -> Result<Buffer> {
                    let size = rows * width * dtype.size_bytes();
                    self.device.upload(
                        dtype,
                        &[rows, width],
                        &get(name)?.bytes()[b * size..][..size],
                    )
                };
            let (rows, mut keys) = (case.rows, Vec::new());
            let sets = (0..BATCHES)
                .map(|b| match case.piece {
                    weighted::Piece::Scores => Ok(vec![
                        set("queries", b, rows, case.heads * case.dim, dtype)?,
                        set("weights", b, rows, case.heads, dtype)?,
                    ]),
                    weighted::Piece::Pick => {
                        let mut inputs = vec![set("scores", b, rows, case.entries, DType::F32)?];
                        if case.eligible.is_some() {
                            inputs.push(set("mask", b, rows, case.entries, DType::U8)?);
                        }
                        Ok(inputs)
                    }
                    weighted::Piece::Candidates => Ok(Vec::new()),
                    weighted::Piece::Pool => {
                        let all = case.sequences * case.pooled_rows();
                        let values = set("values", b, all, case.width, DType::F32)?;
                        let gates = set("gates", b, all, case.width, DType::F32)?;
                        Ok(vec![values, gates])
                    }
                })
                .collect::<Result<_>>()?;
            if case.piece == weighted::Piece::Scores {
                let row = case.dim * dtype.size_bytes();
                let all = get("keys")?;
                for s in 0..case.sequences {
                    let own = &all.bytes()[s * case.entries * row..][..case.entries * row];
                    let segment = match case.layout {
                        weighted::Layout::Contiguous => case.entries.max(1),
                        weighted::Layout::Grown => weighted::SEGMENT,
                    };
                    let cache = (own.chunks(segment * row))
                        .map(|part| {
                            let n = part.len() / row;
                            Ok((self.device.upload(dtype, &[n, case.dim], part)?, n))
                        })
                        .collect::<Result<_>>()?;
                    keys.push(cache);
                }
            }
            let seen: Vec<u8> = match case.piece {
                weighted::Piece::Pick => vec![case.entries; rows],
                weighted::Piece::Candidates => case.seen(),
                _ => vec![0; rows],
            }
            .into_iter()
            .flat_map(|n| u32::try_from(n).unwrap_or(u32::MAX).to_le_bytes())
            .collect();
            let picked = if case.piece == weighted::Piece::Candidates {
                (0..BATCHES)
                    .map(|b| {
                        Ok(Picked {
                            scores: set("scores", b, rows, case.entries, DType::F32)?,
                            places: case.entries,
                            counts: self.device.upload(DType::U32, &[rows], &seen)?,
                            // Unread.
                            picks: self.device.upload(DType::U32, &[1], &[0; 4])?,
                        })
                    })
                    .collect::<Result<_>>()?
            } else {
                Vec::new()
            };
            Ok(IndexReady {
                case: case.clone(),
                sets,
                keys,
                picked,
                counts: self.device.upload(DType::U32, &[rows], &seen)?,
                queue: self.device.queue()?,
                out: None,
            })
        }

        /// What a sample launches, copies (a blit a span `CopyRows` copies) and allocates beside its output, as the forms record them.
        fn launches(&self, case: &weighted::Case) -> (usize, usize, usize) {
            let (rows, places) = (case.rows, case.entries);
            let threshold = |places: usize, form: Option<PickForm>| {
                let chosen = PickForm::chosen(
                    PickParams {
                        places,
                        keep: case.keep,
                        order: BlockOrder::ByPlace,
                    },
                    rows,
                );
                form.unwrap_or(chosen) == PickForm::Threshold
            };
            // A pick: one launch counting, or a start, four passes of two and the writes; their state and bins.
            let pick = |places: usize, form| {
                if threshold(places, form) {
                    (10, 0, rows * (16 + 1024))
                } else {
                    (1, 0, 0)
                }
            };
            match case.piece {
                weighted::Piece::Scores => {
                    // A launch a run of keys of a sequence, all its rows.
                    let runs = match case.layout {
                        weighted::Layout::Contiguous => 1,
                        weighted::Layout::Grown => case.entries.div_ceil(weighted::SEGMENT),
                    };
                    (case.sequences * runs, 0, 0)
                }
                weighted::Piece::Pick => pick(
                    places,
                    match self.arm {
                        IndexArm::Pick(form) => Some(form),
                        _ => None,
                    },
                ),
                weighted::Piece::Candidates => {
                    let blocks = places.div_ceil(case.block);
                    let (launches, _, scratch) = pick(blocks, None);
                    // Each row's maxima pinned: those before its newest block, +∞, those after, each a span if any.
                    let copies: usize = (case.seen().iter())
                        .map(|seen| {
                            let newest = (seen - 1) / case.block;
                            1 + usize::from(newest > 0) + usize::from(newest + 1 < blocks)
                        })
                        .sum();
                    // Maxima, the pick, a mark and the mask's places; the maxima, their pinned copy, the kept blocks and their marks, the
                    // blocks each row holds and the +∞ it pins.
                    (
                        3 + launches,
                        copies,
                        scratch + rows * blocks * 4 * 3 + rows * case.keep * 4 + rows * 4 + 4,
                    )
                }
                weighted::Piece::Pool => {
                    // Each sequence's held rows and its own, of those its groups take, for values and gates.
                    let taken = case.groups() * case.block;
                    let spans =
                        usize::from(case.held.min(taken) > 0) + usize::from(taken > case.held);
                    let gathered = case.sequences * taken;
                    let launches = usize::from(gathered > 0);
                    (
                        launches,
                        2 * case.sequences * spans,
                        2 * gathered * case.width * 4,
                    )
                }
            }
        }
    }

    impl Engine for RheonIndex {
        fn hello(&self) -> Hello {
            hello(self.name, "Metal")
        }

        fn prepare(&mut self, case: &protocol::Case) -> Result<Prepared, NotRun> {
            let (said, folder): (weighted::Case, _) = case_of(case, weighted::KIND)?;
            let fits = matches!(
                (self.arm, said.piece),
                (IndexArm::Chosen, _) | (IndexArm::Pick(_), weighted::Piece::Pick)
            );
            if !fits {
                return Err(NotRun {
                    why: format!("{:?} of {:?}", self.arm, said.piece),
                });
            }
            let ready = self
                .load(&said, &folder)
                .map_err(|e| NotRun { why: e.to_string() })?;
            let (launches, copies, scratch) = self.launches(&said);
            self.ready = Some(ready);
            Ok(Prepared {
                what: json!({
                    "arm": format!("{:?}", self.arm),
                    "launches": launches,
                    "copies": copies,
                    "scratch_bytes": scratch,
                    "runs": self.device.flags(),
                    "language": "Rust",
                }),
            })
        }

        fn clear(&mut self) {
            if let Some(ready) = &mut self.ready {
                ready.out = None;
            }
        }

        fn sample(&mut self, id: usize, times: &mut Times) -> Result<()> {
            let ready = self.ready.as_ref().ok_or_else(|| Error::new("not ready"))?;
            let case = &ready.case;
            let inputs = &ready.sets[id % BATCHES];
            let backend = &self.device.backend;
            let dtype = case.activations.dtype();
            let rows = case.rows;
            let mut out = match case.piece {
                weighted::Piece::Scores => TensorDesc::new(DType::F32, [rows, case.entries.max(1)]),
                weighted::Piece::Pick => TensorDesc::new(DType::U32, [rows, case.keep]),
                weighted::Piece::Candidates => TensorDesc::new(DType::U8, [rows, case.entries]),
                // A word stands in for a pool of no groups.
                weighted::Piece::Pool => {
                    TensorDesc::new(dtype, [(case.sequences * case.groups()).max(1), case.width])
                }
            };
            if case.piece == weighted::Piece::Candidates {
                out = TensorDesc::new(DType::U32, [1]);
            }
            let mut out = backend.alloc_unset(&out).map_err(told)?;
            let arm = self.arm;
            // Each row scores all its sequence's keys.
            let rows = case.own_rows() * ready.keys.len();
            let all = vec![usize::MAX; rows];
            let [queries, weights] = [&inputs[0], &inputs[1]].map(|buffer| CacheRows {
                buffer,
                start: 0,
                rows,
            });
            self.device
                .run(&ready.queue, times, |batch| match case.piece {
                    weighted::Piece::Scores => {
                        #[expect(clippy::cast_precision_loss, reason = "small")]
                        let scale = ((case.heads * case.dim) as f32).sqrt().recip();
                        let params = ScoreParams {
                            dtype,
                            heads: case.heads,
                            dim: case.dim,
                            scale,
                            inner: None,
                            head_sum: HeadSum::InOrder,
                            dots: DotOrder::Blocked,
                            profile: match case.profile {
                                weighted::Rounds::Replay => rheon_core::Profile::Replay,
                                weighted::Rounds::Native => rheon_core::Profile::Native,
                            },
                            places: case.entries.max(1),
                        };
                        let sequences: Vec<_> = (ready.keys.iter())
                            .map(|cache| ScoredRows {
                                rows: case.own_rows(),
                                keys: (cache.iter())
                                    .map(|(buffer, rows)| CacheRows {
                                        buffer,
                                        start: 0,
                                        rows: *rows,
                                    })
                                    .collect(),
                            })
                            .collect();
                        backend.index_scores(
                            batch, &params, &queries, &weights, &sequences, &all, &mut out,
                        )
                    }
                    weighted::Piece::Pick => {
                        let params = PickParams {
                            places: case.entries,
                            keep: case.keep,
                            order: BlockOrder::ByPlace,
                        };
                        let form = match arm {
                            IndexArm::Pick(form) => Some(form),
                            _ => None,
                        };
                        let scores = [&inputs[0], &ready.counts];
                        pick_best_in(
                            backend,
                            batch,
                            form,
                            &params,
                            scores,
                            inputs.get(1),
                            &mut out,
                        )
                    }
                    weighted::Piece::Candidates => {
                        let picked = &ready.picked[id % BATCHES];
                        let places: Vec<Place> = (0..case.sequences)
                            .map(|_| Place {
                                start: case.entries - case.own_rows(),
                                rows: case.own_rows(),
                            })
                            .collect();
                        let params = CandidateParams {
                            block: case.block,
                            keep: case.keep,
                        };
                        out = candidates::<_, rheon_core::Dense>(
                            backend,
                            batch,
                            (&params, 1),
                            picked,
                            &places,
                        )?;
                        Ok(())
                    }
                    weighted::Piece::Pool => {
                        let (w, pooled) = (case.width, case.pooled_rows());
                        let taken = case.groups() * case.block;
                        // A step completing no group gathers nothing and launches nothing.
                        if taken == 0 {
                            return Ok(());
                        }
                        let width = w * DType::F32.size_bytes();
                        let params = PoolParams {
                            dtype,
                            inputs: DType::F32,
                            width: w,
                            block: case.block,
                            from: SumFrom::Positive,
                        };
                        let grouped = TensorDesc::new(DType::F32, [case.sequences * taken, w]);
                        // As the model gathers them: each sequence's rows held before, then its own, of those its groups take.
                        let mut gathered = Vec::new();
                        for all in [&inputs[0], &inputs[1]] {
                            let parts: Vec<_> = (0..case.sequences)
                                .flat_map(|s| {
                                    let (first, held) = (s * pooled, case.held.min(taken));
                                    [
                                        CacheRows {
                                            buffer: all,
                                            start: first,
                                            rows: held,
                                        },
                                        CacheRows {
                                            buffer: all,
                                            start: first + case.held,
                                            rows: taken - held,
                                        },
                                    ]
                                })
                                .filter(|part| part.rows > 0)
                                .collect();
                            let mut into = backend.alloc_unset(&grouped)?;
                            backend.copy_rows(batch, width, &parts, &mut into)?;
                            gathered.push(into);
                        }
                        backend.pool_gated(
                            batch,
                            &params,
                            &gathered[0],
                            &gathered[1],
                            None,
                            &mut out,
                        )
                    }
                })?;
            if let Some(ready) = &mut self.ready {
                ready.out = Some((id, out));
            }
            Ok(())
        }

        fn output(&mut self, id: usize, to: &Path) -> Result<()> {
            let ready = self.ready.as_ref().ok_or_else(|| Error::new("not ready"))?;
            let Some((_, out)) = ready.out.as_ref().filter(|out| out.0 == id) else {
                return Err(Error::new(format!("sample {id} wasn't the last")));
            };
            let case = &ready.case;
            let (name, dtype, shape) = match case.piece {
                weighted::Piece::Scores => {
                    ("scores", DType::F32, vec![case.rows, case.entries.max(1)])
                }
                weighted::Piece::Pick => ("picks", DType::U32, vec![case.rows, case.keep]),
                weighted::Piece::Candidates => ("mask", DType::U8, vec![case.rows, case.entries]),
                weighted::Piece::Pool => (
                    "pooled",
                    case.activations.dtype(),
                    vec![case.sequences * case.groups(), case.width],
                ),
            };
            let bytes = if shape.contains(&0) {
                Vec::new()
            } else {
                out.to_bytes()
            };
            output(to, &[(name, dtype, shape, bytes)])
        }
    }

    pub struct RheonScan {
        name: &'static str,
        device: Device,
        ready: Option<ScanReady>,
    }

    struct ScanReady {
        case: scan::Case,
        index: PooledIndex,
        sets: Vec<Buffer>,
        pooled: Vec<Buffer>,
        queue: Queue,
        out: Option<(usize, Buffer)>,
    }

    impl RheonScan {
        /// The engine `name`, which runs as `flags` say.
        pub fn new(name: &'static str, flags: Flags) -> Result<Self> {
            Ok(Self {
                name,
                device: Device::new(Backend::new().map_err(told)?, flags)?,
                ready: None,
            })
        }

        fn load(&self, case: &scan::Case, folder: &Path) -> Result<ScanReady> {
            let i = case.index;
            let file = open(&folder.join("index.safetensors"))?;
            let get = |name: &str| {
                file.get(name)
                    .ok_or_else(|| Error::new(format!("no {name}")))
            };
            let dtype = case.activations.dtype();
            let width = i.heads * i.dim;
            let queries = get("queries")?;
            let rows = case.all_rows();
            let set = rows * width * dtype.size_bytes();
            let sets = (0..BATCHES)
                .map(|b| {
                    self.device.upload(
                        dtype,
                        &[rows, width],
                        &queries.bytes()[b * set..(b + 1) * set],
                    )
                })
                .collect::<Result<_>>()?;
            let keys = get("pooled")?;
            let key = i.dim * dtype.size_bytes();
            let mut first = 0;
            let mut pooled = Vec::new();
            for count in scan::segments(case.layout, case.blocks().max(1)) {
                let bytes = &keys.bytes()[first * key..(first + count) * key];
                pooled.push(self.device.upload(dtype, &[count, i.dim], bytes)?);
                first += count;
            }
            Ok(ScanReady {
                case: case.clone(),
                index: PooledIndex {
                    heads: i.heads,
                    dim: i.dim,
                    topk: i.topk,
                    block: i.block,
                    tail: i.tail,
                },
                sets,
                pooled,
                queue: self.device.queue()?,
                out: None,
            })
        }
    }

    impl Engine for RheonScan {
        fn hello(&self) -> Hello {
            hello(self.name, "Metal")
        }

        fn prepare(&mut self, case: &protocol::Case) -> Result<Prepared, NotRun> {
            let (said, folder): (scan::Case, _) = case_of(case, scan::KIND)?;
            let ready = self
                .load(&said, &folder)
                .map_err(|e| NotRun { why: e.to_string() })?;
            let segments = ready.pooled.len();
            self.ready = Some(ready);
            Ok(Prepared {
                what: json!({ "segments": segments, "runs": self.device.flags(), "language": "Rust" }),
            })
        }

        fn clear(&mut self) {
            if let Some(ready) = &mut self.ready {
                ready.out = None;
            }
        }

        fn sample(&mut self, id: usize, times: &mut Times) -> Result<()> {
            let ready = self.ready.as_ref().ok_or_else(|| Error::new("not ready"))?;
            let case = &ready.case;
            let dtype = case.activations.dtype();
            let pooled = || {
                (ready.pooled.iter())
                    .map(|buffer| CacheRows {
                        buffer,
                        start: 0,
                        rows: buffer.byte_len() / (case.index.dim * dtype.size_bytes()),
                    })
                    .collect()
            };
            let sequences: Vec<_> = (case.sequences().into_iter())
                .map(|[start, rows]| IndexedRows {
                    span: Span { start, rows },
                    pooled: vec![pooled()],
                })
                .collect();
            let queries = &ready.sets[id % BATCHES];
            let mut out = None;
            self.device.run(&ready.queue, times, |batch| {
                let backend = &self.device.backend;
                out = Some(pick_places(
                    backend,
                    batch,
                    dtype,
                    &ready.index,
                    queries,
                    &sequences,
                )?);
                Ok(())
            })?;
            let out = out.ok_or_else(|| Error::new("no picks"))?;
            if let Some(ready) = &mut self.ready {
                ready.out = Some((id, out));
            }
            Ok(())
        }

        fn output(&mut self, id: usize, to: &Path) -> Result<()> {
            let ready = self.ready.as_ref().ok_or_else(|| Error::new("not ready"))?;
            let Some((_, out)) = ready.out.as_ref().filter(|out| out.0 == id) else {
                return Err(Error::new(format!("sample {id} wasn't the last")));
            };
            let shape = vec![ready.case.all_rows(), ready.case.picks()];
            output(to, &[("picks", DType::U32, shape, out.to_bytes())])
        }
    }
}

/// The disk bytes that the system charges this process with so far, where it says.
#[cfg(target_os = "macos")]
fn disk_read() -> Option<u64> {
    let mut info: libc::rusage_info_v2 = unsafe_zeroed();
    // SAFETY: `info` is a `rusage_info_v2`, as the flavor says, and the call writes no more than it.
    let done = unsafe {
        libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V2,
            std::ptr::from_mut(&mut info).cast(),
        )
    };
    (done == 0).then_some(info.ri_diskio_bytesread)
}

#[cfg(not(target_os = "macos"))]
const fn disk_read() -> Option<u64> {
    None
}

/// A `rusage_info_v2` of zeros, which is a valid value of it.
#[cfg(target_os = "macos")]
fn unsafe_zeroed() -> libc::rusage_info_v2 {
    // SAFETY: it is plain numbers, all of which may be zero.
    unsafe { std::mem::zeroed() }
}

/// One read: a row's file and place there, and where its bytes go in the sample's output.
#[derive(Clone, Copy)]
struct Asked {
    file: usize,
    at: u64,
    out: usize,
}

/// Reads of table rows, of `size` bytes around each row (or the row alone), by `threads` threads.
pub struct RheonRows {
    name: String,
    size: usize,
    threads: usize,
    ready: Option<RowsReady>,
}

struct RowsReady {
    case: table::Case,
    layout: table::Layout,
    files: Arc<Vec<Shard>>,
    /// Every sample's places.
    places: Vec<usize>,
    workers: Vec<mpsc::Sender<Arc<Job>>>,
    done: mpsc::Receiver<std::io::Result<()>>,
    out: Option<(usize, Vec<u8>)>,
    /// Bytes asked for and rows read since it got ready, and the disk bytes before.
    asked: u64,
    rows: u64,
    before: Option<u64>,
}

/// An open shard: the file, where its rows start, and its length.
struct Shard {
    file: File,
    len: u64,
}

/// A sample's reads, which workers take one at a time.
struct Job {
    asked: Vec<Asked>,
    next: AtomicUsize,
    /// Bytes read, as asked of the system.
    read: std::sync::atomic::AtomicU64,
    out: std::sync::Mutex<Vec<u8>>,
}

impl RheonRows {
    /// The engine that reads `size` bytes around each row, or the row alone if that's its size, by `threads` threads.
    pub fn new(size: usize, threads: usize) -> Self {
        Self {
            name: format!("rheon-reads-{size}-{threads}"),
            size,
            threads: threads.max(1),
            ready: None,
        }
    }

    fn load(&self, case: &table::Case, folder: &Path) -> Result<RowsReady> {
        let layout = case.tables.layout()?;
        let files = (layout.files.iter())
            .map(|path| {
                let file = File::open(path)?;
                skip_cache(&file)?;
                let len = file.metadata()?.len();
                table::evict(&file, len)?;
                Ok(Shard { file, len })
            })
            .collect::<Result<Vec<_>>>()?;
        let files = Arc::new(files);
        let places = table::places(folder)?;
        let (done_tx, done) = mpsc::channel();
        let (row_bytes, size) = (layout.row_bytes, self.size);
        let workers = (0..self.threads)
            .map(|_| {
                let (tx, rx) = mpsc::channel::<Arc<Job>>();
                let (files, done) = (Arc::clone(&files), done_tx.clone());
                thread::spawn(move || {
                    for job in rx {
                        let _ = done.send(work(&job, &files, row_bytes, size));
                    }
                });
                tx
            })
            .collect();
        Ok(RowsReady {
            case: case.clone(),
            layout,
            files,
            places,
            workers,
            done,
            out: None,
            asked: 0,
            rows: 0,
            before: disk_read(),
        })
    }
}

/// Reads what `job` asks, until none is left: each row's bytes, or the `size` bytes around them, aligned to the file.
fn work(job: &Job, files: &[Shard], row_bytes: usize, size: usize) -> std::io::Result<()> {
    let mut buffer = vec![0; size.max(row_bytes) * 2];
    loop {
        let at = job.next.fetch_add(1, Ordering::Relaxed);
        let Some(asked) = job.asked.get(at) else {
            return Ok(());
        };
        let shard = &files[asked.file];
        let start = asked.at;
        let (from, len) = if size <= row_bytes {
            (start, row_bytes)
        } else {
            let size = size as u64;
            let from = start / size * size;
            let to = (start + row_bytes as u64).div_ceil(size) * size;
            (from, usize::try_from(to - from).unwrap_or(usize::MAX))
        };
        let len = len.min(usize::try_from(shard.len - from).unwrap_or(len));
        shard.file.read_exact_at(&mut buffer[..len], from)?;
        job.read.fetch_add(len as u64, Ordering::Relaxed);
        let offset = usize::try_from(start - from).unwrap_or(0);
        let mut out = job
            .out
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        out[asked.out..asked.out + row_bytes].copy_from_slice(&buffer[offset..offset + row_bytes]);
    }
}

impl Engine for RheonRows {
    fn hello(&self) -> Hello {
        hello(&self.name, "disk")
    }

    fn prepare(&mut self, case: &protocol::Case) -> Result<Prepared, NotRun> {
        let (said, folder): (table::Case, _) = case_of(case, table::KIND)?;
        let ready = self
            .load(&said, &folder)
            .map_err(|e| NotRun { why: e.to_string() })?;
        self.ready = Some(ready);
        Ok(Prepared {
            what: json!({
                "read_bytes": self.size,
                "threads": self.threads,
                "past_the_cache": cfg!(target_os = "macos"),
                "cache_dropped_when_ready": cfg!(target_os = "macos"),
                "language": "Rust",
            }),
        })
    }

    fn clear(&mut self) {
        if let Some(ready) = &mut self.ready {
            ready.out = None;
        }
    }

    fn sample(&mut self, id: usize, _: &mut Times) -> Result<()> {
        let ready = self.ready.as_mut().ok_or_else(|| Error::new("not ready"))?;
        let layout = &ready.layout;
        let each = ready.case.token_rows * layout.tables.len();
        let places = ready.places.get(id * each..(id + 1) * each);
        let places = places.ok_or_else(|| Error::new(format!("no sample {id}")))?;
        let asked: Vec<Asked> = (places.iter().enumerate())
            .map(|(i, &p)| {
                let (file, at) = layout.place(p);
                Asked {
                    file,
                    at,
                    out: i * layout.row_bytes,
                }
            })
            .collect();
        let rows = asked.len();
        let job = Arc::new(Job {
            asked,
            next: AtomicUsize::new(0),
            read: std::sync::atomic::AtomicU64::new(0),
            out: std::sync::Mutex::new(vec![0; rows * layout.row_bytes]),
        });
        for worker in &ready.workers {
            worker
                .send(Arc::clone(&job))
                .map_err(|_| Error::new("a reader is gone"))?;
        }
        for _ in &ready.workers {
            ready
                .done
                .recv()
                .map_err(|_| Error::new("a reader is gone"))??;
        }
        let read = std::mem::take(
            &mut *job
                .out
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        ready.rows += rows as u64;
        ready.asked += job.read.load(Ordering::Relaxed);
        ready.out = Some((id, read));
        Ok(())
    }

    fn output(&mut self, id: usize, to: &Path) -> Result<()> {
        let ready = self.ready.as_ref().ok_or_else(|| Error::new("not ready"))?;
        let Some((_, read)) = ready.out.as_ref().filter(|out| out.0 == id) else {
            return Err(Error::new(format!("sample {id} wasn't the last")));
        };
        let row = ready.layout.row_bytes;
        output(
            to,
            &[(
                "rows",
                rheon_core::DType::U8,
                vec![read.len() / row, row],
                read.clone(),
            )],
        )
    }

    #[expect(clippy::cast_precision_loss, reason = "counts")]
    fn counters(&self) -> BTreeMap<String, f64> {
        let Some(ready) = &self.ready else {
            return BTreeMap::new();
        };
        let rows = ready.rows.max(1) as f64;
        let mut counters = BTreeMap::from([
            ("rows".into(), ready.rows as f64),
            ("bytes read a row".into(), ready.asked as f64 / rows),
            ("files".into(), ready.files.len() as f64),
        ]);
        if let Some((now, before)) = disk_read().zip(ready.before) {
            let disk = now.saturating_sub(before) as f64;
            counters.insert("disk bytes charged a row".into(), disk / rows);
        }
        counters
    }
}
