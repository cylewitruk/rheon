//! Kernels, compiled for the device by NVRTC the first time one is needed, and the launches of them.

use std::{
    collections::HashMap,
    ffi::c_void,
    ptr,
    sync::{Arc, Mutex, OnceLock, PoisonError},
};

use cudarc::{
    driver::{CudaFunction, CudaModule, result},
    nvrtc::{self, CompileOptions},
};
use rheon_core::{Error, Result};
use rheon_queue::access::Use;

use crate::{
    device::{Device, Stream, failed},
    memory::Allocation,
};

/// The kernels' sources, compiled together.
const SOURCES: &[&str] = &[
    include_str!("../kernels/base.cu"),
    include_str!("../kernels/choose.cu"),
    include_str!("../kernels/affine.cu"),
    include_str!("../kernels/escaped.cu"),
    include_str!("../kernels/ssm.cu"),
    include_str!("../kernels/attn.cu"),
    include_str!("../kernels/latent.cu"),
    include_str!("../kernels/residual.cu"),
    include_str!("../kernels/fp.cu"),
    include_str!("../kernels/index.cu"),
    include_str!("../kernels/embed.cu"),
];

/// Threads in a block of a launch over values.
pub const BLOCK: u32 = 256;

/// The device's kernels, compiled once.
#[derive(Debug, Default)]
pub struct Kernels {
    module: OnceLock<std::result::Result<Arc<CudaModule>, String>>,
    functions: Mutex<HashMap<&'static str, CudaFunction>>,
    /// A kernel that fails.
    #[cfg(test)]
    broken: Mutex<Option<&'static str>>,
}

impl Kernels {
    /// Compiles the kernels, if they haven't been: so that a host without the compiler, or a device it can't compile for, fails
    /// when the backend starts.
    pub fn prewarm(&self, device: &Device) -> Result<()> {
        let module = self
            .module
            .get_or_init(|| compile(device).map_err(|e| e.to_string()));
        module
            .as_ref()
            .map(|_| ())
            .map_err(|e| Error::Backend(e.clone()))
    }

    /// Makes kernel `name` fail from now on.
    #[cfg(all(test, feature = "quant-mlx"))]
    pub fn break_kernel(&self, name: &'static str) {
        *self.broken.lock().unwrap_or_else(PoisonError::into_inner) = Some(name);
    }

    /// Kernel `name`, compiling the kernels first if they haven't been.
    pub fn function(&self, device: &Device, name: &'static str) -> Result<CudaFunction> {
        #[cfg(test)]
        if *self.broken.lock().unwrap_or_else(PoisonError::into_inner) == Some(name) {
            return Err(Error::Backend(format!("{name} is broken")));
        }
        let mut functions = self
            .functions
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(function) = functions.get(name) {
            return Ok(function.clone());
        }
        let module = self
            .module
            .get_or_init(|| compile(device).map_err(|e| e.to_string()));
        let module = module.as_ref().map_err(|e| Error::Backend(e.clone()))?;
        let function = module
            .load_function(name)
            .map_err(|e| failed(&format!("kernel {name}"), e))?;
        functions.insert(name, function.clone());
        Ok(function)
    }
}

/// Compiles every source for the device's architecture: no fast math, and no contraction to fused multiply-adds, so that the
/// kernels compute what they say in the order they say it.
fn compile(device: &Device) -> Result<Arc<CudaModule>> {
    // SAFETY: it only tries to load the compiler's library.
    if !unsafe { nvrtc::sys::is_culib_present() } {
        return Err(Error::Backend("no NVRTC to compile CUDA kernels".into()));
    }
    let context = device.context();
    let (major, minor) = context
        .compute_capability()
        .map_err(|e| failed("device", e))?;
    let options = CompileOptions {
        ftz: Some(false),
        prec_sqrt: Some(true),
        prec_div: Some(true),
        fmad: Some(false),
        use_fast_math: Some(false),
        options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
        ..CompileOptions::default()
    };
    let source = SOURCES.join("\n");
    let ptx = nvrtc::compile_ptx_with_opts(source, options)
        .map_err(|e| Error::Backend(format!("compiling CUDA kernels: {e}")))?;
    context
        .load_module(ptx)
        .map_err(|e| failed("loading kernels", e))
}

/// An argument of a launch.
#[derive(Clone, Debug)]
pub enum Arg {
    /// An allocation the kernel reads.
    In(Arc<Allocation>),
    /// An allocation the kernel writes, and may read.
    Out(Arc<Allocation>),
    /// An allocation the kernel reads, from a byte on.
    At(Arc<Allocation>, usize),
    /// An allocation the kernel writes, from a byte on.
    OutAt(Arc<Allocation>, usize),
    /// An allocation the kernel reads through addresses in a table: claimed, and not a parameter.
    Held(Arc<Allocation>),
    /// No allocation: a null pointer.
    Null,
    U32(u32),
    U64(u64),
    F32(f32),
}

/// A launch of a kernel: its device, grid and block, and its arguments in order.
#[derive(Debug)]
pub struct Launch {
    pub device: Arc<Device>,
    pub function: CudaFunction,
    pub grid: u32,
    pub block: u32,
    pub args: Vec<Arg>,
}

impl Launch {
    /// A launch on `device` of `blocks` blocks. Fails if the device's grids aren't that wide.
    fn new(
        device: &Arc<Device>,
        function: CudaFunction,
        blocks: u64,
        args: Vec<Arg>,
    ) -> Result<Self> {
        let grid = u32::try_from(blocks)
            .ok()
            .filter(|&grid| grid <= device.max_grid())
            .ok_or_else(|| Error::Shape(format!("{blocks} blocks in one launch")))?;
        Ok(Self {
            device: Arc::clone(device),
            function,
            grid,
            block: BLOCK,
            args,
        })
    }

    /// A launch of `blocks` blocks of `threads` threads.
    pub fn blocks(
        device: &Arc<Device>,
        function: CudaFunction,
        blocks: u64,
        threads: u32,
        args: Vec<Arg>,
    ) -> Result<Self> {
        if threads == 0 || threads > 1024 {
            return Err(Error::Shape(format!("{threads} threads in a block")));
        }
        Ok(Self {
            block: threads,
            ..Self::new(device, function, blocks, args)?
        })
    }

    /// A launch with a thread for each of `n` values.
    pub fn over(
        device: &Arc<Device>,
        function: CudaFunction,
        n: u64,
        args: Vec<Arg>,
    ) -> Result<Self> {
        Self::new(device, function, n.div_ceil(u64::from(BLOCK)), args)
    }

    /// A launch with a block of threads for each of `rows` rows.
    pub fn rows(
        device: &Arc<Device>,
        function: CudaFunction,
        rows: u64,
        args: Vec<Arg>,
    ) -> Result<Self> {
        Self::new(device, function, rows, args)
    }

    /// The allocations that it uses, and how.
    pub fn uses(&self) -> impl Iterator<Item = (&Arc<Allocation>, Use)> {
        self.args.iter().filter_map(|arg| match arg {
            Arg::In(allocation) | Arg::At(allocation, _) | Arg::Held(allocation) => {
                Some((allocation, Use::Read))
            }
            Arg::Out(allocation) | Arg::OutAt(allocation, _) => Some((allocation, Use::Write)),
            Arg::Null | Arg::U32(_) | Arg::U64(_) | Arg::F32(_) => None,
        })
    }

    /// Puts the launch on `stream`.
    pub fn encode(&self, stream: &Stream) -> Result<()> {
        if self.grid == 0 {
            return Ok(());
        }
        // Each argument in a slot of its own, as wide as any; the driver reads as many bytes of each as the kernel's parameter has.
        let mut slots: Vec<u64> = self
            .args
            .iter()
            .filter_map(|arg| match arg {
                Arg::In(allocation) | Arg::Out(allocation) => Some(allocation.address()),
                Arg::At(allocation, at) | Arg::OutAt(allocation, at) => {
                    Some(allocation.address() + *at as u64)
                }
                Arg::Held(_) => None,
                Arg::Null => Some(0),
                Arg::U32(v) => Some(u64::from(*v)),
                Arg::U64(v) => Some(*v),
                Arg::F32(v) => Some(u64::from(v.to_bits())),
            })
            .collect();
        let mut params: Vec<*mut c_void> = slots
            .iter_mut()
            .map(|slot| ptr::from_mut(slot).cast())
            .collect();
        // SAFETY: the function is alive while its module is, which `function` holds; each parameter points to a little-endian slot
        // holding its value, alive until the call returns, which copies them; the allocations are granted to the part until the device
        // has finished it.
        unsafe {
            result::launch_kernel(
                self.function.cu_function(),
                (self.grid, 1, 1),
                (self.block, 1, 1),
                0,
                stream.raw(),
                &mut params,
            )
        }
        .map_err(|e| failed("launch", e))
    }
}
