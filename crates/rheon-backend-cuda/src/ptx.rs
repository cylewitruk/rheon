//! The CUDA translation unit and its compilation without a driver or context.

use cudarc::nvrtc::{self, CompileOptions, Ptx};
use rheon_core::{Error, Result};

/// The kernels' sources, compiled together.
pub const SOURCES: &[&str] = &[
    include_str!("../kernels/base.cu"),
    include_str!("../kernels/choose.cu"),
    include_str!("../kernels/affine.cu"),
    include_str!("../kernels/warp.cu"),
    include_str!("../kernels/projections.cu"),
    include_str!("../kernels/escaped.cu"),
    include_str!("../kernels/ssm.cu"),
    include_str!("../kernels/attn.cu"),
    include_str!("../kernels/latent.cu"),
    include_str!("../kernels/residual.cu"),
    include_str!("../kernels/fp.cu"),
    include_str!("../kernels/index.cu"),
    include_str!("../kernels/reductions.cu"),
    include_str!("../kernels/streams.cu"),
    include_str!("../kernels/routed.cu"),
    include_str!("../kernels/parallel.cu"),
    include_str!("../kernels/stream.cu"),
    include_str!("../kernels/embed.cu"),
];

/// Identical numerical options for the runtime and off-device NVRTC check.
pub fn flags(architecture: &str) -> Vec<String> {
    vec![
        "--ftz=false".into(),
        "--prec-sqrt=true".into(),
        "--prec-div=true".into(),
        "--fmad=false".into(),
        format!("--gpu-architecture={architecture}"),
    ]
}

/// Compile for a virtual architecture such as `compute_89` with the backend's rounding rules.
pub fn compile(architecture: &str) -> Result<Ptx> {
    // SAFETY: it only tries to load the compiler's library.
    if !unsafe { nvrtc::sys::is_culib_present() } {
        return Err(Error::Backend("no NVRTC to compile CUDA kernels".into()));
    }
    let options = CompileOptions {
        options: flags(architecture),
        ..CompileOptions::default()
    };
    let source = SOURCES.join("\n");
    nvrtc::compile_ptx_with_opts(source, options)
        .map_err(|e| Error::Backend(format!("compiling CUDA kernels: {e}")))
}
