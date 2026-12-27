//! The CUDA translation unit and its compilation without a driver or context.

use cudarc::nvrtc::{self, CompileOptions, Ptx};
/// The CUDA compiler was unavailable or rejected the translation unit.
#[derive(Debug, thiserror::Error)]
pub enum CompileError {
    /// The NVRTC library could not be loaded.
    #[error("no NVRTC to compile CUDA kernels")]
    Missing,
    /// NVRTC failed for the selected virtual architecture.
    #[error("compiling CUDA kernels for {architecture}: {source}")]
    Compile {
        /// Target virtual architecture.
        architecture: String,
        /// NVRTC stage, result and available compiler output.
        source: nvrtc::CompileError,
    },
}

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
    rheon_gpu_backward::SOURCE,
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
pub fn compile(architecture: &str) -> Result<Ptx, CompileError> {
    // SAFETY: it only tries to load the compiler's library.
    let present = unsafe { nvrtc::sys::is_culib_present() };
    translate(architecture, present, nvrtc::compile_ptx_with_opts)
}

/// Compiles the translation unit if the compiler library was found.
fn translate(
    architecture: &str,
    present: bool,
    compile: impl FnOnce(String, CompileOptions) -> Result<Ptx, nvrtc::CompileError>,
) -> Result<Ptx, CompileError> {
    if !present {
        return Err(CompileError::Missing);
    }
    let options = CompileOptions {
        options: flags(architecture),
        ..CompileOptions::default()
    };
    let source = SOURCES.join("\n");
    compile(source, options).map_err(|e| CompileError::Compile {
        architecture: architecture.into(),
        source: e,
    })
}

#[cfg(test)]
mod tests {
    use super::{CompileError, translate};
    use cudarc::nvrtc::{self, result::NvrtcError, sys::nvrtcResult};
    use std::{assert_matches, ffi::CString};

    /// Loading NVRTC and compiling for a target fail independently of a device.
    #[test]
    fn compiler_diagnostics_survive_translation() {
        let missing = translate("compute_89", false, |_, _| unreachable!());
        assert_matches!(missing, Err(CompileError::Missing));

        let result = translate("compute_89", true, |_, options| {
            Err(nvrtc::CompileError::CompileError {
                nvrtc: NvrtcError(nvrtcResult::NVRTC_ERROR_COMPILATION),
                options: options.options,
                log: CString::new("diagnostic").unwrap(),
            })
        });
        let Err(CompileError::Compile {
            architecture,
            source,
        }) = result
        else {
            panic!("lost compiler failure");
        };
        assert_eq!(architecture, "compute_89");
        assert_matches!(source, nvrtc::CompileError::CompileError {
            nvrtc: NvrtcError(nvrtcResult::NVRTC_ERROR_COMPILATION), log, ..
        } if log.as_bytes() == b"diagnostic");
    }
}
