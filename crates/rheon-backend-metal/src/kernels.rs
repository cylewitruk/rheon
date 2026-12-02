//! MLX's kernels, compiled when they are first used.

use std::{
    borrow::Cow,
    collections::HashMap,
    fmt::{self, Write as _},
    sync::{Mutex, PoisonError},
};

use objc2::{
    available,
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCompileOptions, MTLComputePipelineState, MTLDevice, MTLLanguageVersion, MTLLibrary as _,
    MTLMathFloatingPointFunctions, MTLMathMode,
};
use rheon_core::{Error, Result};

/// A compiled kernel.
pub type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// Embeds headers by their path below MLX's kernels.
macro_rules! headers {
    ($($path:literal),* $(,)?) => {
        &[$(($path, include_str!(concat!("../vendor/mlx/kernels/", $path)))),*]
    };
}

/// MLX's license, which has to come with its kernels, also in binaries.
const LICENSE: &str = include_str!("../vendor/mlx/LICENSE");

const HEADERS: &[(&str, &str)] = headers![
    "bf16.h",
    "bf16_math.h",
    "complex.h",
    "defines.h",
    "logging.h",
    "quantized.h",
    "quantized_utils.h",
    "steel/defines.h",
    "steel/gemm/gemm.h",
    "steel/gemm/kernels/steel_gemm_splitk.h",
    "steel/gemm/loader.h",
    "steel/gemm/mma.h",
    "steel/gemm/params.h",
    "steel/gemm/transforms.h",
    "steel/utils.h",
    "steel/utils/integral_constant.h",
    "steel/utils/type_traits.h",
    "utils.h",
];

/// A change to a header, where MLX's code isn't defined. Neither changes an answer.
struct Patch {
    path: &'static str,
    old: &'static str,
    new: &'static str,
}

const PATCHES: &[Patch] = &[
    // `qmv_impl` moves the last tile back over outputs that another SIMD group writes too.
    Patch {
        path: "quantized.h",
        old: "      if (simd_lid == 0) {
        y[row] = static_cast<T>(result[row]);
      }
    }
  }
}

// Affine analog of fp_qmv_wide.",
        new: "      if (simd_lid == 0 && used_out_row + row >= out_row) {
        y[row] = static_cast<T>(result[row]);
      }
    }
  }
}

// Affine analog of fp_qmv_wide.",
    },
    // `qvm_impl` reads the weights of lanes without an input.
    Patch {
        path: "quantized.h",
        old: "  thread vec_w w_local;\n",
        new: "  thread vec_w w_local = {};\n",
    },
];

/// Where MLX's headers include each other from.
const PREFIX: &str = "#include \"mlx/backend/metal/kernels/";

/// The headers that define a family of kernels, in the order MLX includes them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Family {
    /// Quantized products.
    Quantized,
    /// The sum of a product's parts.
    SplitSum,
}

impl Family {
    const fn roots(self) -> &'static [&'static str] {
        match self {
            Self::Quantized => &[
                "utils.h",
                "steel/gemm/gemm.h",
                "quantized_utils.h",
                "quantized.h",
            ],
            Self::SplitSum => &[
                "utils.h",
                "steel/gemm/gemm.h",
                "steel/gemm/kernels/steel_gemm_splitk.h",
            ],
        }
    }
}

/// One instance of a kernel template.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Kernel {
    family: Family,
    template: &'static str,
    arguments: String,
}

impl Kernel {
    /// Instance `template<arguments>`.
    pub fn new(family: Family, template: &'static str, arguments: &[String]) -> Self {
        Self {
            family,
            template,
            arguments: arguments.join(", "),
        }
    }

    /// Source that defines this instance as the function [`NAME`].
    fn source(&self) -> Result<String> {
        let mut source = format!("/*\n{LICENSE}*/\n");
        let mut included = Vec::new();
        for root in self.family.roots() {
            include(root, &mut included, &mut source)?;
        }
        writeln!(
            source,
            "\ntemplate [[host_name(\"{NAME}\")]] [[kernel]] decltype({self}) {self};"
        )
        .map_err(|e| Error::Backend(e.to_string()))?;
        Ok(source)
    }
}

impl fmt::Display for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}<{}>", self.template, self.arguments)
    }
}

const NAME: &str = "rheon_kernel";

/// Threads in a SIMD group.
const SIMD: usize = 32;

/// Appends header `path` after those it includes, each once, without the includes that this resolves.
fn include(path: &str, included: &mut Vec<String>, out: &mut String) -> Result<()> {
    if included.iter().any(|done| done == path) {
        return Ok(());
    }
    included.push(path.into());
    let (_, text) = HEADERS
        .iter()
        .find(|(name, _)| *name == path)
        .ok_or_else(|| Error::Backend(format!("no header {path}")))?;
    let mut text = Cow::Borrowed(*text);
    for patch in PATCHES.iter().filter(|patch| patch.path == path) {
        if text.matches(patch.old).count() != 1 {
            return Err(Error::Backend(format!("a patch to {path} doesn't apply")));
        }
        text = text.replace(patch.old, patch.new).into();
    }
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(PREFIX) {
            include(rest.trim_end().trim_end_matches('"'), included, out)?;
        } else if line.trim() != "#pragma once" {
            out.push_str(line);
            out.push('\n');
        }
    }
    Ok(())
}

/// The kernels compiled so far for one device.
#[derive(Debug)]
pub struct Kernels {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    compiled: Mutex<HashMap<Kernel, Pipeline>>,
}

impl Kernels {
    /// No kernels yet.
    pub fn new(device: Retained<ProtocolObject<dyn MTLDevice>>) -> Self {
        Self {
            device,
            compiled: Mutex::default(),
        }
    }

    /// `kernel`, compiled.
    pub fn get(&self, kernel: Kernel) -> Result<Pipeline> {
        let mut compiled = self.compiled.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(pipeline) = compiled.get(&kernel) {
            return Ok(pipeline.clone());
        }
        let pipeline = autoreleasepool(|_| self.compile(&kernel))?;
        compiled.insert(kernel, pipeline.clone());
        Ok(pipeline)
    }

    fn compile(&self, kernel: &Kernel) -> Result<Pipeline> {
        let failed =
            |why: &dyn fmt::Display| Error::Backend(format!("can't compile {kernel}: {why}"));
        if !available!(macos = 15.0) {
            return Err(Error::Unsupported("Metal kernels before macOS 15"));
        }
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version3_2);
        options.setMathMode(MTLMathMode::Safe);
        options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        let source = NSString::from_str(&kernel.source()?);
        let library = self
            .device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .map_err(|e| failed(&e.localizedDescription()))?;
        let function = library
            .newFunctionWithName(&NSString::from_str(NAME))
            .ok_or_else(|| failed(&"no such function"))?;
        let pipeline = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| failed(&e.localizedDescription()))?;
        // MLX's kernels divide their work by this width.
        if pipeline.threadExecutionWidth() != SIMD {
            return Err(Error::Unsupported("GPUs whose SIMD groups aren't 32 wide"));
        }
        Ok(pipeline)
    }
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use super::{Family, HEADERS, Kernel, PATCHES};

    #[test]
    fn vendored_files_match_their_checksums() {
        let vendor = concat!(env!("CARGO_MANIFEST_DIR"), "/vendor/mlx");
        let check = Command::new("/usr/bin/shasum")
            .args(["-a", "256", "-c", "--strict", "SHA256SUMS"])
            .current_dir(vendor)
            .output()
            .unwrap();
        assert!(
            check.status.success(),
            "{}",
            String::from_utf8_lossy(&check.stdout)
        );
        let sums = include_str!("../vendor/mlx/SHA256SUMS");
        let listed: Vec<_> = sums
            .lines()
            .filter_map(|line| line.split_once("  kernels/"))
            .map(|(_, path)| path)
            .collect();
        let embedded: Vec<_> = HEADERS.iter().map(|(path, _)| *path).collect();
        assert_eq!(listed, embedded);
    }

    #[test]
    fn sources_are_patched() {
        let kernel = Kernel::new(Family::Quantized, "some_kernel", &["float".into()]);
        let source = kernel.source().unwrap();
        for fixed in [
            "simd_lid == 0 && used_out_row + row >= out_row",
            "thread vec_w w_local = {};",
        ] {
            assert_eq!(source.matches(fixed).count(), 1, "{fixed}");
        }
        for patch in PATCHES {
            assert_ne!(patch.old, patch.new);
            assert_eq!(source.matches(patch.old).count(), 0, "{}", patch.old);
            assert_eq!(source.matches(patch.new).count(), 1, "{}", patch.new);
        }
    }

    #[test]
    fn sources_hold_each_header_once_and_the_instance() {
        for family in [Family::Quantized, Family::SplitSum] {
            let kernel = Kernel::new(
                family,
                "some_kernel",
                &["float", "64", "true"].map(String::from),
            );
            let source = kernel.source().unwrap();
            assert!(source.contains("Permission is hereby granted"));
            assert!(!source.contains("#include \""));
            assert_eq!(source.matches("typedef bfloat bfloat16_t;").count(), 1);
            assert_eq!(source.matches("struct BlockLoader {").count(), 1);
            assert!(source.ends_with(
                "template [[host_name(\"rheon_kernel\")]] [[kernel]] decltype(some_kernel<float, 64, true>) \
                 some_kernel<float, 64, true>;\n"
            ));
        }
    }
}
