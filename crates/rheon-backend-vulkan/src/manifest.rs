//! Pipeline identities for strict builds.

use super::{Kernel, MODULES};
use sha2::{Digest as _, Sha256};
use std::fmt::Write as _;

/// Compare the bytes consumed by the pipeline constructors, even after a cached build.
#[test]
fn embedded_shaders_match_manifest() {
    let mut entries = Vec::new();
    for (prefix, stages) in ["", "grouped-"].into_iter().zip(MODULES) {
        for (stage, bytes) in ["prep", "input", "act", "down"].into_iter().zip(stages) {
            entries.push((format!("{prefix}{stage}.spv"), Sha256::digest(bytes)));
        }
    }
    for kernel in Kernel::ALL {
        let name = match kernel {
            Kernel::Base => "base",
            Kernel::Streams => "streams",
            Kernel::Index => "index",
            Kernel::Recurrent => "ssm",
            Kernel::Copy => "copy",
            Kernel::Attention => "attn",
            Kernel::Matrix => "matrix",
            Kernel::Route => "route",
            Kernel::Training => "training",
            Kernel::AttentionBack => "attention_back",
        };
        entries.push((format!("{name}.spv"), Sha256::digest(kernel.module())));
    }
    entries.sort_unstable();
    let mut actual = String::new();
    for (name, digest) in entries {
        writeln!(actual, "{digest:x}  {name}").unwrap();
    }
    assert_eq!(actual, include_str!("../kernels/modules.sha256"));
}
