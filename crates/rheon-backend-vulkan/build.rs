//! Build and validate the compute modules for the Linux backend.

use std::{env, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=kernels");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rerun-if-env-changed=PATH");
        let status = Command::new("python3")
            .arg("kernels/compile.py")
            .arg(env::var_os("OUT_DIR").expect("Cargo build directory"))
            .status()
            .expect("building Vulkan shaders needs python3, glslang and SPIRV-Tools");
        assert!(
            status.success(),
            "Vulkan shader compilation or validation failed"
        );
    }
}
