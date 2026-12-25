//! Fused expert checks against the CPU, and a serving latency measurement.
#![cfg(target_os = "linux")]

use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_vulkan::Backend as Gpu;
use rheon_core::prepare::Prepare as _;
use rheon_quant_mlx::testing::experts;
use rheon_settings::Layers;
use std::{env, sync::Arc};

#[test]
#[ignore = "needs a Vulkan device"]
fn real_shapes_are_the_cpus() {
    let cpu = Arc::new(Cpu::new());
    let gpu = Gpu::new().unwrap();
    experts::real_shapes_on(&Arc::new(gpu.clone()), &cpu);

    let mut settings = Layers::new()
        .change("vulkan.min_picks_per_tile=1")
        .unwrap()
        .settings()
        .unwrap();
    let tuning = Gpu::settings(&mut settings, true).unwrap();
    let (grouped, ()) = gpu.prepare(&tuning).unwrap();
    experts::real_shapes_on(&grouped, &cpu);
}

#[test]
#[ignore = "needs a Vulkan device"]
fn experts_are_the_cpus() {
    experts::experts_on(&Arc::new(Gpu::new().unwrap()), &Arc::new(Cpu::new()));
}

/// Measure with the default freed-memory cache. Set `MIN_PICKS_PER_TILE` to exercise grouping.
#[test]
#[ignore = "a timing, not a check"]
fn time_calls() {
    let mut layers = Layers::new();
    if let Ok(value) = env::var("MIN_PICKS_PER_TILE") {
        layers = layers
            .change(&format!("vulkan.min_picks_per_tile={value}"))
            .unwrap();
    }
    let mut settings = layers.settings().unwrap();
    let tuning = Gpu::settings(&mut settings, true).unwrap();
    let (backend, ()) = Gpu::new().unwrap().prepare(&tuning).unwrap();
    println!("settings {:?}", settings.as_read());
    experts::time_calls(&backend);
}
