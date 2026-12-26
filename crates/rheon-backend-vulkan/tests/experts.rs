//! Fused expert checks against the CPU, and a serving latency measurement.
#![cfg(target_os = "linux")]

use rheon_backend_cpu::Backend as Cpu;
use rheon_backend_vulkan::{Backend as Gpu, TilePicks, Vulkan};
use rheon_devices::{Opens as _, Purpose};
use rheon_quant_mlx::testing::experts;
use std::{env, sync::Arc};

#[test]
#[ignore = "needs a Vulkan device"]
fn real_shapes_are_the_cpus() {
    let cpu = Arc::new(Cpu::new());
    let gpu = Gpu::new().unwrap();
    experts::real_shapes_on(&Arc::new(gpu.clone()), &cpu);

    gpu.keep_freed(Purpose::Experts.freed_kept());
    let grouped = gpu.with_min_picks_per_tile(TilePicks::new(1).unwrap());
    experts::real_shapes_on(&Arc::new(grouped), &cpu);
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
    let mut gpu = Vulkan::ordinal(0);
    if let Ok(value) = env::var("MIN_PICKS_PER_TILE") {
        let picks = value.parse().unwrap();
        gpu = gpu.with_min_picks_per_tile(TilePicks::new(picks).unwrap());
    }
    println!("{gpu:?}");
    let (backend, ()) = gpu.open(Purpose::Experts).unwrap();
    experts::time_calls(&backend);
}
