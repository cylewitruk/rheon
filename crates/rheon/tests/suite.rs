//! The crate's tests, one binary: each builds the engine's generic code, so one for each file would build it as many times. A file
//! left out here isn't run.

#[cfg(all(feature = "testing", feature = "backend-cpu", feature = "quant-mlx"))]
mod arena;
mod backends;
#[cfg(all(feature = "testing", feature = "backend-cpu"))]
mod choices;
#[cfg(all(feature = "testing", feature = "backend-cpu", feature = "quant-mlx"))]
mod composed;
#[cfg(feature = "testing")]
mod detect;
#[cfg(all(feature = "testing", feature = "backend-cpu"))]
mod engine;
#[cfg(all(feature = "testing", feature = "backend-cpu"))]
mod experts_only;
mod facade;
#[cfg(all(feature = "testing", feature = "backend-cpu", feature = "quant-mlx"))]
mod foreign;
#[cfg(all(feature = "testing", feature = "backend-cpu", feature = "quant-mlx"))]
mod forms;
#[cfg(all(feature = "testing", feature = "backend-cpu"))]
mod given_config;
#[cfg(all(feature = "testing", feature = "backend-cpu", feature = "quant-mlx"))]
mod hosts;
#[cfg(all(feature = "testing", feature = "backend-cpu"))]
mod made_up;
#[cfg(all(feature = "testing", feature = "backend-cpu"))]
mod made_up_routed;
#[cfg(all(unix, feature = "backend-cpu"))]
mod networks;
#[cfg(all(feature = "testing", feature = "backend-cpu"))]
mod pool;
mod prompts;
#[cfg(all(feature = "testing", feature = "backend-cpu", feature = "quant-mlx"))]
mod ranks;
#[cfg(all(feature = "testing", feature = "backend-cpu", feature = "quant-mlx"))]
mod routed;
#[cfg(all(feature = "testing", feature = "backend-cpu"))]
mod routed_spec;
#[cfg(all(feature = "testing", feature = "backend-cpu"))]
mod tcp;
#[cfg(all(unix, feature = "testing", feature = "backend-cpu"))]
mod worker;
