//! Metal.

use std::{
    path::PathBuf,
    sync::{Arc, OnceLock},
};

use rheon::{
    builder::Purpose,
    cluster::{Device, InMemory},
    metal::{Backend, Metal},
};
use rheon_transport_jaccl::builder::ThunderboltRdma;
use rheon_tuning::{
    link,
    metal::Tuning,
    settings::{Section as _, Settings},
};
use serde_json::Value;

use super::{Platform, this_host};
use crate::{Command, Failure, Offered};

impl Platform for Backend {
    type Link = ThunderboltRdma;
    type Driver = Metal;

    fn preset(offered: &Offered) -> Option<&'static str> {
        offered.on_metal
    }

    fn device(
        _: &Command,
        settings: &mut Settings,
        _: &Arc<OnceLock<Value>>,
    ) -> Result<Device<Metal, InMemory>, Failure> {
        let metal = settings.section::<Tuning>()?.driver();
        Ok(this_host().device("gpu").driven_by(metal).host_memory())
    }

    fn freed_kept(metal: &Metal, purpose: Purpose) -> Option<(&'static str, usize)> {
        Some((Tuning::NAME, metal.freed_kept(purpose)))
    }

    fn link(link: &link::Tuning) -> Option<ThunderboltRdma> {
        Some(ThunderboltRdma::from_env().with_slots(link.slots()))
    }

    fn writes(metal: &Metal) -> Vec<(&'static str, PathBuf)> {
        let times = (metal.gpu_times()).map(|path| ("metal.gpu_times", path.into()));
        times.into_iter().collect()
    }
}
