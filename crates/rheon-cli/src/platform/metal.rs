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
use rheon_transport_jaccl::{
    JacclPair, JacclRouted, Over,
    builder::{OpensRdma, ThunderboltRdma},
};
use serde_json::{Map, Value};

use super::{Platform, this_host};
use crate::{
    Command, Failure, Offered,
    hosts::{Beside, Others},
    settings::{Section as _, Settings, link, metal::Tuning},
};

impl Platform for Backend {
    type Link = ThunderboltRdma;
    type Driver = Metal;
    /// Replies over a pair land in the GPU's memory.
    type Kinds<O: OpensRdma> = (Over<JacclRouted, O>, Over<JacclPair, O>);

    fn preset(offered: &Offered) -> Option<&'static str> {
        offered.on_metal
    }

    fn driver(
        _: &Map<String, Value>,
        settings: &mut Settings,
        _: &Arc<OnceLock<Value>>,
    ) -> Result<Metal, Failure> {
        Ok(settings.section::<Tuning>()?.driver())
    }

    fn kinds<O: OpensRdma>(link: &link::Tuning, opens: O) -> Self::Kinds<O> {
        let pair = JacclPair::new().with_slots(link.slots());
        (
            Over::new(link.routed(), opens.clone()),
            Over::new(pair, opens),
        )
    }

    fn device(
        _: &Command,
        settings: &mut Settings,
        adapter: &Arc<OnceLock<Value>>,
    ) -> Result<Device<Metal, InMemory>, Failure> {
        let metal = Self::driver(&Map::new(), settings, adapter)?;
        Ok(this_host().device("gpu").driven_by(metal).host_memory())
    }

    fn freed_kept(metal: &Metal, purpose: Purpose) -> Option<(&'static str, usize)> {
        Some((Tuning::NAME, metal.freed_kept(purpose)))
    }

    fn among(others: &mut Others) -> &mut Vec<Beside<Self>> {
        &mut others.metal
    }

    fn link(link: &link::Tuning) -> Option<ThunderboltRdma> {
        Some(ThunderboltRdma::from_env().with_slots(link.slots()))
    }

    fn writes(metal: &Metal) -> Vec<(&'static str, PathBuf)> {
        let times = (metal.gpu_times()).map(|path| ("metal.gpu_times", path.into()));
        times.into_iter().collect()
    }
}
