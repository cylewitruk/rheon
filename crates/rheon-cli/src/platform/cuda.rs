//! CUDA.

use std::sync::{Arc, OnceLock};

use rheon::{
    builder::{GpuChoice, Purpose},
    cluster::{Device, InMemory},
    cuda::{Backend, Cuda},
};
use rheon_transport_jaccl::builder::{CopiedRdma, OpensRdma};
use serde_json::{Map, Value};

use super::{Copied, Platform, copied, this_host};
use crate::{
    Command, Failure,
    hosts::{Beside, Others},
    settings::{Section as _, Settings, cuda::Tuning, link},
};

impl Platform for Backend {
    type Link = CopiedRdma;
    type Driver = Cuda;
    type Kinds<O: OpensRdma> = Copied<O>;

    fn driver(
        options: &Map<String, Value>,
        settings: &mut Settings,
        _: &Arc<OnceLock<Value>>,
    ) -> Result<Cuda, Failure> {
        let tuning = settings.section::<Tuning>()?;
        Ok(tuning.driver(match GpuChoice::described(options) {
            GpuChoice::Ordinal(ordinal) => Cuda::ordinal(ordinal),
            GpuChoice::Uuid(uuid) => Cuda::uuid(uuid),
            // CUDA has none. The device is refused for it once it is driven.
            GpuChoice::Kind(_) => Cuda::ordinal(0),
        }))
    }

    fn kinds<O: OpensRdma>(link: &link::Tuning, opens: O) -> Copied<O> {
        copied(link, opens)
    }

    fn device(
        _: &Command,
        settings: &mut Settings,
        adapter: &Arc<OnceLock<Value>>,
    ) -> Result<Device<Cuda, InMemory>, Failure> {
        let cuda = Self::driver(&Map::new(), settings, adapter)?;
        Ok(this_host().device(cuda).named("gpu").own_memory())
    }

    fn freed_kept(cuda: &Cuda, purpose: Purpose) -> Option<(&'static str, usize)> {
        Some((Tuning::NAME, cuda.freed_kept(purpose)))
    }

    fn among(others: &mut Others) -> &mut Vec<Beside<Self>> {
        &mut others.cuda
    }

    fn link(link: &link::Tuning) -> Option<CopiedRdma> {
        Some(CopiedRdma::from_env().with_slots(link.slots()))
    }
}
