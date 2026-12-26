//! CUDA.

use std::sync::{Arc, OnceLock};

use rheon::{
    builder::Purpose,
    cluster::{Device, InMemory},
    cuda::{Backend, Cuda},
};
use rheon_transport_jaccl::builder::CopiedRdma;
use rheon_tuning::{
    cuda::Tuning,
    link,
    settings::{Section as _, Settings},
};
use serde_json::Value;

use super::{Platform, this_host};
use crate::{Command, Failure};

impl Platform for Backend {
    type Link = CopiedRdma;
    type Driver = Cuda;

    fn device(
        _: &Command,
        settings: &mut Settings,
        _: &Arc<OnceLock<Value>>,
    ) -> Result<Device<Cuda, InMemory>, Failure> {
        let cuda = settings.section::<Tuning>()?.driver();
        Ok(this_host().device("gpu").driven_by(cuda).own_memory())
    }

    fn freed_kept(cuda: &Cuda, purpose: Purpose) -> Option<(&'static str, usize)> {
        Some((Tuning::NAME, cuda.freed_kept(purpose)))
    }

    fn link(link: &link::Tuning) -> Option<CopiedRdma> {
        Some(CopiedRdma::from_env().with_slots(link.slots()))
    }
}
