//! A state that another device keeps: what is asked of it is asked of the state there, and what is kept outlives the device. The CPU's
//! backend is both devices.

use std::{assert_matches, sync::Arc};

use rheon_backend_cpu::Backend;
use rheon_cluster::{DeviceRef, Driver, Host};
use rheon_core::{Commit, DType, Error, Result, SequenceState as _};
use rheon_devices::{Opens, Purpose};
use rheon_elsewhere::{ElsewhereError, StateElsewhere, StateParams};
use rheon_states::{Recurrent, RecurrentParams, RowTensor, Rows, RowsParams, State, States};
use rheon_testing::cause;

/// Opens the CPU.
#[derive(Clone)]
struct Cores;

impl Driver for Cores {
    const NAME: &'static str = "cores";
}

impl Opens for Cores {
    type Backend = Backend;
    type Hold = ();

    fn open(&self, _: Purpose) -> Result<(Arc<Backend>, ())> {
        Ok((Arc::new(Backend::new()), ()))
    }
}

fn cores() -> DeviceRef<Cores> {
    let desk = Host::local("desk");
    let cores = desk.device("cores").driven_by(Cores).host_memory();
    cores.reference()
}

/// A sequence that keeps `inner` on `there`.
fn states<S: State<Backend>>(
    there: &Arc<Backend>,
    inner: S::Params,
) -> States<Backend, StateElsewhere<Backend, S>> {
    let params = StateParams::new(&cores(), there, inner);
    States::new(Arc::new(Backend::new()), [params].into()).unwrap()
}

/// One that keeps its last row alone is asked for its rows again if a step that wasn't staged to be checked keeps a part. One that keeps
/// every row isn't, nor one whose step was.
#[test]
fn a_part_of_a_step_is_kept_as_the_state_there_can() {
    let there = Arc::new(Backend::new());
    let tensor = RowTensor {
        dtype: DType::F32,
        width: 2,
    };
    let recurrent = RecurrentParams {
        tensors: vec![rheon_core::TensorDesc::new(DType::F32, [2])],
    };

    let mut last = states::<Recurrent>(&there, recurrent);
    for (kept, commit) in [
        (0, Commit::Truncated),
        (2, Commit::Replay),
        (3, Commit::Truncated),
    ] {
        let before = last.position();
        let step = last.stage(3).unwrap();
        assert_eq!(last.publish(step, kept), commit);
        let went = if commit == Commit::Replay { 0 } else { kept };
        assert_eq!(last.position(), before + went);
    }
    let step = last.stage_checked(3).unwrap();
    assert_eq!(last.publish(step, 2), Commit::Truncated);
    assert_eq!(last.position(), 5);

    let every = RowsParams {
        tensors: vec![tensor],
        window: None,
    };
    let mut every = states::<Rows>(&there, every);
    let step = every.stage(3).unwrap();
    assert_eq!(every.publish(step, 2), Commit::Truncated);
}

/// Once the device has ended, a checkpoint can still be gone back to, and dropped, but no step is taken from it.
#[test]
fn what_is_kept_outlives_the_device() {
    let there = Arc::new(Backend::new());
    let every = RowsParams {
        tensors: vec![RowTensor {
            dtype: DType::F32,
            width: 2,
        }],
        window: None,
    };
    let mut states = states::<Rows>(&there, every);
    let kept = states.checkpoint();

    // A step needs it, for as long as it is staged.
    let step = states.stage(3).unwrap();
    let there = Arc::try_unwrap(there).unwrap_err();
    states.publish(step, 3);
    Arc::try_unwrap(there).unwrap();

    assert!(states.restore(kept).is_ok());
    let error = states.stage(1).map(drop).unwrap_err();
    assert_matches!(&error, Error::Request(_));
    assert_eq!(
        cause::<ElsewhereError>(&error),
        &ElsewhereError::Ended("cores".into())
    );
}
