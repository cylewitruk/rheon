//! Expert slots filled from a file through pinned staging, and read by queues once loaded.

use std::{assert_matches, env, fs, io::Read as _, process, sync::Arc};

use common::desc;
use rheon_backend_cuda::Backend;
use rheon_core::{
    Backend as _, Batch as _, BufferWriter as _, Completion as _, Error, ExpertKey, Queue as _,
    Slot,
};

mod common;

const KEY: ExpertKey = ExpertKey {
    layer: 0,
    expert: 3,
};

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// Short read.
    #[error("short read")]
    ShortRead,
}

/// A file holding `bytes`, removed when dropped.
struct File(std::path::PathBuf);

impl File {
    fn new(name: &str, bytes: &[u8]) -> Self {
        let path = env::temp_dir().join(format!("rheon-cuda-{name}-{}", process::id()));
        fs::write(&path, bytes).unwrap();
        Self(path)
    }
}

impl Drop for File {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn an_expert_read_from_a_file_is_what_a_queue_reads_once_loaded() {
    let backend = Backend::new().unwrap();
    backend.keep_staging(1 << 20);
    let queue = backend.new_queue().unwrap();
    let bytes: Vec<u8> = (1..=64).collect();
    let on_disk = File::new("expert", &bytes);
    let mut slot = Slot::new(&backend, 0, &desc(bytes.len())).unwrap();
    let fill = Slot::assign(&mut slot, KEY, &backend).unwrap();
    let lease = Slot::lease(&slot).unwrap();

    // The batch is committed before the expert has loaded, and waits for it.
    let mut out = backend.alloc(&desc(bytes.len())).unwrap();
    let mut batch = queue.batch();
    batch.wait(lease.loaded());
    batch.copy(lease.buffer(), &mut out).unwrap();
    batch.retain(lease);
    let done = queue.commit(batch);
    assert!(done.poll().is_none());

    let mut source = fs::File::open(&on_disk.0).unwrap();
    fill.writer()
        .write_with(0, bytes.len(), |to| {
            source.read_exact(to).map_err(Error::Io)
        })
        .unwrap();
    fill.finish(Ok(()));
    done.wait_host().unwrap();
    assert_eq!(out.to_bytes().unwrap(), bytes);
    // The batch let go of its lease when it resolved.
    assert!(!Slot::is_busy(&slot));
}

/// A load that fails fails every batch that waits for it, on each queue, and they write nothing.
#[test]
#[ignore = "needs a CUDA device"]
fn a_failed_load_fails_the_batches_of_every_queue_that_wait_for_it() {
    let backend = Backend::new().unwrap();
    let queues = [(); 2].map(|()| backend.new_queue().unwrap());
    let mut slot = Slot::new(&backend, 0, &desc(4)).unwrap();
    let fill = Slot::assign(&mut slot, KEY, &backend).unwrap();
    let lease = Slot::lease(&slot).unwrap();
    let mut outs: Vec<_> = queues
        .iter()
        .map(|_| backend.alloc(&desc(4)).unwrap())
        .collect();
    let done: Vec<_> = queues
        .iter()
        .zip(&mut outs)
        .map(|(queue, out)| {
            let mut batch = queue.batch();
            batch.wait(lease.loaded());
            batch.copy(lease.buffer(), out).unwrap();
            batch.retain(lease.clone());
            queue.commit(batch)
        })
        .collect();
    drop(lease);
    fill.writer().write(0, &[9; 4]).unwrap();
    fill.finish(Err(Error::backend(FixtureError::ShortRead)));
    for done in done {
        assert_matches!(done.wait_host(), Err(Error::Upstream(e)) if matches!(*e, Error::Operation(_)));
    }
    for out in &outs {
        assert_eq!(out.to_bytes().unwrap(), [0; 4]);
    }
    assert!(!Slot::is_busy(&slot));
    drop(Arc::clone(&slot));
}
