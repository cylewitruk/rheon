//! Command-buffer times written to the file a backend is given, by every queue of it and its clones.

#![cfg(target_os = "macos")]

use std::{
    collections::BTreeSet,
    env, fs, process, thread,
    time::{Duration, Instant},
};

use rheon_backend_metal::{Backend, host_time};
use rheon_core::{
    Backend as _, Batch as _, Completion as _, DType, Queue as _, TensorDesc, TensorView,
};
use serde_json::Value;

#[test]
fn every_queue_of_a_backend_and_its_clones_writes_its_command_buffers_to_its_file() {
    let path = env::temp_dir().join(format!("rheon-noted-{}.jsonl", process::id()));
    let backend = Backend::new().unwrap().with_gpu_times(&path).unwrap();
    let clone = backend.clone();
    let (plain, timed) = (
        backend.new_queue().unwrap(),
        clone.new_timed_queue().unwrap(),
    );
    let desc = TensorDesc::new(DType::U8, [4]);
    let from = backend
        .upload(&TensorView::new(desc.clone(), &[1, 2, 3, 4]).unwrap())
        .unwrap();
    let mut to = backend.alloc(&desc).unwrap();
    let before = host_time();
    let mut done = Vec::new();
    let mut batches = BTreeSet::new();
    for queue in [&plain, &timed] {
        let mut batch = queue.batch();
        batch.copy(&from, &mut to).unwrap();
        batches.insert(batch.id().get());
        done.push(queue.commit(batch));
    }
    // The queues and backends go first: what they were given still writes its line.
    drop((plain, timed, backend, clone));
    for done in done {
        done.wait_host().unwrap();
    }

    // A thread of its own writes the lines.
    let until = Instant::now() + Duration::from_secs(5);
    let lines = loop {
        let text = fs::read_to_string(&path).unwrap_or_default();
        let lines: Vec<Value> = text
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect();
        if lines.len() >= 3 || Instant::now() > until {
            break lines;
        }
        thread::sleep(Duration::from_millis(10));
    };
    fs::remove_file(&path).unwrap();
    let [clocks, ran @ ..] = lines.as_slice() else {
        panic!("{lines:?}");
    };
    assert!(clocks["uptime"].as_f64().unwrap() <= before);
    assert!(clocks["unix"].as_f64().unwrap() > 1.0e9);
    assert_eq!(ran.len(), 2, "{lines:?}");
    let queues: BTreeSet<u64> = ran.iter().map(|r| r["queue"].as_u64().unwrap()).collect();
    let noted: BTreeSet<u64> = ran.iter().map(|r| r["batch"].as_u64().unwrap()).collect();
    assert_eq!((queues.len(), noted), (2, batches));
    for ran in ran {
        let [start, end] = [0, 1].map(|i| ran["gpu"][i].as_f64().unwrap());
        assert!(
            ran["committed"].as_f64().unwrap() >= before && start <= end,
            "{ran}"
        );
        assert_eq!(ran["waited"], serde_json::json!([]));
    }
}

/// Without a file, nothing is written anywhere, and timed queues still note their times.
#[test]
fn a_backend_without_a_file_notes_times_only_for_timed_queues() {
    let backend = Backend::new().unwrap();
    let queue = backend.new_timed_queue().unwrap();
    let desc = TensorDesc::new(DType::U8, [4]);
    let from = backend
        .upload(&TensorView::new(desc.clone(), &[1, 2, 3, 4]).unwrap())
        .unwrap();
    let mut to = backend.alloc(&desc).unwrap();
    let mut batch = queue.batch();
    batch.copy(&from, &mut to).unwrap();
    let id = batch.id();
    queue.commit(batch).wait_host().unwrap();
    assert_eq!(queue.take_times(id).len(), 1);
}
