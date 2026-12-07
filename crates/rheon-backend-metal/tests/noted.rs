//! Command-buffer times written where `RHEON_GPU_TIMES` says, by every queue. Its own binary: the variable is read once a process.

#![cfg(target_os = "macos")]

use std::{
    env, fs, process, thread,
    time::{Duration, Instant},
};

use rheon_backend_metal::{Backend, host_time};
use rheon_core::{Backend as _, Completion as _, DType, Queue as _, TensorDesc, TensorView};
use serde_json::Value;

#[test]
fn every_queue_writes_its_command_buffers_where_the_variable_says() {
    let path = env::temp_dir().join(format!("rheon-noted-{}.jsonl", process::id()));
    // SAFETY: set before this binary's only test starts any thread that reads the environment.
    unsafe { env::set_var("RHEON_GPU_TIMES", &path) };
    let backend = Backend::new().unwrap();
    let queue = backend.new_queue().unwrap();
    let desc = TensorDesc::new(DType::U8, [4]);
    let from = backend
        .upload(&TensorView::new(desc.clone(), &[1, 2, 3, 4]).unwrap())
        .unwrap();
    let mut to = backend.alloc(&desc).unwrap();
    let before = host_time();
    let mut batch = queue.batch();
    batch.copy(&from, &mut to).unwrap();
    queue.commit(batch).wait_host().unwrap();

    // A thread of its own writes the lines.
    let until = Instant::now() + Duration::from_secs(5);
    let lines = loop {
        let text = fs::read_to_string(&path).unwrap_or_default();
        let lines: Vec<Value> = text
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect();
        if lines.len() >= 2 || Instant::now() > until {
            break lines;
        }
        thread::sleep(Duration::from_millis(10));
    };
    fs::remove_file(&path).unwrap();
    let [clocks, ran, ..] = lines.as_slice() else {
        panic!("{lines:?}");
    };
    assert!(clocks["uptime"].as_f64().unwrap() <= before);
    assert!(clocks["unix"].as_f64().unwrap() > 1.0e9);
    let [start, end] = [0, 1].map(|i| ran["gpu"][i].as_f64().unwrap());
    assert!(
        ran["committed"].as_f64().unwrap() >= before && start <= end,
        "{ran}"
    );
    assert_eq!(ran["waited"], serde_json::json!([]));
    assert!(ran["queue"].is_u64() && ran["batch"].is_u64(), "{ran}");
}
