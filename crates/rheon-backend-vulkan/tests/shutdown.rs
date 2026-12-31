//! Queue teardown after a Vulkan device has compiled pipelines.
#![cfg(target_os = "linux")]

use rheon_backend_vulkan::Backend;
use rheon_core::{Backend as _, CacheRows, Completion as _, DType, Queue as _, TensorDesc};
use rheon_layers::base::CopyRows as _;

/// Destroy every queue worker before its Vulkan context leaves the process.
#[test]
#[ignore = "needs a Vulkan device"]
fn queues_finish_before_process_exit() {
    for _ in 0..3 {
        let backend = Backend::inference(0).unwrap();
        let queue = backend.new_queue().unwrap();
        let source = backend.alloc(&TensorDesc::new(DType::U8, [16])).unwrap();
        let mut output = backend.alloc(&TensorDesc::new(DType::U8, [16])).unwrap();
        let mut batch = queue.batch();
        backend
            .copy_rows(
                &mut batch,
                16,
                &[CacheRows {
                    buffer: &source,
                    start: 0,
                    rows: 1,
                }],
                &mut output,
            )
            .unwrap();
        queue.commit(batch).wait_host().unwrap();
        drop(queue);
        drop(backend);
    }
}
