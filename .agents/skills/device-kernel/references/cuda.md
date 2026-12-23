# CUDA

- Check [support per op](../../../../crates/rheon-backend-cuda/README.md#state). Latent attention refuses Replay,
  while index scoring accepts both profiles. Check individual choices too, such as the head sum order.
- Register CUDA C in [`SOURCES`](../../../../crates/rheon-backend-cuda/src/ptx.rs). NVRTC compiles the sources
  together for the device. Fast math, flushing to zero and contraction are off. Use `fmaf` for fused `f32` arithmetic.
  Use [offline compilation](../../../../crates/rheon-backend-cuda/README.md#compile-the-kernels-off-device) to check the kernels without a GPU.
- Treat buffers as device memory. Account for host checks, transfers and staging. Queue work behind successful
  producers and retain buffers until the stream's completion is known. Follow the
  [backend's failure handling](../../../../docs/design/backends.md#cuda-backend) if the device wait fails.
- Mark hardware tests with `#[ignore = "needs a CUDA device"]`. Without a device, run each test once with
  the CPU backend in its place and report CUDA qualification as outstanding.
