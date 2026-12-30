#!/usr/bin/env bash
# List or run the CUDA tests for a host with one device, including the families' model tests.
set -euo pipefail
cd "$(dirname "$0")/../../.."

case "${1:-run}" in
    list) test_command=(cargo nextest list) ;;
    run)
        echo "CUDA tests on one device, all features, revision $(git describe --always --abbrev=40 --dirty)"
        echo "Excluded: memory_of_another_device_is_refused (needs two CUDA devices)"
        rustc -V
        cargo nextest --version
        if command -v nvidia-smi >/dev/null; then
            nvidia-smi --query-gpu=name,driver_version --format=csv
        fi
        if command -v nvcc >/dev/null; then
            nvcc --version
        fi
        # A separate process for each test, including tests which deliberately break a device.
        test_command=(cargo nextest run --test-threads 1 --no-fail-fast --success-output immediate)
        ;;
    *) echo "usage: $0 [list|run]" >&2; exit 2 ;;
esac

# Build only the families' device binaries. Report both suites even if one fails.
test_command+=(--locked --all-features --run-ignored only)
status=0
"${test_command[@]}" -p rheon-backend-cuda \
    -E 'not test(memory_of_another_device_is_refused) and not test(host_kernel_bytes) and not test(time_candidates)' || status=$?
"${test_command[@]}" -p rheon-arch-llama -p rheon-arch-glm5 -p rheon-arch-deepseek4 -p rheon-arch-qwen35 -p rheon-arch-qwen4 \
    --test suite -E 'test(/^devices::cuda::/) | test(/^oracle::cuda::/) | test(=train::device::cuda_update_and_resume) | test(/^train::resident_moe::.*_cuda$/)' || status=$?
exit "$status"
