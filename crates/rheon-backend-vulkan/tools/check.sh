#!/usr/bin/env bash
# Run from the workspace root, with VK_DRIVER_FILES selecting the target driver.
set -euo pipefail
tools=crates/rheon-backend-vulkan/tools
families=(-p rheon-arch-llama -p rheon-arch-qwen35 -p rheon-arch-qwen4 -p rheon-arch-glm5 -p rheon-arch-deepseek4)
run=(cargo nextest run --locked --run-ignored only --no-fail-fast --test-threads 1)
case "${1:-}" in
    device)
        python3 "$tools/reproduce.py"
        cargo nextest run --locked -p rheon-backend-vulkan "${families[@]}" --features rheon-backend-vulkan/quant-fp --lib -E 'test(embedded_shaders_match_manifest)'
        # i915 hints have their own device requirements and timing is separate.
        "${run[@]}" -p rheon-backend-vulkan --all-features \
            -E 'not (test(=time_calls) or test(requests_boost) or test(short_part))'
        ;;
    software)
        test -d crates/rheon-backend-vulkan/kernels/diagnostic
        # The diagnostic relaxes FMA and denormal preservation.
        "${run[@]}" -p rheon-backend-vulkan --all-features \
            -E 'binary(=forward) or (binary(=operations) and not test(=subnormal_adapter_addition)) or binary(=routes) or test(decay_keeps)'
        ;;
    *)
        echo "usage: bash $tools/check.sh {device|software}" >&2
        exit 2
        ;;
esac
"${run[@]}" "${families[@]}" --test suite -E 'test(/^devices::vulkan::/) | test(=train::device::vulkan_update_and_resume) | test(/^train::resident_moe::.*_vulkan$/)'
"${run[@]}" -p rheon-cli --features backend-vulkan --test program -E 'test(/^vulkan_(runs|serves)_/)'
