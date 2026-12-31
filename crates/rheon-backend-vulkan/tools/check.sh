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
        modules=crates/rheon-backend-vulkan/kernels/diagnostic
        mode=$(cat "$modules/denorm-mode")
        filter='binary(=forward) or binary(=operations) or binary(=routes) or test(decay_keeps)'
        if [[ $mode == relaxed ]]; then
            # Derive both the exclusion and the report from the same test inventory.
            strict='binary(=operations) and test(/^subnormal_/)'
            unsupported=$(cargo nextest list --locked --run-ignored only -p rheon-backend-vulkan --all-features -E "$strict")
            filter="($filter) and not ($strict)"
            report_unsupported() {
                printf 'Software Vulkan without FP32 DenormPreserve. Unsupported cases\n%s\n' "$unsupported"
            }
            trap report_unsupported EXIT
        fi
        "${run[@]}" -p rheon-backend-vulkan --all-features -E "$filter"
        ;;
    *)
        echo "usage: bash $tools/check.sh {device|software}" >&2
        exit 2
        ;;
esac
"${run[@]}" "${families[@]}" --test suite -E 'test(/^devices::vulkan::/) | test(=train::device::vulkan_update_and_resume) | test(/^train::resident_moe::.*_vulkan$/)'
"${run[@]}" -p rheon-cli --features backend-vulkan --test program -E 'test(/^vulkan_(runs|serves)_/)'
