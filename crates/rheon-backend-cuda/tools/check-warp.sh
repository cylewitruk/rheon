#!/usr/bin/env bash
# Host execution of CUDA source on a little-endian host, without CUDA.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p target
export RHEON_WARP_HOST="$PWD/target/warp-host"
for name in warp parts; do
    "${CXX:-c++}" -std=c++20 -pthread -O2 -fno-strict-aliasing -ffp-contract=off \
        "crates/rheon-backend-cuda/tools/$name-host.cpp" -o "target/$name-host"
done
target/parts-host
# Only the simulator needs an ignored test. All other ignored tests require CUDA.
tests=(cargo nextest run --locked -p rheon-backend-cuda --features quant-mlx --lib)
"${tests[@]}" -E 'test(warp::tests::)'
"${tests[@]}" --run-ignored only -E 'test(=warp::tests::host_kernel_bytes)'

# Optionally prove that Clang emits all variants, with identical PTX on a second build.
if [[ $# -gt 0 ]]; then
    for pass in 1 2; do
        bash crates/rheon-backend-cuda/tools/ptx.sh "$1" > "target/warp-$pass.ptx"
    done
    cmp target/warp-1.ptx target/warp-2.ptx
    for name in prepare activate gate gate_grouped fused fused_grouped down down_grouped linear; do
        grep -Fq ".entry warp_${name}(" target/warp-1.ptx
    done
    for name in dense_maps dense_rows warp_weights block_weights block_values short_conv stream_gate stream_low stream_mean inject pool_keys rectified routed_product routed_sum warp_rms warp_layer warp_best warp_index stream paired; do
        for dtype in f32 bf16; do
            grep -Fq ".entry ${name}_${dtype}(" target/warp-1.ptx
        done
    done
    for name in finish_route route_order grad_add grad_zero grad_fold grad_adam grad_dense grad_affine grad_norm grad_norm_with_inverse warp_rms_inverse_f32 warp_rms_inverse_bf16 grad_unary \
        grad_scale grad_dot grad_swiglu grad_project grad_pair grad_triple grad_rank grad_stats grad_attention \
        grad_route grad_activation_weight grad_gather; do
        grep -Fq ".entry ${name}(" target/warp-1.ptx
    done
    shasum -a 256 target/warp-1.ptx
fi
