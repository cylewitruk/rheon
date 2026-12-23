#!/usr/bin/env bash
# Compile the backend's CUDA sources to PTX with Clang. No GPU or CUDA driver needed.
set -euo pipefail
cd "$(dirname "$0")/../../.."
cache="$PWD/target/cuda-12.8"

# Reuse verified archives offline and publish downloads only after checking their digest.
fetch_wheel() {
    local file=$1 digest=$2 url=$3
    if [[ -f "$file" ]] && echo "$digest  $file" | shasum -a 256 -c -; then
        return
    fi
    curl -fsSL "$url" -o "$file.part"
    echo "$digest  $file.part" | shasum -a 256 -c -
    mv "$file.part" "$file"
}

# Extract headers and LLVM bitcode, never install or execute the wheels.
if [[ $# == 1 && ( $1 == setup || $1 == native ) ]]; then
    mkdir -p "$cache"
    cd "$cache"
    fetch_wheel nvcc.whl 2b35ada240938d19398119ca596faaf626ba5e729511be9715842a29d112926d \
        'https://files.pythonhosted.org/packages/df/26/38b9f7d19a1d4bc7bc5988aa07c8c7ab8fb20f5a2d92018fd037eaff4eb7/nvidia_cuda_nvcc_cu12-12.8.93-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.whl'
    if [[ $1 == native ]]; then
        fetch_wheel nvrtc.whl fc1fec1e1637854b4c0a65fb9a8346b51dd9ee69e61ebaccc82058441f15bce8 \
            'https://files.pythonhosted.org/packages/eb/d1/e50d0acaab360482034b84b6e27ee83c6738f7d32182b987f9c7a4e32962/nvidia_cuda_nvrtc_cu12-12.8.93-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.whl'
        mkdir -p native
        unzip -joq nvcc.whl 'nvidia/cuda_nvcc/bin/ptxas' -d native
        unzip -joq nvrtc.whl 'nvidia/cuda_nvrtc/lib/*.so.*' -d native
        chmod +x native/ptxas
        exit 0
    fi
    fetch_wheel runtime.whl 52bf7bbee900262ffefe5e9d5a2a69a30d97e2bc5bb6cc866688caa976966e3d \
        'https://files.pythonhosted.org/packages/7c/75/f865a3b236e4647605ea34cc450900854ba123834a5f1598e160b9530c3a/nvidia_cuda_runtime_cu12-12.8.90-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.whl'

    unzip -qo nvcc.whl 'nvidia/cuda_nvcc/include/*' 'nvidia/cuda_nvcc/nvvm/libdevice/*'
    unzip -qo runtime.whl 'nvidia/cuda_runtime/include/*'
    # Clang discovers the CUDA version from include/cuda.h and expects a bin directory.
    mkdir -p nvidia/cuda_nvcc/bin
    cp -R nvidia/cuda_runtime/include/. nvidia/cuda_nvcc/include/
    # Clang's CUDA wrapper unconditionally includes this cuRAND header. We use no cuRAND APIs.
    touch nvidia/cuda_nvcc/include/curand_mtgp32_kernel.h
    exit 0
fi

if [[ $# != 1 ]]; then
    echo "usage: $0 setup | native | sm_<architecture>" >&2
    exit 2
fi
cuda=${CUDA_PATH:-"$cache/nvidia/cuda_nvcc"}
clang=${CLANGXX:-clang++}
"$clang" --version >&2
cargo run --locked --quiet -p rheon-backend-cuda --example ptx -- source |
    "$clang" -x cuda --cuda-device-only --cuda-path="$cuda" --cuda-gpu-arch="$1" \
        -ffp-contract=off -O2 -S -o - -
