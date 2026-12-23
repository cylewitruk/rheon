#!/usr/bin/env bash
# Compile with NVIDIA's Linux ARM64 toolchain twice. Only generated inputs enter the container.
set -euo pipefail
cd "$(dirname "$0")/../../.."
tools=crates/rheon-backend-cuda/tools
image=python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
bash "$tools/ptx.sh" native
build=(cargo run --locked --quiet -p rheon-backend-cuda --example ptx --)
input="$PWD/target/cuda-12.8/native"
"${build[@]}" source > "$input/kernels.cu"
if [[ $# == 0 ]]; then set -- sm_86 sm_89 sm_120; fi
for arch in "$@"; do
    [[ $arch =~ ^sm_[0-9]+$ ]] || { echo "expected sm_<architecture>" >&2; exit 2; }
    out="$PWD/target/cuda-12.8/$arch"
    mkdir -p "$out"
    "${build[@]}" flags "compute_${arch#sm_}" > "$input/$arch.flags"
    docker run --rm --platform linux/arm64 --network none --cpus=2 --memory=2g \
        --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp --cap-drop ALL \
        -v "$input:/compiler:ro" -v "$out:/out" -w /out \
        -e LD_LIBRARY_PATH=/compiler -i "$image" python - "$arch" < "$tools/native.py"
    cmp "$out/1.ptx" "$out/2.ptx"
    cmp "$out/1.cubin" "$out/2.cubin"
    (cd "$out" && shasum -a 256 1.ptx 1.cubin | tee "$arch.sha256")
done
