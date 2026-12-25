#!/usr/bin/env bash
# Build only the four command-line tools, without the optional optimizer.
set -euo pipefail
prefix=${1:?supply the installation directory}
mkdir -p "$prefix/bin"
prefix=$(cd "$prefix" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"

source_archive() {
    local name=$1 tag=$2 digest=$3
    curl -fsSL --retry 3 "https://github.com/KhronosGroup/$name/archive/refs/tags/$tag.tar.gz" -o "$name.tar.gz"
    printf '%s  %s.tar.gz\n' "$digest" "$name" | shasum -a 256 --check
    mkdir "$name"
    tar -xf "$name.tar.gz" --strip-components=1 -C "$name"
}

sdk=vulkan-sdk-1.4.363.0
source_archive SPIRV-Headers "$sdk" 5b3a0d099f5c7649e29c0938476c462e71d66ad89a0bde42fa1ba3eb476956c9
source_archive SPIRV-Tools "$sdk" e6c83a215538fbfd265ccf398d3877985055df1273dbed73912bd05307664688
source_archive glslang 16.7.0 68b6beb0d4575fdac61b0530a46a427993543124f751fd08954048b4bf6ec04e

jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-2}
cmake -S SPIRV-Tools -B tools -DCMAKE_BUILD_TYPE=Release -DSPIRV_WERROR=OFF \
    -DSPIRV-Headers_SOURCE_DIR="$work/SPIRV-Headers" -DSPIRV_SKIP_TESTS=ON
cmake --build tools --parallel "$jobs" --target spirv-as spirv-dis spirv-val
cp tools/tools/{spirv-as,spirv-dis,spirv-val} "$prefix/bin/"

cmake -S glslang -B compiler -DCMAKE_BUILD_TYPE=Release -DENABLE_OPT=OFF \
    -DBUILD_EXTERNAL=OFF -DENABLE_CTEST=OFF -DCMAKE_INSTALL_PREFIX="$prefix"
cmake --build compiler --parallel "$jobs"
cmake --install compiler
if ! test -x "$prefix/bin/glslangValidator"; then
    ln -s glslang "$prefix/bin/glslangValidator"
fi
"$prefix/bin/glslangValidator" --version
"$prefix/bin/spirv-as" --version
