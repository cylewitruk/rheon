// Host substitutes for the CUDA builtins used by both source checks.
#pragma once
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define __device__
#define __global__
#define __forceinline__ inline
#define __shared__ static
#define __syncthreads() ((void)0)
#define __uint_as_float(x) std::bit_cast<float>(x)
#define __float_as_uint(x) std::bit_cast<unsigned>(x)
#define __double_as_longlong(x) std::bit_cast<long long>(x)
#define __ffs(x) __builtin_ffs(x)
#define __fsqrt_rn(x) std::sqrt(x)
using std::isfinite;
using std::isnan;
struct Dim { unsigned x; };
static thread_local Dim blockIdx, threadIdx;
static Dim blockDim{256};
#include "../kernels/base.cu"
#include "../kernels/affine.cu"
