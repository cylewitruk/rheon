// Adapted from MLX 0.32.4's `mlx/backend/metal/kernels/rms_norm.metal`: Copyright © 2024 Apple Inc., under the MIT license in
// `vendor/mlx/LICENSE`. The sums are MLX's. What differs: weights are `float`, one row or a row for each of `groups` rows in turn;
// each value is rounded to `T` before and after its weight, or once; and rows are addressed in 64 bits.

#include <metal_common>
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

typedef bfloat bfloat16_t;

// Values a thread reads at once.
constant constexpr uint N_READS = 4;

// Adds `acc` over the threadgroup, and leaves the inverse RMS in `inverse` for all its threads.
inline void finish_rms(
    float acc,
    threadgroup float* sums,
    threadgroup float* inverse,
    float eps,
    uint width,
    uint simd_lane_id,
    uint simd_group_id) {
  acc = simd_sum(acc);
  if (simd_group_id == 0) {
    sums[simd_lane_id] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lane_id == 0) {
    sums[simd_group_id] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group_id == 0) {
    acc = simd_sum(sums[simd_lane_id]);
    if (simd_lane_id == 0) {
      inverse[0] = metal::precise::rsqrt(acc / width + eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Whether a norm rounds once, `T(x · inverse · weight)`, and whether it has no weight, which then isn't read: `RmsNormOnce`'s.
constant bool norm_once [[function_constant(320)]];
constant bool rounds_once = is_function_constant_defined(norm_once) && norm_once;
constant bool norm_unweighted [[function_constant(321)]];
constant bool unweighted = is_function_constant_defined(norm_unweighted) && norm_unweighted;

template <typename T>
inline T weighted(float weight, float x, float inverse) {
  if (rounds_once) {
    return static_cast<T>(x * inverse * weight);
  }
  return static_cast<T>(weight * static_cast<float>(static_cast<T>(x * inverse)));
}

// A threadgroup per row, with a thread for every `N_READS` values.
template <typename T>
[[kernel]] void rms_single_row(
    const device T* x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant float& eps [[buffer(3)]],
    const constant uint& width [[buffer(4)]],
    const constant uint& groups [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup float inverse[1];
  threadgroup float sums[32];

  const uint start = lid * N_READS;
  x += gid * size_t(width);
  out += gid * size_t(width);
  w += (gid % groups) * size_t(width);

  float acc = 0;
  float values[N_READS];
  for (uint i = 0; i < N_READS; i++) {
    values[i] = (start + i < width) ? static_cast<float>(x[start + i]) : 0;
    acc += values[i] * values[i];
  }
  finish_rms(acc, sums, inverse, eps, width, simd_lane_id, simd_group_id);
  for (uint i = 0; i < N_READS; i++) {
    if (start + i < width) {
      out[start + i] = weighted<T>(unweighted ? 1.0f : w[start + i], values[i], inverse[0]);
    }
  }
}

// A threadgroup per row, whose threads go over it together.
template <typename T>
[[kernel]] void rms_looped(
    const device T* x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant float& eps [[buffer(3)]],
    const constant uint& width [[buffer(4)]],
    const constant uint& groups [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup float inverse[1];
  threadgroup float sums[32];

  x += gid * size_t(width);
  out += gid * size_t(width);
  w += (gid % groups) * size_t(width);

  float acc = 0;
  for (uint r = lid * N_READS; r < width; r += lsize * N_READS) {
    for (uint i = r; i < min(r + N_READS, width); i++) {
      float value = x[i];
      acc += value * value;
    }
  }
  finish_rms(acc, sums, inverse, eps, width, simd_lane_id, simd_group_id);
  for (uint r = lid * N_READS; r < width; r += lsize * N_READS) {
    for (uint i = r; i < min(r + N_READS, width); i++) {
      out[i] = weighted<T>(unweighted ? 1.0f : w[i], x[i], inverse[0]);
    }
  }
}

// Whether `rms_flat` writes a row as it is, and its inverse RMS apart.
constant bool flat_raw_c [[function_constant(374)]];
constant bool flat_raw = is_function_constant_defined(flat_raw_c) && flat_raw_c;
// The backward needs the same inverse without writing activation rows.
constant bool flat_inverse_c [[function_constant(378)]];
constant bool flat_inverse = is_function_constant_defined(flat_inverse_c) && flat_inverse_c;

// A row's norm in `f32`, without weights: the sums of both kernels above, at their widths. If `flat_raw`, the row in `f32` as it is,
// and its inverse RMS in `inverses`.
template <typename T>
[[kernel]] void rms_flat(
    const device T* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    const constant float& eps [[buffer(2)]],
    const constant uint& width [[buffer(3)]],
    device float* inverses [[buffer(4), function_constant(flat_raw)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup float inverse[1];
  threadgroup float sums[32];

  x += gid * size_t(width);

  float acc = 0;
  for (uint r = lid * N_READS; r < width; r += lsize * N_READS) {
    for (uint i = r; i < min(r + N_READS, width); i++) {
      float value = x[i];
      acc += value * value;
    }
  }
  finish_rms(acc, sums, inverse, eps, width, simd_lane_id, simd_group_id);
  if (flat_inverse) {
    if (lid == 0) {
      out[gid] = inverse[0];
    }
    return;
  }
  out += gid * size_t(width);
  if (flat_raw && lid == 0) {
    inverses[gid] = inverse[0];
  }
  for (uint r = lid * N_READS; r < width; r += lsize * N_READS) {
    for (uint i = r; i < min(r + N_READS, width); i++) {
      out[i] = flat_raw ? static_cast<float>(x[i]) : static_cast<float>(x[i]) * inverse[0];
    }
  }
}
