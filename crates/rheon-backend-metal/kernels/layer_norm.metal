// Layer norms.

// Products are added after they are rounded, except where `fma` says otherwise.
#pragma METAL fp contract(off)

// Whether a norm has no bias, which then isn't read.
constant bool norm_unbiased [[function_constant(322)]];
constant bool unbiased = is_function_constant_defined(norm_unbiased) && norm_unbiased;

// A sum over a threadgroup, in the order of its SIMD groups.
inline float group_sum(float value, threadgroup float* sums, uint lane, uint group) {
  value = simd_sum(value);
  if (group == 0) {
    sums[lane] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) {
    sums[group] = value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  value = simd_sum(sums[lane]);
  // Before anyone uses `sums` again.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return value;
}

// A row less its mean, times the inverse of its deviation, with a weight and an offset (none if `unbiased`), in `f32`. A threadgroup
// per row, whose threads take 8 values at a time.
template <typename T>
[[kernel]] void layer_norm(
    const device T* x [[buffer(0)]],
    const device float* weight [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant uint& width [[buffer(4)]],
    const constant float& eps [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint READS = 8;
  threadgroup float sums[32];
  x += row * size_t(width);
  out += row * size_t(width);

  float mean = 0;
  for (uint at = lid * READS; at < width; at += threads * READS) {
    for (uint i = at; i < min(at + READS, width); i++) {
      mean += float(x[i]);
    }
  }
  mean = group_sum(mean, sums, lane, group) / width;
  float deviation = 0;
  for (uint at = lid * READS; at < width; at += threads * READS) {
    for (uint i = at; i < min(at + READS, width); i++) {
      const float value = float(x[i]) - mean;
      deviation = fma(value, value, deviation);
    }
  }
  deviation = group_sum(deviation, sums, lane, group);
  const float inverse = metal::precise::rsqrt(deviation / width + eps);
  for (uint at = lid * READS; at < width; at += threads * READS) {
    for (uint i = at; i < min(at + READS, width); i++) {
      const float value = (float(x[i]) - mean) * inverse;
      out[i] = static_cast<T>(unbiased ? weight[i] * value : fma(weight[i], value, bias[i]));
    }
  }
}
