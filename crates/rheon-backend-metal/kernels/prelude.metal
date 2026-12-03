// What rheon's kernels share.

#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

typedef bfloat bfloat16_t;

// As MLX computes it.
inline float sigmoid(float x) {
  const float y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

// Whether one scored thing comes before another: NaN is last, and the lower of two equal ones is first.
inline bool before(float a, uint a_id, float b, uint b_id) {
  if (isnan(a) != isnan(b)) {
    return isnan(b);
  }
  return isnan(a) || a == b ? a_id < b_id : a > b;
}

// As MLX has them: a first operand that is NaN stays, and a second.
inline float minimum(float x, float y) {
  return isnan(x) || x < y ? x : y;
}

inline float maximum(float x, float y) {
  return isnan(x) || x > y ? x : y;
}

