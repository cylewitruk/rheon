// What rheon's kernels share.

#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

typedef bfloat bfloat16_t;

// The index of `width` bits that starts at bit `start` of `indices`: the 4 bytes from the one it starts in hold it whole.
inline uint palette_index(const device uint8_t* indices, size_t start, uint width) {
  const device uint8_t* p = indices + (start >> 3);
  const uint word = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
  return (word >> uint(start & 7)) & ((1u << width) - 1);
}

// Value `at` of a stream of `bits`-bit values, low bits first: from the byte it starts in, and the next where it crosses into it.
template <int bits>
inline uint stream_value(const device uint8_t* stream, size_t at) {
  const size_t bit = at * bits;
  const uint shift = uint(bit & 7);
  uint value = uint(stream[bit >> 3]) >> shift;
  // A width that is a power of two never crosses a byte.
  if constexpr ((bits & (bits - 1)) != 0) {
    if (shift + bits > 8) {
      value |= uint(stream[(bit >> 3) + 1]) << (8 - shift);
    }
  }
  return value & ((1u << bits) - 1);
}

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


// The lanes' values, added by a fixed butterfly (`xor` 16, 8, 4, 2, 1), so that every lane holds the same sum.
inline float lanes_sum(float value) {
  for (ushort mask = 16; mask > 0; mask /= 2) {
    value = value + simd_shuffle_xor(value, mask);
  }
  return value;
}

// Products whose terms are split over `groups` SIMD groups of 32 lanes: lane `l` of group `g` adds inputs `8(32g + l) + 256·groups·j`
// through 8 more, in order, by `fma` in `f32`, then the lanes by `lanes_sum`.
template <typename T>
inline void load8(const device T* p, thread float (&out)[8]) {
  const auto v = (const device vec<T, 4>*)p;
  const float4 a = float4(v[0]), b = float4(v[1]);
  for (int i = 0; i < 4; i++) {
    out[i] = a[i];
    out[4 + i] = b[i];
  }
}

// Group `group` of `groups`' sums of the products of row `w` of a matrix, `width` inputs, with `rows` rows of `x`, `stride` apart,
// of at most `R`. Every lane holds them. Eight values are read at once where `aligned` says that both start on 16 bytes.
template <int R, typename W, typename X>
inline void products(
    const device W* w, X x, size_t stride, int rows, uint width, uint group, uint groups, uint lane, bool aligned,
    thread float (&sums)[R]) {
  for (int r = 0; r < R; r++) {
    sums[r] = 0;
  }
  // Unsigned: the host checks that `width` and a step past it fit in 31 bits.
  const uint step = 256 * groups;
  uint first = 8 * (32 * group + lane);
  aligned = aligned && width % 8 == 0 && stride % 8 == 0;
  for (; aligned && first + 8 <= width; first += step) {
    float weights[8];
    load8(w + first, weights);
    for (int r = 0; r < R; r++) {
      if (r < rows) {
        float values[8];
        load8(x + r * stride + first, values);
        for (int i = 0; i < 8; i++) {
          sums[r] = fma(weights[i], values[i], sums[r]);
        }
      }
    }
  }
  for (; first < width; first += step) {
    for (uint i = 0; i < min(8u, width - first); i++) {
      const float weight = float(w[first + i]);
      for (int r = 0; r < R; r++) {
        if (r < rows) {
          sums[r] = fma(weight, float(x[r * stride + first + i]), sums[r]);
        }
      }
    }
  }
  for (int r = 0; r < R; r++) {
    sums[r] = lanes_sum(sums[r]);
  }
}

// A function of a value, in `f32`: `op` is its number, as the host gives it; `a` and `b` are its settings: the factor or the term, or
// a clamp's least and greatest values, already in the activations' type.
inline float function(int op, float v, float a, float b) {
  switch (op) {
    case 1:
      return v * sigmoid(v);
    case 2:
      return sigmoid(v);
    case 3:
      return maximum(v, 0);
    case 4:
      return v * v;
    case 5:
      return metal::precise::tanh(v);
    case 6:
      return v * a;
    case 7:
      return v + a;
    case 8:
      return minimum(maximum(v, a), b);
    default:
      return v;
  }
}

// A value of a matrix of `tiles_qualify`'s trial `trial`: `which` of the three, at `[i, j]`, from a hash; of either sign, with
// exponents 2^-12 to 2^12, so that sums in another order give other bytes.
inline float trial_value(uint trial, uint which, uint i, uint j) {
  const uint h = (trial * 977u + which * 131u + i * 8u + j + 1u) * 2654435761u;
  const uint exponent = 115u + (h >> 24) % 25u;
  return as_type<float>((h & 0x80000000u) | (exponent << 23) | (h & 0x7fffffu));
}

// Whether a SIMD group's 8 × 8 products are what tiled kernels take them for, on this GPU: a lane holds row `fm`, columns `fn` and
// `fn + 1` of each matrix, and each output is the chain of multiply-adds over `k`, in order, from the accumulator. Each lane writes
// whether any of its values in 64 trials differed. `T` is the matrices' type, `float`.
template <typename T>
[[kernel]] void tiles_qualify(device uint* differed [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
  const uint qid = lane / 4;
  const uint fm = (qid & 4) + (lane / 2) % 4;
  const uint fn = (qid & 2) * 2 + (lane % 2) * 2;
  uint wrong = 0;
  for (uint trial = 0; trial < 64; trial++) {
    simdgroup_matrix<T, 8, 8> m[3];
    for (uint which = 0; which < 3; which++) {
      reinterpret_cast<thread float2&>(m[which].thread_elements()) =
          float2(trial_value(trial, which, fm, fn), trial_value(trial, which, fm, fn + 1));
    }
    simdgroup_multiply_accumulate(m[2], m[0], m[1], m[2]);
    const float2 got = reinterpret_cast<thread float2&>(m[2].thread_elements());
    for (uint e = 0; e < 2; e++) {
      float want = trial_value(trial, 2, fm, fn + e);
      for (uint k = 0; k < 8; k++) {
        want = fma(trial_value(trial, 0, fm, k), trial_value(trial, 1, k, fn + e), want);
      }
      wrong |= uint(as_type<uint>(want) != as_type<uint>(got[e]));
    }
  }
  differed[lane] = wrong;
}
