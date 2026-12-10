// Rows in blocks of small floats, as `rheon_core::BlockEncoding` has them, bit for bit: a block's scale by its rule from its largest
// magnitude raised to the floor, each value divided by it, clamped and rounded to the nearest, ties to even.

// The small float types, as `rheon_core::Minifloat` numbers them here.
constant uint E4M3 = 0;
constant uint E2M1 = 1;
constant uint E8M0 = 2;

// How a block's scale follows from its largest magnitude.
constant uint POWER_UP = 0;

// 2^e, exactly where `float` holds it: zero below its least subnormal, infinite past its largest.
inline float pow2(int e) {
  if (e >= 128) {
    return INFINITY;
  }
  if (e >= -126) {
    return as_type<float>(uint(e + 127) << 23);
  }
  if (e >= -149) {
    return as_type<float>(1u << uint(e + 149));
  }
  return 0.0f;
}

inline int exponent_field(float v) {
  return int((as_type<uint>(v) >> 23) & 0xff);
}

inline float largest(uint kind) {
  return kind == E4M3 ? 448.0f : kind == E2M1 ? 6.0f : pow2(127);
}

// Mantissa bits and bias.
inline int2 layout(uint kind) {
  return kind == E4M3 ? int2(3, 7) : kind == E2M1 ? int2(1, 1) : int2(0, 127);
}

// The value of `code`, exactly.
inline float decode(uint kind, uint code) {
  if (kind == E8M0) {
    return code == 0xff ? NAN : pow2(int(code) - 127);
  }
  const uint top = kind == E4M3 ? 7 : 3;
  const bool negative = ((code >> top) & 1) != 0;
  const uint magnitude = code & ((1u << top) - 1);
  if (kind == E4M3 && magnitude == 0x7f) {
    return NAN;
  }
  const int2 l = layout(kind);
  const uint exponent = magnitude >> uint(l.x), mantissa = magnitude & ((1u << uint(l.x)) - 1);
  const float value = exponent == 0 ? float(mantissa) * pow2(1 - l.y - l.x)
                                    : float((1u << uint(l.x)) | mantissa) * pow2(int(exponent) - l.y - l.x);
  return negative ? -value : value;
}

// The code of a number rounded to an element type: to the nearest, ties to even, past the largest saturating to it; zero keeps its sign.
inline uint encode(uint kind, float value) {
  const uint top = kind == E4M3 ? 7 : 3;
  const uint sign = signbit(value) ? (1u << top) : 0u;
  if (isnan(value)) {
    return kind == E4M3 ? (0x7fu | sign) : 0u;
  }
  const int2 l = layout(kind);
  const int most = kind == E4M3 ? 0x7e : 0x7;
  const float magnitude = fabs(value);
  int code;
  if (isinf(magnitude)) {
    code = most;
  } else if (magnitude < pow2(1 - l.y)) {
    // Multiples of the least subnormal; the multiple past the last is the least normal value's code.
    code = int(rint(magnitude * pow2(l.y - 1 + l.x)));
  } else {
    const int e = exponent_field(magnitude) - 127;
    const int steps = int(rint(magnitude * pow2(l.x - e)));
    code = ((e + l.y) << l.x) + steps - (1 << l.x);
  }
  return uint(min(code, most)) | sign;
}

// The code of a scale, past the scale type's largest stored as it; a scale the type can't hold is code 0.
inline uint stored(uint kind, float scale) {
  const float value = fmin(scale, largest(kind));
  if (kind != E8M0) {
    return encode(kind, value);
  }
  if (isnan(value)) {
    return 0xff;
  }
  if (value > 0.0f && isfinite(value) && (as_type<uint>(value) & 0x7fffff) == 0) {
    return uint(exponent_field(value));
  }
  // 2^-127, the one subnormal float the type holds, is code 0, as is any value it can't hold.
  return 0u;
}

// A block's scale, from its largest magnitude raised to the floor: its code, and the value its values are divided by, which is the
// code's but for a block with an infinity.
struct Scale {
  uint code;
  float value;
};

inline Scale scale_of(uint element, uint kind, uint rule, float amax) {
  const float most = largest(element);
  if (rule == POWER_UP) {
    const float scaled = amax * metal::precise::divide(1.0f, most);
    const uint mantissa = as_type<uint>(scaled) & 0x7fffff;
    const float scale = pow2(exponent_field(scaled) - 127 + int(mantissa != 0));
    const uint code = stored(kind, scale);
    return {code, isfinite(scale) ? decode(kind, code) : scale};
  }
  const uint code = stored(kind, metal::precise::divide(amax, most));
  return {code, decode(kind, code)};
}

// What blocks are and what this lane reads: the element and scale types, the values a block, its rule, its floor; and the block's
// largest magnitude of the values, the lanes of a block together.
struct Blocks {
  uint element;
  uint kind;
  uint block;
  uint rule;
  float floor;
};

inline Scale block_scale(constant Blocks& b, float value) {
  // `fmax` ignores NaN.
  float amax = isnan(value) ? 0.0f : fabs(value);
  for (uint offset = b.block / 2; offset > 0; offset /= 2) {
    amax = fmax(amax, simd_shuffle_xor(amax, ushort(offset)));
  }
  return scale_of(b.element, b.kind, b.rule, fmax(amax, b.floor));
}

// The code of `value` in a block of scale `scale`: divided by it, clamped and rounded. `fmax` and `fmin` ignore NaN.
inline uint code_of(constant Blocks& b, float value, float scale) {
  const float most = largest(b.element);
  return encode(b.element, fmin(fmax(metal::precise::divide(value, scale), -most), most));
}

// `value` as a `T`, every NaN as one, whichever NaN the GPU's arithmetic or conversion made: the bits are chosen after the
// conversion, which on some GPUs gives a `bfloat` NaN of its own.
template <typename T>
inline T written(float value) {
  return static_cast<T>(isnan(value) ? as_type<float>(0x7fc00000u) : value);
}

template <>
inline bfloat written<bfloat>(float value) {
  const ushort bits = as_type<ushort>(static_cast<bfloat>(value));
  return as_type<bfloat>(isnan(value) ? ushort(0x7fc0) : bits);
}

// Each value of `x`, `count` in all, as packing and unpacking it gives it, into `out`. A SIMD group takes 32 values; a block is a
// power of two at most 32.
template <typename T>
[[kernel]] void round_blocks(
    const device T* x [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant Blocks& b [[buffer(2)]],
    const constant uint& count [[buffer(3)]],
    uint at [[thread_position_in_grid]]) {
  const float value = at < count ? float(x[at]) : 0.0f;
  const Scale scale = block_scale(b, value);
  if (at < count) {
    out[at] = written<T>(decode(b.element, code_of(b, value, scale.value)) * scale.value);
  }
}

// The same values packed: their codes into `values`, two to a byte, the first in the low bits, for E2M1, and each block's scale's
// code into `scales`.
template <typename T>
[[kernel]] void pack_blocks(
    const device T* x [[buffer(0)]],
    device uchar* values [[buffer(1)]],
    device uchar* scales [[buffer(2)]],
    constant Blocks& b [[buffer(3)]],
    const constant uint& count [[buffer(4)]],
    uint at [[thread_position_in_grid]]) {
  const float value = at < count ? float(x[at]) : 0.0f;
  const Scale scale = block_scale(b, value);
  const uint code = code_of(b, value, scale.value);
  const uint next = simd_shuffle_down(code, ushort(1));
  if (at >= count) {
    return;
  }
  if (at % b.block == 0) {
    scales[at / b.block] = uchar(scale.code);
  }
  if (b.element == E2M1) {
    if (at % 2 == 0) {
      values[at / 2] = uchar((code & 0xf) | ((next & 0xf) << 4));
    }
  } else {
    values[at] = uchar(code);
  }
}
