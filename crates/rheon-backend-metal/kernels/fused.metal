// Products with quantized matrices whose terms are fused, in an order that is the same for any number of rows.

#pragma METAL fp contract(off)

// `LANES` values beside each other, one of each row.
template <int LANES>
struct Beside {
  typedef vec<float, LANES> type;
};

template <>
struct Beside<1> {
  typedef float type;
};

// The parts of a matrix whose scales and biases are each a value per group. All is zero if it isn't there.
template <typename T>
struct Parts {
  const device uint8_t* weight;
  const device T* scales;
  const device T* biases;
};

static_assert(sizeof(Parts<float>) == 24, "as the host writes it");

// The parts of a matrix whose scales and biases are a palette of (scale, bias) entries, with an index of `width` bits per group, low
// bits first, the first at bit `offset` of `indices`. All is zero if it isn't there.
template <typename T>
struct Paletted {
  const device uint8_t* weight;
  const device T* palette;
  const device uint8_t* indices;
  uint width;
  uint offset;
};

static_assert(sizeof(Paletted<float>) == 32, "as the host writes it");

// The parts of a matrix of either kind.
template <typename T, bool paletted>
using PartsOf = conditional_t<paletted, Paletted<T>, Parts<T>>;

// Each group's scale and bias, from a group on: those of the `at`th after it, and those from `groups` further on.
template <typename T>
struct Pairs {
  const device T* scales;
  const device T* biases;

  METAL_FUNC float2 operator[](int at) const {
    return float2(float(scales[at]), float(biases[at]));
  }

  METAL_FUNC void skip(int groups) {
    scales += groups;
    biases += groups;
  }
};

// The same, looked up in a palette.
template <typename T>
struct Looked {
  const device T* palette;
  const device uint8_t* indices;
  uint width;
  // Where the first group's index starts.
  size_t bit;

  METAL_FUNC float2 operator[](int at) const {
    // The 4 bytes from the one the index starts in hold it whole.
    const size_t start = bit + size_t(at) * width;
    const device uint8_t* p = indices + (start >> 3);
    const uint word = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
    const uint index = (word >> uint(start & 7)) & ((1u << width) - 1);
    return float2(float(palette[2 * index]), float(palette[2 * index + 1]));
  }

  METAL_FUNC void skip(int groups) {
    bit += size_t(groups) * width;
  }
};

// The scales and biases of a matrix's parts, from group `at` on.
template <typename T>
METAL_FUNC Pairs<T> pairs(const Parts<T> parts, size_t at) {
  return Pairs<T>{parts.scales + at, parts.biases + at};
}

template <typename T>
METAL_FUNC Looked<T> pairs(const Paletted<T> parts, size_t at) {
  return Looked<T>{parts.palette, parts.indices, parts.width, parts.offset + at * parts.width};
}

// Rows that a matrix has together: where they begin in the list of rows, and in `out`.
template <typename P>
struct Together {
  P parts;
  uint first;
  uint unused;
};

static_assert(sizeof(Together<Parts<float>>) == 32, "as the host writes it");
static_assert(sizeof(Together<Paletted<float>>) == 40, "as the host writes it");

// Value `at` of those that are packed in `weight`, the first in the lowest bits.
template <int bits>
METAL_FUNC float unpacked(const device uint8_t* weight, size_t at) {
  const size_t bit = at * bits;
  const uint shift = uint(bit & 7);
  return float((uint(weight[bit >> 3]) >> shift) & ((1u << bits) - 1));
}

// The products of `LANES` rows with a tile of a matrix, whose weights are read once for all. With `fast`, a tile is two SIMD groups
// with four outputs each, and a lane has the next eight of 4-bit inputs. Otherwise it's a SIMD group with one output, and a lane has
// every 32nd input. Scales and biases are read through `parts`, of either kind.
template <typename T, int group, int bits, int LANES, bool fast, typename P>
METAL_FUNC void fused_tile(
    const P parts,
    const thread array<const device T*, LANES>& from,
    device T* out,
    int inputs,
    int outputs,
    uint tile,
    uint simd_gid,
    uint simd_lid) {
  typedef typename Beside<LANES>::type V;
  const auto load = [&](int at) {
    V values;
    if constexpr (LANES == 1) {
      values = float(from[0][at]);
    } else {
      for (int lane = 0; lane < LANES; lane++) {
        values[lane] = float(from[lane][at]);
      }
    }
    return values;
  };
  const auto store = [&](V result, int output) {
    result = simd_sum(result);
    if (int(simd_lid) < LANES) {
      device T* to = out + size_t(simd_lid) * outputs + output;
      if constexpr (LANES == 1) {
        *to = static_cast<T>(result);
      } else {
        *to = static_cast<T>(result[simd_lid]);
      }
    }
  };

  const int width = int(size_t(inputs) * bits / 8), groups = inputs / group;
  if constexpr (fast) {
    constexpr int OUTPUTS = 4, VALUES = 8, BLOCK = VALUES * 32, STEP = group / VALUES;
    const int first = (int(tile) * 2 + int(simd_gid)) * OUTPUTS;
    const device uint8_t* weight = parts.weight + size_t(first) * width + simd_lid * (VALUES / 2);
    auto source = pairs(parts, size_t(first) * groups + simd_lid / STEP);
    V r0 = 0, r1 = 0, r2 = 0, r3 = 0;
    for (int k = int(simd_lid) * VALUES; k < inputs; k += BLOCK) {
      const V v0 = load(k), v1 = load(k + 1), v2 = load(k + 2), v3 = load(k + 3);
      const V v4 = load(k + 4), v5 = load(k + 5), v6 = load(k + 6), v7 = load(k + 7);
      const V sum = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
      // A value is used where it is in its word, so it's divided by what that multiplies it with.
      const V w1 = v1 * 0.0625f, w2 = v2 * 0.00390625f, w3 = v3 * 0.000244140625f;
      const V w5 = v5 * 0.0625f, w6 = v6 * 0.00390625f, w7 = v7 * 0.000244140625f;
      const auto add = [&](V result, int output) {
        const device uint16_t* packed = (const device uint16_t*)(weight + output * width);
        const float2 pair = source[output * groups];
        const V scale = pair.x, bias = pair.y;
        const int p = packed[0], q = packed[1];
        V total = v0 * float(p & 0x000f);
        total = fma(w1, V(float(p & 0x00f0)), total);
        total = fma(w2, V(float(p & 0x0f00)), total);
        total = fma(w3, V(float(p & 0xf000)), total);
        total = fma(v4, V(float(q & 0x000f)), total);
        total = fma(w5, V(float(q & 0x00f0)), total);
        total = fma(w6, V(float(q & 0x0f00)), total);
        total = fma(w7, V(float(q & 0xf000)), total);
        return fma(scale, total, fma(sum, bias, result));
      };
      r0 = add(r0, 0);
      r1 = add(r1, 1);
      r2 = add(r2, 2);
      r3 = add(r3, 3);
      weight += BLOCK / 2;
      source.skip(BLOCK / group);
    }
    store(r0, first);
    store(r1, first + 1);
    store(r2, first + 2);
    store(r3, first + 3);
  } else {
    const device uint8_t* weight = parts.weight + size_t(tile) * width;
    const auto source = pairs(parts, size_t(tile) * groups);
    V result = 0;
    for (int at = int(simd_lid); at < inputs; at += 32) {
      const float2 pair = source[at / group];
      const float scale = pair.x, bias = pair.y;
      const float value = fma(scale, unpacked<bits>(weight, at), bias);
      result = fma(load(at), V(value), result);
    }
    store(result, int(tile));
  }
}

// The products of rows that follow each other, `LANES` at a time, with one matrix. If it's `paletted`, its scales and biases are the
// palette and the indices, and `code` is their width and offset.
template <typename T, int group, int bits, int LANES, bool fast, bool paletted>
[[kernel]] void fused_rows(
    const device uint8_t* weight [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int& inputs [[buffer(5)]],
    const constant int& outputs [[buffer(6)]],
    const constant uint2& code [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const size_t first = size_t(tid.x) * LANES;
  array<const device T*, LANES> from;
  for (int lane = 0; lane < LANES; lane++) {
    from[lane] = x + (first + lane) * inputs;
  }
  const auto parts = [&]() {
    if constexpr (paletted) {
      return Paletted<T>{weight, scales, (const device uint8_t*)biases, code.x, code.y};
    } else {
      return Parts<T>{weight, scales, biases};
    }
  }();
  fused_tile<T, group, bits, LANES, fast>(parts, from, out + first * outputs, inputs, outputs, tid.y, simd_gid, simd_lid);
}

// The same of rows in any order, with a matrix for every `LANES` of them.
template <typename T, int group, int bits, int LANES, bool fast, bool paletted>
[[kernel]] void fused_picked(
    const device Together<PartsOf<T, paletted>>* groups [[buffer(0)]],
    const device T* x [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int& inputs [[buffer(3)]],
    const constant int& outputs [[buffer(4)]],
    const device uint* rows [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const Together<PartsOf<T, paletted>> together = groups[tid.x];
  array<const device T*, LANES> from;
  for (int lane = 0; lane < LANES; lane++) {
    from[lane] = x + size_t(rows[together.first + lane]) * inputs;
  }
  out += size_t(together.first) * outputs;
  fused_tile<T, group, bits, LANES, fast>(together.parts, from, out, inputs, outputs, tid.y, simd_gid, simd_lid);
}

// The same for pick `tid.x` of a route, whose expert is looked up. Zeros if it isn't there.
template <typename T, int group, int bits, int LANES, bool fast, bool paletted, bool own>
[[kernel]] void fused_routed(
    const device PartsOf<T, paletted>* places [[buffer(0)]],
    const device T* x [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int& inputs [[buffer(3)]],
    const constant int& outputs [[buffer(4)]],
    const device uint* route [[buffer(5)]],
    const constant int& top [[buffer(6)]],
    const constant int& experts [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(LANES == 1, "a pick has an expert of its own");
  const uint row = tid.x / uint(top);
  const uint id = route[size_t(row) * 2 * top + tid.x % uint(top)];
  out += size_t(tid.x) * outputs;
  if (id < uint(experts) && places[id].weight != nullptr) {
    array<const device T*, LANES> from;
    from[0] = x + size_t(own ? tid.x : row) * inputs;
    fused_tile<T, group, bits, LANES, fast>(places[id], from, out, inputs, outputs, tid.y, simd_gid, simd_lid);
  } else {
    const uint tile = fast ? 4 : 1;
    const uint at = fast ? (tid.y * 2 + simd_gid) * 4 + simd_lid : tid.y;
    if (simd_lid < tile && at < uint(outputs)) {
      out[at] = T(0);
    }
  }
}
