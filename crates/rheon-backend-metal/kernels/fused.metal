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

// The parts of a matrix. All is zero if it isn't there.
template <typename T>
struct Parts {
  const device uint8_t* weight;
  const device T* scales;
  const device T* biases;
};

static_assert(sizeof(Parts<float>) == 24, "as the host writes it");

// Rows that a matrix has together: where they begin in the list of rows, and in `out`.
template <typename T>
struct Together {
  Parts<T> parts;
  uint first;
  uint unused;
};

static_assert(sizeof(Together<float>) == 32, "as the host writes it");

// Value `at` of those that are packed in `weight`, the first in the lowest bits.
template <int bits>
METAL_FUNC float unpacked(const device uint8_t* weight, size_t at) {
  const size_t bit = at * bits;
  const uint shift = uint(bit & 7);
  return float((uint(weight[bit >> 3]) >> shift) & ((1u << bits) - 1));
}

// The products of `LANES` rows with a tile of a matrix, whose weights are read once for all. With `fast`, a tile is two SIMD groups
// with four outputs each, and a lane has the next eight of 4-bit inputs. Otherwise it's a SIMD group with one output, and a lane has
// every 32nd input.
template <typename T, int group, int bits, int LANES, bool fast>
METAL_FUNC void fused_tile(
    const Parts<T> parts,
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
    const device T* scales = parts.scales + size_t(first) * groups + simd_lid / STEP;
    const device T* biases = parts.biases + size_t(first) * groups + simd_lid / STEP;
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
        const V scale = float(scales[output * groups]), bias = float(biases[output * groups]);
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
      scales += BLOCK / group;
      biases += BLOCK / group;
    }
    store(r0, first);
    store(r1, first + 1);
    store(r2, first + 2);
    store(r3, first + 3);
  } else {
    const device uint8_t* weight = parts.weight + size_t(tile) * width;
    const device T* scales = parts.scales + size_t(tile) * groups;
    const device T* biases = parts.biases + size_t(tile) * groups;
    V result = 0;
    for (int at = int(simd_lid); at < inputs; at += 32) {
      const float scale = scales[at / group], bias = biases[at / group];
      const float value = fma(scale, unpacked<bits>(weight, at), bias);
      result = fma(load(at), V(value), result);
    }
    store(result, int(tile));
  }
}

// The products of rows that follow each other, `LANES` at a time, with one matrix.
template <typename T, int group, int bits, int LANES, bool fast>
[[kernel]] void fused_rows(
    const device uint8_t* weight [[buffer(0)]],
    const device T* scales [[buffer(1)]],
    const device T* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int& inputs [[buffer(5)]],
    const constant int& outputs [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const size_t first = size_t(tid.x) * LANES;
  array<const device T*, LANES> from;
  for (int lane = 0; lane < LANES; lane++) {
    from[lane] = x + (first + lane) * inputs;
  }
  fused_tile<T, group, bits, LANES, fast>(
      Parts<T>{weight, scales, biases}, from, out + first * outputs, inputs, outputs, tid.y, simd_gid, simd_lid);
}

// The same of rows in any order, with a matrix for every `LANES` of them.
template <typename T, int group, int bits, int LANES, bool fast>
[[kernel]] void fused_picked(
    const device Together<T>* groups [[buffer(0)]],
    const device T* x [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int& inputs [[buffer(3)]],
    const constant int& outputs [[buffer(4)]],
    const device uint* rows [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const Together<T> together = groups[tid.x];
  array<const device T*, LANES> from;
  for (int lane = 0; lane < LANES; lane++) {
    from[lane] = x + size_t(rows[together.first + lane]) * inputs;
  }
  out += size_t(together.first) * outputs;
  fused_tile<T, group, bits, LANES, fast>(together.parts, from, out, inputs, outputs, tid.y, simd_gid, simd_lid);
}

// The same for pick `tid.x` of a route, whose expert is looked up. Zeros if it isn't there.
template <typename T, int group, int bits, int LANES, bool fast, bool own>
[[kernel]] void fused_routed(
    const device Parts<T>* places [[buffer(0)]],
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
