// Matrices whose scales and biases are a palette of (scale, bias) entries with an index per group, and their decoding to a value of
// each per group.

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

// Groups a thread of a decoder takes, one after another.
constant constexpr uint EACH = 8;

// Groups `first` to `first + EACH` of `groups`, those there are, of a matrix of `U`s with the scales' bits: each one's entry of
// `palette`, its scale to `scales` and its bias to `biases`, 16 bytes at a time when all are there, so both must start on 16 bytes.
// The indices are read a byte at a time, each byte once.
template <typename U>
METAL_FUNC void decode_groups(
    const device uint8_t* palette,
    const device uint8_t* indices,
    size_t offset,
    uint width,
    uint first,
    uint groups,
    device U* scales,
    device U* biases) {
  if (first >= groups) {
    return;
  }
  const size_t start = offset + size_t(first) * width;
  const device uint8_t* p = indices + (start >> 3);
  const uint mask = (1u << width) - 1;
  const uint count = min(EACH, groups - first);
  ulong window = 0;
  uint have = 0, skip = uint(start & 7);
  vec<U, EACH> s, b;
#pragma unroll
  for (uint k = 0; k < EACH; k++) {
    if (k < count) {
      while (have < skip + width) {
        window |= ulong(*p++) << have;
        have += 8;
      }
      const uint at = uint(window >> skip) & mask;
      window >>= skip + width;
      have -= skip + width;
      skip = 0;
      const vec<U, 2> entry = ((const device vec<U, 2>*)palette)[at];
      s[k] = entry.x;
      b[k] = entry.y;
    }
  }
  // Values of `U` that 16 bytes hold.
  constexpr uint WIDE = 16 / sizeof(U);
  static_assert(EACH % WIDE == 0, "groups of a thread are whole 16 bytes");
  if (count == EACH) {
#pragma unroll
    for (uint at = 0; at < EACH; at += WIDE) {
      vec<U, WIDE> scale, bias;
#pragma unroll
      for (uint k = 0; k < WIDE; k++) {
        scale[k] = s[at + k];
        bias[k] = b[at + k];
      }
      *(device vec<U, WIDE>*)(scales + first + at) = scale;
      *(device vec<U, WIDE>*)(biases + first + at) = bias;
    }
  } else {
#pragma unroll
    for (uint k = 0; k < EACH; k++) {
      if (k < count) {
        scales[first + k] = s[k];
        biases[first + k] = b[k];
      }
    }
  }
}

// A matrix to decode: its palette, indices, their width and first bit, as `Paletted` has them; its groups; and where in the scratch
// its scales and its biases go, in bytes.
struct Decoding {
  const device uint8_t* palette;
  const device uint8_t* indices;
  uint width;
  uint offset;
  uint groups;
  uint unused;
  ulong scales;
  ulong biases;
};

static_assert(sizeof(Decoding) == 48, "as the host writes it");

// Groups `EACH tid.x` on of matrix `tid.y`, of scales whose bits are a `U`. Its scales and biases start on 16 bytes.
template <typename U>
[[kernel]] void decode_palettes(
    const device Decoding* matrices [[buffer(0)]],
    device uint8_t* scratch [[buffer(1)]],
    uint2 tid [[thread_position_in_grid]]) {
  const Decoding m = matrices[tid.y];
  device U* scales = (device U*)(scratch + m.scales);
  device U* biases = (device U*)(scratch + m.biases);
  decode_groups<U>(m.palette, m.indices, m.offset, m.width, tid.x * EACH, m.groups, scales, biases);
}

// Groups `EACH tid` on of one matrix whose parts are bound as buffers, for GPUs that read nothing by address: its palette and indices,
// its scales and biases, which start on 16 bytes, and the indices' width, first bit and its groups in `code`, whose fourth is unused.
template <typename U>
[[kernel]] void decode_palette(
    const device uint8_t* palette [[buffer(0)]],
    const device uint8_t* indices [[buffer(1)]],
    device U* scales [[buffer(2)]],
    device U* biases [[buffer(3)]],
    const constant uint4& code [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  decode_groups<U>(palette, indices, code.y, code.x, tid * EACH, code.z, scales, biases);
}

// Pick `tid.x` of row `tid.y` of a route of `top` picks a row, as `route` writes it: the first pick of each of `experts` lists its
// expert. `listed` has a mark for each expert, all zero, then how many are listed, zero, then room for each pick, in no fixed order.
template <typename I>
[[kernel]] void list_picked(
    const device I* route [[buffer(0)]],
    device atomic_uint* listed [[buffer(1)]],
    const constant int& top [[buffer(2)]],
    const constant int& experts [[buffer(3)]],
    uint2 tid [[thread_position_in_grid]]) {
  const uint id = uint(route[size_t(tid.y) * 2 * top + tid.x]);
  if (id < uint(experts) && atomic_exchange_explicit(&listed[id], 1u, memory_order_relaxed) == 0u) {
    const uint slot = atomic_fetch_add_explicit(&listed[experts], 1u, memory_order_relaxed);
    atomic_store_explicit(&listed[experts + 1 + slot], id, memory_order_relaxed);
  }
}

// A routed matrix of each expert, to decode for the listed ones: its table of paletted places; where in the plain tables its decoded
// places go, and where in the scratch its listed experts' scales and biases go, in bytes, each expert's after the last's; its groups;
// and bytes of a listed expert's scales, and again of its biases, a multiple of 16.
struct RoutedDecoding {
  const device uint8_t* paletted;
  ulong plain;
  ulong scratch;
  uint groups;
  uint half_slot;
};

static_assert(sizeof(RoutedDecoding) == 32, "as the host writes it");

// Groups `EACH tid.x` on of matrix `m` of expert `id`, of scales whose bits are a `U`, into slot `slot` of the scratch; the first thread
// writes the expert's plain place, which is zero if the expert isn't there.
template <typename U>
METAL_FUNC void decode_expert(
    const RoutedDecoding m,
    uint id,
    uint slot,
    device uint8_t* scratch,
    device uint8_t* plain,
    uint3 tid) {
  const Paletted<U> place = ((const device Paletted<U>*)m.paletted)[id];
  device uint8_t* at = scratch + m.scratch + size_t(slot) * 2 * m.half_slot;
  device U* scales = (device U*)at;
  device U* biases = (device U*)(at + m.half_slot);
  const bool there = place.weight != nullptr;
  if (tid.x == 0) {
    ((device Parts<U>*)(plain + m.plain))[id] = there ? Parts<U>{place.weight, scales, biases} : Parts<U>{nullptr, nullptr, nullptr};
  }
  if (there) {
    const device uint8_t* palette = (const device uint8_t*)place.palette;
    decode_groups<U>(palette, place.indices, place.offset, place.width, tid.x * EACH, m.groups, scales, biases);
  }
}

// Matrix `tid.z` of listed expert `tid.y`, as [`decode_expert`] decodes it into slot `tid.y`.
template <typename U>
[[kernel]] void decode_routed(
    const device RoutedDecoding* matrices [[buffer(0)]],
    const device uint* listed [[buffer(1)]],
    device uint8_t* scratch [[buffer(2)]],
    device uint8_t* plain [[buffer(3)]],
    const constant int& experts [[buffer(4)]],
    uint3 tid [[thread_position_in_grid]]) {
  if (tid.y >= listed[experts]) {
    return;
  }
  const uint id = listed[experts + 1 + tid.y];
  decode_expert<U>(matrices[tid.z], id, tid.y, scratch, plain, tid);
}

// Matrix `tid.z` of the expert of pick `tid.y` of a route of `top` picks a row, as `route` writes it, if it is the first pick of its
// expert, one of `experts`: as [`decode_expert`] decodes it into slot `tid.y`. For routes of few picks, which are compared with each other.
template <typename U>
[[kernel]] void decode_route(
    const device RoutedDecoding* matrices [[buffer(0)]],
    const device uint* route [[buffer(1)]],
    device uint8_t* scratch [[buffer(2)]],
    device uint8_t* plain [[buffer(3)]],
    const constant int& experts [[buffer(4)]],
    const constant int& top [[buffer(5)]],
    uint3 tid [[thread_position_in_grid]]) {
  // Whether the pick is its expert's first, by its row's picks before it and earlier rows'.
  const uint picks = uint(top), row = tid.y / picks, place = tid.y - row * picks;
  const device uint* ids = route + size_t(row) * 2 * picks;
  const uint id = ids[place];
  if (id >= uint(experts)) {
    return;
  }
  for (uint before = 0; before < place; before++) {
    if (ids[before] == id) {
      return;
    }
  }
  for (const device uint* earlier = route; earlier < ids; earlier += 2 * picks) {
    for (uint before = 0; before < picks; before++) {
      if (earlier[before] == id) {
        return;
      }
    }
  }
  decode_expert<U>(matrices[tid.z], id, tid.y, scratch, plain, tid);
}
