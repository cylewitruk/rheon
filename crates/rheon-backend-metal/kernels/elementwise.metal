// Embeddings and sums.

// Tokens that the device wrote, which an embedding checks before it reads by them: one not below `limit` reads row 0, and sets
// `wrong`, which fails the work.
constant bool written_tokens [[function_constant(300)]];
constant bool checks_tokens = is_function_constant_defined(written_tokens) && written_tokens;

// A row of a quantized matrix, rounded to the scales' type `E`, then to `T`.
template <typename E, typename T, int group_size, int bits>
[[kernel]] void embed_affine(
    const device uint* weight [[buffer(0)]],
    const device E* scales [[buffer(1)]],
    const device E* biases [[buffer(2)]],
    const device uint* tokens [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int& width [[buffer(5)]],
    device atomic_uint* wrong [[buffer(8), function_constant(checks_tokens)]],
    const constant int& limit [[buffer(9), function_constant(checks_tokens)]],
    uint2 at [[thread_position_in_grid]]) {
  constexpr int per_word = 32 / bits;
  uint token = tokens[at.y];
  if (checks_tokens && token >= uint(limit)) {
    atomic_store_explicit(wrong, 1, memory_order_relaxed);
    token = 0;
  }
  const size_t element = size_t(token) * size_t(width) + at.x;
  const size_t group = element / group_size;
  const uint q = (weight[element / per_word] >> (bits * (at.x % per_word))) & ((1u << bits) - 1);
  const E value = static_cast<E>(fma(float(scales[group]), float(q), float(biases[group])));
  out[size_t(at.y) * size_t(width) + at.x] = static_cast<T>(value);
}

// A row of an unquantized matrix, rounded to `T`.
template <typename E, typename T>
[[kernel]] void embed_dense(
    const device E* weight [[buffer(0)]],
    const device uint* tokens [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int& width [[buffer(3)]],
    device atomic_uint* wrong [[buffer(8), function_constant(checks_tokens)]],
    const constant int& limit [[buffer(9), function_constant(checks_tokens)]],
    uint2 at [[thread_position_in_grid]]) {
  uint token = tokens[at.y];
  if (checks_tokens && token >= uint(limit)) {
    atomic_store_explicit(wrong, 1, memory_order_relaxed);
    token = 0;
  }
  const E value = weight[size_t(token) * size_t(width) + at.x];
  out[size_t(at.y) * size_t(width) + at.x] = static_cast<T>(value);
}

template <typename T>
[[kernel]] void add(
    const device T* a [[buffer(0)]],
    const device T* b [[buffer(1)]],
    device T* out [[buffer(2)]],
    uint at [[thread_position_in_grid]]) {
  out[at] = a[at] + b[at];
}

// Each row's best score's index: the highest, the lowest index of a tie. A row with a NaN gets 0xFFFFFFFF. A threadgroup a row, of
// whole SIMD groups.
template <typename T>
[[kernel]] void best(
    const device T* scores [[buffer(0)]],
    device uint* out [[buffer(1)]],
    const constant int& width [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint at [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]) {
  const device T* x = scores + size_t(row) * uint(width);
  float value = -INFINITY;
  uint id = 0xFFFFFFFFu;
  bool nan = false;
  for (uint i = at; i < uint(width); i += threads) {
    const float v = float(x[i]);
    nan = nan || isnan(v);
    if (v > value || id == 0xFFFFFFFFu) {
      value = v;
      id = i;
    }
  }
  // Better: higher, or as high with a lower index. A thread that saw nothing has the highest index.
  for (ushort step = 16; step > 0; step /= 2) {
    const float other = simd_shuffle_down(value, step);
    const uint other_id = simd_shuffle_down(id, step);
    if (other > value || (other == value && other_id < id)) {
      value = other;
      id = other_id;
    }
  }
  nan = simd_any(nan);
  threadgroup float values[32];
  threadgroup uint ids[32];
  threadgroup bool nans[32];
  if (lane == 0) {
    values[group] = value;
    ids[group] = id;
    nans[group] = nan;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (group == 0) {
    const uint groups = (threads + 31) / 32;
    value = lane < groups ? values[lane] : -INFINITY;
    id = lane < groups ? ids[lane] : 0xFFFFFFFFu;
    nan = lane < groups && nans[lane];
    for (ushort step = 16; step > 0; step /= 2) {
      const float other = simd_shuffle_down(value, step);
      const uint other_id = simd_shuffle_down(id, step);
      if (other > value || (other == value && other_id < id)) {
        value = other;
        id = other_id;
      }
    }
    nan = simd_any(nan);
    if (lane == 0) {
      out[row] = nan ? 0xFFFFFFFFu : id;
    }
  }
}

// What a check of `rows` tokens keeps, from each row's best token: as `rheon_core::decide`, writing its record (rows kept, the next
// token, whether it failed, the index of the guessing layer's pair that goes on) and the `room` tokens after the pairs' rows. One
// thread.
template <typename W>
[[kernel]] void decide(
    const device W* picks [[buffer(0)]],
    const device uint* tokens [[buffer(1)]],
    device uint* record [[buffer(2)]],
    device uint* copy [[buffer(3)]],
    device uint* after [[buffer(4)]],
    const constant int& rows [[buffer(5)]],
    const constant int& room [[buffer(6)]],
    const constant int& waited [[buffer(7)]]) {
  const uint nan = 0xFFFFFFFFu;
  uint kept = 1;
  while (kept < uint(rows) && picks[kept - 1] == tokens[kept] && tokens[kept] != nan) {
    kept++;
  }
  const uint next = picks[kept - 1];
  bool failed = false;
  for (uint i = 0; i < kept; i++) {
    failed = failed || picks[i] == nan;
  }
  const uint4 words = uint4(kept, next, failed ? 1u : 0u, uint(waited) + kept - 1);
  for (uint i = 0; i < 4; i++) {
    record[i] = words[i];
    copy[i] = words[i];
  }
  uint at = 0;
  if (!failed) {
    for (uint i = waited != 0 ? 0u : 1u; i < kept; i++) {
      after[at++] = tokens[i];
    }
  }
  for (; at < uint(room); at++) {
    after[at] = failed ? 0u : next;
  }
}

// The sum, as `add`'s, of row `index[at]` of `a` and of `b`, which have `rows` of `width`, or of the first, if that is past them.
template <typename T>
[[kernel]] void add_row_at(
    const device T* a [[buffer(0)]],
    const device T* b [[buffer(1)]],
    const device uint* index [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant int& width [[buffer(4)]],
    const constant int& rows [[buffer(5)]],
    const constant int& at [[buffer(6)]],
    uint value [[thread_position_in_grid]]) {
  const uint row = index[at] < uint(rows) ? index[at] : 0u;
  const size_t from = size_t(row) * uint(width) + value;
  out[value] = a[from] + b[from];
}

// Values as another type.
template <typename T, typename U>
[[kernel]] void convert(
    const device T* x [[buffer(0)]],
    device U* out [[buffer(1)]],
    uint at [[thread_position_in_grid]]) {
  out[at] = static_cast<U>(x[at]);
}

// The same, from the value of `x` whose index `place` holds when it runs. Those past `values` read as zero.
template <typename T, typename U>
[[kernel]] void convert_placed(
    const device T* x [[buffer(0)]],
    const device uint* place [[buffer(1)]],
    device U* out [[buffer(2)]],
    constant uint& values [[buffer(3)]],
    uint at [[thread_position_in_grid]]) {
  const ulong from = ulong(place[0]) + at;
  out[at] = from < values ? static_cast<U>(x[from]) : U(0);
}
