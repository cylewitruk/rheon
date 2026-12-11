// Embeddings and sums.

// Tokens that the device wrote, which an embedding checks before it reads by them: one not below `limit` reads row 0, and sets
// `wrong`, which fails the work.
constant bool written_tokens [[function_constant(300)]];
constant bool checks_tokens = is_function_constant_defined(written_tokens) && written_tokens;

// A row of a quantized matrix, rounded to the scales' type `E`, then to `T`. If it's `paletted`, its scales and biases are the palette
// and the indices, and `code` is their width and the bit the first index starts at.
template <typename E, typename T, int group_size, int bits, bool paletted = false>
[[kernel]] void embed_affine(
    const device uint* weight [[buffer(0)]],
    const device E* scales [[buffer(1)]],
    const device E* biases [[buffer(2)]],
    const device uint* tokens [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int& width [[buffer(5)]],
    const constant uint2& code [[buffer(6)]],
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
  float scale, bias;
  if (paletted) {
    const uint entry = palette_index((const device uint8_t*)biases, code.y + group * code.x, code.x);
    scale = float(scales[2 * entry]);
    bias = float(scales[2 * entry + 1]);
  } else {
    scale = float(scales[group]);
    bias = float(biases[group]);
  }
  const E value = static_cast<E>(fma(scale, float(q), bias));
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

// `T(op(x))` of each value, in `f32`, as `function` has it.
template <typename T, int OP>
[[kernel]] void unary(
    const device T* x [[buffer(0)]],
    device T* out [[buffer(1)]],
    const constant float& a [[buffer(2)]],
    const constant float& b [[buffer(3)]],
    uint at [[thread_position_in_grid]]) {
  out[at] = static_cast<T>(function(OP, float(x[at]), a, b));
}

// `T(op(a, b))` of each pair of values, in `f32`: their sum if `OP` is 0, else their product.
template <typename T, int OP>
[[kernel]] void binary(
    const device T* a [[buffer(0)]],
    const device T* b [[buffer(1)]],
    device T* out [[buffer(2)]],
    uint at [[thread_position_in_grid]]) {
  const float x = float(a[at]), y = float(b[at]);
  out[at] = static_cast<T>(OP == 0 ? x + y : x * y);
}

// `T(x · scales[r])` of each value of row `r`, `at.y`.
template <typename T>
[[kernel]] void scale_rows(
    const device T* scales [[buffer(0)]],
    const device T* x [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant uint& width [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) {
  const size_t place = size_t(at.y) * width + at.x;
  out[place] = static_cast<T>(float(x[place]) * float(scales[at.y]));
}

// Whether `summed` adds a bias.
constant bool summed_biased [[function_constant(340)]];
constant bool biased = is_function_constant_defined(summed_biased) && summed_biased;

// SIMD groups of a product of `summed`.
constant constexpr int SUMMED = 8;

// `O(Σ matrix · x + bias)` for each output `at.x` of a tile of rows `at.y`: the matrix's weights `W`, `x` of type `T`, sums in `f32`
// split over 8 SIMD groups, as `products` has them, and the groups' sums in order; the `f32` bias, if any, added before the one
// rounding.
template <typename W, typename T, typename O, int R>
[[kernel]] void summed(
    const device W* matrix [[buffer(0)]],
    const device T* x [[buffer(1)]],
    device O* out [[buffer(2)]],
    const constant int& inputs [[buffer(3)]],
    const constant int& outputs [[buffer(4)]],
    const constant int& rows [[buffer(5)]],
    const constant int& aligned [[buffer(6)]],
    const device float* bias [[buffer(7), function_constant(biased)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint g [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[SUMMED * R];
  const int first = int(at.y) * R, held = min(R, rows - first);
  float sums[R];
  products<R>(
      matrix + size_t(at.x) * inputs, x + size_t(first) * inputs, size_t(inputs), held, uint(inputs), g, SUMMED, lane,
      aligned != 0, sums);
  if (lane == 0) {
    for (int r = 0; r < held; r++) {
      parts[int(g) * R + r] = sums[r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (g != 0 || lane != 0) {
    return;
  }
  for (int r = 0; r < held; r++) {
    float sum = parts[r];
    for (int k = 1; k < SUMMED; k++) {
      sum = sum + parts[k * R + r];
    }
    if (biased) {
      sum = sum + bias[at.x];
    }
    out[size_t(first + r) * outputs + at.x] = static_cast<O>(sum);
  }
}

// `T(Σ w · x + bias)` for output `at.x` of row `at.y`, of a quantized matrix: a SIMD group's lanes take every 32nd input, by `fma` in
// `f32`, then `lanes_sum`; each weight `fma(scale, q, bias)` in `f32`, rounded to `T` first if `rounded`. The `f32` bias is added
// before the one rounding.
template <typename E, typename T, int group_size, int bits>
[[kernel]] void biased_affine(
    const device uint* weight [[buffer(0)]],
    const device E* scales [[buffer(1)]],
    const device E* biases [[buffer(2)]],
    const device T* x [[buffer(3)]],
    const device float* bias [[buffer(4)]],
    device T* out [[buffer(5)]],
    const constant uint& inputs [[buffer(6)]],
    const constant uint& outputs [[buffer(7)]],
    const constant int& rounded [[buffer(8)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint per_word = 32 / bits;
  float sum = 0;
  for (uint i = lane; i < inputs; i += 32) {
    const size_t element = size_t(at.x) * inputs + i;
    const size_t group = element / group_size;
    const uint q = (weight[element / per_word] >> (bits * (i % per_word))) & ((1u << bits) - 1);
    float w = fma(float(scales[group]), float(q), float(biases[group]));
    if (rounded) {
      w = float(static_cast<T>(w));
    }
    sum = fma(w, float(x[size_t(at.y) * inputs + i]), sum);
  }
  sum = lanes_sum(sum);
  if (lane == 0) {
    out[size_t(at.y) * outputs + at.x] = static_cast<T>(sum + bias[at.x]);
  }
}

// Whether the step's tokens are read through a map of ids.
constant bool ngram_mapped_c [[function_constant(377)]];
constant bool ngram_mapped = is_function_constant_defined(ngram_mapped_c) && ngram_mapped_c;

// The step's tokens, read through `map` of `entries` ids if `ngram_mapped`: a token past it reads 0, and sets `wrong`.
template <typename I>
struct StepTokens {
  const device I* tokens;
  const device uint* map;
  uint entries;
  device atomic_uint* wrong;

  I at(uint i) const {
    const I token = tokens[i];
    if (!ngram_mapped) {
      return token;
    }
    if (uint(token) >= entries) {
      atomic_store_explicit(wrong, 1, memory_order_relaxed);
      return 0;
    }
    return I(map[token]);
  }
};

// A sequence's token at `place` of its history: its kept tokens' last `real`, then the step's.
template <typename I>
inline I history(const device I* kept, StepTokens<I> tokens, uint context, uint real, uint place) {
  return place < real ? kept[context - real + place] : tokens.at(place - real);
}

// The ids of row `at` of a sequence's step, as `NGramHash` says: for each `m` from 2 to `n`, the tokens shifted by up to `m − 1`
// (`fill` past the first known one, or over a `stop` if `stops`) multiplied by their multipliers, `xor`ed, then for each of that
// `m`'s tables the remainder by its size plus its offset. Unsigned 64-bit arithmetic, which wraps. `I` is the tokens' type.
template <typename I>
[[kernel]] void ngram_ids(
    const device I* tokens [[buffer(0)]],
    const device I* kept [[buffer(1)]],
    const constant ulong* multipliers [[buffer(2)]],
    const constant ulong* sizes [[buffer(3)]],
    const constant ulong* offsets [[buffer(4)]],
    device uint* out [[buffer(5)]],
    const constant uint& n [[buffer(6)]],
    const constant uint& tables [[buffer(7)]],
    const constant uint& context [[buffer(8)]],
    const constant uint& real [[buffer(9)]],
    const constant uint& fill [[buffer(10)]],
    const constant uint& stop [[buffer(11)]],
    const constant int& stops [[buffer(12)]],
    const device uint* map [[buffer(13), function_constant(ngram_mapped)]],
    const constant uint& entries [[buffer(14), function_constant(ngram_mapped)]],
    device atomic_uint* wrong [[buffer(15), function_constant(ngram_mapped)]],
    uint at [[thread_position_in_grid]]) {
  const StepTokens<I> step = ngram_mapped ? StepTokens<I>{tokens, map, entries, wrong} : StepTokens<I>{tokens, nullptr, 0, nullptr};
  const uint place = real + at;
  ulong mixed = ulong(history<I>(kept, step, context, real, place)) * multipliers[0];
  bool ended = false;
  device uint* ids = out + size_t(at) * (n - 1) * tables;
  for (uint m = 2; m <= n; m++) {
    const uint shift = m - 1;
    I token = fill;
    if (shift <= place) {
      const I prior = history<I>(kept, step, context, real, place - shift);
      ended = ended || (stops != 0 && prior == I(stop));
      token = ended ? I(fill) : prior;
    }
    mixed ^= ulong(token) * multipliers[m - 1];
    for (uint t = 0; t < tables; t++) {
      const uint table = (m - 2) * tables + t;
      ids[table] = uint(mixed % sizes[table] + offsets[table]);
    }
  }
}

// A sequence's last `context` tokens after its first `after` known ones (its kept tokens' last `real`, then the step's, mapped if
// they are hashed mapped), zeros before the first: token `at.x` of slot `at.y`, which holds those after the step's row `at.y` with `every_row`, else after the last.
template <typename I>
[[kernel]] void ngram_kept(
    const device I* tokens [[buffer(0)]],
    const device I* kept [[buffer(1)]],
    device I* next [[buffer(2)]],
    const constant uint& context [[buffer(3)]],
    const constant uint& real [[buffer(4)]],
    const constant uint& count [[buffer(5)]],
    const constant int& every_row [[buffer(6)]],
    const device uint* map [[buffer(7), function_constant(ngram_mapped)]],
    const constant uint& entries [[buffer(8), function_constant(ngram_mapped)]],
    device atomic_uint* wrong [[buffer(9), function_constant(ngram_mapped)]],
    uint2 at [[thread_position_in_grid]]) {
  const StepTokens<I> step = ngram_mapped ? StepTokens<I>{tokens, map, entries, wrong} : StepTokens<I>{tokens, nullptr, 0, nullptr};
  const uint end = real + (every_row ? at.y + 1 : count);
  next[size_t(at.y) * context + at.x] =
      end + at.x < context ? 0 : history<I>(kept, step, context, real, end + at.x - context);
}

// A value gated for stream `at.x` of row `at.y` by a key of that stream: `T(sigmoid(sign(d) · sqrt(max(|d|, 10^-6))) · value)`, `d =
// Σ key · stream / root`, summed in channel order, a product then a sum, as the contract says. A SIMD group a stream: lane 0 sums,
// then all write.
template <typename T>
[[kernel]] void stream_gate(
    const device T* keys [[buffer(0)]],
    const device T* streams [[buffer(1)]],
    const device T* value [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant uint& hidden [[buffer(4)]],
    const constant uint& count [[buffer(5)]],
    const constant float& root [[buffer(6)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
#pragma METAL fp contract(off)
  const size_t first = (size_t(at.y) * count + at.x) * hidden;
  float sum = 0;
  if (lane == 0) {
    for (uint i = 0; i < hidden; i++) {
      const float product = float(keys[first + i]) * float(streams[first + i]);
      sum = sum + product;
    }
  }
  const float d = simd_broadcast(sum, 0) / root;
  const float sign = d == 0 ? 0 : (d < 0 ? -1 : 1);
  const float gate = sigmoid(sign * metal::precise::sqrt(maximum(metal::abs(d), 1e-6f)));
  for (uint i = lane; i < hidden; i += 32) {
    out[first + i] = static_cast<T>(gate * float(value[size_t(at.y) * hidden + i]));
  }
}

// Each stream `at.x` of row `at.y` plus a value, gated by how well the stream matches a key of its own, as `KeyedGate` says: `T(s + g ·
// value)`, `g = sigmoid(copysign(sqrt(max(|d|, floor)), d))`, `d = (Σ s · w · key) · (r(s) · r(key)) · scale`, `r(v) = 1 / sqrt(Σ v² /
// width + eps)`, all in `f32`, the sums in channel order from `-0`. A SIMD group a stream: lane 0 sums, then all write. A row of `keyed`
// is each stream's key, then the value.
template <typename T>
[[kernel]] void keyed_gate(
    const device float* weights [[buffer(0)]],
    const device T* keyed [[buffer(1)]],
    const device T* streams [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant uint& width [[buffer(4)]],
    const constant uint& count [[buffer(5)]],
    const constant float& eps [[buffer(6)]],
    const constant float& floor [[buffer(7)]],
    const constant float& scale [[buffer(8)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
#pragma METAL fp contract(off)
  const size_t first = (size_t(at.y) * count + at.x) * width;
  const device T* key = keyed + size_t(at.y) * (count + 1) * width + size_t(at.x) * width;
  const device T* value = keyed + (size_t(at.y) * (count + 1) + count) * width;
  const device float* w = weights + size_t(at.x) * width;
  float gate = 0;
  if (lane == 0) {
    float dot = -0.0f, own = -0.0f, keys = -0.0f;
    for (uint i = 0; i < width; i++) {
      const float s = streams[first + i], k = key[i];
      const float term = s * w[i] * k;
      dot = dot + term;
      const float square = s * s, key_square = k * k;
      own = own + square;
      keys = keys + key_square;
    }
    const float n = float(width);
    const float r = metal::precise::divide(1.0f, metal::precise::sqrt(metal::precise::divide(own, n) + eps));
    const float q = metal::precise::divide(1.0f, metal::precise::sqrt(metal::precise::divide(keys, n) + eps));
    const float d = dot * (r * q) * scale;
    gate = sigmoid(metal::copysign(metal::precise::sqrt(maximum(metal::abs(d), floor)), d));
  }
  gate = simd_broadcast(gate, 0);
  for (uint i = lane; i < width; i += 32) {
    const float gated = gate * float(value[i]);
    out[first + i] = static_cast<T>(float(streams[first + i]) + gated);
  }
}

// A low-rank term's first product, `h[row][r] = Σ_i a[r][i] · x[row][i]`, over the inputs in order, in f32: a thread for each `r`
// (x) of each row (y).
template <typename T>
[[kernel]] void low_rank_down(
    const device T* x [[buffer(0)]],
    const device float* a [[buffer(1)]],
    device float* h [[buffer(2)]],
    const constant int& inputs [[buffer(3)]],
    const constant int& rank [[buffer(4)]],
    uint2 at [[thread_position_in_grid]]) {
  const device T* row = x + size_t(at.y) * uint(inputs);
  const device float* factor = a + size_t(at.x) * uint(inputs);
  float sum = -0.0f;
  for (int i = 0; i < inputs; i++) {
    sum += factor[i] * float(row[i]);
  }
  h[size_t(at.y) * uint(rank) + at.x] = sum;
}

// Its second, `t[row][o] = (Σ_r b[o][r] · h[row][r]) · scale`, over the rank in order, in `F`, f32: a thread for each output (x) of
// each row (y).
template <typename F>
[[kernel]] void low_rank_up(
    const device F* h [[buffer(0)]],
    const device F* b [[buffer(1)]],
    device F* t [[buffer(2)]],
    const constant int& rank [[buffer(3)]],
    const constant int& outputs [[buffer(4)]],
    const constant F& scale [[buffer(5)]],
    uint2 at [[thread_position_in_grid]]) {
  const device F* low = h + size_t(at.y) * uint(rank);
  const device F* factor = b + size_t(at.x) * uint(rank);
  F sum = -0.0f;
  for (int r = 0; r < rank; r++) {
    sum += factor[r] * low[r];
  }
  t[size_t(at.y) * uint(outputs) + at.x] = sum * scale;
}

// A term added to a product's output, `T(out + term)`. A zero term, known by its bits, leaves the value as it is, as adding -0.0 does,
// subnormals included where the device flushes them.
template <typename T>
[[kernel]] void add_term(
    const device float* term [[buffer(0)]],
    device T* out [[buffer(1)]],
    uint at [[thread_position_in_grid]]) {
  const float added = term[at];
  if ((as_type<uint>(added) & 0x7FFFFFFFu) != 0) {
    out[at] = static_cast<T>(float(out[at]) + added);
  }
}

// The largest of each block of `block` values of each row, `width` wide, from the first: NaN if either is NaN (`f32`'s canonical one),
// else the larger, `+0` over `-0`; a missing value -∞. Compared by their bits alone, so that no comparison of floats flushes a
// subnormal. A thread a block, `at.y` the row.
template <typename S>
[[kernel]] void row_block_max(
    const device S* x [[buffer(0)]],
    device S* out [[buffer(1)]],
    const constant uint& width [[buffer(2)]],
    const constant uint& block [[buffer(3)]],
    uint2 at [[thread_position_in_grid]],
    uint2 size [[threads_per_grid]]) {
  const device S* row = x + size_t(at.y) * width;
  const ulong first = ulong(at.x) * block, last = min(first + block, ulong(width));
  // The bits of the largest, and its key in the values' order.
  uint top = as_type<uint>(-INFINITY);
  bool nan = false;
  auto key = [](uint bits) { return (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u; };
  for (ulong i = first; i < last; i++) {
    const uint v = as_type<uint>(row[i]);
    nan = nan || (v & 0x7fffffffu) > 0x7f800000u;
    top = key(v) > key(top) ? v : top;
  }
  out[size_t(at.y) * size.x + at.x] = as_type<S>(nan ? 0x7fc00000u : top);
}
