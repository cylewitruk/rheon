// Latent attention.

// Products are added after they are rounded, except where `fma` says otherwise.
#pragma METAL fp contract(off)

// `[a, b, width]` values as `[b, a, width]`.
template <typename T>
[[kernel]] void swap_rows(
    const device T* x [[buffer(0)]],
    device T* out [[buffer(1)]],
    const constant int& width [[buffer(2)]],
    uint3 at [[thread_position_in_grid]],
    uint3 size [[threads_per_grid]]) {
  const size_t from = (size_t(at.z) * size.y + at.y) * width + at.x;
  out[(size_t(at.y) * size.z + at.z) * width + at.x] = x[from];
}

// Values times a scale, both rounded to `U`.
template <typename T, typename U>
[[kernel]] void scaled(
    const device T* x [[buffer(0)]],
    device U* out [[buffer(1)]],
    const constant float& scale [[buffer(2)]],
    uint at [[thread_position_in_grid]]) {
  out[at] = static_cast<U>(float(x[at]) * float(static_cast<U>(scale)));
}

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

// A row less its mean, times the inverse of its deviation, with a weight and an offset, in `f32`. A threadgroup per row, whose
// threads take 8 values at a time.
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
      out[i] = static_cast<T>(fma(weight[i], value, bias[i]));
    }
  }
}

// The pooled key of each block: a softmax over its positions, each channel on its own.
template <typename T>
[[kernel]] void pool(
    const device T* keys [[buffer(0)]],
    const device T* gates [[buffer(1)]],
    const device float* offsets [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant int& width [[buffer(4)]],
    const constant int& block [[buffer(5)]],
    uint2 at [[thread_position_in_grid]]) {
  const size_t first = at.y * (size_t(block) * width) + at.x;
  auto logit = [&](int j) { return float(gates[first + j * size_t(width)]) + offsets[j * size_t(width) + at.x]; };
  float top = logit(0);
  for (int j = 1; j < block; j++) {
    const float value = logit(j);
    top = maximum(top, value);
  }
  float total = metal::precise::exp(logit(0) - top);
  for (int j = 1; j < block; j++) {
    total = total + metal::precise::exp(logit(j) - top);
  }
  float sum = (metal::precise::exp(logit(0) - top) / total) * float(keys[first]);
  for (int j = 1; j < block; j++) {
    const float weight = metal::precise::exp(logit(j) - top) / total;
    const float term = weight * float(keys[first + j * size_t(width)]);
    sum = sum + term;
  }
  out[at.y * size_t(width) + at.x] = static_cast<T>(sum);
}

// A block's score: its heads' scores, weighted and added. Under 32 heads, 8 lanes are added one after another; from there, 32 lanes
// as one sum in `f32`. A threadgroup of one SIMD group per block.
template <typename T>
[[kernel]] void block_scores(
    const device T* scores [[buffer(0)]],
    const device T* weights [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int& heads [[buffer(3)]],
    const constant int& blocks [[buffer(4)]],
    uint block [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int lanes = heads < 32 ? min(heads, 8) : 32;
  T total = T(0);
  if (int(lane) < lanes) {
    for (int head = int(lane); head < heads; head += lanes) {
      const T score = scores[head * size_t(blocks) + block];
      const T kept = isnan(float(score)) || score > T(0) ? score : T(0);
      const T term = static_cast<T>(float(weights[head]) * float(kept));
      total = static_cast<T>(float(term) + float(total));
    }
  }
  if (lanes == 32) {
    total = static_cast<T>(simd_sum(float(total)));
  } else {
    const float mine = total;
    T sum = static_cast<T>(simd_shuffle(mine, ushort(0)));
    for (int j = 1; j < lanes; j++) {
      sum = static_cast<T>(simd_shuffle(mine, ushort(j)) + float(sum));
    }
    total = sum;
  }
  if (lane == 0) {
    out[block] = total;
  }
}

// A block's score in `f32`: its heads' products with the query, scaled, none below zero, weighted and added in order. A product's
// terms are added by 32 lanes, and then over them. A threadgroup of one SIMD group per block.
template <typename T>
[[kernel]] void native_scores(
    const device T* queries [[buffer(0)]],
    const device T* pooled [[buffer(1)]],
    const device float* weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    const constant int& heads [[buffer(4)]],
    const constant int& dim [[buffer(5)]],
    const constant float& scale [[buffer(6)]],
    uint block [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const device T* key = pooled + block * size_t(dim);
  float total = 0;
  for (int head = 0; head < heads; head++) {
    const device T* query = queries + head * size_t(dim);
    float score = 0;
    for (int i = int(lane); i < dim; i += 32) {
      score = fma(float(query[i]), float(key[i]), score);
    }
    score = maximum(simd_sum(score) * scale, 0);
    const float term = weights[head] * score;
    total = total + term;
  }
  if (lane == 0) {
    out[block] = total;
  }
}

// The best `keep` blocks of every `chunk` blocks, best first, at the start of the chunk's place. A threadgroup per chunk, of at most
// 1,024, which reads the chunk's scores once.
template <typename T>
[[kernel, max_total_threads_per_threadgroup(1024)]] void rank_blocks(
    const device T* scores [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    const constant int& blocks [[buffer(2)]],
    const constant int& keep [[buffer(3)]],
    const constant int& chunk [[buffer(4)]],
    uint at [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float held[1024];
  const uint first = at / chunk * chunk, end = min(first + chunk, uint(blocks));
  held[tid] = float(scores[at]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float score = held[tid];
  const uint base = at - tid;
  uint rank = 0;
  for (uint other = first; other < end; other++) {
    rank += before(held[other - base], other, score, at);
  }
  if (rank < uint(keep)) {
    ids[first + rank] = at;
  }
}

// Merges pairs of sorted lists, each at the start of a place of `span` blocks, keeping the best `keep` of both.
template <typename T>
[[kernel]] void merge_blocks(
    const device T* scores [[buffer(0)]],
    const device uint* ids [[buffer(1)]],
    device uint* out [[buffer(2)]],
    const constant int& blocks [[buffer(3)]],
    const constant int& keep [[buffer(4)]],
    const constant int& span [[buffer(5)]],
    uint at [[thread_position_in_grid]]) {
  const uint mine = at / span * span, position = at - mine;
  const uint first = at / (2 * span) * (2 * span);
  const uint theirs = mine == first ? first + span : first;
  auto held = [&](uint start) { return start >= uint(blocks) ? 0u : min(min(uint(span), uint(keep)), uint(blocks) - start); };
  if (position >= held(mine)) {
    return;
  }
  const uint id = ids[at];
  const float score = scores[id];
  // How many of the other list come before this block.
  uint low = 0, high = held(theirs);
  while (low < high) {
    const uint middle = (low + high) / 2, other = ids[theirs + middle];
    if (before(scores[other], other, score, id)) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  const uint rank = position + low;
  if (rank < uint(keep)) {
    out[first + rank] = id;
  }
}

// Pooled blocks' scores for up to `rows` rows of a sequence, `Σ_heads max(q · k, 0) / root`, in `f32`: the 8 lanes of a block each
// add inputs `4l + 32j` through 3 more in order, by `fma`, then the lanes are added by a fixed butterfly (`xor` 4, 2, 1); heads in
// order. Blocks `first..` of the sequence, whose keys `pooled` holds, to row `r`'s scores at `out + r * stride`. A threadgroup of
// 256 threads scores 32 blocks, with the rows' queries in its memory.
template <typename T>
[[kernel]] void pooled_scores(
    const device T* queries [[buffer(0)]],
    const device T* pooled [[buffer(1)]],
    device float* out [[buffer(2)]],
    const constant int& heads [[buffer(3)]],
    const constant int& dim [[buffer(4)]],
    const constant int& rows [[buffer(5)]],
    const constant int& stride [[buffer(6)]],
    const constant int& first [[buffer(7)]],
    const constant int& blocks [[buffer(8)]],
    const constant float& root [[buffer(9)]],
    uint at [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float asked[4096];
  const int width = heads * dim;
  for (int i = int(tid); i < rows * width; i += 256) {
    asked[i] = float(queries[i]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint block = at * 32 + tid / 8, part = lane % 8;
  if (int(block) >= blocks) {
    return;
  }
  const device T* key = pooled + size_t(block) * dim;
  for (int r = 0; r < rows; r++) {
    float total = 0;
    for (int head = 0; head < heads; head++) {
      const threadgroup float* query = asked + r * width + head * dim;
      float score = 0;
      for (int start = 4 * int(part); start < dim; start += 32) {
        for (int i = 0; i < min(4, dim - start); i++) {
          score = fma(query[start + i], float(key[start + i]), score);
        }
      }
      for (ushort mask = 4; mask > 0; mask /= 2) {
        score = score + simd_shuffle_xor(score, mask);
      }
      total = total + maximum(score, 0);
    }
    if (part == 0) {
      out[size_t(r) * stride + first + block] = total / root;
    }
  }
}

// What a row at `place` reads: its `kept` blocks, `block` places each, from `ids` by place, up to the first it doesn't see, if `listed`,
// or else the first ones; the rest of its unfinished block if `tail`; then `UNPICKED`. A threadgroup per row, which holds up to 4,096
// ids.
template <typename I>
[[kernel]] void place_picks(
    const device I* ids [[buffer(0)]],
    device uint* out [[buffer(1)]],
    const constant int& place [[buffer(2)]],
    const constant int& kept [[buffer(3)]],
    const constant int& block [[buffer(4)]],
    const constant int& picks [[buffer(5)]],
    const constant int& tail [[buffer(6)]],
    const constant int& listed [[buffer(7)]],
    uint at [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  threadgroup I held[4096];
  // Unsigned and wide: the host checks `place + 1` and `picks`, but a stride past `kept` may not fit.
  const uint size = uint(block), all = uint(picks);
  const bool fits = uint(kept) <= 4096;
  if (listed && fits) {
    for (uint i = at; i < uint(kept); i += threads) {
      held[i] = ids[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // The ids before the first that the row doesn't see, as `UNPICKED` isn't.
  const uint seen = uint(place + 1) / size;
  threadgroup atomic_uint listed_ids;
  if (at == 0) {
    atomic_store_explicit(&listed_ids, uint(kept), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = at; listed && i < uint(kept); i += threads) {
    if (uint(fits ? held[i] : ids[i]) >= seen) {
      atomic_fetch_min_explicit(&listed_ids, i, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint count = atomic_load_explicit(&listed_ids, memory_order_relaxed);
  for (uint i = at; i < count; i += threads) {
    const I id = !listed ? I(i) : fits ? held[i] : ids[i];
    for (uint j = 0; j < size; j++) {
      out[size_t(i) * size + j] = uint(id) * size + j;
    }
  }
  const uint from = count * size, rest = tail ? uint(place + 1) - seen * size : 0;
  for (uint i = at; i < all - from; i += threads) {
    out[from + i] = i < rest ? seen * size + i : 0xFFFFFFFFu;
  }
}

// What a row reads: its best blocks, then what follows `rest`.
struct Choice {
  // Keys in all.
  int keys;
  // Blocks, and positions in each.
  int blocks;
  int block;
  // Position of the first key after the blocks'.
  int rest;
};

inline uint chosen(const constant Choice& choice, const device uint* ids, uint at) {
  const uint listed = choice.blocks * choice.block;
  return at < listed ? ids[at / choice.block] * choice.block + at % choice.block : choice.rest + (at - listed);
}

// The keys that a row reads, next to each other.
template <typename T>
[[kernel]] void gather_keys(
    const device T* keys [[buffer(0)]],
    const device uint* ids [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant Choice& choice [[buffer(3)]],
    const constant int& width [[buffer(4)]],
    uint2 at [[thread_position_in_grid]]) {
  out[at.y * size_t(width) + at.x] = keys[chosen(choice, ids, at.y) * size_t(width) + at.x];
}

// Attention in `f32` over the keys that a row reads, after MLX's one-pass vector attention. A threadgroup of 32 SIMD groups per
// head: a lane has the next values of a latent, and a SIMD group every 32nd key.
template <typename T, int D>
[[kernel, max_total_threads_per_threadgroup(1024)]] void attend_once(
    const device T* queries [[buffer(0)]],
    const device T* keys [[buffer(1)]],
    const device uint* ids [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant Choice& choice [[buffer(4)]],
    const constant float& scale [[buffer(5)]],
    uint head [[threadgroup_position_in_grid]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int PART = (D + 31) / 32;
  threadgroup float outputs[32 * 32];
  threadgroup float maxima[32];
  threadgroup float totals[32];

  const int first = PART * int(lane);
  float q[PART], k[PART], o[PART];
  for (int i = 0; i < PART; i++) {
    q[i] = first + i < D ? scale * float(queries[head * size_t(D) + first + i]) : 0;
    o[i] = 0;
  }
  float most = -FLT_MAX, total = 0;
  for (int at = int(group); at < choice.keys; at += 32) {
    const device T* key = keys + chosen(choice, ids, at) * size_t(D);
    float score = 0;
    for (int i = 0; i < PART; i++) {
      k[i] = first + i < D ? float(key[first + i]) : 0;
      score = fma(q[i], k[i], score);
    }
    score = simd_sum(score);
    const float next = max(most, score);
    const float factor = fast::exp(most - next), weight = fast::exp(score - next);
    most = next;
    total = fma(total, factor, weight);
    for (int i = 0; i < PART; i++) {
      o[i] = fma(o[i], factor, weight * k[i]);
    }
  }
  if (lane == 0) {
    maxima[group] = most;
    totals[group] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  most = maxima[lane];
  const float factor = fast::exp(most - simd_max(most));
  total = simd_sum(totals[lane] * factor);
  for (int i = 0; i < PART; i++) {
    outputs[lane * 32 + group] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sum = simd_sum(outputs[group * 32 + lane] * factor);
    const int channel = PART * int(group) + i;
    if (lane == 0 && channel < D) {
      out[head * size_t(D) + channel] = static_cast<T>(total == 0 ? 0 : sum / total);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Each head of each row of a span, turned by the row's place: of its `rotated` channels from `first`, pair `i` (channel `i` of the
// first half with channel `i` of the second, or channels `2i` and `2i + 1` if `adjacent`) by `a = place · frequencies[i]`, in `f32`,
// the other way if `back`; the other channels as they were. Row `at.z` of the span is at `start + stride · at.z`. `at.x` is a pair,
// or a channel that doesn't turn; `at.y` is the head.
template <typename T>
[[kernel]] void rotate(
    const device T* x [[buffer(0)]],
    const device float* frequencies [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant uint& heads [[buffer(3)]],
    const constant uint& dim [[buffer(4)]],
    const constant uint& rotated [[buffer(5)]],
    const constant uint& start [[buffer(6)]],
    const constant uint& stride [[buffer(7)]],
    const constant uint& first [[buffer(8)]],
    const constant uint& adjacent [[buffer(9)]],
    const constant uint& back [[buffer(10)]],
    uint3 at [[thread_position_in_grid]]) {
  const uint pairs = rotated / 2;
  const size_t head = (size_t(at.z) * heads + at.y) * dim;
  if (at.x >= pairs) {
    const uint unturned = at.x - pairs;
    const size_t channel = head + (unturned < first ? unturned : unturned + rotated);
    out[channel] = x[channel];
    return;
  }
  const float angle = float(start + stride * at.z) * frequencies[at.x];
  const float sine = metal::precise::sin(angle), turn_cos = metal::precise::cos(angle);
  const float turn_sin = back != 0 ? -sine : sine;
  const size_t a = head + first + (adjacent != 0 ? 2 * at.x : at.x);
  const size_t b = adjacent != 0 ? a + 1 : a + pairs;
  const float one = float(x[a]), two = float(x[b]);
  out[a] = static_cast<T>(one * turn_cos - two * turn_sin);
  out[b] = static_cast<T>(two * turn_cos + one * turn_sin);
}

// Each complete block's mean key, `T(Σ / block)`, summed in `f32` from the block's first row on: channel `at.x` of block `at.y`.
template <typename T>
[[kernel]] void mean_blocks(
    const device T* keys [[buffer(0)]],
    device T* out [[buffer(1)]],
    const constant uint& dim [[buffer(2)]],
    const constant uint& block [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) {
  const size_t first = size_t(at.y) * block * dim + at.x;
  float sum = float(keys[first]);
  for (uint j = 1; j < block; j++) {
    sum = sum + float(keys[first + size_t(j) * dim]);
  }
  out[size_t(at.y) * dim + at.x] = static_cast<T>(sum / float(block));
}

// Each row's best `keep` of its first `min(counts[row], places)` scores, as `before` ranks them, ascending by place, then `UNPICKED`. A
// threadgroup per row, a thread per place, `places` at most 1,024.
template <typename S>
[[kernel, max_total_threads_per_threadgroup(1024)]] void pick_counted(
    const device S* scores [[buffer(0)]],
    const device uint* counts [[buffer(1)]],
    device uint* out [[buffer(2)]],
    const constant uint& places [[buffer(3)]],
    const constant uint& keep [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float held[1024];
  // How many each SIMD group keeps.
  threadgroup uint kept[32];
  const uint count = min(counts[row], places);
  if (tid < count) {
    held[tid] = float(scores[size_t(row) * places + tid]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bool mine = false;
  if (tid < count) {
    const float score = held[tid];
    uint rank = 0;
    for (uint other = 0; other < count; other++) {
      rank += before(held[other], other, score, tid);
    }
    mine = rank < keep;
  }
  // Each kept place's rank among the kept: those before it in its SIMD group, then in the groups before.
  const uint before = simd_prefix_exclusive_sum(uint(mine));
  if (lane == simd_max(lane)) {
    kept[group] = before + uint(mine);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device uint* own = out + size_t(row) * keep;
  if (mine) {
    uint at = before;
    for (uint other = 0; other < group; other++) {
      at += kept[other];
    }
    own[at] = tid;
  }
  for (uint i = min(count, keep) + tid; i < keep; i += threads) {
    own[i] = 0xFFFFFFFFu;
  }
}

// Each row's state for ranking by a threshold, from its count `C`: nothing found, `min(seen, keep)` to find, `seen = min(count,
// places)`, and the row; its picks past those it finds `UNPICKED`. A threadgroup per row.
template <typename C>
[[kernel]] void radix_start(
    const device C* counts [[buffer(0)]],
    device uint4* state [[buffer(1)]],
    device uint* out [[buffer(2)]],
    const constant uint& places [[buffer(3)]],
    const constant uint& keep [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  const uint seen = min(uint(counts[row]), places), taken = min(seen, keep);
  if (tid == 0) {
    state[row] = uint4(0, taken, seen, row);
  }
  for (uint i = taken + tid; i < keep; i += threads) {
    out[size_t(row) * keep + i] = 0xFFFFFFFFu;
  }
}

// Ranking blocks by a threshold. A score's key is its `f32` bits in an order that `rank` agrees with: `−0` as `+0`, every NaN one key
// below `−∞`. Four passes of 8 bits find the key of a row's `keep`-th block, the highest first: each counts, of the keys whose higher
// bits are those found so far, how many have each next 8 bits, and then picks the bits. `state` has, for each row that ranks, the bits
// found, how many of the keep are left to find, how many blocks it sees, and its row of scores.
inline uint ordered(float score) {
  if (isnan(score)) {
    return 0;
  }
  const uint bits = as_type<uint>(score == 0 ? 0.0f : score);
  return (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;
}

// Of chunk `at.x` of the keys of ranking row `at.y`, how many have each next 8 bits, added to `counts`. `S` is the scores' type.
template <typename S>
[[kernel]] void radix_count(
    const device S* scores [[buffer(0)]],
    const device uint4* state [[buffer(1)]],
    device atomic_uint* counts [[buffer(2)]],
    const constant uint& stride [[buffer(3)]],
    const constant uint& shift [[buffer(4)]],
    const constant uint& chunk [[buffer(5)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 size [[threads_per_threadgroup]]) {
  const uint threads = size.x;
  threadgroup atomic_uint local[256];
  for (uint b = tid; b < 256; b += threads) {
    atomic_store_explicit(&local[b], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint4 own = state[at.y];
  const uint found = own.x, seen = own.z;
  const device S* row = scores + size_t(own.w) * stride;
  const uint from = at.x * chunk, to = min(from + chunk, seen);
  for (uint i = from + tid; i < to; i += threads) {
    const uint key = ordered(row[i]);
    const bool matches = shift == 24 || (key >> (shift + 8)) == (found >> (shift + 8));
    if (matches) {
      atomic_fetch_add_explicit(&local[(key >> shift) & 255], 1, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint b = tid; b < 256; b += threads) {
    const uint n = atomic_load_explicit(&local[b], memory_order_relaxed);
    if (n != 0) {
      atomic_fetch_add_explicit(&counts[size_t(at.y) * 256 + b], n, memory_order_relaxed);
    }
  }
}

// For ranking row `at`, the next 8 bits: those of the highest bin whose keys, with all above them, reach how many are left to find.
// Leaves the counts zero for the next pass.
template <typename S>
[[kernel]] void radix_pick(
    device uint4* state [[buffer(1)]],
    device uint* counts [[buffer(2)]],
    const constant uint& shift [[buffer(4)]],
    uint at [[threadgroup_position_in_grid]]) {
  uint4 own = state[at];
  device uint* bins = counts + size_t(at) * 256;
  uint above = 0;
  int bin = 255;
  for (; bin > 0; bin--) {
    if (above + bins[bin] >= own.y) {
      break;
    }
    above += bins[bin];
  }
  own.x |= uint(bin) << shift;
  own.y -= above;
  state[at] = own;
  for (uint b = 0; b < 256; b++) {
    bins[b] = 0;
  }
}

// The blocks that ranking row `at` keeps, ascending: those whose keys are above the one found, and of those equal to it, the first
// that are left to find. A threadgroup per row: each thread counts a part of the blocks in order, the parts' counts are added in order,
// then each thread writes its part's ids.
template <typename S>
[[kernel, max_total_threads_per_threadgroup(1024)]] void radix_keep(
    const device S* scores [[buffer(0)]],
    const device uint4* state [[buffer(1)]],
    device uint* kept [[buffer(2)]],
    const constant uint& stride [[buffer(3)]],
    const constant uint& kept_stride [[buffer(4)]],
    uint at [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  threadgroup uint above[1024];
  threadgroup uint equal[1024];
  const uint4 own = state[at];
  const uint key = own.x, ties = own.y, seen = own.z;
  const device S* row = scores + size_t(own.w) * stride;
  const uint part = (seen + threads - 1) / threads, from = min(tid * part, seen), to = min(from + part, seen);
  uint up = 0, same = 0;
  for (uint i = from; i < to; i++) {
    const uint k = ordered(row[i]);
    up += k > key;
    same += k == key;
  }
  above[tid] = up;
  equal[tid] = same;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint u = 0, e = 0;
    for (uint t = 0; t < threads; t++) {
      const uint a = above[t], b = equal[t];
      above[t] = u;
      equal[t] = e;
      u += a;
      e += b;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = above[tid], tied = equal[tid];
  device uint* out = kept + size_t(own.w) * kept_stride;
  for (uint i = from; i < to; i++) {
    const uint k = ordered(row[i]);
    if (k > key || (k == key && tied < ties)) {
      out[before + min(tied, ties)] = i;
      before += k > key;
    }
    tied += k == key;
  }
}
