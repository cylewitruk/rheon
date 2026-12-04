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

// The best `keep` blocks of every `chunk` blocks, best first, at the start of the chunk's place.
template <typename T>
[[kernel]] void rank_blocks(
    const device T* scores [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    const constant int& blocks [[buffer(2)]],
    const constant int& keep [[buffer(3)]],
    const constant int& chunk [[buffer(4)]],
    uint at [[thread_position_in_grid]]) {
  const uint first = at / chunk * chunk, end = min(first + chunk, uint(blocks));
  const float score = scores[at];
  uint rank = 0;
  for (uint other = first; other < end; other++) {
    rank += before(scores[other], other, score, at);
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
