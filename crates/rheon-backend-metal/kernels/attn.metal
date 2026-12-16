// Latent attention.

// Products are added after they are rounded, except where `fma` says otherwise.
#pragma METAL fp contract(off)

// Values times a scale, both rounded to `U`.
template <typename T, typename U>
[[kernel]] void scaled(
    const device T* x [[buffer(0)]],
    device U* out [[buffer(1)]],
    const constant float& scale [[buffer(2)]],
    uint at [[thread_position_in_grid]]) {
  out[at] = static_cast<U>(float(x[at]) * float(static_cast<U>(scale)));
}

// Each block's pooled row: a softmax over its rows of gates `I`, each channel on its own, plus row `j`'s offset if `OFFSET`; the
// weighted sum from `+0` if `POSITIVE`, else from the first term (as from `-0`), rounded to `T`.
template <typename T, typename I, bool OFFSET, bool POSITIVE>
[[kernel]] void pool(
    const device I* keys [[buffer(0)]],
    const device I* gates [[buffer(1)]],
    const device float* offsets [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant int& width [[buffer(4)]],
    const constant int& block [[buffer(5)]],
    uint2 at [[thread_position_in_grid]]) {
  const size_t first = at.y * (size_t(block) * width) + at.x;
  auto logit = [&](int j) {
    const float gate = float(gates[first + j * size_t(width)]);
    return OFFSET ? gate + offsets[j * size_t(width) + at.x] : gate;
  };
  float top = logit(0);
  for (int j = 1; j < block; j++) {
    const float value = logit(j);
    top = maximum(top, value);
  }
  float total = metal::precise::exp(logit(0) - top);
  for (int j = 1; j < block; j++) {
    total = total + metal::precise::exp(logit(j) - top);
  }
  const float term = (metal::precise::exp(logit(0) - top) / total) * float(keys[first]);
  float sum = POSITIVE ? 0.0f + term : term;
  for (int j = 1; j < block; j++) {
    const float weight = metal::precise::exp(logit(j) - top) / total;
    const float term = weight * float(keys[first + j * size_t(width)]);
    sum = sum + term;
  }
  out[at.y * size_t(width) + at.x] = static_cast<T>(sum);
}

// A score's key, from its bits alone, so that no comparison of floats flushes a subnormal: in an order that `rank` agrees with, `−0`
// as `+0`, every NaN one key below `−∞`.
inline uint ordered(float score) {
  uint bits = as_type<uint>(score);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return 0;
  }
  bits = (bits & 0x7fffffffu) == 0 ? 0 : bits;
  return (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;
}

// Whether place `a` of a row, eligible if `a_ok`, comes before its place `b`: eligible places first, the higher key (`ordered`) first,
// the earlier of equal ones; then the others by place.
inline bool precedes(bool a_ok, uint a, uint a_id, bool b_ok, uint b, uint b_id) {
  if (a_ok != b_ok) {
    return a_ok;
  }
  return a_ok && a != b ? a > b : a_id < b_id;
}

// Whether place `id` of a row is eligible: among its first `count`, and, if `MASKED`, its byte of `mask` isn't zero.
template <bool MASKED>
inline bool eligible_place(const device uchar* mask, size_t row_start, uint count, uint id) {
  return id < count && (!MASKED || mask[row_start + id] != 0);
}

// Each row's places ranked best first, as `precedes` ranks their keys, its eligible places its first `min(counts[row], places)` and, if
// `MASKED`, those whose byte of `mask` isn't zero. Of every `chunk` places of a row, the best `keep`, at the start of the chunk's place
// in the row's list of `ids`, `places` wide; or, if `LAST` (a row is one chunk), the row's best `keep` in its row of `ids`, `keep` wide,
// those that aren't eligible and those past its places `UNPICKED`. A threadgroup per chunk of a row, of at most 1,024, which reads the
// chunk's scores once.
template <bool MASKED, bool LAST>
[[kernel, max_total_threads_per_threadgroup(1024)]] void rank_places(
    const device float* scores [[buffer(0)]],
    const device uint* counts [[buffer(1)]],
    const device uchar* mask [[buffer(2)]],
    device uint* ids [[buffer(3)]],
    const constant uint& places [[buffer(4)]],
    const constant uint& keep [[buffer(5)]],
    const constant uint& chunk [[buffer(6)]],
    uint2 at [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint held[1024];
  threadgroup bool eligible[1024];
  const uint place = at.x;
  const size_t row_start = size_t(at.y) * places;
  const uint count = min(counts[at.y], places);
  const uint first = place / chunk * chunk, end = min(first + chunk, places);
  // The scores of places that aren't eligible aren't read: past a row's count they may be unwritten.
  const bool own_ok = eligible_place<MASKED>(mask, row_start, count, place);
  held[tid] = own_ok ? ordered(scores[row_start + place]) : 0;
  eligible[tid] = own_ok;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint score = held[tid];
  const bool mine = eligible[tid];
  const uint base = place - tid;
  uint rank = 0;
  for (uint other = first; other < end; other++) {
    rank += precedes(eligible[other - base], held[other - base], other, mine, score, place);
  }
  if (!LAST) {
    if (rank < keep) {
      ids[row_start + first + rank] = place;
    }
    return;
  }
  device uint* own = ids + size_t(at.y) * keep;
  if (rank < keep) {
    own[rank] = mine ? place : 0xFFFFFFFFu;
  }
  for (uint i = places + place; i < keep; i += places) {
    own[i] = 0xFFFFFFFFu;
  }
}

// Merges pairs of a row's lists of places, ranked as `rank_places` ranks them, each at the start of a place of `span` in the row's list
// of `lists`, `places` wide, keeping the best `keep` of both: into `out` likewise, or, if `LAST` (a pair is the row), as `rank_places`
// writes its last.
template <bool MASKED, bool LAST>
[[kernel]] void merge_places(
    const device float* scores [[buffer(0)]],
    const device uint* counts [[buffer(1)]],
    const device uchar* mask [[buffer(2)]],
    const device uint* lists [[buffer(3)]],
    device uint* out [[buffer(4)]],
    const constant uint& places [[buffer(5)]],
    const constant uint& keep [[buffer(6)]],
    const constant uint& span [[buffer(7)]],
    uint2 at [[thread_position_in_grid]]) {
  const uint place = at.x;
  const size_t row_start = size_t(at.y) * places;
  const uint count = min(counts[at.y], places);
  device uint* own = LAST ? out + size_t(at.y) * keep : out + row_start;
  if (LAST) {
    for (uint i = places + place; i < keep; i += places) {
      own[i] = 0xFFFFFFFFu;
    }
  }
  const uint mine = place / span * span, position = place - mine;
  const uint first = place / (2 * span) * (2 * span);
  const uint theirs = mine == first ? first + span : first;
  auto held = [&](uint start) { return start >= places ? 0u : min(min(span, keep), places - start); };
  if (position >= held(mine)) {
    return;
  }
  const device uint* listed = lists + row_start;
  const uint id = listed[place];
  const bool ok = eligible_place<MASKED>(mask, row_start, count, id);
  const uint score = ok ? ordered(scores[row_start + id]) : 0;
  // How many of the other list come before this place.
  uint low = 0, high = held(theirs);
  while (low < high) {
    const uint middle = (low + high) / 2, other = listed[theirs + middle];
    const bool other_ok = eligible_place<MASKED>(mask, row_start, count, other);
    const uint key = other_ok ? ordered(scores[row_start + other]) : 0;
    if (precedes(other_ok, key, other, ok, score, id)) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  const uint rank = position + low;
  if (rank < keep) {
    if (LAST) {
      own[rank] = ok ? id : 0xFFFFFFFFu;
    } else {
      own[first + rank] = id;
    }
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

// `v` rounded to `T` if `ROUND`, NaN kept as NaN.
template <typename T, bool ROUND>
inline float rounded_to(float v) {
  return ROUND && !isnan(v) ? float(static_cast<T>(v)) : v;
}

// A key's term of head `h`: `w_h · max(s · (q_h · k), 0)`, `w_h = weight · scale`, `s` the `inner` scale, `dot` the head's product;
// rounded to `T` where `REPLAY` rounds: the product, the scaled product, the weight and the term.
template <typename T, bool REPLAY>
inline float index_term(float dot, float weight, float scale, float inner) {
  const float w = rounded_to<T, REPLAY>(weight * scale);
  const float product = rounded_to<T, REPLAY>(rounded_to<T, REPLAY>(dot) * inner);
  return rounded_to<T, REPLAY>(w * maximum(product, 0));
}

// The heads' terms of a key's score, added one at a time in head order, as `HeadSum` says: in order from `+0`, the sum rounded to `T`
// if `REPLAY`; or, if `INTERLEAVED`, head `h` to lane `h mod lanes` (`min(heads, 8)` lanes under 32 heads, else 32), each addition
// rounded, then the lanes one after another from the first, each addition rounded, or 32 lanes neighbours first, rounded once.
template <typename T, bool REPLAY, bool INTERLEAVED>
struct HeadTerms {
  float lanes[INTERLEAVED ? 32 : 1];
  int width;

  HeadTerms(int heads) : width(INTERLEAVED ? (heads < 32 ? min(heads, 8) : 32) : 1) {
    for (int lane = 0; lane < (INTERLEAVED ? 32 : 1); lane++) {
      lanes[lane] = 0;
    }
  }

  void add(int head, float term) {
    if (INTERLEAVED) {
      const int lane = head % width;
      lanes[lane] = rounded_to<T, REPLAY>(term + lanes[lane]);
    } else {
      lanes[0] = lanes[0] + term;
    }
  }

  float total() {
    if (!INTERLEAVED) {
      return rounded_to<T, REPLAY>(lanes[0]);
    }
    if (width < 32) {
      float sum = lanes[0];
      for (int lane = 1; lane < width; lane++) {
        sum = rounded_to<T, REPLAY>(lanes[lane] + sum);
      }
      return sum;
    }
    for (int span = 1; span < 32; span *= 2) {
      for (int lane = 0; lane < 32; lane += 2 * span) {
        lanes[lane] = lanes[lane] + lanes[lane + span];
      }
    }
    return rounded_to<T, REPLAY>(lanes[0]);
  }
};

// Index scores of rows of a sequence, of the keys `keys` holds, which are its keys `first..first + count`: `Σ_h w_h · max(s · (q_h ·
// k), 0)`, the heads' terms (`index_term`) added as `HeadTerms` adds them. Row `r`'s queries, `heads · DIM`, and weights, `heads`,
// follow its previous row's; its scores are at `out + r · stride`. Each `q_h · k` is a chain of the SIMD groups' 8 × 8 products, keys
// by heads, over the channels in order from `+0`. A threadgroup of 4 SIMD groups scores 32 keys (`at.x`) of row `at.y`, 8 keys a group.
template <typename T, int DIM, bool REPLAY, bool INTERLEAVED>
[[kernel]] void index_scores(
    const device T* queries [[buffer(0)]],
    const device T* weights [[buffer(1)]],
    const device T* keys [[buffer(2)]],
    device float* out [[buffer(3)]],
    const constant int& heads [[buffer(4)]],
    const constant int& stride [[buffer(5)]],
    const constant int& first [[buffer(6)]],
    const constant int& count [[buffer(7)]],
    const constant float& scale [[buffer(8)]],
    const constant float& inner [[buffer(9)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]) {
  // Each group's products of 8 keys by 8 heads.
  threadgroup float dots[4][8][8];
  const uint qid = lane / 4;
  const uint fm = (qid & 4) + (lane / 2) % 4;
  const uint fn = (qid & 2) * 2 + (lane % 2) * 2;
  const int own = int(at.x) * 32 + int(group) * 8;
  // Key `own + fm`, channels `fn` and `fn + 1` of each 8; zeros past the keys.
  float2 held[DIM / 8];
  if (own + int(fm) < count) {
    const device T* key = keys + size_t(own + int(fm)) * DIM;
    for (int c = 0; c < DIM / 8; c++) {
      held[c] = float2(float(key[c * 8 + fn]), float(key[c * 8 + fn + 1]));
    }
  } else {
    for (int c = 0; c < DIM / 8; c++) {
      held[c] = float2(0);
    }
  }
  const size_t r = at.y;
  const device T* query = queries + r * heads * DIM;
  const device T* weight = weights + r * heads;
  HeadTerms<T, REPLAY, INTERLEAVED> total(heads);
  for (int h = 0; h < heads; h += 8) {
    simdgroup_matrix<float, 8, 8> sum = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const device T* asked = query + size_t(h + fn) * DIM + fm;
    for (int c = 0; c < DIM / 8; c++) {
      simdgroup_matrix<float, 8, 8> a_keys, b_queries;
      reinterpret_cast<thread float2&>(a_keys.thread_elements()) = held[c];
      reinterpret_cast<thread float2&>(b_queries.thread_elements()) =
          float2(float(asked[c * 8]), float(asked[DIM + c * 8]));
      simdgroup_multiply_accumulate(sum, a_keys, b_queries, sum);
    }
    const float2 d = reinterpret_cast<thread float2&>(sum.thread_elements());
    dots[group][fm][fn] = d.x;
    dots[group][fm][fn + 1] = d.y;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 8) {
      for (int e = 0; e < 8; e++) {
        total.add(h + e, index_term<T, REPLAY>(dots[group][lane][e], float(weight[h + e]), scale, inner));
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lane < 8 && own + int(lane) < count) {
    out[r * stride + first + own + lane] = total.total();
  }
}

// `index_scores`' arithmetic, a thread a key and row (`at`), each `q_h · k` added from `-0` in order, a product then a sum, as the CPU
// adds them.
template <typename T, bool REPLAY, bool INTERLEAVED>
[[kernel]] void index_scores_lanes(
    const device T* queries [[buffer(0)]],
    const device T* weights [[buffer(1)]],
    const device T* keys [[buffer(2)]],
    device float* out [[buffer(3)]],
    const constant int& heads [[buffer(4)]],
    const constant int& dim [[buffer(5)]],
    const constant int& stride [[buffer(6)]],
    const constant int& first [[buffer(7)]],
    const constant float& scale [[buffer(8)]],
    const constant float& inner [[buffer(9)]],
    uint2 at [[thread_position_in_grid]]) {
  const device T* query = queries + size_t(at.y) * heads * dim;
  const device T* key = keys + size_t(at.x) * dim;
  HeadTerms<T, REPLAY, INTERLEAVED> total(heads);
  for (int h = 0; h < heads; h++) {
    float dot = -0.0f;
    for (int i = 0; i < dim; i++) {
      const float product = float(query[size_t(h) * dim + i]) * float(key[i]);
      dot = dot + product;
    }
    total.add(h, index_term<T, REPLAY>(dot, float(weights[size_t(at.y) * heads + size_t(h)]), scale, inner));
  }
  out[size_t(at.y) * stride + first + at.x] = total.total();
}

// `index_scores`' arithmetic, each `q_h · k` added by 32 lanes, channel `i` to lane `i mod 32` by `fma`, then over the lanes. A
// threadgroup of one SIMD group scores key `at.x` of row `at.y`.
template <typename T, bool REPLAY, bool INTERLEAVED>
[[kernel]] void split_scores(
    const device T* queries [[buffer(0)]],
    const device T* weights [[buffer(1)]],
    const device T* keys [[buffer(2)]],
    device float* out [[buffer(3)]],
    const constant int& heads [[buffer(4)]],
    const constant int& dim [[buffer(5)]],
    const constant int& stride [[buffer(6)]],
    const constant int& first [[buffer(7)]],
    const constant float& scale [[buffer(8)]],
    const constant float& inner [[buffer(9)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const device T* key = keys + size_t(at.x) * dim;
  const device T* row = queries + size_t(at.y) * heads * dim;
  HeadTerms<T, REPLAY, INTERLEAVED> total(heads);
  for (int head = 0; head < heads; head++) {
    const device T* query = row + head * size_t(dim);
    float score = 0;
    for (int i = int(lane); i < dim; i += 32) {
      score = fma(float(query[i]), float(key[i]), score);
    }
    const float weight = float(weights[size_t(at.y) * heads + size_t(head)]);
    total.add(head, index_term<T, REPLAY>(simd_sum(score), weight, scale, inner));
  }
  if (lane == 0) {
    out[size_t(at.y) * stride + first + at.x] = total.total();
  }
}

// A row's scores of `count` keys from its heads' products with them, `products` (`[heads, count]`, as a matrix product gives them):
// `index_scores`' terms, added in order, or if `INTERLEAVED` head `h` to SIMD lane `h mod lanes`, then over the lanes as `HeadTerms`
// says. A threadgroup of one SIMD group per key.
template <typename T, bool REPLAY, bool INTERLEAVED>
[[kernel]] void head_scores(
    const device T* products [[buffer(0)]],
    const device T* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    const constant int& heads [[buffer(3)]],
    const constant int& count [[buffer(4)]],
    const constant float& scale [[buffer(5)]],
    const constant float& inner [[buffer(6)]],
    uint key [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  auto term = [&](int head) {
    const float product = float(products[head * size_t(count) + key]);
    return index_term<T, REPLAY>(product, float(weights[head]), scale, inner);
  };
  if (!INTERLEAVED) {
    if (lane == 0) {
      HeadTerms<T, REPLAY, false> total(heads);
      for (int head = 0; head < heads; head++) {
        total.add(head, term(head));
      }
      out[key] = total.total();
    }
    return;
  }
  const int lanes = heads < 32 ? min(heads, 8) : 32;
  float total = 0;
  if (int(lane) < lanes) {
    for (int head = int(lane); head < heads; head += lanes) {
      total = rounded_to<T, REPLAY>(term(head) + total);
    }
  }
  if (lanes == 32) {
    total = rounded_to<T, REPLAY>(simd_sum(total));
  } else {
    float sum = simd_shuffle(total, ushort(0));
    for (int j = 1; j < lanes; j++) {
      sum = rounded_to<T, REPLAY>(simd_shuffle(total, ushort(j)) + sum);
    }
    total = sum;
  }
  if (lane == 0) {
    out[key] = total;
  }
}

// -∞ at places `from..` of each row `at.y`, `at.x` past `from`, rows `stride` apart.
template <typename S>
[[kernel]] void scores_past(
    device S* out [[buffer(0)]],
    const constant int& stride [[buffer(1)]],
    const constant int& from [[buffer(2)]],
    uint2 at [[thread_position_in_grid]]) {
  out[size_t(at.y) * stride + from + at.x] = S(-INFINITY);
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

// Each row's best `keep` of its eligible places, as their keys (`ordered`) rank them, the earlier of equal first, ascending by place, then `UNPICKED`: its first `min(counts[row],
// places)`, and of those, if `MASKED`, the ones whose byte of `mask` isn't zero. A threadgroup per row, a thread per place, `places` at
// most 1,024.
template <typename S, bool MASKED>
[[kernel, max_total_threads_per_threadgroup(1024)]] void pick_counted(
    const device S* scores [[buffer(0)]],
    const device uint* counts [[buffer(1)]],
    device uint* out [[buffer(2)]],
    const constant uint& places [[buffer(3)]],
    const constant uint& keep [[buffer(4)]],
    const device uchar* mask [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint held[1024];
  threadgroup bool eligible[MASKED ? 1024 : 1];
  // How many each SIMD group keeps.
  threadgroup uint kept[32];
  const uint count = min(counts[row], places);
  if (tid < count) {
    held[tid] = ordered(scores[size_t(row) * places + tid]);
    if (MASKED) {
      eligible[tid] = mask[size_t(row) * places + tid] != 0;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bool mine = false;
  if (tid < count && (!MASKED || eligible[tid])) {
    const uint key = held[tid];
    uint rank = 0;
    for (uint other = 0; other < count; other++) {
      const uint theirs = held[other];
      rank += (!MASKED || eligible[other]) && (theirs > key || (theirs == key && other < tid));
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
  uint taken = min(count, keep);
  if (MASKED) {
    taken = 0;
    for (uint g = 0; g < (threads + 31) / 32; g++) {
      taken += kept[g];
    }
  }
  for (uint i = taken + tid; i < keep; i += threads) {
    own[i] = 0xFFFFFFFFu;
  }
}

// Each row's state for ranking by a threshold, from its count `C`: nothing found, `min(seen, keep)` to find, `seen = min(count,
// places)`, and the row; its picks past those it finds `UNPICKED`, unless `MASKED`, where the first pass finds how many it keeps and
// `radix_keep` writes them. A threadgroup per row.
template <typename C, bool MASKED>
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
  for (uint i = MASKED ? keep : taken + tid; i < keep; i += threads) {
    out[size_t(row) * keep + i] = 0xFFFFFFFFu;
  }
}

// Ranking blocks by a threshold. A score's key is its `f32` bits in an order that `rank` agrees with: `−0` as `+0`, every NaN one key
// below `−∞`. Four passes of 8 bits find the key of a row's `keep`-th block, the highest first: each counts, of the keys whose higher
// bits are those found so far, how many have each next 8 bits, and then picks the bits. `state` has, for each row that ranks, the bits
// found, how many of the keep are left to find, how many blocks it sees, and its row of scores.

// Of chunk `at.x` of the keys of ranking row `at.y`, how many have each next 8 bits, added to `counts`: if `MASKED`, of the places whose
// byte of `mask` isn't zero alone. `S` is the scores' type.
template <typename S, bool MASKED>
[[kernel]] void radix_count(
    const device S* scores [[buffer(0)]],
    const device uint4* state [[buffer(1)]],
    device atomic_uint* counts [[buffer(2)]],
    const constant uint& stride [[buffer(3)]],
    const constant uint& shift [[buffer(4)]],
    const constant uint& chunk [[buffer(5)]],
    const device uchar* mask [[buffer(6)]],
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
  const device uchar* allowed = mask + size_t(own.w) * stride;
  const uint from = at.x * chunk, to = min(from + chunk, seen);
  for (uint i = from + tid; i < to; i += threads) {
    if (MASKED && allowed[i] == 0) {
      continue;
    }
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

// For ranking row `at`, the next 8 bits: those of the highest bin whose keys, with all above them, reach how many are left to find;
// if `MASKED`, the first pass first takes as many to find as there are eligible keys, if fewer. Leaves the counts zero for the next pass.
template <typename S, bool MASKED>
[[kernel]] void radix_pick(
    device uint4* state [[buffer(1)]],
    device uint* counts [[buffer(2)]],
    const constant uint& shift [[buffer(4)]],
    uint at [[threadgroup_position_in_grid]]) {
  uint4 own = state[at];
  device uint* bins = counts + size_t(at) * 256;
  if (MASKED && shift == 24) {
    uint eligible = 0;
    for (uint b = 0; b < 256; b++) {
      eligible += bins[b];
    }
    own.y = min(own.y, eligible);
  }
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
// that are left to find; if `MASKED`, of the eligible alone, and then `UNPICKED`. A threadgroup per row: each thread counts a part of the
// blocks in order, the parts' counts are added in order, then each thread writes its part's ids.
template <typename S, bool MASKED>
[[kernel, max_total_threads_per_threadgroup(1024)]] void radix_keep(
    const device S* scores [[buffer(0)]],
    const device uint4* state [[buffer(1)]],
    device uint* kept [[buffer(2)]],
    const constant uint& stride [[buffer(3)]],
    const constant uint& kept_stride [[buffer(4)]],
    const device uchar* mask [[buffer(5)]],
    uint at [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  threadgroup uint above[1024];
  threadgroup uint equal[1024];
  threadgroup uint taken;
  const uint4 own = state[at];
  const uint key = own.x, ties = own.y, seen = own.z;
  const device S* row = scores + size_t(own.w) * stride;
  const device uchar* allowed = mask + size_t(own.w) * stride;
  auto skipped = [&](uint i) { return MASKED && allowed[i] == 0; };
  const uint part = (seen + threads - 1) / threads, from = min(tid * part, seen), to = min(from + part, seen);
  uint up = 0, same = 0;
  for (uint i = from; i < to; i++) {
    if (skipped(i)) {
      continue;
    }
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
    taken = u + min(e, ties);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = above[tid], tied = equal[tid];
  device uint* out = kept + size_t(own.w) * kept_stride;
  if (MASKED) {
    for (uint i = taken + tid; i < kept_stride; i += threads) {
      out[i] = 0xFFFFFFFFu;
    }
  }
  for (uint i = from; i < to; i++) {
    if (skipped(i)) {
      continue;
    }
    const uint k = ordered(row[i]);
    if (k > key || (k == key && tied < ties)) {
      out[before + min(tied, ties)] = i;
      before += k > key;
    }
    tied += k == key;
  }
}

// Marks each block that row `at.y` picks, pick `at.x` of `keep`, in `marks`, a word a block of `blocks`, zero before: `UNPICKED` and
// blocks past the row's marks none. An atomic store, so that a block picked twice is one write. `P` is the picks' type.
template <typename P>
[[kernel]] void mask_mark(
    const device P* picks [[buffer(0)]],
    device atomic_uint* marks [[buffer(1)]],
    const constant uint& blocks [[buffer(2)]],
    const constant uint& keep [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) {
  const uint pick = uint(picks[size_t(at.y) * keep + at.x]);
  if (pick < blocks) {
    atomic_store_explicit(&marks[size_t(at.y) * blocks + pick], 1u, memory_order_relaxed);
  }
}

// Each place of row `at.y`: 1 if its block is marked, else 0.
template <typename M>
[[kernel]] void mask_places(
    const device uint* marks [[buffer(0)]],
    device M* out [[buffer(1)]],
    const constant uint& places [[buffer(2)]],
    const constant uint& blocks [[buffer(3)]],
    const constant uint& block [[buffer(4)]],
    uint2 at [[thread_position_in_grid]]) {
  out[size_t(at.y) * places + at.x] = M(marks[size_t(at.y) * blocks + at.x / block] != 0);
}
