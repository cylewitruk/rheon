// Reading keys and values: by a range of places for each row, or by the places that its rows of picks name, of one source or more:
// a row's reads are its picks of each source in order, ranked among them alone.
//
// A row's reads, in order, are cut into leaves of 32 places, a lane a place. A leaf keeps its largest score `m`, `Σ exp(s − m)` by
// `lanes_sum`, and each value channel's `Σ exp(s − m) · v` by `fma` in place order, values scaled by `2^−k`. Leaves merge in pairs,
// (0, 1), (2, 3) and on, then pairs of those; leaves past the reads are empty, and a merge with an empty side keeps the other, so the
// tree is that of the reads' leaves alone. A SIMD group merges 4 leaves, a threadgroup its 8 SIMD groups' (a run of 32 leaves), and
// `attend_merge` the runs of a row that has more than one.

constant bool save_norms [[function_constant(359)]];
constant bool normalized = is_function_constant_defined(save_norms) && save_norms;
constant bool attend_picks [[function_constant(350)]];
constant bool picked = is_function_constant_defined(attend_picks) && attend_picks;
constant bool attend_sinks [[function_constant(351)]];
constant bool sunk = is_function_constant_defined(attend_sinks) && attend_sinks;
constant bool attend_steps [[function_constant(352)]];
constant bool stepped = is_function_constant_defined(attend_steps) && attend_steps;
constant bool attend_ordered [[function_constant(358)]];
constant bool ordered = is_function_constant_defined(attend_ordered) && attend_ordered;

// Sources that a call reads by picks at most.
constant constexpr uint SOURCES = 4;

// Places of a leaf, leaves a SIMD group merges, and SIMD groups of a threadgroup.
constant constexpr uint LEAF = 32;
constant constexpr uint LEAVES = 4;
constant constexpr uint GROUPS = 8;
constant constexpr uint RUN = LEAVES * GROUPS;

// What the host says of a call, as it writes it.
struct AttendSizes {
  // Place of the first row, and of the first key and value.
  ulong start;
  ulong first;
  uint heads;
  uint key_heads;
  // Runs that the parts' buffer has room for, for each row and head.
  uint runs;
  // Keys and values.
  uint held;
  // Picks of a row.
  uint width;
  uint steps;
  float scale;
  // Sources read by picks.
  uint sources;
};

static_assert(sizeof(AttendSizes) == 48, "as the host writes it");

// A source that rows read by picks: the place of its first key and value, how many it holds, its picks of a row, and their order:
// ascending if `block` is 0, else in whole blocks of `block` places.
struct AttendSource {
  ulong first;
  uint held;
  uint width;
  uint block;
};

static_assert(sizeof(AttendSource) == 24, "as the host writes it");

// The sources' buffers of picks, keys and values, those past the call's bound to the first's.
template <typename T>
struct Picked {
  const device uint* picks[SOURCES];
  const device T* keys[SOURCES];
  const device T* values[SOURCES];
};

// A step from scores to weights: a function of each score (`kind` 0, with `op`, `a` and `b` as `function` takes them), the head's
// value added (1), or the head's value times how many places the key is before the row added (2).
struct AttendStep {
  uint kind;
  int op;
  float a;
  float b;
};

static_assert(sizeof(AttendStep) == 16, "as the host writes it");

// A part of a row's reads: its largest score, the sum of `exp(s − m)`, and the sums of the lane's value channels. Empty if `m` is
// `−∞`.
template <int V>
struct Part {
  float m;
  float l;
  float acc[V];
};

template <int V>
inline Part<V> empty_part() {
  Part<V> part;
  part.m = -INFINITY;
  part.l = 0;
  for (int j = 0; j < V; j++) {
    part.acc[j] = 0;
  }
  return part;
}

// Two parts as one, the first's places before the second's.
template <int V>
inline Part<V> merged(thread const Part<V>& a, thread const Part<V>& b) {
  if (a.m == -INFINITY) {
    return b;
  }
  if (b.m == -INFINITY) {
    return a;
  }
  Part<V> out;
  out.m = isnan(a.m) || isnan(b.m) ? NAN : max(a.m, b.m);
  const float sa = metal::precise::exp(a.m - out.m), sb = metal::precise::exp(b.m - out.m);
  out.l = fma(b.l, sb, a.l * sa);
  for (int j = 0; j < V; j++) {
    out.acc[j] = fma(b.acc[j], sb, a.acc[j] * sa);
  }
  return out;
}

// The row's answer from the root of its tree: the sink joined as a score with no value, then each lane's channels, scaled back. A
// sink that is NaN or `+∞` gives NaN, as the CPU's; one of `−∞` changes nothing; a root of no mass, NaN.
template <typename T, int DV, int V>
inline void finish(
    Part<V> root, const device float* sink, uint head, uint k, device T* out, uint lane, device float* norms, size_t at) {
  if (sunk) {
    const float score = sink[head];
    if (isnan(score) || score == INFINITY) {
      if (normalized && lane == 0) { norms[at] = score; norms[at+1] = NAN; }
      for (int j = 0; j < V; j++) {
        const uint channel = uint(j) * 32 + lane;
        if (channel < uint(DV)) {
          out[channel] = static_cast<T>(NAN);
        }
      }
      return;
    }
    if (score != -INFINITY) {
      Part<V> joined = empty_part<V>();
      joined.m = score;
      joined.l = 1;
      root = merged(root, joined);
    }
  }
  if (normalized && lane == 0) {
    norms[at] = root.m;
    norms[at+1] = root.l;
  }
  for (int j = 0; j < V; j++) {
    const uint channel = uint(j) * 32 + lane;
    if (channel < uint(DV)) {
      const float mean = root.acc[j] / root.l;
      float value = ldexp(mean, int(k));
      if (isinf(value) && isfinite(mean)) {
        value = copysign(FLT_MAX, value);
      }
      out[channel] = static_cast<T>(value);
    }
  }
}

// `k` for `count` reads: `⌈log₂ count⌉`, or 0.
inline uint scale_of(uint count) {
  return count <= 1 ? 0 : 32 - clz(count - 1);
}

// Leaves and runs of `count` reads.
inline uint2 runs_of(uint count) {
  const ulong leaves = (ulong(count) + LEAF - 1) / LEAF;
  return uint2(uint(leaves), uint((leaves + RUN - 1) / RUN));
}

// Whether pick `i` of a row at `place` of a source read ascending is wrong, given the one before it: not ascending, before the source's
// first key, past its keys or the row, or after the row's first `UNPICKED`.
inline bool wrong_ascending(const device uint* own, ulong i, ulong place, const constant AttendSource& source) {
  const uint pick = own[i], before = i > 0 ? own[i - 1] : 0;
  if (pick == 0xFFFFFFFFu) {
    return false;
  }
  const bool after_end = i > 0 && before == 0xFFFFFFFFu;
  const bool wrong_place = ulong(pick) < source.first || ulong(pick) - source.first >= source.held || ulong(pick) > place;
  return after_end || wrong_place || (i > 0 && before >= pick);
}

// Whether pick `i` of a row at `place` of a source read in blocks of `block` is wrong, given the `count` before its first `UNPICKED`:
// after those and not `UNPICKED`; before the source's first key, past its keys or the row; before the last whole block's end, not of a
// whole block from a multiple of `block`; after it, not of the row's unfinished block, ascending. That each block is named once is
// `repeated_block`'s.
inline bool wrong_in_blocks(const device uint* own, ulong i, uint count, ulong place, const constant AttendSource& source) {
  const uint pick = own[i];
  if (i >= count) {
    return pick != 0xFFFFFFFFu;
  }
  if (ulong(pick) < source.first || ulong(pick) - source.first >= source.held || ulong(pick) > place) {
    return true;
  }
  const uint block = source.block, whole = count / block * block;
  if (i >= whole) {
    return ulong(pick) < (place + 1) / block * block || (i > whole && own[i - 1] >= pick);
  }
  const uint start = own[i - i % block];
  return start % block != 0 || ulong(pick) != ulong(start) + i % block;
}

// Whether pick `i`, of `count` before its row's first `UNPICKED`, is the first of a whole block of `block` that an earlier block's first
// names: the blocks' firsts compared pairwise.
inline bool repeated_block(const device uint* own, ulong i, uint count, uint block) {
  if (i % block != 0 || i >= count / block * block) {
    return false;
  }
  for (ulong j = 0; j < i; j += block) {
    if (own[j] == own[i]) {
      return true;
    }
  }
  return false;
}

// Words of the bitset of block ids by which `marked_twice` finds a block named twice.
constant constexpr uint SEEN = 2048;

// Whether pick `i`, of `count` before its row's first `UNPICKED`, is the first of a whole block of `block` whose id, its first over
// `block`, another block's first has marked in `seen`, a cleared bitset of `SEEN` words, before it marks it: so of each id named more
// than once, all but the first to mark it. An id past the bitset is compared pairwise. Two firsts of one id that differ aren't both
// multiples of `block`, which `wrong_in_blocks` finds: so a row has a block named twice by this as by `repeated_block`.
inline bool marked_twice(const device uint* own, ulong i, uint count, uint block, threadgroup atomic_uint* seen) {
  if (i % block != 0 || i >= count / block * block) {
    return false;
  }
  const uint id = own[i] / block;
  if (id >= SEEN * 32) {
    return repeated_block(own, i, count, block);
  }
  const uint bit = 1u << (id % 32);
  return (atomic_fetch_or_explicit(&seen[id / 32], bit, memory_order_relaxed) & bit) != 0;
}

// Checks a row's picks of every source of the call, `threads` threads from `tid`, before anything is loaded by them, and finds how many
// each source has before its first `UNPICKED`. Ascending picks are checked as they are scanned; if `blocks`, which a kernel knows when
// it is compiled, picks in blocks after, once their count is known, and, given `seen`, a bitset of `SEEN` words, whether a block is
// named twice (`marked_twice`). A wrong pick raises `wrong`, and gives false.
inline bool checked_row(
    const device uint* const (&picks)[SOURCES], ulong place, const constant AttendSource* table, uint sources, uint tid,
    uint threads, threadgroup atomic_uint& bad, threadgroup atomic_uint (&ends)[SOURCES], device atomic_uint* wrong,
    thread uint (&counts)[SOURCES], bool blocks, threadgroup atomic_uint* seen) {
  if (tid == 0) {
    atomic_store_explicit(&bad, 0, memory_order_relaxed);
    for (uint s = 0; s < SOURCES; s++) {
      atomic_store_explicit(&ends[s], s < sources ? table[s].width : 0, memory_order_relaxed);
    }
  }
  for (uint w = tid; seen != nullptr && w < SEEN; w += threads) {
    atomic_store_explicit(&seen[w], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 0; s < sources; s++) {
    const bool ascending = table[s].block == 0;
    for (ulong i = tid; i < table[s].width; i += threads) {
      if (picks[s][i] == 0xFFFFFFFFu) {
        atomic_fetch_min_explicit(&ends[s], uint(i), memory_order_relaxed);
      }
      if (ascending && wrong_ascending(picks[s], i, place, table[s])) {
        atomic_store_explicit(&bad, 1, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 0; s < SOURCES; s++) {
    counts[s] = atomic_load_explicit(&ends[s], memory_order_relaxed);
  }
  if (blocks) {
    for (uint s = 0; s < sources; s++) {
      const uint block = table[s].block;
      for (ulong i = tid; block != 0 && i < table[s].width; i += threads) {
        const bool repeated = seen != nullptr && marked_twice(picks[s], i, counts[s], block, seen);
        if (repeated || wrong_in_blocks(picks[s], i, counts[s], place, table[s])) {
          atomic_store_explicit(&bad, 1, memory_order_relaxed);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (atomic_load_explicit(&bad, memory_order_relaxed) != 0) {
    if (tid == 0) {
      atomic_store_explicit(wrong, 1, memory_order_relaxed);
    }
    return false;
  }
  return true;
}

// Where each source's reads start among a row's, from how many it has, and the row's count of all.
struct Ranks {
  uint start[SOURCES];
  uint count;
};

inline Ranks ranks_of(const thread uint (&counts)[SOURCES], uint sources) {
  Ranks ranks;
  ranks.count = 0;
  for (uint s = 0; s < SOURCES; s++) {
    ranks.start[s] = ranks.count;
    ranks.count += s < sources ? counts[s] : 0;
  }
  return ranks;
}

// The source of read `index` of a row, and its rank there.
inline uint2 source_of(const thread Ranks& ranks, uint sources, uint index) {
  uint s = 0;
  for (uint t = 1; t < sources; t++) {
    s = index >= ranks.start[t] ? t : s;
  }
  return uint2(s, index - ranks.start[s]);
}

// A score after the steps.
inline float stepped_score(
    float score, const constant AttendStep* steps, uint count, const device float* const (&buffers)[4], uint head,
    float distance) {
  for (uint s = 0; s < count; s++) {
    const AttendStep step = steps[s];
    if (step.kind == 0) {
      score = function(step.op, score, step.a, step.b);
    } else if (step.kind == 1) {
      score = score + buffers[s][head];
    } else {
      score = score + buffers[s][head] * distance;
    }
  }
  return score;
}

// Run `at.x` of the reads of head `at.y` of row `at.z` of one sequence. `reads` has three words a row: the first read's index among
// the keys, the reads, and `k`. A row of picks is checked whole by every threadgroup before any load by it: a bad pick raises `wrong`,
// and nothing is loaded or written; its reads are the picks before its first `UNPICKED`.
template <typename T, int DK, int DV>
[[kernel, max_total_threads_per_threadgroup(256)]] void attend(
    const device T* queries [[buffer(0)]],
    const device T* keys [[buffer(1)]],
    const device T* values [[buffer(2)]],
    const constant uint* reads [[buffer(3)]],
    device T* out [[buffer(4)]],
    device float* parts [[buffer(5)]],
    const constant AttendSizes& sizes [[buffer(6)]],
    const device uint* picks [[buffer(7), function_constant(picked)]],
    device atomic_uint* wrong [[buffer(8), function_constant(picked)]],
    const device float* sink [[buffer(9), function_constant(sunk)]],
    const constant AttendStep* steps [[buffer(10), function_constant(stepped)]],
    const device float* step_0 [[buffer(11), function_constant(stepped)]],
    const device float* step_1 [[buffer(12), function_constant(stepped)]],
    const device float* step_2 [[buffer(13), function_constant(stepped)]],
    const device float* step_3 [[buffer(14), function_constant(stepped)]],
    const constant AttendSource* table [[buffer(15), function_constant(picked)]],
    const device uint* picks_1 [[buffer(16), function_constant(picked)]],
    const device T* keys_1 [[buffer(17), function_constant(picked)]],
    const device T* values_1 [[buffer(18), function_constant(picked)]],
    const device uint* picks_2 [[buffer(19), function_constant(picked)]],
    const device T* keys_2 [[buffer(20), function_constant(picked)]],
    const device T* values_2 [[buffer(21), function_constant(picked)]],
    const device uint* picks_3 [[buffer(22), function_constant(picked)]],
    const device T* keys_3 [[buffer(23), function_constant(picked)]],
    const device T* values_3 [[buffer(24), function_constant(picked)]],
    device float* norms [[buffer(25), function_constant(normalized)]],
    uint3 at [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]) {
  constexpr int V = (DV + 31) / 32;
  threadgroup float query[DK];
  threadgroup float ms[GROUPS];
  threadgroup float ls[GROUPS];
  threadgroup float sums[GROUPS][V * 32];
  threadgroup atomic_uint bad;
  threadgroup atomic_uint first_unpicked[SOURCES];

  const uint run = at.x, head = at.y, row = at.z;
  const size_t read_at = 3 * size_t(row);
  const uint begin = reads[read_at];
  uint count = reads[read_at + 1], k = reads[read_at + 2];
  const ulong place = ulong(sizes.start) + row;
  device T* answer = out + (size_t(row) * sizes.heads + head) * DV;
  Picked<T> by;
  Ranks ranks;
  if (picked) {
    by = {{picks, picks_1, picks_2, picks_3}, {keys, keys_1, keys_2, keys_3}, {values, values_1, values_2, values_3}};
    for (uint s = 0; s < SOURCES; s++) {
      by.picks[s] += size_t(row) * table[s].width;
    }
    uint counts[SOURCES];
    if (!checked_row(by.picks, place, table, sizes.sources, tid, GROUPS * 32, bad, first_unpicked, wrong, counts, ordered, nullptr)) {
      return;
    }
    ranks = ranks_of(counts, sizes.sources);
    count = ranks.count;
    k = scale_of(count);
  }
  const uint runs = runs_of(count).y;
  if (count == 0) {
    if (normalized && run == 0 && tid == 0) {
      const size_t at = 2 * (size_t(row) * sizes.heads + head);
      norms[at] = sunk ? sink[head] : -INFINITY;
      norms[at+1] = sunk ? 1 : 0;
    }
    // A row that reads nothing gives zeros.
    for (uint d = tid; run == 0 && d < uint(DV); d += GROUPS * 32) {
      answer[d] = 0;
    }
    return;
  }
  if (run >= runs) {
    return;
  }

  const uint shared = sizes.heads / sizes.key_heads, key_head = head / shared;
  for (uint d = tid; d < uint(DK); d += GROUPS * 32) {
    query[d] = float(queries[(size_t(row) * sizes.heads + head) * DK + d]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device float* buffers[4] = {step_0, step_1, step_2, step_3};

  // The SIMD group's leaves, merged in pairs.
  Part<V> pair[2];
  for (uint side = 0; side < 2; side++) {
    Part<V> leaf[2];
    for (uint j = 0; j < 2; j++) {
      const uint index = (run * RUN + group * LEAVES + side * 2 + j) * LEAF + lane;
      uint key = 0, source = 0;
      ulong first = sizes.first;
      const bool present = index < count;
      if (present && picked) {
        const uint2 at_source = source_of(ranks, sizes.sources, index);
        source = at_source.x;
        first = table[source].first;
        key = uint(ulong(by.picks[source][at_source.y]) - first);
      } else if (present) {
        key = begin + index;
      }
      float score = -INFINITY;
      if (present) {
        const device T* k_row = (picked ? by.keys[source] : keys) + (size_t(key) * sizes.key_heads + key_head) * DK;
        float dot = 0;
        for (int d = 0; d < DK; d++) {
          dot = fma(query[d], float(k_row[d]), dot);
        }
        score = sizes.scale * dot;
        if (stepped) {
          const float distance = float(long(place - first) - long(key));
          score = stepped_score(score, steps, sizes.steps, buffers, head, distance);
        }
      }
      const bool nan = simd_any(present && isnan(score));
      float m = simd_max(present ? score : -INFINITY);
      m = nan ? NAN : m;
      if (m == -INFINITY) {
        leaf[j] = empty_part<V>();
        continue;
      }
      const float p = present ? metal::precise::exp(score - m) : 0;
      leaf[j].m = m;
      leaf[j].l = lanes_sum(p);
      for (int c = 0; c < V; c++) {
        leaf[j].acc[c] = 0;
      }
      for (uint i = 0; i < LEAF; i++) {
        const bool there = simd_shuffle(ushort(present), ushort(i)) != 0;
        if (!there) {
          continue;
        }
        const float weight = simd_shuffle(p, ushort(i));
        const uint at_key = simd_shuffle(key, ushort(i)), at_source = simd_shuffle(source, ushort(i));
        const device T* v_row = (picked ? by.values[at_source] : values) + (size_t(at_key) * sizes.key_heads + key_head) * DV;
        for (int c = 0; c < V; c++) {
          const uint channel = uint(c) * 32 + lane;
          if (channel < uint(DV)) {
            leaf[j].acc[c] = fma(weight, ldexp(float(v_row[channel]), -int(k)), leaf[j].acc[c]);
          }
        }
      }
    }
    pair[side] = merged(leaf[0], leaf[1]);
  }
  const Part<V> mine = merged(pair[0], pair[1]);
  if (lane == 0) {
    ms[group] = mine.m;
    ls[group] = mine.l;
  }
  for (int c = 0; c < V; c++) {
    sums[group][c * 32 + lane] = mine.acc[c];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (group != 0) {
    return;
  }

  // The SIMD groups' parts, merged in pairs, then pairs of those.
  Part<V> level[GROUPS];
  for (uint g = 0; g < GROUPS; g++) {
    level[g].m = ms[g];
    level[g].l = ls[g];
    for (int c = 0; c < V; c++) {
      level[g].acc[c] = sums[g][c * 32 + lane];
    }
  }
  for (uint width = 1; width < GROUPS; width *= 2) {
    for (uint g = 0; g + width < GROUPS; g += 2 * width) {
      level[g] = merged(level[g], level[g + width]);
    }
  }
  if (runs == 1) {
    finish<T, DV, V>(level[0], sink, head, k, answer, lane, norms, 2 * (size_t(row) * sizes.heads + head));
    return;
  }
  device float* part = parts + ((size_t(row) * sizes.heads + head) * sizes.runs + run) * (2 + V * 32);
  if (lane == 0) {
    part[0] = level[0].m;
    part[1] = level[0].l;
  }
  for (int c = 0; c < V; c++) {
    part[2 + c * 32 + lane] = level[0].acc[c];
  }
}

// The runs of head `at.x` of row `at.y`, merged in pairs, then pairs of those, in place; then the row's answer. A SIMD group, whose
// lanes have every 32nd value channel.
template <typename T, int DV>
[[kernel]] void attend_merge(
    const constant uint* reads [[buffer(3)]],
    device T* out [[buffer(4)]],
    device float* parts [[buffer(5)]],
    const constant AttendSizes& sizes [[buffer(6)]],
    const device uint* picks [[buffer(7), function_constant(picked)]],
    const device float* sink [[buffer(9), function_constant(sunk)]],
    const constant AttendSource* table [[buffer(15), function_constant(picked)]],
    const device uint* picks_1 [[buffer(16), function_constant(picked)]],
    const device uint* picks_2 [[buffer(19), function_constant(picked)]],
    const device uint* picks_3 [[buffer(22), function_constant(picked)]],
    device float* norms [[buffer(25), function_constant(normalized)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int V = (DV + 31) / 32;
  const uint head = at.x, row = at.y;
  uint count = reads[3 * size_t(row) + 1], k = reads[3 * size_t(row) + 2];
  if (picked) {
    // Each source's picks before its first `UNPICKED`, as `attend` found them.
    const device uint* all[SOURCES] = {picks, picks_1, picks_2, picks_3};
    count = 0;
    for (uint s = 0; s < sizes.sources; s++) {
      const device uint* own = all[s] + size_t(row) * table[s].width;
      uint first = table[s].width;
      for (ulong i = lane; i < table[s].width; i += 32) {
        if (own[i] == 0xFFFFFFFFu) {
          first = min(first, uint(i));
        }
      }
      count += simd_min(first);
    }
    k = scale_of(count);
  }
  const uint runs = runs_of(count).y;
  if (runs < 2) {
    return;
  }
  device float* first = parts + (size_t(row) * sizes.heads + head) * sizes.runs * (2 + V * 32);
  auto load = [&](uint run) {
    const device float* part = first + size_t(run) * (2 + V * 32);
    Part<V> out;
    out.m = part[0];
    out.l = part[1];
    for (int c = 0; c < V; c++) {
      out.acc[c] = part[2 + c * 32 + lane];
    }
    return out;
  };
  for (uint width = 1; width < runs; width *= 2) {
    for (uint r = 0; r + width < runs; r += 2 * width) {
      const Part<V> a = load(r), b = load(r + width);
      const Part<V> both = merged(a, b);
      simdgroup_barrier(mem_flags::mem_device);
      device float* part = first + size_t(r) * (2 + V * 32);
      if (lane == 0) {
        part[0] = both.m;
        part[1] = both.l;
      }
      for (int c = 0; c < V; c++) {
        part[2 + c * 32 + lane] = both.acc[c];
      }
      simdgroup_barrier(mem_flags::mem_device);
    }
  }
  finish<T, DV, V>(load(0), sink, head, k, out + (size_t(row) * sizes.heads + head) * DV, lane, norms, 2 * (size_t(row) * sizes.heads + head));
}

// Reading by blocks of a row's positions, in order, as `Weighting::Blocks` defines it: a block's scores, its largest `m'` with the
// largest before (`m`), `a = exp(m - m')` and each `e = exp(score - m')`; then `D = a · D + Σ e` and `N = a · N + Σ round(e) · value`.
// The positions are a row's slots, each source its width (`Blocks`), or, read `Wide`, its reads ranked among them alone, starting
// from no score, `e` unrounded, values scaled by `2^-k`, and the sink joined as a score.
constant bool attend_wide [[function_constant(354)]];
constant bool widely = is_function_constant_defined(attend_wide) && attend_wide;

// Positions of a block, and what `Blocks` starts its largest score from.
constant constexpr uint BLOCK = 64;
constant constexpr float FLOOR = -1e30f;

// How a blocks' read goes: what each `e` is rounded to for its product (0 `f32`, 1 `f16`, 2 `bf16`), and how many threadgroups
// share a head's value channels.
struct BlockRead {
  uint rounded;
  uint splits;
};

static_assert(sizeof(BlockRead) == 8, "as the host writes it");

inline float rounded_as(uint kind, float e) {
  return kind == 1 ? float(half(e)) : kind == 2 ? float(bfloat(e)) : e;
}

// Position `at` of a row's reads: its source and its index among the source's keys, or `ABSENT` if it reads nothing.
constant constexpr uint ABSENT = 0xFFFFFFFFu;

inline uint2 position(
    const thread Ranks& ranks, const thread uint (&counts)[SOURCES], const constant AttendSource* table, uint sources,
    const device uint* const (&picks)[SOURCES], uint at) {
  uint s = 0, rank = at;
  if (widely) {
    if (at >= ranks.count) {
      return uint2(ABSENT);
    }
    const uint2 found = source_of(ranks, sources, at);
    s = found.x;
    rank = found.y;
  } else {
    while (s + 1 < sources && rank >= table[s].width) {
      rank -= table[s].width;
      s++;
    }
    if (rank >= counts[s]) {
      return uint2(ABSENT);
    }
  }
  return uint2(s, uint(ulong(picks[s][rank]) - table[s].first));
}

// What a row's positions are: `Blocks`' slots, or `Wide`'s reads.
inline uint positions_of(const thread Ranks& ranks, const constant AttendSource* table, uint sources) {
  if (widely) {
    return ranks.count;
  }
  uint all = 0;
  for (uint s = 0; s < sources; s++) {
    all += table[s].width;
  }
  return all;
}

// A head's running sums over blocks: its largest score `m` and `D`. `Blocks` starts `m` at `-10^30`, `Wide` at no score.
struct Running {
  float m;
  float d;
};

inline Running running_start() {
  return {widely ? -INFINITY : FLOOR, 0};
}

// One block's step, for its 64 scores two to a lane of one SIMD group: its `e` (rounded for `Blocks`), the running sums after it, and
// its `a`; `counts` is false for a block that adds nothing (no pick, or, read `Wide`, no score above `-∞`), and leaves them as they
// were. A NaN score makes `m'` NaN.
inline float block_step(thread Running& run, thread float2& e, float2 score, bool2 present, uint rounded, thread bool& counts) {
  const bool nan = simd_any((present.x && isnan(score.x)) || (present.y && isnan(score.y)));
  float top = simd_max(max(present.x ? score.x : -INFINITY, present.y ? score.y : -INFINITY));
  top = nan ? NAN : top;
  counts = simd_any(present.x || present.y) && !(widely && top == -INFINITY);
  e = float2(0);
  if (!counts) {
    return 1;
  }
  const float next = isnan(top) || isnan(run.m) ? NAN : max(run.m, top);
  const float a = metal::precise::exp(run.m - next);
  e = float2(
      present.x ? metal::precise::exp(score.x - next) : 0, present.y ? metal::precise::exp(score.y - next) : 0);
  run.d = fma(a, run.d, simd_sum(e.x + e.y));
  run.m = next;
  if (!widely) {
    e = float2(rounded_as(rounded, e.x), rounded_as(rounded, e.y));
  }
  return a;
}

// Head `at.y` of row `at.z`, its value channels split `splits` ways, part `at.x`: by blocks of 64 positions in order, a threadgroup of
// 8 SIMD groups. Each SIMD group makes 8 scores of a block, its lanes the key's channels; SIMD group 0 steps the running sums; each
// thread then adds the block's products of its channels, chains in position order.
template <typename T, int DK, int DV>
[[kernel, max_total_threads_per_threadgroup(256)]] void attend_blocks(
    const device T* queries [[buffer(0)]],
    const device T* keys [[buffer(1)]],
    const device T* values [[buffer(2)]],
    device T* out [[buffer(4)]],
    const constant AttendSizes& sizes [[buffer(6)]],
    const device uint* picks [[buffer(7)]],
    device atomic_uint* wrong [[buffer(8)]],
    const device float* sink [[buffer(9), function_constant(sunk)]],
    const constant AttendStep* steps [[buffer(10), function_constant(stepped)]],
    const device float* step_0 [[buffer(11), function_constant(stepped)]],
    const device float* step_1 [[buffer(12), function_constant(stepped)]],
    const device float* step_2 [[buffer(13), function_constant(stepped)]],
    const device float* step_3 [[buffer(14), function_constant(stepped)]],
    const constant AttendSource* table [[buffer(15)]],
    const device uint* picks_1 [[buffer(16)]],
    const device T* keys_1 [[buffer(17)]],
    const device T* values_1 [[buffer(18)]],
    const device uint* picks_2 [[buffer(19)]],
    const device T* keys_2 [[buffer(20)]],
    const device T* values_2 [[buffer(21)]],
    const device uint* picks_3 [[buffer(22)]],
    const device T* keys_3 [[buffer(23)]],
    const device T* values_3 [[buffer(24)]],
    const constant BlockRead& read [[buffer(25)]],
    uint3 at [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint THREADS = GROUPS * 32;
  threadgroup float query[DK];
  threadgroup float scores[BLOCK];
  threadgroup float weights[BLOCK];
  threadgroup uint2 places[BLOCK];
  threadgroup float steps_of[1];
  threadgroup uint counted;
  threadgroup atomic_uint bad;
  threadgroup atomic_uint ends[SOURCES];

  const uint part = at.x, head = at.y, row = at.z;
  const ulong place = ulong(sizes.start) + row;
  device T* answer = out + (size_t(row) * sizes.heads + head) * DV;
  Picked<T> by = {
      {picks, picks_1, picks_2, picks_3}, {keys, keys_1, keys_2, keys_3}, {values, values_1, values_2, values_3}};
  for (uint s = 0; s < SOURCES; s++) {
    by.picks[s] += size_t(row) * table[s].width;
  }
  uint counts[SOURCES];
  if (!checked_row(by.picks, place, table, sizes.sources, tid, THREADS, bad, ends, wrong, counts, ordered, nullptr)) {
    return;
  }
  const Ranks ranks = ranks_of(counts, sizes.sources);
  const uint width = DV / read.splits, first_channel = part * width;
  if (ranks.count == 0) {
    // A row that reads nothing gives zeros.
    for (uint d = tid; d < width; d += THREADS) {
      answer[first_channel + d] = 0;
    }
    return;
  }
  const uint k = widely ? scale_of(ranks.count) : 0;
  const uint shared = sizes.heads / sizes.key_heads, key_head = head / shared;
  for (uint d = tid; d < uint(DK); d += THREADS) {
    query[d] = float(queries[(size_t(row) * sizes.heads + head) * DK + d]);
  }
  const device float* buffers[4] = {step_0, step_1, step_2, step_3};
  const uint all = positions_of(ranks, table, sizes.sources);

  // A thread's channels: `first_channel + tid`, and so on every 256.
  constexpr uint MOST = (DV + THREADS - 1) / THREADS;
  float sums[MOST];
  for (uint c = 0; c < MOST; c++) {
    sums[c] = 0;
  }
  Running running = running_start();
  for (uint block = 0; ulong(block) * BLOCK < all; block++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each SIMD group's 8 positions: their scores, lanes taking every 32nd channel.
    for (uint i = 0; i < BLOCK / GROUPS; i++) {
      const uint slot = group * (BLOCK / GROUPS) + i;
      const ulong index = ulong(block) * BLOCK + slot;
      const uint2 found = index < all ? position(ranks, counts, table, sizes.sources, by.picks, uint(index)) : uint2(ABSENT);
      float dot = 0;
      if (found.x != ABSENT) {
        const device T* key = by.keys[found.x] + (size_t(found.y) * sizes.key_heads + key_head) * DK;
        for (uint d = lane; d < uint(DK); d += 32) {
          dot = fma(query[d], float(key[d]), dot);
        }
      }
      dot = simd_sum(dot);
      if (lane == 0) {
        float score = -INFINITY;
        if (found.x != ABSENT) {
          score = sizes.scale * dot;
          if (stepped) {
            const float distance = float(long(place - table[found.x].first) - long(found.y));
            score = stepped_score(score, steps, sizes.steps, buffers, head, distance);
          }
        }
        scores[slot] = score;
        places[slot] = found;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
      const bool2 present = bool2(places[lane].x != ABSENT, places[lane + 32].x != ABSENT);
      float2 e;
      bool counts_block;
      const float a =
          block_step(running, e, float2(scores[lane], scores[lane + 32]), present, read.rounded, counts_block);
      weights[lane] = e.x;
      weights[lane + 32] = e.y;
      if (lane == 0) {
        steps_of[0] = a;
        counted = counts_block ? 1 : 0;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (counted == 0) {
      continue;
    }
    const float a = steps_of[0];
    for (uint c = 0; c < MOST; c++) {
      const uint channel = first_channel + tid + c * THREADS;
      if (tid + c * THREADS >= width) {
        break;
      }
      float sum = 0;
      for (uint slot = 0; slot < BLOCK; slot++) {
        const uint2 found = places[slot];
        if (found.x == ABSENT) {
          continue;
        }
        float value = float(by.values[found.x][(size_t(found.y) * sizes.key_heads + key_head) * DV + channel]);
        value = widely ? ldexp(value, -int(k)) : value;
        sum = fma(weights[slot], value, sum);
      }
      sums[c] = fma(a, sums[c], sum);
    }
  }
  // Every thread's running sums, as SIMD group 0 has them.
  threadgroup float totals[2];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    totals[0] = running.m;
    totals[1] = running.d;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float m = totals[0], d = totals[1];
  float scale = 1;
  bool nan_out = false;
  if (sunk) {
    const float score = sink[head];
    if (widely) {
      if (isnan(score) || score == INFINITY) {
        nan_out = true;
      } else if (score != -INFINITY) {
        const float next = isnan(m) ? NAN : max(m, score);
        scale = metal::precise::exp(m - next);
        d = fma(d, scale, metal::precise::exp(score - next));
      }
    } else {
      d = d + metal::precise::exp(score - m);
    }
  }
  for (uint c = 0; c < MOST; c++) {
    const uint offset = tid + c * THREADS;
    if (offset >= width) {
      break;
    }
    float value;
    if (nan_out) {
      value = NAN;
    } else if (widely) {
      const float mean = (sums[c] * scale) / d;
      value = ldexp(mean, int(k));
      if (isinf(value) && isfinite(mean)) {
        value = copysign(FLT_MAX, value);
      }
    } else {
      value = sums[c] / d;
    }
    answer[first_channel + offset] = static_cast<T>(value);
  }
}

// Heads read together: a threadgroup of 4 SIMD groups for 8 heads of one key head, its value channels split `splits` ways, part `at.x`
// of heads `8 · at.y` on of row `at.z`. Each block's scores are the SIMD groups' 8 × 8 products of 8 positions' keys with the 8
// heads' queries, chains over the key's channels in order; each SIMD group steps two heads' running sums; each block's weighted values
// are products of the 8 heads' weights with 8 positions' values, chains over the block's positions in order, then `N = a · N + Σ`.
// A lane holds row `fm`, columns `fn` and `fn + 1` of each 8 × 8.
//
// Its scores once: a first pass (`scoring`) writes each head's weights of every position, each block's `a` and the head's `m` and `D`
// into `scored`, and a pass for each split of the value channels (`weighing`) reads them instead of making them.
constant constexpr uint TOGETHER = 8;
constant constexpr uint TOGETHER_GROUPS = 4;
constant bool attend_scoring [[function_constant(355)]];
constant bool scoring = is_function_constant_defined(attend_scoring) && attend_scoring;
constant bool attend_weighing [[function_constant(356)]];
constant bool weighing = is_function_constant_defined(attend_weighing) && attend_weighing;

// Where a head's weights, `a` and sums are in `scored`: each row's heads', room for `room` weights (the sources' widths), then for a
// block's `a` each, then `m` and `D`.
inline size_t scored_at(uint row, uint head, uint heads, uint room) {
  return (size_t(row) * heads + head) * (size_t(room) + (size_t(room) + BLOCK - 1) / BLOCK + 2);
}

template <typename T, int DK, int DV>
[[kernel, max_total_threads_per_threadgroup(128)]] void attend_heads(
    const device T* queries [[buffer(0)]],
    const device T* keys [[buffer(1)]],
    const device T* values [[buffer(2)]],
    device T* out [[buffer(4)]],
    const constant AttendSizes& sizes [[buffer(6)]],
    const device uint* picks [[buffer(7)]],
    device atomic_uint* wrong [[buffer(8)]],
    const device float* sink [[buffer(9), function_constant(sunk)]],
    const constant AttendStep* steps [[buffer(10), function_constant(stepped)]],
    const device float* step_0 [[buffer(11), function_constant(stepped)]],
    const device float* step_1 [[buffer(12), function_constant(stepped)]],
    const device float* step_2 [[buffer(13), function_constant(stepped)]],
    const device float* step_3 [[buffer(14), function_constant(stepped)]],
    const constant AttendSource* table [[buffer(15)]],
    const device uint* picks_1 [[buffer(16)]],
    const device T* keys_1 [[buffer(17)]],
    const device T* values_1 [[buffer(18)]],
    const device uint* picks_2 [[buffer(19)]],
    const device T* keys_2 [[buffer(20)]],
    const device T* values_2 [[buffer(21)]],
    const device uint* picks_3 [[buffer(22)]],
    const device T* keys_3 [[buffer(23)]],
    const device T* values_3 [[buffer(24)]],
    const constant BlockRead& read [[buffer(25)]],
    device float* scored [[buffer(26), function_constant(scoring)]],
    const device float* weighed [[buffer(26), function_constant(weighing)]],
    uint3 at [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint THREADS = TOGETHER_GROUPS * 32;
  threadgroup float query[TOGETHER][DK];
  threadgroup float scores[TOGETHER][BLOCK];
  threadgroup float weights[TOGETHER][BLOCK];
  threadgroup uint2 places[BLOCK];
  threadgroup float rescale[TOGETHER];
  threadgroup bool counted[TOGETHER];
  threadgroup float totals[TOGETHER][2];
  threadgroup atomic_uint bad;
  threadgroup atomic_uint ends[SOURCES];

  const uint part = at.x, first_head = at.y * TOGETHER, row = at.z;
  const ulong place = ulong(sizes.start) + row;
  Picked<T> by = {
      {picks, picks_1, picks_2, picks_3}, {keys, keys_1, keys_2, keys_3}, {values, values_1, values_2, values_3}};
  for (uint s = 0; s < SOURCES; s++) {
    by.picks[s] += size_t(row) * table[s].width;
  }
  uint counts[SOURCES];
  if (!checked_row(by.picks, place, table, sizes.sources, tid, THREADS, bad, ends, wrong, counts, ordered, nullptr)) {
    return;
  }
  const Ranks ranks = ranks_of(counts, sizes.sources);
  const uint width = DV / read.splits, first_channel = part * width;
  device T* answers = out + (size_t(row) * sizes.heads + first_head) * DV + first_channel;
  if (ranks.count == 0) {
    // A row that reads nothing gives zeros.
    for (uint i = tid; i < TOGETHER * width; i += THREADS) {
      answers[(i / width) * DV + i % width] = 0;
    }
    return;
  }
  const uint k = widely ? scale_of(ranks.count) : 0;
  const uint key_head = first_head / (sizes.heads / sizes.key_heads);
  for (uint i = tid; !weighing && i < TOGETHER * uint(DK); i += THREADS) {
    query[i / DK][i % DK] = float(queries[(size_t(row) * sizes.heads + first_head + i / DK) * DK + i % DK]);
  }
  const device float* buffers[4] = {step_0, step_1, step_2, step_3};
  const uint all = positions_of(ranks, table, sizes.sources);
  uint room = 0;
  for (uint s = 0; s < sizes.sources; s++) {
    room += table[s].width;
  }
  // Where a head's `a` start in `scored`, and its sums.
  const size_t at_a = room, at_sums = size_t(room) + (size_t(room) + BLOCK - 1) / BLOCK;
  const uint qid = lane / 4;
  const uint fm = (qid & 4) + (lane / 2) % 4;
  const uint fn = (qid & 2) * 2 + (lane % 2) * 2;

  // This SIMD group's tiles of the heads' value channels: `TILES` of 8, every 4th from `group`.
  constexpr uint TILES = (DV / 8 + TOGETHER_GROUPS - 1) / TOGETHER_GROUPS;
  const uint tiles = width / 8;
  simdgroup_float8x8 sums[TILES];
  for (uint t = 0; t < TILES; t++) {
    sums[t] = simdgroup_float8x8(0);
  }
  Running running[2] = {running_start(), running_start()};
  for (uint block = 0; ulong(block) * BLOCK < all; block++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < BLOCK) {
      const ulong index = ulong(block) * BLOCK + tid;
      places[tid] = index < all ? position(ranks, counts, table, sizes.sources, by.picks, uint(index)) : uint2(ABSENT);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (weighing) {
      for (uint i = tid; i < TOGETHER * BLOCK; i += THREADS) {
        const size_t own = scored_at(row, first_head + i / BLOCK, sizes.heads, room);
        const ulong position = ulong(block) * BLOCK + i % BLOCK;
        weights[i / BLOCK][i % BLOCK] = position < all ? weighed[own + position] : 0;
        if (i % BLOCK == 0) {
          // A block that adds nothing for a head is stored as an `a` of -1.
          const float a = weighed[own + at_a + block];
          rescale[i / BLOCK] = a < 0 ? 1 : a;
          counted[i / BLOCK] = !(a < 0);
        }
      }
    }
    // Scores: each SIMD group two tiles of 8 positions, a position a row of `A` (its key), a head a column of `B`.
    for (uint t = 0; !weighing && t < 2; t++) {
      const uint first_slot = (group * 2 + t) * 8;
      const uint2 found = places[first_slot + fm];
      const device T* key =
          found.x != ABSENT ? by.keys[found.x] + (size_t(found.y) * sizes.key_heads + key_head) * DK : nullptr;
      simdgroup_float8x8 total = simdgroup_float8x8(0);
      for (uint c = 0; c < uint(DK); c += 8) {
        simdgroup_float8x8 a_keys, b_queries;
        const float2 two = key ? float2(float(key[c + fn]), float(key[c + fn + 1])) : float2(0);
        reinterpret_cast<thread float2&>(a_keys.thread_elements()) = two;
        reinterpret_cast<thread float2&>(b_queries.thread_elements()) =
            float2(query[fn][c + fm], query[fn + 1][c + fm]);
        simdgroup_multiply_accumulate(total, a_keys, b_queries, total);
      }
      const float2 dots = reinterpret_cast<thread float2&>(total.thread_elements());
      for (uint e = 0; e < 2; e++) {
        const uint head = fn + e;
        float score = -INFINITY;
        if (found.x != ABSENT) {
          score = sizes.scale * dots[e];
          if (stepped) {
            const float distance = float(long(place - table[found.x].first) - long(found.y));
            score = stepped_score(score, steps, sizes.steps, buffers, first_head + head, distance);
          }
        }
        scores[head][first_slot + fm] = score;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each SIMD group's two heads' running sums.
    for (uint h = 0; !weighing && h < 2; h++) {
      const uint head = group * 2 + h;
      const bool2 present = bool2(places[lane].x != ABSENT, places[lane + 32].x != ABSENT);
      float2 e;
      bool counts_block;
      const float a = block_step(
          running[h], e, float2(scores[head][lane], scores[head][lane + 32]), present, read.rounded, counts_block);
      weights[head][lane] = e.x;
      weights[head][lane + 32] = e.y;
      if (lane == 0) {
        rescale[head] = counts_block ? a : 1;
        counted[head] = counts_block;
      }
      if (scoring) {
        const size_t own = scored_at(row, first_head + head, sizes.heads, room);
        for (uint i = 0; i < 2; i++) {
          const ulong position = ulong(block) * BLOCK + lane + 32 * i;
          if (position < all) {
            scored[own + position] = e[i];
          }
        }
        if (lane == 0) {
          scored[own + at_a + block] = counts_block ? a : -1;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (scoring) {
      continue;
    }
    // Weighted values: each tile of 8 channels, a product of the heads' weights (rows of `A`) with 8 positions' values at a time.
    const float a = rescale[fm];
    for (uint t = 0; t < TILES; t++) {
      const uint tile = group + t * TOGETHER_GROUPS;
      if (tile >= tiles) {
        break;
      }
      const uint channel = first_channel + tile * 8 + fn;
      simdgroup_float8x8 block_sum = simdgroup_float8x8(0);
      for (uint s = 0; s < BLOCK; s += 8) {
        simdgroup_float8x8 a_weights, b_values;
        reinterpret_cast<thread float2&>(a_weights.thread_elements()) =
            float2(weights[fm][s + fn], weights[fm][s + fn + 1]);
        const uint2 found = places[s + fm];
        float2 two = float2(0);
        if (found.x != ABSENT) {
          const device T* value = by.values[found.x] + (size_t(found.y) * sizes.key_heads + key_head) * DV + channel;
          two = float2(float(value[0]), float(value[1]));
          two = widely ? float2(ldexp(two.x, -int(k)), ldexp(two.y, -int(k))) : two;
        }
        reinterpret_cast<thread float2&>(b_values.thread_elements()) = two;
        simdgroup_multiply_accumulate(block_sum, a_weights, b_values, block_sum);
      }
      thread float2& n = reinterpret_cast<thread float2&>(sums[t].thread_elements());
      const float2 p = reinterpret_cast<thread float2&>(block_sum.thread_elements());
      // A head whose block adds nothing keeps its sums, as the block's values times its weights of zero may not be zero.
      if (counted[fm]) {
        n = float2(fma(a, n.x, p.x), fma(a, n.y, p.y));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0 && !weighing) {
    for (uint h = 0; h < 2; h++) {
      totals[group * 2 + h][0] = running[h].m;
      totals[group * 2 + h][1] = running[h].d;
      if (scoring) {
        const size_t own = scored_at(row, first_head + group * 2 + h, sizes.heads, room) + at_sums;
        scored[own] = running[h].m;
        scored[own + 1] = running[h].d;
      }
    }
  }
  if (weighing && tid < TOGETHER) {
    const size_t own = scored_at(row, first_head + tid, sizes.heads, room) + at_sums;
    totals[tid][0] = weighed[own];
    totals[tid][1] = weighed[own + 1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (scoring) {
    return;
  }
  // Each lane's head `fm`: the sink, then its answers.
  const float m = totals[fm][0];
  float d = totals[fm][1], scale = 1;
  bool nan_out = false;
  if (sunk) {
    const float score = sink[first_head + fm];
    if (widely) {
      if (isnan(score) || score == INFINITY) {
        nan_out = true;
      } else if (score != -INFINITY) {
        const float next = isnan(m) ? NAN : max(m, score);
        scale = metal::precise::exp(m - next);
        d = fma(d, scale, metal::precise::exp(score - next));
      }
    } else {
      d = d + metal::precise::exp(score - m);
    }
  }
  for (uint t = 0; t < TILES; t++) {
    const uint tile = group + t * TOGETHER_GROUPS;
    if (tile >= tiles) {
      break;
    }
    const float2 n = reinterpret_cast<thread float2&>(sums[t].thread_elements());
    for (uint e = 0; e < 2; e++) {
      float value;
      if (nan_out) {
        value = NAN;
      } else if (widely) {
        const float mean = (n[e] * scale) / d;
        value = ldexp(mean, int(k));
        if (isinf(value) && isfinite(mean)) {
          value = copysign(FLT_MAX, value);
        }
      } else {
        value = n[e] / d;
      }
      answers[fm * DV + tile * 8 + fn + e] = static_cast<T>(value);
    }
  }
}

// A latent read: one source of one key head whose keys are its values, read by its picks, which `check_picks` checks once a row, or
// by its first keys.

// Products are added after they are rounded, except where `fma` says otherwise.
#pragma METAL fp contract(off)

// A row's count that says its picks are wrong.
constant constexpr uint WRONG_ROW = 0xFFFFFFFFu;

// Whether a latent read reads by picks, or its first keys.
constant bool latent_picks [[function_constant(357)]];
constant bool listed = is_function_constant_defined(latent_picks) && latent_picks;

// Each row's picks of a source checked once, a block named twice found by a bitset of block ids, a threadgroup a row at `start + row`:
// its count of picks, or `WRONG_ROW` if a pick is wrong or, if `lengthed`, its count isn't its length. A wrong row raises `wrong`.
template <typename I>
[[kernel, max_total_threads_per_threadgroup(256)]] void check_picks(
    const device I* picks [[buffer(0)]],
    device uint* counts [[buffer(1)]],
    const constant AttendSource& source [[buffer(2)]],
    const constant ulong& start [[buffer(3)]],
    const device uint* lengths [[buffer(4)]],
    const constant uint& lengthed [[buffer(5)]],
    device atomic_uint* wrong [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint bad;
  threadgroup atomic_uint ends[SOURCES];
  threadgroup atomic_uint seen[SEEN];
  const device uint* own = picks + size_t(row) * source.width;
  const device uint* const all[SOURCES] = {own, own, own, own};
  uint found[SOURCES];
  // Ascending picks need no bitset: they are checked as they are scanned.
  threadgroup atomic_uint* blocks = source.block != 0 ? seen : nullptr;
  const bool checked = checked_row(all, start + row, &source, 1, tid, threads, bad, ends, wrong, found, true, blocks);
  if (tid == 0) {
    const bool fits = checked && (lengthed == 0 || found[0] == lengths[row]);
    if (checked && !fits) {
      atomic_store_explicit(wrong, 1, memory_order_relaxed);
    }
    counts[row] = fits ? found[0] : WRONG_ROW;
  }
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

// Keys a threadgroup of `gather_picked` copies.
constant constexpr uint GATHERED = 32;

// The `length` keys that a row reads, in the order of its picks, next to each other, `GATHERED` a threadgroup; nothing if its `count`
// says its picks are wrong.
template <typename T>
[[kernel]] void gather_picked(
    const device T* keys [[buffer(0)]],
    const device uint* picks [[buffer(1)]],
    device T* out [[buffer(2)]],
    const device uint* count [[buffer(3)]],
    const constant uint& length [[buffer(4)]],
    const constant uint& width [[buffer(5)]],
    uint part [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  if (count[0] == WRONG_ROW) {
    return;
  }
  const uint first = part * GATHERED;
  for (uint i = tid; i < GATHERED * width; i += threads) {
    const uint at = first + i / width, channel = i % width;
    if (at < length) {
      out[size_t(at) * width + channel] = keys[size_t(picks[at]) * width + channel];
    }
  }
}

// Attention in `f32` over the keys that a row reads, after MLX's one-pass vector attention: a threadgroup of 32 SIMD groups per row
// `at.x` and head `at.y`, rows first, which reads many rows faster than heads first; a lane has the next values of a latent, and a SIMD
// group every 32nd key. A row reads `counts[at.x]` keys: by its picks, `width` a row, if `listed`, else its sequence's first ones; none,
// writing nothing, if its count says its picks are wrong.
template <typename T, int D>
[[kernel, max_total_threads_per_threadgroup(1024)]] void attend_once(
    const device T* queries [[buffer(0)]],
    const device T* keys [[buffer(1)]],
    const device uint* picks [[buffer(2), function_constant(listed)]],
    device T* out [[buffer(3)]],
    const device uint* counts [[buffer(4)]],
    const constant float& scale [[buffer(5)]],
    const constant uint& width [[buffer(6)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int PART = (D + 31) / 32;
  threadgroup float outputs[32 * 32];
  threadgroup float maxima[32];
  threadgroup float totals[32];

  const uint row = at.x, head = at.y, count = counts[row];
  if (count == WRONG_ROW) {
    return;
  }
  const device uint* own = listed ? picks + size_t(row) * width : nullptr;
  const size_t first_value = (size_t(row) * grid.y + head) * D;
  const int first = PART * int(lane);
  float q[PART], k[PART], o[PART];
  for (int i = 0; i < PART; i++) {
    q[i] = first + i < D ? scale * float(queries[first_value + first + i]) : 0;
    o[i] = 0;
  }
  float most = -FLT_MAX, total = 0;
  for (uint read = group; read < count; read += 32) {
    const device T* key = keys + size_t(listed ? own[read] : read) * D;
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
      out[first_value + channel] = static_cast<T>(total == 0 ? 0 : sum / total);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
