// Reading keys and values: by a range of places for each row, or by the places that its row of picks names.
//
// A row's reads, in order, are cut into leaves of 32 places, a lane a place. A leaf keeps its largest score `m`, `Σ exp(s − m)` by
// `lanes_sum`, and each value channel's `Σ exp(s − m) · v` by `fma` in place order, values scaled by `2^−k`. Leaves merge in pairs,
// (0, 1), (2, 3) and on, then pairs of those; leaves past the reads are empty, and a merge with an empty side keeps the other, so the
// tree is that of the reads' leaves alone. A SIMD group merges 4 leaves, a threadgroup its 8 SIMD groups' (a run of 32 leaves), and
// `attend_merge` the runs of a row that has more than one.

constant bool attend_picks [[function_constant(350)]];
constant bool picked = is_function_constant_defined(attend_picks) && attend_picks;
constant bool attend_sinks [[function_constant(351)]];
constant bool sunk = is_function_constant_defined(attend_sinks) && attend_sinks;
constant bool attend_steps [[function_constant(352)]];
constant bool stepped = is_function_constant_defined(attend_steps) && attend_steps;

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
};

static_assert(sizeof(AttendSizes) == 48, "as the host writes it");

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
    Part<V> root, const device float* sink, uint head, uint k, device T* out, uint lane) {
  if (sunk) {
    const float score = sink[head];
    if (isnan(score) || score == INFINITY) {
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

// Whether pick `i` of a row at `place` is wrong, given the one before it: not ascending, before the first key, past the keys or the
// row, or after the row's first `UNPICKED`.
inline bool wrong_pick(const device uint* own, ulong i, ulong place, const constant AttendSizes& sizes) {
  const uint pick = own[i], before = i > 0 ? own[i - 1] : 0;
  if (pick == 0xFFFFFFFFu) {
    return false;
  }
  const bool after_end = i > 0 && before == 0xFFFFFFFFu;
  const bool wrong_place = ulong(pick) < sizes.first || ulong(pick) - sizes.first >= sizes.held || ulong(pick) > place;
  return after_end || wrong_place || (i > 0 && before >= pick);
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
  threadgroup atomic_uint first_unpicked;

  const uint run = at.x, head = at.y, row = at.z;
  const size_t read_at = 3 * size_t(row);
  const uint begin = reads[read_at];
  uint count = reads[read_at + 1], k = reads[read_at + 2];
  const ulong place = ulong(sizes.start) + row;
  device T* answer = out + (size_t(row) * sizes.heads + head) * DV;
  const device uint* own = nullptr;
  if (picked) {
    own = picks + size_t(row) * sizes.width;
    if (tid == 0) {
      atomic_store_explicit(&bad, 0, memory_order_relaxed);
      atomic_store_explicit(&first_unpicked, sizes.width, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ulong i = tid; i < sizes.width; i += GROUPS * 32) {
      if (own[i] == 0xFFFFFFFFu) {
        atomic_fetch_min_explicit(&first_unpicked, uint(i), memory_order_relaxed);
      }
      if (wrong_pick(own, i, place, sizes)) {
        atomic_store_explicit(&bad, 1, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&bad, memory_order_relaxed) != 0) {
      if (tid == 0) {
        atomic_store_explicit(wrong, 1, memory_order_relaxed);
      }
      return;
    }
    count = atomic_load_explicit(&first_unpicked, memory_order_relaxed);
    k = scale_of(count);
  }
  const uint runs = runs_of(count).y;
  if (count == 0) {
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
      uint key = 0;
      bool present = index < count;
      if (present && picked) {
        const uint pick = own[index];
        present = pick != 0xFFFFFFFFu;
        key = uint(ulong(pick) - sizes.first);
      } else if (present) {
        key = begin + index;
      }
      float score = -INFINITY;
      if (present) {
        const device T* k_row = keys + (size_t(key) * sizes.key_heads + key_head) * DK;
        float dot = 0;
        for (int d = 0; d < DK; d++) {
          dot = fma(query[d], float(k_row[d]), dot);
        }
        score = sizes.scale * dot;
        if (stepped) {
          const float distance = float(long(place - sizes.first) - long(key));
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
        const uint at_key = simd_shuffle(key, ushort(i));
        const device T* v_row = values + (size_t(at_key) * sizes.key_heads + key_head) * DV;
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
    finish<T, DV, V>(level[0], sink, head, k, answer, lane);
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
    uint2 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int V = (DV + 31) / 32;
  const uint head = at.x, row = at.y;
  uint count = reads[3 * size_t(row) + 1], k = reads[3 * size_t(row) + 2];
  if (picked) {
    // The picks before the first `UNPICKED`, as `attend` found them.
    const device uint* own = picks + size_t(row) * sizes.width;
    uint first = sizes.width;
    for (ulong i = lane; i < sizes.width; i += 32) {
      if (own[i] == 0xFFFFFFFFu) {
        first = min(first, uint(i));
      }
    }
    count = simd_min(first);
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
  finish<T, DV, V>(load(0), sink, head, k, out + (size_t(row) * sizes.heads + head) * DV, lane);
}
