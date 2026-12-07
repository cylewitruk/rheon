// Picks chosen with the host chooser's arithmetic, as `rheon_sample::choose` makes them.

// A product that is added is rounded first, as on the host.
#pragma METAL fp contract(off)

// `rheon_sample`'s portable `exp`, line for line.
inline float portable_exp(float x) {
  const float LOG2E = 1.44269504088896340736f;
  const float LN2_HI = 0.6933594f;
  const float LN2_LO = -2.1219444e-4f;
  if (isnan(x)) {
    return x;
  }
  if (x > 88.72284f) {
    return INFINITY;
  }
  if (x < -103.97208f) {
    return 0.0f;
  }
  const float k = metal::round(x * LOG2E);
  const float r = (x - k * LN2_HI) - k * LN2_LO;
  const float r2 = r * r;
  const float p =
      ((((1.9875691e-4f * r + 1.3981999e-3f) * r + 8.333452e-3f) * r + 4.1665796e-2f) * r + 1.6666665e-1f) * r + 0.5f;
  const float y = p * r2 + r + 1.0f;
  const int ki = int(k);
  const int half_k = ki / 2;
  return y * as_type<float>(uint(half_k + 127) << 23) * as_type<float>(uint(ki - half_k + 127) << 23);
}

// Philox 4×32 with 10 rounds, as `rand_philox::philox4x32_10`.
inline uint4 philox(uint4 ctr, uint2 key) {
  const uint M0 = 0xD2511F53u;
  const uint M1 = 0xCD9E8D57u;
  for (int round = 0; round < 10; round++) {
    if (round > 0) {
      key.x += 0x9E3779B9u;
      key.y += 0xBB67AE85u;
    }
    const uint hi0 = metal::mulhi(M0, ctr.x);
    const uint lo0 = M0 * ctr.x;
    const uint hi1 = metal::mulhi(M1, ctr.z);
    const uint lo1 = M1 * ctr.z;
    ctr = uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
  }
  return ctr;
}

// The draw in [0, 1) for `position` and `choice`: lane 0's top 24 bits.
inline float draw(ulong seed, ulong position, uint choice) {
  const uint4 out = philox(uint4(uint(position), uint(position >> 32), choice, 0u), uint2(uint(seed), uint(seed >> 32)));
  return float(out.x >> 8) * (1.0f / 16777216.0f);
}

// A choice's settings, as the host packs them.
struct ChoiceSettings {
  uint width;
  uint rows;
  uint counted;
  uint sampled;
  uint top_k;
  float frequency;
  float presence;
  float temperature;
  float top_p;
  float min_p;
  uint choice;
  uint seed_low;
  uint seed_high;
  uint position_low;
  uint position_high;
};

// A score's bits in `f32`, read without arithmetic, so that nothing is flushed.
template <typename T>
inline uint score_bits(const device T* row, uint i);

template <>
inline uint score_bits<float>(const device float* row, uint i) {
  return ((const device uint*)row)[i];
}

template <>
inline uint score_bits<bfloat16_t>(const device bfloat16_t* row, uint i) {
  return uint(((const device ushort*)row)[i]) << 16;
}

// Whether `x` may round otherwise here than on the host, where subnormals are flushed: nonzero and below 2^-100 (as an operand of
// a subtraction) or below `floor`.
inline bool below(float x, uint floor_bits) {
  return x != 0.0f && metal::abs(x) < as_type<float>(floor_bits);
}

constant uint TWO_TO_MINUS_100 = 0x0D800000u;
constant uint TWO_TO_MINUS_125 = 0x01000000u;
constant uint NO_ID = 0xFFFFFFFFu;

// The order of tempered scores: higher first, then the lower id. Finite scores only; -0 is +0.
inline ulong key_of(float value, uint id) {
  const uint bits = as_type<uint>(value == 0.0f ? 0.0f : value);
  const uint ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
  return (ulong(ordered) << 32) | ulong(NO_ID - id);
}

inline float value_of(ulong key) {
  const uint ordered = uint(key >> 32);
  return as_type<float>((ordered & 0x80000000u) ? (ordered & 0x7FFFFFFFu) : ~ordered);
}

inline uint id_of(ulong key) {
  return NO_ID - uint(key & 0xFFFFFFFFu);
}

// The choice of the last row of `scores`, as `rheon_sample::choose_counted` makes it with no limit and no log probabilities,
// written as its pick and a status: 0 a pick, 1 a score that isn't a number, 2 nothing left, 3 the host chooses. `tempered` is
// scratch of `width` floats. One threadgroup, of whole SIMD groups, at least 256 threads.
template <typename T>
[[kernel]] void choose(
    const device T* scores [[buffer(0)]],
    const device uint2* counts [[buffer(1)]],
    device float* tempered [[buffer(2)]],
    device uint* out [[buffer(3)]],
    constant ChoiceSettings& s [[buffer(4)]],
    uint at [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]) {
  // Each phase's own flags, read only after the barrier that ends it, so that no thread reads what a later phase writes.
  threadgroup atomic_uint raw_flags;
  threadgroup atomic_uint penalty_flags;
  threadgroup atomic_uint temper_flags;
  threadgroup atomic_uint infinite;
  threadgroup atomic_uint finite;
  threadgroup atomic_uint selected;
  threadgroup atomic_uint histograms[8][256];
  threadgroup float best_values[32];
  threadgroup uint best_ids[32];
  threadgroup uint walk[3];
  threadgroup ulong picked[1024];
  threadgroup float weights[1024];

  const uint width = s.width;
  const device T* row = scores + size_t(s.rows - 1) * width;
  const uint NAN_SEEN = 1u, ON_HOST = 2u;
  if (at == 0) {
    atomic_store_explicit(&raw_flags, 0, memory_order_relaxed);
    atomic_store_explicit(&penalty_flags, 0, memory_order_relaxed);
    atomic_store_explicit(&temper_flags, 0, memory_order_relaxed);
    atomic_store_explicit(&infinite, NO_ID, memory_order_relaxed);
    atomic_store_explicit(&finite, 0, memory_order_relaxed);
    atomic_store_explicit(&selected, 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 1. The raw row, from its bits: a NaN fails it, the lowest +inf is the pick, and a subnormal is the host's.
  for (ulong i = at; i < width; i += threads) {
    const uint bits = score_bits<T>(row, i);
    const uint exponent = bits & 0x7F800000u, mantissa = bits & 0x007FFFFFu;
    if (exponent == 0x7F800000u && mantissa != 0) {
      atomic_fetch_or_explicit(&raw_flags, NAN_SEEN, memory_order_relaxed);
    } else if (exponent == 0 && mantissa != 0) {
      atomic_fetch_or_explicit(&raw_flags, ON_HOST, memory_order_relaxed);
    } else if (bits == 0x7F800000u) {
      atomic_fetch_min_explicit(&infinite, uint(i), memory_order_relaxed);
    }
    tempered[i] = as_type<float>(bits);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  const uint raw = atomic_load_explicit(&raw_flags, memory_order_relaxed);
  const uint first_infinite = atomic_load_explicit(&infinite, memory_order_relaxed);
  if ((raw & NAN_SEEN) != 0 || first_infinite != NO_ID || (raw & ON_HOST) != 0) {
    if (at == 0) {
      const bool nan = (raw & NAN_SEEN) != 0;
      out[0] = (!nan && first_infinite != NO_ID) ? first_infinite : 0;
      out[1] = nan ? 1 : (first_infinite != NO_ID ? 0 : 3);
    }
    return;
  }

  // 2. Penalties at the counted ids: a rounded product, then two subtractions. NaN drops out, as -inf does.
  for (ulong j = at; j < s.counted; j += threads) {
    const uint id = counts[j].x, count = counts[j].y;
    // A count of 0 penalizes nothing, as on the host.
    if (id >= width || count == 0) {
      continue;
    }
    const float score = tempered[id];
    const float product = s.frequency * float(count);
    const float less = score - product;
    if (count > (1u << 24) || below(score, TWO_TO_MINUS_100) || below(product, TWO_TO_MINUS_100) ||
        below(less, TWO_TO_MINUS_100) || below(s.presence, TWO_TO_MINUS_100)) {
      atomic_fetch_or_explicit(&penalty_flags, ON_HOST, memory_order_relaxed);
    }
    const float penalized = less - s.presence;
    tempered[id] = metal::isnan(penalized) ? -INFINITY : penalized;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (atomic_load_explicit(&penalty_flags, memory_order_relaxed) != 0) {
    if (at == 0) {
      out[0] = 0;
      out[1] = 3;
    }
    return;
  }

  // The highest remaining score (+inf included), the lower id of a tie.
  float value = -INFINITY;
  uint id = NO_ID;
  for (ulong i = at; i < width; i += threads) {
    const float v = tempered[i];
    if (v != -INFINITY && (v > value || id == NO_ID)) {
      value = v;
      id = uint(i);
    }
  }
  for (ushort step = 16; step > 0; step /= 2) {
    const float other = simd_shuffle_down(value, step);
    const uint other_id = simd_shuffle_down(id, step);
    if (other_id != NO_ID && (id == NO_ID || other > value || (other == value && other_id < id))) {
      value = other;
      id = other_id;
    }
  }
  if (lane == 0) {
    best_values[group] = value;
    best_ids[group] = id;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  value = -INFINITY;
  id = NO_ID;
  const uint groups = (threads + 31) / 32;
  for (uint g = 0; g < groups; g++) {
    const float other = best_values[g];
    const uint other_id = best_ids[g];
    if (other_id != NO_ID && (id == NO_ID || other > value || (other == value && other_id < id))) {
      value = other;
      id = other_id;
    }
  }
  // A penalized greedy pick is that, and nothing left fails it.
  if (s.sampled == 0 || id == NO_ID || value == INFINITY) {
    if (at == 0) {
      const bool picked_one = s.sampled == 0 && id != NO_ID;
      out[0] = picked_one ? id : 0;
      out[1] = picked_one ? 0 : 2;
    }
    return;
  }
  const float largest = value;

  // 3. The largest subtracted, then divided by the temperature; what isn't finite is excluded.
  uint kept_here = 0;
  bool on_host = below(largest, TWO_TO_MINUS_100);
  for (ulong i = at; i < width; i += threads) {
    const float v = tempered[i];
    if (v == -INFINITY) {
      continue;
    }
    const float difference = v - largest;
    const float quotient = metal::precise::divide(difference, s.temperature);
    on_host = on_host || below(v, TWO_TO_MINUS_100);
    if (!metal::isfinite(quotient)) {
      tempered[i] = -INFINITY;
      continue;
    }
    on_host = on_host || (difference != 0.0f && metal::abs(quotient) < as_type<float>(TWO_TO_MINUS_125));
    tempered[i] = quotient;
    kept_here++;
  }
  if (on_host) {
    atomic_fetch_or_explicit(&temper_flags, ON_HOST, memory_order_relaxed);
  }
  atomic_fetch_add_explicit(&finite, kept_here, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  const uint finite_count = atomic_load_explicit(&finite, memory_order_relaxed);
  if (atomic_load_explicit(&temper_flags, memory_order_relaxed) != 0 || finite_count == 0) {
    if (at == 0) {
      out[0] = 0;
      out[1] = finite_count == 0 ? 2 : 3;
    }
    return;
  }

  // 4. Top-k: the k highest keys, by a radix select from the top byte, then sorted.
  const uint k = metal::min(s.top_k, finite_count);
  ulong prefix = 0, mask = 0;
  uint need = k;
  for (int shift = 56; shift >= 0; shift -= 8) {
    for (uint b = at; b < 8 * 256; b += threads) {
      atomic_store_explicit(&histograms[b / 256][b % 256], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ulong i = at; i < width; i += threads) {
      const float v = tempered[i];
      if (v == -INFINITY) {
        continue;
      }
      const ulong key = key_of(v, uint(i));
      if ((key & mask) == prefix) {
        atomic_fetch_add_explicit(&histograms[group % 8][uint(key >> shift) & 0xFFu], 1, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (at < 256) {
      uint sum = 0;
      for (uint c = 0; c < 8; c++) {
        sum += atomic_load_explicit(&histograms[c][at], memory_order_relaxed);
      }
      atomic_store_explicit(&histograms[0][at], sum, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (at == 0) {
      uint above = 0;
      int bin = 255;
      for (; bin > 0; bin--) {
        const uint here = atomic_load_explicit(&histograms[0][bin], memory_order_relaxed);
        if (above + here >= need) {
          break;
        }
        above += here;
      }
      walk[0] = uint(bin);
      walk[1] = above;
      walk[2] = atomic_load_explicit(&histograms[0][bin], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= ulong(walk[0]) << shift;
    mask |= ulong(0xFFu) << shift;
    need -= walk[1];
    // Every key of this bin is needed: the lowest key with the prefix is the threshold.
    if (walk[2] == need) {
      break;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const ulong threshold = prefix;
  for (ulong i = at; i < width; i += threads) {
    const float v = tempered[i];
    if (v == -INFINITY) {
      continue;
    }
    const ulong key = key_of(v, uint(i));
    if (key >= threshold) {
      picked[atomic_fetch_add_explicit(&selected, 1, memory_order_relaxed)] = key;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint n = 1;
  while (n < k) {
    n *= 2;
  }
  for (uint i = k + at; i < n; i += threads) {
    picked[i] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // A bitonic sort, highest key first.
  for (uint size = 2; size <= n; size *= 2) {
    for (uint stride = size / 2; stride > 0; stride /= 2) {
      for (uint i = at; i < n; i += threads) {
        const uint other = i ^ stride;
        if (other > i) {
          const bool descending = (i & size) == 0;
          const ulong a = picked[i], b = picked[other];
          if (descending ? (a < b) : (a > b)) {
            picked[i] = b;
            picked[other] = a;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (at != 0) {
    return;
  }

  // 5 to 7, in order on one thread: softmax by the portable exp, top-p, min-p, and the draw.
  const float first = value_of(picked[0]);
  float sum = 0.0f;
  for (uint i = 0; i < k; i++) {
    weights[i] = portable_exp(value_of(picked[i]) - first);
    sum += weights[i];
  }
  uint kept = 0;
  float running = 0.0f;
  for (uint i = 0; i < k; i++) {
    kept++;
    running += metal::precise::divide(weights[i], sum);
    if (running >= s.top_p) {
      break;
    }
  }
  const float floor = s.min_p * metal::precise::divide(weights[0], sum);
  if (s.min_p != 0.0f && metal::abs(floor) < as_type<float>(TWO_TO_MINUS_125)) {
    out[0] = 0;
    out[1] = 3;
    return;
  }
  float total = 0.0f;
  for (uint i = 0; i < kept; i++) {
    const float p = metal::precise::divide(weights[i], sum);
    if (p >= floor) {
      total += p;
    }
  }
  const ulong seed = (ulong(s.seed_high) << 32) | s.seed_low;
  const ulong position = (ulong(s.position_high) << 32) | s.position_low;
  const float target = draw(seed, position, s.choice) * total;
  running = 0.0f;
  uint last = NO_ID;
  for (uint i = 0; i < kept; i++) {
    const float p = metal::precise::divide(weights[i], sum);
    if (p < floor) {
      continue;
    }
    last = id_of(picked[i]);
    running += p;
    if (running > target) {
      out[0] = last;
      out[1] = 0;
      return;
    }
  }
  out[0] = last == NO_ID ? 0 : last;
  out[1] = last == NO_ID ? 2 : 0;
}

// The portable `exp` of each of `x`, on its own: for tests.
template <typename T>
[[kernel]] void exp_each(const device T* x [[buffer(0)]], device T* out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  out[i] = portable_exp(x[i]);
}

// Each pair's quotient, as a choice divides: for tests.
template <typename T>
[[kernel]] void divide_each(const device T* x [[buffer(0)]], device T* out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  out[i] = metal::precise::divide(x[2 * i], x[2 * i + 1]);
}
