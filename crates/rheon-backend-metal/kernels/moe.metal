// Routes, and the rows of experts.

// A product that is added is rounded first.
#pragma METAL fp contract(off)

// A threadgroup of one SIMD group per row. Each pick is the best candidate after the one before. Lane `l` looks at experts `l`,
// `l + 32`, and so on. `N` isn't 1 if weights are divided by their sum.
template <int N>
[[kernel]] void route(
    const device float* logits [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    device uint* out [[buffer(2)]],
    const constant int& experts [[buffer(3)]],
    const constant int& top [[buffer(4)]],
    const constant float& scale [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  logits += size_t(row) * experts;
  device uint* ids = out + size_t(row) * 2 * top;
  device float* weights = (device float*)(ids + top);

  const uint none = UINT_MAX;
  float last = 0;
  uint last_id = none;
  float total = 0;
  for (int k = 0; k < top; k++) {
    float value = 0;
    uint id = none;
    for (uint other = lane; other < uint(experts); other += 32) {
      const float score = sigmoid(logits[other]) + bias[other];
      const bool after = last_id == none || before(last, last_id, score, other);
      if (after && (id == none || before(score, other, value, id))) {
        value = score;
        id = other;
      }
    }
    for (ushort apart = 1; apart < 32; apart *= 2) {
      const float value_there = simd_shuffle_xor(value, apart);
      const uint id_there = simd_shuffle_xor(id, apart);
      if (id_there != none && (id == none || before(value_there, id_there, value, id))) {
        value = value_there;
        id = id_there;
      }
    }
    last = value;
    last_id = id;
    const float score = sigmoid(logits[id]);
    total = k == 0 ? score : total + score;
    if (lane == 0) {
      ids[k] = id;
      weights[k] = score;
    }
  }
  if (lane == 0) {
    for (int k = 0; k < top; k++) {
      const float weight = N == 1 ? weights[k] : weights[k] / (total + 1e-20f);
      weights[k] = weight * scale;
    }
  }
}

// A softmax over a row's logits, in `float`, its best `top` scores (NaN last, the lower of equals first), and their weights: divided by
// their sum (from the first, in pick order) plus `epsilon` if `normalize`, times `scale`, rounded to `To`. A threadgroup of one SIMD
// group per row; lane `l` looks at experts `l`, `l + 32`, and so on.
constant bool route_scores_only [[function_constant(379)]];

template <typename T, typename To>
[[kernel]] void route_softmax(
    const device T* logits [[buffer(0)]],
    device uint* out [[buffer(1)]],
    const constant int& experts [[buffer(2)]],
    const constant int& top [[buffer(3)]],
    const constant int& normalize [[buffer(4)]],
    const constant float& epsilon [[buffer(5)]],
    const constant float& scale [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  logits += size_t(row) * experts;

  // The largest logit, NaN ignored, as the host's fold does; then the sum of each one's exp.
  float most = -INFINITY;
  for (uint e = lane; e < uint(experts); e += 32) {
    most = fmax(most, float(logits[e]));
  }
  most = simd_max(most);
  float sum = 0;
  for (uint e = lane; e < uint(experts); e += 32) {
    sum += metal::precise::exp(float(logits[e]) - most);
  }
  sum = lanes_sum(sum);
  if (route_scores_only) {
    device float* scores = (device float*)out + size_t(row) * experts;
    for (uint e = lane; e < uint(experts); e += 32) {
      scores[e] = metal::precise::divide(metal::precise::exp(float(logits[e]) - most), sum);
    }
    return;
  }


  device uint* ids = out + size_t(row) * 2 * top;
  device float* weights = (device float*)(ids + top);

  const uint none = UINT_MAX;
  float last = 0;
  uint last_id = none;
  for (int k = 0; k < top; k++) {
    float value = 0;
    uint id = none;
    for (uint other = lane; other < uint(experts); other += 32) {
      const float score = metal::precise::divide(metal::precise::exp(float(logits[other]) - most), sum);
      const bool after = last_id == none || before(last, last_id, score, other);
      if (after && (id == none || before(score, other, value, id))) {
        value = score;
        id = other;
      }
    }
    for (ushort apart = 1; apart < 32; apart *= 2) {
      const float value_there = simd_shuffle_xor(value, apart);
      const uint id_there = simd_shuffle_xor(id, apart);
      if (id_there != none && (id == none || before(value_there, id_there, value, id))) {
        value = value_there;
        id = id_there;
      }
    }
    last = value;
    last_id = id;
    if (lane == 0) {
      ids[k] = id;
      weights[k] = value;
    }
  }
  if (lane == 0) {
    float total = weights[0];
    for (int k = 1; k < top; k++) {
      total = total + weights[k];
    }
    total = total + epsilon;
    for (int k = 0; k < top; k++) {
      const float weight = normalize ? metal::precise::divide(weights[k], total) : weights[k];
      weights[k] = float(To(weight * scale));
    }
  }
}

// Adds a pick: the product and the sum are rounded.
template <typename T>
inline T add_pick(T sum, float weight, float value) {
  return static_cast<T>(float(sum) + float(static_cast<T>(weight * value)));
}

// Whether a combine adds its outputs as they are, in `f32` from `+0`, rounded once; and whether it then adds a shared row.
constant bool combine_added_c [[function_constant(370)]];
constant bool combine_added = is_function_constant_defined(combine_added_c) && combine_added_c;
constant bool combine_shared_c [[function_constant(371)]];
constant bool combine_shared = is_function_constant_defined(combine_shared_c) && combine_shared_c;

// A row's sum of its picks: each weighted output and each sum rounded to `T`; or, if `combine_added`, the outputs as they are added
// in `f32` from `+0`, then the shared row's value if `combine_shared`, rounded once.
template <typename T>
struct Combined {
  T rounded = T(0);
  float wide = 0.0f;

  void add(float weight, float value) {
    if (combine_added) {
      wide = wide + value;
    } else {
      rounded = add_pick(rounded, weight, value);
    }
  }

  T done(const device T* shared, size_t at) const {
    if (!combine_added) {
      return rounded;
    }
    return static_cast<T>(combine_shared ? wide + float(shared[at]) : wide);
  }
};

// Adds each row's picks, in order, as `Combined` does. Row `r` has picks `starts[r]` to `starts[r + 1]`; `shared`, if read, a row
// for each row.
template <typename T>
[[kernel]] void combine(
    const device T* outputs [[buffer(0)]],
    const device uint* sources [[buffer(1)]],
    const device float* weights [[buffer(2)]],
    const device uint* starts [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int& width [[buffer(5)]],
    const device T* shared [[buffer(10), function_constant(combine_shared)]],
    uint2 at [[thread_position_in_grid]]) {
  Combined<T> sum;
  for (uint pick = starts[at.y]; pick < starts[at.y + 1]; pick++) {
    const float value = outputs[size_t(sources[pick]) * width + at.x];
    sum.add(weights[pick], value);
  }
  const size_t to = size_t(at.y) * width + at.x;
  out[to] = sum.done(shared, to);
}

// The same for outputs in two places: from `split` on, sources are of `rest`.
template <typename T>
[[kernel]] void combine_both(
    const device T* outputs [[buffer(0)]],
    const device uint* sources [[buffer(1)]],
    const device float* weights [[buffer(2)]],
    const device uint* starts [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int& width [[buffer(5)]],
    const device T* rest [[buffer(6)]],
    const constant int& split [[buffer(7)]],
    const device T* shared [[buffer(10), function_constant(combine_shared)]],
    uint2 at [[thread_position_in_grid]]) {
  Combined<T> sum;
  for (uint pick = starts[at.y]; pick < starts[at.y + 1]; pick++) {
    const uint source = sources[pick];
    const bool early = source < uint(split);
    const device T* from = early ? outputs : rest;
    const size_t row = early ? source : source - uint(split);
    sum.add(weights[pick], float(from[row * width + at.x]));
  }
  const size_t to = size_t(at.y) * width + at.x;
  out[to] = sum.done(shared, to);
}

// The same, with `rest` read from the value whose index the first word of `place` holds when it runs. Values of `rest` past `limit`
// read as zero.
template <typename T>
[[kernel]] void combine_placed(
    const device T* outputs [[buffer(0)]],
    const device uint* sources [[buffer(1)]],
    const device float* weights [[buffer(2)]],
    const device uint* starts [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int& width [[buffer(5)]],
    const device T* rest [[buffer(6)]],
    const constant int& split [[buffer(7)]],
    const device uint* place [[buffer(8)]],
    const constant int& limit [[buffer(9)]],
    const device T* shared [[buffer(10), function_constant(combine_shared)]],
    uint2 at [[thread_position_in_grid]]) {
  const ulong start = place[0];
  Combined<T> sum;
  for (uint pick = starts[at.y]; pick < starts[at.y + 1]; pick++) {
    const uint source = sources[pick];
    float value;
    if (source < uint(split)) {
      value = float(outputs[size_t(source) * width + at.x]);
    } else {
      const ulong index = start + ulong(source - uint(split)) * ulong(width) + at.x;
      value = index < ulong(limit) ? float(rest[index]) : 0.0f;
    }
    sum.add(weights[pick], value);
  }
  const size_t to = size_t(at.y) * width + at.x;
  out[to] = sum.done(shared, to);
}

// Says if a pick isn't an expert. A pick has `words` words: its id, and its weight.
template <int words>
[[kernel]] void check_route(
    const device uint* route [[buffer(0)]],
    const constant int& top [[buffer(1)]],
    const constant int& experts [[buffer(2)]],
    device atomic_uint* wrong [[buffer(3)]],
    uint row [[thread_position_in_grid]]) {
  const device uint* ids = route + size_t(row) * words * top;
  for (int k = 0; k < top; k++) {
    if (ids[k] >= uint(experts)) {
      atomic_store_explicit(wrong, 1, memory_order_relaxed);
    }
  }
}

// What `combine` needs for a route whose picks' outputs follow each other: by id, and equal ones as they are, or as they are. Says if one
// isn't in `places`, `stride` words for each expert, the first of which is zero if it isn't there.
template <bool by_id, int stride>
[[kernel]] void order_route(
    const device uint* route [[buffer(0)]],
    const device ulong* places [[buffer(1)]],
    device uint* sources [[buffer(2)]],
    device float* weights [[buffer(3)]],
    device uint* starts [[buffer(4)]],
    const constant int& top [[buffer(5)]],
    const constant int& experts [[buffer(6)]],
    device atomic_uint* missing [[buffer(7)]],
    uint row [[thread_position_in_grid]]) {
  const device uint* ids = route + size_t(row) * 2 * top;
  const device float* from = (const device float*)(ids + top);
  const uint first = row * uint(top);
  if (row == 0) {
    starts[0] = 0;
  }
  starts[row + 1] = first + uint(top);
  int last = -1;
  for (int k = 0; k < top; k++) {
    if (ids[k] >= uint(experts) || places[size_t(ids[k]) * stride] == 0) {
      atomic_store_explicit(missing, 1, memory_order_relaxed);
    }
    int next = k;
    if (by_id) {
      next = -1;
      for (int other = 0; other < top; other++) {
        const bool after = last < 0 || ids[other] > ids[last] || (ids[other] == ids[last] && other > last);
        if (after && (next < 0 || ids[other] < ids[next])) {
          next = other;
        }
      }
      last = next;
    }
    sources[first + k] = first + uint(next);
    weights[first + k] = from[next];
  }
}
