// Residuals of several streams.

// Products are added after they are rounded.
#pragma METAL fp contract(off)

// Every stream of a row starts as that row.
template <typename T>
[[kernel]] void spread(
    const device T* x [[buffer(0)]],
    device T* out [[buffer(1)]],
    const constant int& hidden [[buffer(2)]],
    uint3 at [[thread_position_in_grid]],
    uint3 size [[threads_per_grid]]) {
  const size_t stream = size_t(at.z) * size.y + at.y;
  out[stream * hidden + at.x] = x[size_t(at.z) * hidden + at.x];
}

// A row softmax of each row of a matrix, balanced by dividing columns, then rows and columns in turn.
template <int S, typename Values>
inline void balance(Values held, int rounds, float eps) {
  for (int i = 0; i < S; i++) {
    Values row = held + size_t(i) * S;
    float top = -INFINITY;
    for (int j = 0; j < S; j++) {
      top = fmax(top, row[j]);
    }
    float total = 0;
    for (int j = 0; j < S; j++) {
      row[j] = metal::precise::exp(row[j] - top);
      total = total + row[j];
    }
    for (int j = 0; j < S; j++) {
      row[j] = row[j] / total + eps;
    }
  }
  for (int round = 0; round == 0 || round < rounds; round++) {
    for (int i = 0; round > 0 && i < S; i++) {
      Values row = held + size_t(i) * S;
      float sum = 0;
      for (int j = 0; j < S; j++) {
        sum = sum + row[j];
      }
      sum = sum + eps;
      for (int j = 0; j < S; j++) {
        row[j] = row[j] / sum;
      }
    }
    for (int j = 0; j < S; j++) {
      float sum = 0;
      for (int i = 0; i < S; i++) {
        sum = sum + held[size_t(i) * S + j];
      }
      sum = sum + eps;
      for (int i = 0; i < S; i++) {
        held[size_t(i) * S + j] = held[size_t(i) * S + j] / sum;
      }
    }
  }
}

// Whether a row's mixes were projected from its raw streams, and are multiplied by its inverse RMS first.
constant bool weigh_raw_c [[function_constant(375)]];
constant bool weigh_raw = is_function_constant_defined(weigh_raw_c) && weigh_raw_c;

// What a row's mixes say: the weights that its streams are read with, those that a sublayer's output is written with, and the
// matrix that mixes the streams. A thread per row, which balances the matrix in its own memory, or, if that is too much, in place.
template <int S, bool in_place>
[[kernel]] void weigh(
    const device float* mixes [[buffer(0)]],
    const device float* base [[buffer(1)]],
    const device float* scale [[buffer(2)]],
    device float* pre [[buffer(3)]],
    device float* post [[buffer(4)]],
    device float* comb [[buffer(5)]],
    const constant int& rounds [[buffer(6)]],
    const constant float& eps [[buffer(7)]],
    const device float* inverses [[buffer(8), function_constant(weigh_raw)]],
    uint row [[thread_position_in_grid]]) {
  constexpr size_t MATRIX = size_t(S) * S;
  const float inverse = weigh_raw ? inverses[row] : 1;
  mixes += row * (2 * size_t(S) + MATRIX);
  pre += row * size_t(S);
  post += row * size_t(S);
  comb += row * MATRIX;
  auto mix = [&](size_t at, int part) {
    const float scaled = (weigh_raw ? mixes[at] * inverse : mixes[at]) * scale[part];
    return scaled + base[at];
  };
  for (int s = 0; s < S; s++) {
    pre[s] = sigmoid(mix(s, 0)) + eps;
    post[s] = 2 * sigmoid(mix(size_t(S) + s, 1));
  }
  float own[in_place ? 1 : MATRIX];
  for (size_t at = 0; at < MATRIX; at++) {
    const float value = mix(2 * size_t(S) + at, 2);
    if (in_place) {
      comb[at] = value;
    } else {
      own[at] = value;
    }
  }
  if (in_place) {
    balance<S>(comb, rounds, eps);
  } else {
    balance<S>(&own[0], rounds, eps);
    for (size_t at = 0; at < MATRIX; at++) {
      comb[at] = own[at];
    }
  }
}

// A sublayer's input before its norm: a row's streams, weighted and added.
template <typename T, int S>
[[kernel]] void collapse(
    const device T* streams [[buffer(0)]],
    const device float* pre [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int& hidden [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) {
  const device T* row = streams + at.y * (size_t(S) * hidden) + at.x;
  pre += at.y * size_t(S);
  float sum = pre[0] * float(row[0]);
  for (int s = 1; s < S; s++) {
    const float term = pre[s] * float(row[s * size_t(hidden)]);
    sum = sum + term;
  }
  out[at.y * size_t(hidden) + at.x] = static_cast<T>(sum);
}

// Whether the streams after a sublayer round once, `T(post · out + Σ comb · stream)`.
constant bool expand_once_c [[function_constant(376)]];
constant bool expand_once = is_function_constant_defined(expand_once_c) && expand_once_c;

// The streams after a sublayer: `T(T(T(post) · out) + T(Σ T(comb) · stream))`, or rounded once if `expand_once`.
template <typename T, int S>
[[kernel]] void expand(
    const device T* streams [[buffer(0)]],
    const device T* output [[buffer(1)]],
    const device float* post [[buffer(2)]],
    const device float* comb [[buffer(3)]],
    device T* next [[buffer(4)]],
    const constant int& hidden [[buffer(5)]],
    uint3 at [[thread_position_in_grid]]) {
  const size_t first = at.z * (size_t(S) * hidden) + at.x;
  comb += at.z * (size_t(S) * S) + at.y;
  if (expand_once) {
    float mixed = comb[0] * float(streams[first]);
    for (int from = 1; from < S; from++) {
      const float term = comb[from * size_t(S)] * float(streams[first + from * size_t(hidden)]);
      mixed = mixed + term;
    }
    const float own = post[at.z * size_t(S) + at.y] * float(output[at.z * size_t(hidden) + at.x]);
    next[first + at.y * size_t(hidden)] = static_cast<T>(own + mixed);
    return;
  }
  float mixed = float(static_cast<T>(comb[0])) * float(streams[first]);
  for (int from = 1; from < S; from++) {
    const float term = float(static_cast<T>(comb[from * size_t(S)])) * float(streams[first + from * size_t(hidden)]);
    mixed = mixed + term;
  }
  const T weight = static_cast<T>(post[at.z * size_t(S) + at.y]);
  const T own = static_cast<T>(float(weight) * float(output[at.z * size_t(hidden) + at.x]));
  next[first + at.y * size_t(hidden)] = static_cast<T>(float(own) + float(static_cast<T>(mixed)));
}

// The mean of a row's streams.
template <typename T, int S>
[[kernel]] void merge(
    const device T* streams [[buffer(0)]],
    device T* out [[buffer(1)]],
    const constant int& hidden [[buffer(2)]],
    uint2 at [[thread_position_in_grid]]) {
  const device T* row = streams + at.y * (size_t(S) * hidden) + at.x;
  float sum = float(row[0]);
  for (int s = 1; s < S; s++) {
    sum = sum + float(row[s * size_t(hidden)]);
  }
  out[at.y * size_t(hidden) + at.x] = static_cast<T>(sum * (1.0f / S));
}

// Gated streams. A product's terms are split over `G` SIMD groups of 32 lanes: lane `l` of group `g` adds inputs `8(32g + l) +
// 256Gj` through 8 more, in order, by `fma` in `f32`; each group's lanes are added by `lanes_sum`, and then the groups' sums in
// order. `down`, `inject` and a stream's sum of squares have `G = 8`, `up` `G = 1`.

constant bool gated_injects [[function_constant(310)]];
constant bool injects = is_function_constant_defined(gated_injects) && gated_injects;

// SIMD groups of a product of `down` or `inject`.
constant constexpr int DOWN = 8;


// One stream of a row, normed by a threadgroup of `DOWN` SIMD groups, `T(x · inverse RMS · w)`: its sum of squares is split as a
// product of `down` is. Every thread of the threadgroup calls it; `sums` holds a value per SIMD group.
template <typename T, typename Out>
inline void norm_stream(
    const device T* x, const device float* w, Out out, int hidden, float eps, uint g, uint lane, uint tid, threadgroup float* sums) {
  float squares = 0;
  for (int first = 8 * (32 * int(g) + int(lane)); first < hidden; first += 256 * DOWN) {
    for (int i = 0; i < min(8, hidden - first); i++) {
      const float value = float(x[first + i]);
      squares = fma(value, value, squares);
    }
  }
  squares = lanes_sum(squares);
  if (lane == 0) {
    sums[g] = squares;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = sums[0];
  for (int k = 1; k < DOWN; k++) {
    total = total + sums[k];
  }
  const float inverse = 1 / metal::precise::sqrt(total / float(hidden) + eps);
  for (int at = int(tid); at < hidden; at += 32 * DOWN) {
    out[at] = static_cast<T>(float(x[at]) * inverse * w[at]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Each row's streams, normed. A threadgroup of `DOWN` SIMD groups per stream and row.
template <typename T>
[[kernel]] void gated_norm(
    const device T* streams [[buffer(0)]],
    const device float* norm [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int& hidden [[buffer(3)]],
    const constant float& eps [[buffer(4)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint2 size [[threadgroups_per_grid]],
    uint g [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float sums[DOWN];
  const size_t first = (size_t(at.y) * size.x + at.x) * hidden;
  norm_stream<T>(streams + first, norm + size_t(at.x) * hidden, out + first, hidden, eps, g, lane, tid, sums);
}

// The low-rank values of the normed streams `n` and, if it injects, how much of the output each stream gets. A threadgroup of `DOWN`
// SIMD groups per output, for a tile of rows of at most `R`.
template <typename T, typename W, int R>
[[kernel]] void gated_low(
    const device T* n [[buffer(0)]],
    const device W* down [[buffer(1)]],
    device T* low [[buffer(2)]],
    const constant int& hidden [[buffer(3)]],
    const constant int& count [[buffer(4)]],
    const constant int& rank [[buffer(5)]],
    const constant int& rows [[buffer(6)]],
    const constant int& aligned [[buffer(7)]],
    const device W* inject [[buffer(8), function_constant(injects)]],
    device T* injected [[buffer(9), function_constant(injects)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint g [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[DOWN * R];
  // The host checks that the width, and every output, fit.
  const uint width = uint(count) * uint(hidden), output = at.x;
  const int first = int(at.y) * R, held = min(R, rows - first);
  const device W* weights = output < uint(rank) ? down + size_t(output) * width : inject + size_t(output - rank) * width;
  float sums[R];
  products<R>(weights, n + size_t(first) * width, size_t(width), held, width, g, DOWN, lane, aligned != 0, sums);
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
    for (int k = 1; k < DOWN; k++) {
      sum = sum + parts[k * R + r];
    }
    const float mean = float(static_cast<T>(float(static_cast<T>(sum)) / float(count)));
    const size_t row = size_t(first + r);
    if (output < uint(rank)) {
      low[row * rank + output] = static_cast<T>(mean * sigmoid(mean));
    } else {
      injected[row * count + output - rank] = static_cast<T>(2 * float(static_cast<T>(sigmoid(mean))));
    }
  }
}

// The streams' gated values `T(T(sigmoid(T(up · low))) · n)` of a channel, and their mean, added in stream order, `T(Σ / s)`. A
// threadgroup of a SIMD group per stream, for a channel and a tile of rows.
template <typename T, typename W, int R>
[[kernel]] void gated_up(
    const device T* n [[buffer(0)]],
    const device T* low [[buffer(1)]],
    const device W* up [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant int& hidden [[buffer(4)]],
    const constant int& count [[buffer(5)]],
    const constant int& rank [[buffer(6)]],
    const constant int& rows [[buffer(7)]],
    const constant int& aligned [[buffer(8)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint stream [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float gated[32 * R];
  const int width = count * hidden, channel = int(at.x);
  const int first = int(at.y) * R, held = min(R, rows - first);
  const size_t place = size_t(stream) * hidden + channel;
  float sums[R];
  products<R>(up + place * rank, low + size_t(first) * rank, size_t(rank), held, uint(rank), 0, 1, lane, aligned != 0, sums);
  if (lane == 0) {
    for (int r = 0; r < held; r++) {
      const float gate = float(static_cast<T>(sigmoid(float(static_cast<T>(sums[r])))));
      gated[stream * R + r] = float(static_cast<T>(gate * float(n[size_t(first + r) * width + place])));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (int(tid) < held) {
    float sum = gated[tid];
    for (int s = 1; s < count; s++) {
      sum = sum + gated[s * R + tid];
    }
    out[size_t(first + int(tid)) * hidden + channel] = static_cast<T>(sum / float(count));
  }
}

// The streams after a sublayer: each stream plus the output times its weight, `T(x + T(y · w))`.
template <typename T>
[[kernel]] void gated_inject(
    const device T* streams [[buffer(0)]],
    const device T* output [[buffer(1)]],
    const device T* weights [[buffer(2)]],
    device T* next [[buffer(3)]],
    const constant int& hidden [[buffer(4)]],
    uint3 at [[thread_position_in_grid]],
    uint3 size [[threads_per_grid]]) {
  const size_t place = (size_t(at.z) * size.y + at.y) * hidden + at.x;
  const float weight = float(weights[size_t(at.z) * size.y + at.y]);
  const float own = float(static_cast<T>(float(output[size_t(at.z) * hidden + at.x]) * weight));
  next[place] = static_cast<T>(float(streams[place]) + own);
}
