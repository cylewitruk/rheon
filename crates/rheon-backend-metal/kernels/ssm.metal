// Delta attention.

// Products are added after they are rounded, except where `fma` says otherwise.
#pragma METAL fp contract(off)

// The squares of `x`, added as MLX adds a row: blocks of 128 values, 4 per lane, then what is left, then over the lanes.
template <int D>
inline float square_sum(const threadgroup float* x, uint lane) {
  float sum = 0;
  for (int block = 0; block < (D + 127) / 128; block++) {
    for (int i = 0; i < 4; i++) {
      const int at = 128 * block + 4 * int(lane) + i;
      if (at < D) {
        sum = x[at] * x[at] + sum;
      }
    }
  }
  return simd_sum(sum);
}

// A threadgroup of 32 SIMD groups per head runs a sequence's rows in order. A lane has `KEYS` of the state's columns, and a SIMD
// group every 32nd of its rows; either may have fewer. Elements of a head are shared out over all threads. `U` is what unit vectors
// are rounded to.
template <typename T, typename U, int D>
[[kernel, max_total_threads_per_threadgroup(1024)]] void delta(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device T* v [[buffer(2)]],
    const device T* decays [[buffer(3)]],
    const device T* gates [[buffer(4)]],
    const device T* strengths [[buffer(5)]],
    const device T* window [[buffer(6)]],
    const device float* conv [[buffer(7)]],
    const device float* scale [[buffer(8)]],
    const device float* bias [[buffer(9)]],
    const device float* norm [[buffer(10)]],
    const device float* state [[buffer(11)]],
    device T* out [[buffer(12)]],
    device float* next_state [[buffer(13)]],
    const constant int& heads [[buffer(14)]],
    const constant int& rows [[buffer(15)]],
    const constant int& taps [[buffer(16)]],
    const constant float& bound [[buffer(17)]],
    const constant float& eps [[buffer(18)]],
    const constant float& query_scale [[buffer(19)]],
    const constant int& every_row [[buffer(20)]],
    uint head [[threadgroup_position_in_grid]],
    uint thread_id [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]) {
  constexpr int THREADS = 32 * 32;
  constexpr int KEYS = (D + 31) / 32;
  constexpr int VALUES = (D + 31) / 32;

  threadgroup float part[3][D];
  threadgroup float decay[D];
  threadgroup float y[D];
  threadgroup float shared[3];

  const size_t width = size_t(heads) * D;
  const size_t first = size_t(head) * D;
  const int key = KEYS * int(lane);

  float held[VALUES][KEYS];
  for (int j = 0; j < VALUES; j++) {
    for (int i = 0; i < KEYS; i++) {
      const int row = int(group) + 32 * j, column = key + i;
      held[j][i] = row < D && column < D ? state[(first + row) * D + column] : 0;
    }
  }

  for (int r = 0; r < rows; r++) {
    // The convolution over the window and the row.
    for (int at = int(thread_id); at < 3 * D; at += THREADS) {
      const int which = at / D, d = at % D;
      const device T* rows_of = which == 0 ? q : which == 1 ? k : v;
      const size_t channel = which * width + first + d;
      float sum = 0;
      for (int tap = 0; tap < taps; tap++) {
        const int e = r + tap;
        const float value = e < taps - 1 ? float(window[e * (3 * width) + channel])
                                         : float(rows_of[(e - (taps - 1)) * width + first + d]);
        const float term = value * conv[tap * (3 * width) + channel];
        sum = tap == 0 ? term : sum + term;
      }
      part[which][d] = float(static_cast<T>(sum * sigmoid(sum)));
    }
    for (int d = int(thread_id); d < D; d += THREADS) {
      const float sum = float(decays[r * width + first + d]) + bias[first + d];
      decay[d] = metal::precise::exp(bound * sigmoid(scale[head] * sum));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Lengths.
    if (group == 0) {
      const float query = square_sum<D>(part[0], lane), keys = square_sum<D>(part[1], lane);
      if (lane == 0) {
        shared[0] = metal::precise::rsqrt(query + 1e-6f);
        shared[1] = metal::precise::rsqrt(keys + 1e-6f);
        shared[2] = float(static_cast<T>(sigmoid(float(strengths[r * size_t(heads) + head]))));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int d = int(thread_id); d < D; d += THREADS) {
      part[0][d] = float(static_cast<U>((part[0][d] * shared[0]) * query_scale));
      part[1][d] = float(static_cast<U>(part[1][d] * shared[1]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The recurrence.
    for (int j = 0; j < VALUES; j++) {
      const int row = int(group) + 32 * j;
      float stored = 0;
      for (int i = 0; i < KEYS; i++) {
        if (key + i < D) {
          held[j][i] = held[j][i] * decay[key + i];
          stored = fma(held[j][i], part[1][key + i], stored);
        }
      }
      stored = simd_sum(stored);
      const float error = row < D ? (part[2][row] - stored) * shared[2] : 0;
      float sum = 0;
      for (int i = 0; i < KEYS; i++) {
        if (key + i < D) {
          held[j][i] = fma(part[1][key + i], error, held[j][i]);
          sum = fma(held[j][i], part[0][key + i], sum);
        }
      }
      sum = simd_sum(sum);
      if (lane == 0 && row < D) {
        y[row] = float(static_cast<T>(sum));
      }
    }
    if (every_row) {
      // The state after this row, in its own slot.
      device float* after = next_state + size_t(r) * heads * D * D;
      for (int j = 0; j < VALUES; j++) {
        for (int i = 0; i < KEYS; i++) {
          const int row = int(group) + 32 * j, column = key + i;
          if (row < D && column < D) {
            after[(first + row) * D + column] = held[j][i];
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The gated norm.
    if (group == 0) {
      const float sum = square_sum<D>(y, lane);
      if (lane == 0) {
        shared[0] = metal::precise::rsqrt(sum / D + eps);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int d = int(thread_id); d < D; d += THREADS) {
      const float value = norm[d] * (y[d] * shared[0]);
      const float gate = sigmoid(float(gates[r * width + first + d]));
      out[r * width + first + d] = static_cast<T>(value * gate);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (every_row) {
    return;
  }
  for (int j = 0; j < VALUES; j++) {
    for (int i = 0; i < KEYS; i++) {
      const int row = int(group) + 32 * j, column = key + i;
      if (row < D && column < D) {
        next_state[(first + row) * D + column] = held[j][i];
      }
    }
  }
}

// The last `taps - 1` rows of the window and of `rows` rows after it. With `every_row`, slot `at.z` gets those after row `at.z`.
template <typename T>
[[kernel]] void advance(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device T* v [[buffer(2)]],
    const device T* window [[buffer(3)]],
    device T* next_window [[buffer(4)]],
    const constant int& width [[buffer(5)]],
    const constant int& rows [[buffer(6)]],
    const constant int& taps [[buffer(7)]],
    const constant int& every_row [[buffer(8)]],
    uint3 at [[thread_position_in_grid]]) {
  const int count = every_row ? int(at.z) + 1 : rows;
  const int row = count + int(at.y) - (taps - 1);
  const uint which = at.x / uint(width), c = at.x % uint(width);
  const device T* rows_of = which == 0 ? q : which == 1 ? k : v;
  const size_t slot = size_t(at.z) * (taps - 1) * 3 * size_t(width);
  next_window[slot + at.y * (3 * size_t(width)) + at.x] =
      row < 0 ? window[size_t(count + int(at.y)) * 3 * size_t(width) + at.x] : rows_of[size_t(row) * width + c];
}
