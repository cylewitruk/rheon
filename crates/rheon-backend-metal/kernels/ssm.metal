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

// The last `reach` rows of a window and of the step's `count` rows after it, `width` wide: row `at.y` of slot `at.z`, which holds
// those after row `at.z` with `every_row`, else after the last.
template <typename T>
[[kernel]] void kept_rows(
    const device T* window [[buffer(0)]],
    const device T* rows [[buffer(1)]],
    device T* next [[buffer(2)]],
    const constant uint& width [[buffer(3)]],
    const constant uint& reach [[buffer(4)]],
    const constant uint& count [[buffer(5)]],
    const constant int& every_row [[buffer(6)]],
    uint3 at [[thread_position_in_grid]]) {
  // Places among the window's rows and the step's, which follow them.
  const uint after = every_row ? at.z + 1 : count;
  const uint place = after + at.y;
  const size_t slot = size_t(at.z) * reach * width;
  next[slot + size_t(at.y) * width + at.x] =
      place < reach ? window[size_t(place) * width + at.x] : rows[size_t(place - reach) * width + at.x];
}

// A causal depthwise convolution, dilated: `T(silu(T(Σ_k w[c, k] · x[p − (taps − 1 − k) · dilation, c])))` for channel `at.x` of row
// `at.y` of the step; rows before it are the window's `reach`, the last before it last. Products, then sums in tap order from 0.
template <typename T>
[[kernel]] void short_conv(
    const device T* window [[buffer(0)]],
    const device T* x [[buffer(1)]],
    const device float* weight [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant uint& channels [[buffer(4)]],
    const constant uint& taps [[buffer(5)]],
    const constant uint& dilation [[buffer(6)]],
    const constant uint& reach [[buffer(7)]],
    uint2 at [[thread_position_in_grid]]) {
  float sum = 0;
  for (uint k = 0; k < taps; k++) {
    const uint place = reach + at.y - (taps - 1 - k) * dilation;
    const float value = place < reach ? float(window[size_t(place) * channels + at.x])
                                      : float(x[size_t(place - reach) * channels + at.x]);
    sum = sum + weight[at.x * taps + k] * value;
  }
  const float rounded = float(static_cast<T>(sum));
  out[size_t(at.y) * channels + at.x] = static_cast<T>(rounded * sigmoid(rounded));
}

// `ln(1 + y)`, near `y` itself when it is small: the logarithm of the sum as rounded, corrected by what the rounding took.
inline float log_one_plus(float y) {
  const float sum = 1 + y;
  return sum == 1 ? y : metal::precise::log(sum) * (y / (sum - 1));
}

// Gated delta attention, as `GatedDeltaParams` says: a threadgroup of 32 SIMD groups per value head runs a sequence's rows in order. A
// lane has `KEYS` of the state's columns, and a SIMD group every 32nd of its rows. `DK` and `DV` are the widths of a key and a value
// head; the convolution's channels of `q | k | v` are those of the head's key head and its own value head. `factors` are the unit
// vectors' scales: `D^-1/2` for `q` and 1 for `k`, or in `replay` `T(1 / D)` and `T(D^-1/2)`, after `√D`.
template <typename T, int DK, int DV>
[[kernel, max_total_threads_per_threadgroup(1024)]] void gated_delta(
    const device T* qkv [[buffer(0)]],
    const device T* z [[buffer(1)]],
    const device T* strengths [[buffer(2)]],
    const device T* inputs [[buffer(3)]],
    const device T* window [[buffer(4)]],
    const device float* conv [[buffer(5)]],
    const device float* decay [[buffer(6)]],
    const device float* bias [[buffer(7)]],
    const device float* norm [[buffer(8)]],
    const device float* state [[buffer(9)]],
    device T* out [[buffer(10)]],
    device float* next_state [[buffer(11)]],
    const constant int& key_heads [[buffer(12)]],
    const constant int& value_heads [[buffer(13)]],
    const constant int& rows [[buffer(14)]],
    const constant int& taps [[buffer(15)]],
    const constant float& eps [[buffer(16)]],
    const constant int& every_row [[buffer(17)]],
    const constant int& replay [[buffer(18)]],
    const constant int& sigmoid_gate [[buffer(19)]],
    const constant float3& factors [[buffer(20)]],
    uint head [[threadgroup_position_in_grid]],
    uint thread_id [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]]) {
  constexpr int THREADS = 32 * 32;
  constexpr int KEYS = (DK + 31) / 32;
  constexpr int VALUES = (DV + 31) / 32;
  constexpr int OWN = 2 * DK + DV;

  threadgroup float q[DK];
  threadgroup float k[DK];
  threadgroup float v[DV];
  threadgroup float y[DV];
  threadgroup float shared[4];

  const int keys = key_heads * DK;
  const size_t channels = size_t(2 * keys + value_heads * DV);
  const int key_head = int(head) / (value_heads / key_heads);
  const size_t values = size_t(value_heads) * DV;
  const int key = KEYS * int(lane);
  const float root = factors.x;

  float held[VALUES][KEYS];
  for (int j = 0; j < VALUES; j++) {
    for (int i = 0; i < KEYS; i++) {
      const int row = int(group) + 32 * j, column = key + i;
      held[j][i] = row < DV && column < DK ? state[(size_t(head) * DV + row) * DK + column] : 0;
    }
  }

  for (int r = 0; r < rows; r++) {
    // The convolution over the window and the row, in tap order: `T(silu(T(sum)))`.
    for (int at = int(thread_id); at < OWN; at += THREADS) {
      const size_t channel = at < DK       ? size_t(key_head * DK + at)
                             : at < 2 * DK ? size_t(keys + key_head * DK + at - DK)
                                           : size_t(2 * keys) + head * DV + (at - 2 * DK);
      float sum = 0;
      for (int tap = 0; tap < taps; tap++) {
        const int e = r + tap;
        const float value = e < taps - 1 ? float(window[e * channels + channel])
                                         : float(qkv[(e - (taps - 1)) * channels + channel]);
        const float term = value * conv[tap * channels + channel];
        sum = tap == 0 ? term : sum + term;
      }
      const float rounded = float(static_cast<T>(sum));
      const float mixed = float(static_cast<T>(rounded * sigmoid(rounded)));
      if (at < DK) {
        q[at] = mixed;
      } else if (at < 2 * DK) {
        k[at - DK] = mixed;
      } else {
        v[at - 2 * DK] = mixed;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Lengths, the decay and the strength.
    if (group == 0) {
      const float queries = square_sum<DK>(q, lane), lengths = square_sum<DK>(k, lane);
      if (lane == 0) {
        shared[0] = 1 / metal::precise::sqrt(queries + 1e-6f);
        shared[1] = 1 / metal::precise::sqrt(lengths + 1e-6f);
        float input = float(inputs[r * size_t(value_heads) + head]) + bias[head];
        input = replay ? float(static_cast<T>(input)) : input;
        float soft = input > 20 ? input : log_one_plus(metal::precise::exp(input));
        soft = replay ? float(static_cast<T>(soft)) : soft;
        shared[2] = metal::precise::exp(-metal::precise::exp(decay[head]) * soft);
        shared[3] = float(static_cast<T>(sigmoid(float(strengths[r * size_t(value_heads) + head]))));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int d = int(thread_id); d < DK; d += THREADS) {
      if (replay) {
        q[d] = float(static_cast<T>(float(static_cast<T>(q[d] * shared[0] * root)) * factors.y));
        k[d] = float(static_cast<T>(float(static_cast<T>(k[d] * shared[1] * root)) * factors.z));
      } else {
        q[d] = (q[d] * shared[0]) * factors.y;
        k[d] = (k[d] * shared[1]) * factors.z;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The recurrence.
    const float g = shared[2], beta = shared[3];
    for (int j = 0; j < VALUES; j++) {
      const int row = int(group) + 32 * j;
      float stored = 0;
      for (int i = 0; i < KEYS; i++) {
        if (key + i < DK) {
          held[j][i] = held[j][i] * g;
          stored = fma(held[j][i], k[key + i], stored);
        }
      }
      stored = simd_sum(stored);
      const float error = row < DV ? (v[row] - stored) * beta : 0;
      float sum = 0;
      for (int i = 0; i < KEYS; i++) {
        if (key + i < DK) {
          held[j][i] = fma(k[key + i], error, held[j][i]);
          sum = fma(held[j][i], q[key + i], sum);
        }
      }
      sum = simd_sum(sum);
      if (lane == 0 && row < DV) {
        y[row] = float(static_cast<T>(sum));
      }
    }
    if (every_row) {
      device float* after = next_state + size_t(r) * value_heads * DV * DK;
      for (int j = 0; j < VALUES; j++) {
        for (int i = 0; i < KEYS; i++) {
          const int row = int(group) + 32 * j, column = key + i;
          if (row < DV && column < DK) {
            after[(size_t(head) * DV + row) * DK + column] = held[j][i];
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The norm and the gate.
    if (group == 0) {
      const float sum = square_sum<DV>(y, lane);
      if (lane == 0) {
        shared[0] = 1 / metal::precise::sqrt(sum / DV + eps);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int d = int(thread_id); d < DV; d += THREADS) {
      const float normed = replay ? norm[d] * (y[d] * shared[0])
                                  : norm[d] * float(static_cast<T>(y[d] * shared[0]));
      const float gate = float(z[r * values + head * DV + d]);
      const float opened = sigmoid_gate ? sigmoid(gate) : gate * sigmoid(gate);
      out[r * values + head * DV + d] = static_cast<T>(opened * float(static_cast<T>(normed)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (every_row) {
    return;
  }
  for (int j = 0; j < VALUES; j++) {
    for (int i = 0; i < KEYS; i++) {
      const int row = int(group) + 32 * j, column = key + i;
      if (row < DV && column < DK) {
        next_state[(size_t(head) * DV + row) * DK + column] = held[j][i];
      }
    }
  }
}
