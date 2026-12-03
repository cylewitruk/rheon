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

// What a row's mixes say: the weights that its streams are read with, those that a sublayer's output is written with, and the
// matrix that mixes the streams. A thread per row.
template <int S>
[[kernel]] void weigh(
    const device float* mixes [[buffer(0)]],
    const device float* base [[buffer(1)]],
    const device float* scale [[buffer(2)]],
    device float* pre [[buffer(3)]],
    device float* post [[buffer(4)]],
    device float* comb [[buffer(5)]],
    const constant int& rounds [[buffer(6)]],
    const constant float& eps [[buffer(7)]],
    uint row [[thread_position_in_grid]]) {
  mixes += row * size_t((2 + S) * S);
  pre += row * size_t(S);
  post += row * size_t(S);
  comb += row * size_t(S * S);
  auto mix = [&](int at, int part) {
    const float scaled = mixes[at] * scale[part];
    return scaled + base[at];
  };
  for (int s = 0; s < S; s++) {
    pre[s] = sigmoid(mix(s, 0)) + eps;
    post[s] = 2 * sigmoid(mix(S + s, 1));
  }

  float held[S][S];
  for (int i = 0; i < S; i++) {
    float top = -INFINITY;
    for (int j = 0; j < S; j++) {
      held[i][j] = mix((2 + i) * S + j, 2);
      top = fmax(top, held[i][j]);
    }
    float total = 0;
    for (int j = 0; j < S; j++) {
      held[i][j] = metal::precise::exp(held[i][j] - top);
      total = total + held[i][j];
    }
    for (int j = 0; j < S; j++) {
      held[i][j] = held[i][j] / total + eps;
    }
  }
  for (int round = 0; round == 0 || round < rounds; round++) {
    for (int i = 0; round > 0 && i < S; i++) {
      float sum = 0;
      for (int j = 0; j < S; j++) {
        sum = sum + held[i][j];
      }
      sum = sum + eps;
      for (int j = 0; j < S; j++) {
        held[i][j] = held[i][j] / sum;
      }
    }
    for (int j = 0; j < S; j++) {
      float sum = 0;
      for (int i = 0; i < S; i++) {
        sum = sum + held[i][j];
      }
      sum = sum + eps;
      for (int i = 0; i < S; i++) {
        held[i][j] = held[i][j] / sum;
      }
    }
  }
  for (int i = 0; i < S; i++) {
    for (int j = 0; j < S; j++) {
      comb[i * S + j] = held[i][j];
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
  const device T* row = streams + at.y * size_t(S * hidden) + at.x;
  pre += at.y * size_t(S);
  float sum = pre[0] * float(row[0]);
  for (int s = 1; s < S; s++) {
    const float term = pre[s] * float(row[s * size_t(hidden)]);
    sum = sum + term;
  }
  out[at.y * size_t(hidden) + at.x] = static_cast<T>(sum);
}

// The streams after a sublayer.
template <typename T, int S>
[[kernel]] void expand(
    const device T* streams [[buffer(0)]],
    const device T* output [[buffer(1)]],
    const device float* post [[buffer(2)]],
    const device float* comb [[buffer(3)]],
    device T* next [[buffer(4)]],
    const constant int& hidden [[buffer(5)]],
    uint3 at [[thread_position_in_grid]]) {
  const size_t first = at.z * size_t(S * hidden) + at.x;
  comb += at.z * size_t(S * S) + at.y;
  float mixed = float(static_cast<T>(comb[0])) * float(streams[first]);
  for (int from = 1; from < S; from++) {
    const float term = float(static_cast<T>(comb[from * S])) * float(streams[first + from * size_t(hidden)]);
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
  const device T* row = streams + at.y * size_t(S * hidden) + at.x;
  float sum = float(row[0]);
  for (int s = 1; s < S; s++) {
    sum = sum + float(row[s * size_t(hidden)]);
  }
  out[at.y * size_t(hidden) + at.x] = static_cast<T>(sum * (1.0f / S));
}
