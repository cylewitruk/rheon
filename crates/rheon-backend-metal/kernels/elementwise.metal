// Embeddings and sums.

// A row of a quantized matrix, rounded to the scales' type `E`, then to `T`.
template <typename E, typename T, int group_size, int bits>
[[kernel]] void embed_affine(
    const device uint* weight [[buffer(0)]],
    const device E* scales [[buffer(1)]],
    const device E* biases [[buffer(2)]],
    const device uint* tokens [[buffer(3)]],
    device T* out [[buffer(4)]],
    const constant int& width [[buffer(5)]],
    uint2 at [[thread_position_in_grid]]) {
  constexpr int per_word = 32 / bits;
  const size_t element = size_t(tokens[at.y]) * size_t(width) + at.x;
  const size_t group = element / group_size;
  const uint q = (weight[element / per_word] >> (bits * (at.x % per_word))) & ((1u << bits) - 1);
  const E value = static_cast<E>(fma(float(scales[group]), float(q), float(biases[group])));
  out[size_t(at.y) * size_t(width) + at.x] = static_cast<T>(value);
}

// A row of an unquantized matrix, rounded to `T`.
template <typename E, typename T>
[[kernel]] void embed_dense(
    const device E* weight [[buffer(0)]],
    const device uint* tokens [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int& width [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) {
  const E value = weight[size_t(tokens[at.y]) * size_t(width) + at.x];
  out[size_t(at.y) * size_t(width) + at.x] = static_cast<T>(value);
}

template <typename T>
[[kernel]] void add(
    const device T* a [[buffer(0)]],
    const device T* b [[buffer(1)]],
    device T* out [[buffer(2)]],
    uint at [[thread_position_in_grid]]) {
  out[at] = a[at] + b[at];
}

// Values as another type.
template <typename T, typename U>
[[kernel]] void convert(
    const device T* x [[buffer(0)]],
    device U* out [[buffer(1)]],
    uint at [[thread_position_in_grid]]) {
  out[at] = static_cast<U>(x[at]);
}
