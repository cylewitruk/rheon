// Work that nobody needs.

// Counts to `rounds` on each thread.
template <typename T>
[[kernel]] void spin(
    device T* out [[buffer(0)]],
    const constant uint& rounds [[buffer(1)]],
    uint at [[thread_position_in_grid]]) {
  T value = T(at);
  for (uint round = 0; round < rounds; round++) {
    value = value * T(1664525) + T(1013904223);
  }
  out[at] = value;
}
