// The activation of a SwiGLU.

// `limit` is infinite if there is none.
template <typename T>
[[kernel]] void swiglu(
    const device T* gate [[buffer(0)]],
    const device T* up [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant float& limit [[buffer(3)]],
    uint at [[thread_position_in_grid]]) {
  const float most = float(static_cast<T>(limit));
  const float g = minimum(gate[at], most);
  const float u = minimum(maximum(up[at], -most), most);
  out[at] = static_cast<T>(g * sigmoid(g)) * static_cast<T>(u);
}
