// The activation of a SwiGLU.

// Whether the activation rounds once, `T(silu(gate) · up)` in `f32`; and whether each row's weight multiplies it in `f32` before its
// last rounding.
constant bool swiglu_once_c [[function_constant(372)]];
constant bool swiglu_once = is_function_constant_defined(swiglu_once_c) && swiglu_once_c;
constant bool swiglu_weighted_c [[function_constant(373)]];
constant bool swiglu_weighted = is_function_constant_defined(swiglu_weighted_c) && swiglu_weighted_c;

// `limit` is infinite if there is none. Weighted, row `at / width`'s weight is `weights`' value of it.
template <typename T>
[[kernel]] void swiglu(
    const device T* gate [[buffer(0)]],
    const device T* up [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant float& limit [[buffer(3)]],
    const device float* weights [[buffer(4), function_constant(swiglu_weighted)]],
    const constant uint& width [[buffer(5), function_constant(swiglu_weighted)]],
    uint at [[thread_position_in_grid]]) {
  const float most = float(static_cast<T>(limit));
  const float g = minimum(gate[at], most);
  const float u = minimum(maximum(up[at], -most), most);
  const float silu = g * sigmoid(g);
  if (!swiglu_once && !swiglu_weighted) {
    out[at] = static_cast<T>(silu) * static_cast<T>(u);
    return;
  }
  const float activation = swiglu_once ? silu * u : float(static_cast<T>(silu)) * u;
  out[at] = static_cast<T>(swiglu_weighted ? weights[at / width] * activation : activation);
}
