
// Products of rows that each have a matrix of their own.

using namespace metal;

// A row of a product: the parts of its matrix, and which row of the inputs it takes.
template <typename T>
struct Picked {
  const device uint32_t* weight;
  const device T* scales;
  const device T* biases;
  uint row;
};

static_assert(sizeof(Picked<float>) == 32, "as the host writes it");

// Where a matrix is. All is zero if it isn't there.
template <typename T>
struct Place {
  const device uint32_t* weight;
  const device T* scales;
  const device T* biases;
};

static_assert(sizeof(Place<float>) == 24, "as the host writes it");

// Row `tile.y` of threadgroups of a row's product, as `qmv_fast_impl` or `qmv_impl` computes it alone.
template <typename T, int group_size, int bits, bool fast>
METAL_FUNC void row_qmv(
    const device uint32_t* weight,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* out,
    const constant int& inputs,
    const constant int& outputs,
    uint3 tile,
    uint simd_gid,
    uint simd_lid) {
  if constexpr (fast) {
    qmv_fast_impl<T, group_size, bits, false>(
        weight, scales, biases, x, out, inputs, outputs, tile, simd_gid, simd_lid);
  } else {
    qmv_impl<T, group_size, bits>(
        weight, scales, biases, x, out, inputs, outputs, tile, simd_gid, simd_lid);
  }
}

template <typename T, int group_size, int bits, bool fast>
[[kernel]] void picked_qmv(
    const device Picked<T>* picks [[buffer(0)]],
    const device T* x [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int& inputs [[buffer(3)]],
    const constant int& outputs [[buffer(4)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const Picked<T> pick = picks[tid.x];
  x += size_t(pick.row) * inputs;
  out += size_t(tid.x) * outputs;
  row_qmv<T, group_size, bits, fast>(
      pick.weight, pick.scales, pick.biases, x, out, inputs, outputs, uint3(0, tid.y, 0), simd_gid, simd_lid);
}

// The same for pick `tid.x` of a route, whose expert is looked up. Zeros if it isn't there.
template <typename T, int group_size, int bits, bool fast, bool own>
[[kernel]] void routed_qmv(
    const device Place<T>* places [[buffer(0)]],
    const device T* x [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int& inputs [[buffer(3)]],
    const constant int& outputs [[buffer(4)]],
    const device uint* route [[buffer(5)]],
    const constant int& top [[buffer(6)]],
    const constant int& experts [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const uint row = tid.x / uint(top);
  const uint id = route[size_t(row) * 2 * top + tid.x % uint(top)];
  out += size_t(tid.x) * outputs;
  if (id < uint(experts) && places[id].weight != nullptr) {
    const Place<T> place = places[id];
    x += size_t(own ? tid.x : row) * inputs;
    row_qmv<T, group_size, bits, fast>(
        place.weight, place.scales, place.biases, x, out, inputs, outputs, uint3(0, tid.y, 0), simd_gid, simd_lid);
  } else if (simd_lid < 4) {
    const uint at = tid.y * 8 + simd_gid * 4 + simd_lid;
    if (at < uint(outputs)) {
      out[at] = T(0);
    }
  }
}

// Rows that take turns with matrices: row `tid.x` has matrix `tid.x % count`. The product of each as `affine_qmv_fast` or `affine_qmv`
// computes it alone.
template <typename T, int group_size, int bits, bool fast, bool partial>
[[kernel]] void turns_qmv(
    const device Place<T>* places [[buffer(0)]],
    const device T* x [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int& inputs [[buffer(3)]],
    const constant int& outputs [[buffer(4)]],
    const constant int& count [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const Place<T> place = places[tid.x % uint(count)];
  x += size_t(tid.x) * inputs;
  out += size_t(tid.x) * outputs;
  const uint3 tile(0, tid.y, 0);
  if constexpr (fast) {
    qmv_fast_impl<T, group_size, bits, partial>(
        place.weight, place.scales, place.biases, x, out, inputs, outputs, tile, simd_gid, simd_lid);
  } else {
    qmv_impl<T, group_size, bits>(
        place.weight, place.scales, place.biases, x, out, inputs, outputs, tile, simd_gid, simd_lid);
  }
}

// The same for `affine_qvm`.
template <typename T, int group_size, int bits>
[[kernel]] void turns_qvm(
    const device Place<T>* places [[buffer(0)]],
    const device T* x [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int& inputs [[buffer(3)]],
    const constant int& outputs [[buffer(4)]],
    const constant int& count [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const Place<T> place = places[tid.x % uint(count)];
  x += size_t(tid.x) * inputs;
  out += size_t(tid.x) * outputs;
  qvm_impl<T, group_size, bits>(
      place.weight, place.scales, place.biases, x, out, inputs, outputs, inputs, uint3(0, tid.y, 0), simd_gid, simd_lid);
}
