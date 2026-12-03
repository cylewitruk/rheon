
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

// Row `tid.x` as `qmv_fast_impl` or `qmv_impl` computes it alone.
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
  const uint3 tile = uint3(0, tid.y, 0);
  if constexpr (fast) {
    qmv_fast_impl<T, group_size, bits, false>(
        pick.weight, pick.scales, pick.biases, x, out, inputs, outputs, tile, simd_gid, simd_lid);
  } else {
    qmv_impl<T, group_size, bits>(
        pick.weight, pick.scales, pick.biases, x, out, inputs, outputs, tile, simd_gid, simd_lid);
  }
}
