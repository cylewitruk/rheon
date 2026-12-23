// One whole warp per row. Each partial depends on channel position alone.
namespace reductions {
__device__ __forceinline__ float sum(float v) {
    #pragma unroll
    for (int mask = 1; mask < 32; mask *= 2)
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    return v;
}

// One warp scores a key. Lane h computes head h in the original channel order.
// Lane zero consumes the terms in order, including across partial final tiles.
template<class T>
__device__ __forceinline__ void score(const void* q, const void* w, const void* keys, float* out,
                                      const u64* counts, u64 index, u64 row, u64 count, u64 heads, u64 dim,
                                      u64 stride, u64 first, float scale, float inner, u32 replay, u32 interleaved) {
    u64 r = row + index / count, k = index % count;
    u64 place = first + k;
    if (place >= counts[r]) {
        if (threadIdx.x == 0) out[r * stride + place] = -INFINITY;
        return;
    }
    __shared__ float terms[32];
    float total = 0.0f;
    u32 step = interleaved && heads < 32 ? 8 : 32;
    for (u64 base = 0; base < heads; base += step) {
        u64 h = base + threadIdx.x;
        if (threadIdx.x < step && h < heads) {
            float dot = -0.0f;
            for (u64 c = 0; c < dim; ++c)
                dot += T::load(q, (r * heads + h) * dim + c) * T::load(keys, k * dim + c);
            float weight = T::replay(T::load(w, r * heads + h) * scale, replay);
            float product = T::replay(T::replay(dot, replay) * inner, replay);
            float term = T::replay(weight * maximum(product, 0.0f), replay);
            if (interleaved) total = T::replay(term + total, replay);
            else terms[threadIdx.x] = term;
        }
        __syncwarp();
        if (!interleaved && threadIdx.x == 0) {
            for (u32 i = 0; i < 32 && base + i < heads; ++i) total += terms[i];
        }
        __syncwarp();
    }
    if (interleaved && step == 32) {
        // Neighbour pairs first. Only the lane sums and final result round.
        total = sum(total);
    } else if (interleaved) {
        terms[threadIdx.x] = total;
        __syncwarp();
        if (threadIdx.x == 0) {
            total = 0.0f;
            for (u32 i = 0; i < step && i < heads; ++i) total = T::replay(terms[i] + total, replay);
        }
        __syncwarp();
    }
    if (threadIdx.x == 0) out[r * stride + place] = T::replay(total, replay);
}
} // namespace reductions

#define REDUCTIONS(T) \
struct Channel_##T { \
    static __device__ float load(const void* p, u64 i) { return load_##T(p, i); } \
    static __device__ void store(void* p, u64 i, float v) { store_##T(p, i, v); } \
    static __device__ float round(float v) { return round_##T(v); } \
    static __device__ float replay(float v, u32 yes) { return replayed_##T(v, yes); } \
}; \
extern "C" __global__ void warp_index_##T(const void* q, const void* weights, const void* keys, float* out, const u64* counts, \
                                         u64 row, u64 rows, u64 count, u64 heads, u64 dim, u64 stride, u64 first, \
                                         float scale, float inner, u32 replay, u32 interleaved) { \
    for (u64 i = blockIdx.x; i < rows * count; i += gridDim.x) \
        reductions::score<Channel_##T>(q, weights, keys, out, counts, i, row, count, heads, dim, stride, first, scale, inner, replay, interleaved); \
}
REDUCTIONS(f32)
REDUCTIONS(bf16)
