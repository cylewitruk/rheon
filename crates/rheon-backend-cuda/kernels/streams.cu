// The history followed by the new rows, without copying the concatenation.
template<class T>
__device__ float history(const void* kept, const void* x, u64 reach, u64 channels, u64 r, u64 c) {
    return r < reach ? T::load(kept, r * channels + c) : T::load(x, (r - reach) * channels + c);
}

template<class T>
__device__ void short_conv(const float* weights, const void* x, const void* kept, void* next, void* out,
                           u64 rows, u64 channels, u64 taps, u64 dilation, u64 reach, u32 every) {
    u64 c = index();
    if (c >= channels) return;
    for (u64 r = 0; r < rows; ++r) {
        float sum = -0.0f;
        for (u64 k = 0; k < taps; ++k)
            sum += weights[c * taps + k] * history<T>(kept, x, reach, channels, r + k * dilation, c);
        float v = T::round(sum);
        T::store(out, r * channels + c, v * sigmoid(v));
    }
    for (u64 s = 0; s < (every ? rows : 1); ++s) {
        u64 first = every ? s + 1 : rows;
        for (u64 j = 0; j < reach; ++j)
            T::store(next, (s * reach + j) * channels + c, history<T>(kept, x, reach, channels, first + j, c));
    }
}

// Each key controls the shared value independently. A zero dot has a zero logit.
template<class T>
__device__ void stream_gate(const void* keys, const void* streams, const void* value, void* out, u64 count, u64 n, u64 h) {
    u64 i = index();
    if (i >= count) return;
    float dot = -0.0f;
    for (u64 c = i * h; c < (i + 1) * h; ++c) dot += T::load(keys, c) * T::load(streams, c);
    float d = dot / (float)sqrt((double)h);
    float gate = sigmoid(d == 0.0f ? 0.0f : copysignf(__fsqrt_rn(maximum(fabsf(d), 1e-6f)), d));
    for (u64 c = 0; c < h; ++c) T::store(out, i * h + c, gate * T::load(value, i / n * h + c));
}

// Low-rank and injection projections share the same normalization and rounding.
template<class T>
__device__ void stream_low(const void* norm, const void* down, const void* weights, void* low, void* inject,
                          u32 kind, u64 rows, u64 n, u64 h, u64 rank) {
    u64 i = index(), width = n * h;
    if (i < rows * rank) {
        float dot = -0.0f;
        for (u64 c = 0; c < width; ++c)
            dot += load_kind(down, (i % rank) * width + c, kind) * T::load(norm, (i / rank) * width + c);
        float v = T::round(T::round(dot) / (float)n);
        T::store(low, i, v * sigmoid(v));
    }
    if (inject && i < rows * n) {
        float dot = -0.0f;
        for (u64 c = 0; c < width; ++c)
            dot += load_kind(weights, (i % n) * width + c, kind) * T::load(norm, (i / n) * width + c);
        float v = T::round(T::round(dot) / (float)n);
        T::store(inject, i, 2.0f * T::round(sigmoid(v)));
    }
}

template<class T>
__device__ void stream_mean(const void* norm, const void* up, const void* low, void* out,
                            u32 kind, u64 rows, u64 n, u64 h, u64 rank) {
    u64 i = index();
    if (i >= rows * h) return;
    float sum = -0.0f;
    for (u64 s = 0; s < n; ++s) {
        u64 channel = s * h + i % h;
        float dot = -0.0f;
        for (u64 k = 0; k < rank; ++k)
            dot += load_kind(up, channel * rank + k, kind) * T::load(low, (i / h) * rank + k);
        float gate = T::round(sigmoid(T::round(dot)));
        sum += T::round(gate * T::load(norm, (i / h) * n * h + channel));
    }
    T::store(out, i, sum / (float)n);
}

#define STREAM_OPS(T) \
extern "C" __global__ void short_conv_##T(const float* w, const void* x, const void* k, void* next, void* y, \
                                          u64 rows, u64 c, u64 taps, u64 dilation, u64 reach, u32 every) { \
    short_conv<Channel_##T>(w, x, k, next, y, rows, c, taps, dilation, reach, every); \
} \
extern "C" __global__ void stream_gate_##T(const void* k, const void* x, const void* v, void* y, u64 count, u64 n, u64 h) { \
    stream_gate<Channel_##T>(k, x, v, y, count, n, h); \
} \
extern "C" __global__ void stream_low_##T(const void* x, const void* d, const void* w, void* low, void* inject, \
                                          u32 kind, u64 rows, u64 n, u64 h, u64 rank) { \
    stream_low<Channel_##T>(x, d, w, low, inject, kind, rows, n, h, rank); \
} \
extern "C" __global__ void stream_mean_##T(const void* x, const void* u, const void* low, void* y, \
                                           u32 kind, u64 rows, u64 n, u64 h, u64 rank) { \
    stream_mean<Channel_##T>(x, u, low, y, kind, rows, n, h, rank); \
} \
extern "C" __global__ void inject_##T(const void* x, const void* y, const void* w, void* out, u64 count, u64 n, u64 h) { \
    u64 i = index(); \
    if (i >= count) return; \
    float delta = load_##T(y, i / h / n * h + i % h) * load_##T(w, i / h); \
    store_##T(out, i, load_##T(x, i) + round_##T(delta)); \
}
STREAM_OPS(f32)
STREAM_OPS(bf16)

// The address table skips cache gaps, including within a pooling block.
#define KEY_OPS(T) \
extern "C" __global__ void pool_keys_##T(const void* const* keys, void* out, u64 n, u64 dim, u64 block) { \
    u64 i = index(); \
    if (i >= n) return; \
    u64 first = i / dim * block; \
    float sum = load_##T(keys[first], i % dim); \
    for (u64 j = 1; j < block; ++j) sum += load_##T(keys[first + j], i % dim); \
    store_##T(out, i, sum / (float)block); \
} \
extern "C" __global__ void rectified_##T(const void* const* keys, const void* q, const u64* counts, float* out, \
                                         u64 row, u64 rows, u64 places, u64 heads, u64 dim, float divisor) { \
    u64 i = index(); \
    if (i >= rows * places) return; \
    u64 r = row + i / places, k = i % places; \
    float sum = -0.0f; \
    if (k < counts[r]) { \
        for (u64 h = 0; h < heads; ++h) { \
            float dot = -0.0f; \
            for (u64 c = 0; c < dim; ++c) dot += load_##T(q, (r * heads + h) * dim + c) * load_##T(keys[k], c); \
            sum += maximum(dot, 0.0f); \
        } \
    } \
    out[r * places + k] = k < counts[r] ? sum / divisor : -INFINITY; \
}
KEY_OPS(f32)
KEY_OPS(bf16)
