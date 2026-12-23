// Recurrent layers, delta attention (KDA) and gated delta attention, in the CPU backend's Native arithmetic.
//
// A layer runs in two kernels for each sequence. The first, one thread a channel, runs the causal depthwise convolution over the
// sequence's rows in order, keeping the window. The second, one block a head with one thread a row of the head's state, runs the
// recurrence over the rows in order. Windows and states after a row are written to their slots where asked.

__device__ __forceinline__ float softplus(float v) { return v > 20.0f ? v : log1pf(expf(v)); }

// The projection's value of channel `c` of row `r`: channels are the first part's `widths[0]`, then the second's, then the third's,
// each part a buffer of rows of its own width.
__device__ __forceinline__ u64 part_of(u64 c, u64 w0, u64 w1, u64* at) {
    if (c < w0) { *at = c; return 0; }
    if (c < w0 + w1) { *at = c - w0; return 1; }
    *at = c - w0 - w1;
    return 2;
}

// The convolution: for each row, the window then the row, `sum = w0 c0 + w1 c1 + ...` in tap order (from the first term), then
// `T(silu(sum))`, or `T(silu(T(sum)))` if `round_sum`. The rows' projection is in up to three parts, `p0`, `p1`, `p2`, `w0`, `w1` and
// `w2` wide. `window` holds the last `taps - 1` rows of the projection; it is kept in place, and copied to slot `r` of `windows`
// after row `r` if `every_row`.
#define CONV(T)                                                                                                                   \
    extern "C" __global__ void conv_##T(const void* p0, const void* p1, const void* p2, u64 w0, u64 w1, u64 w2,                  \
                                        const float* weights, void* window, void* windows, void* mixed, u64 rows, u64 channels,   \
                                        u64 taps, u32 round_sum, u32 every_row) {                                                 \
        u64 c = index();                                                                                                          \
        if (c >= channels) return;                                                                                                \
        u64 at;                                                                                                                   \
        u64 part = part_of(c, w0, w1, &at);                                                                                       \
        const void* source = part == 0 ? p0 : (part == 1 ? p1 : p2);                                                              \
        u64 width = part == 0 ? w0 : (part == 1 ? w1 : w2);                                                                       \
        u64 kept = taps - 1;                                                                                                      \
        for (u64 r = 0; r < rows; ++r) {                                                                                          \
            float sum = 0.0f;                                                                                                     \
            for (u64 tap = 0; tap < taps; ++tap) {                                                                                \
                float v = tap < kept ? load_##T(window, tap * channels + c) : load_##T(source, r * width + at);                    \
                float term = v * weights[tap * channels + c];                                                                     \
                sum = tap == 0 ? term : sum + term;                                                                               \
            }                                                                                                                     \
            float s = round_sum ? round_##T(sum) : sum;                                                                           \
            store_##T(mixed, r * channels + c, s * sigmoid(s));                                                                   \
            for (u64 tap = 0; tap + 1 < kept; ++tap) store_##T(window, tap * channels + c, load_##T(window, (tap + 1) * channels + c)); \
            if (kept > 0) store_##T(window, (kept - 1) * channels + c, load_##T(source, r * width + at));                         \
            if (every_row) {                                                                                                      \
                for (u64 tap = 0; tap < kept; ++tap) {                                                                            \
                    store_##T(windows, (r * kept + tap) * channels + c, load_##T(window, tap * channels + c));                    \
                }                                                                                                                 \
            }                                                                                                                     \
        }                                                                                                                         \
    }

CONV(f32)
CONV(bf16)

// `x · r · scale` of a head of `width` values, `r = (sum x² + 1e-6)^-1/2`, the sum from -0 in order, by the block's first thread into
// `out`.
__device__ __forceinline__ void unit(const float* x, float* out, u64 width, float scale) {
    float sum = -0.0f;
    for (u64 i = 0; i < width; ++i) sum += x[i] * x[i];
    float inverse = 1.0f / __fsqrt_rn(sum + 1e-6f);
    for (u64 i = 0; i < width; ++i) out[i] = (x[i] * inverse) * scale;
}

// One value row of a head's state through a row: `state ·= decay` along the keys, `error = (v - state · k) · beta`,
// `state += k error`, and `y = state · q`, each sum from +0 in order.
__device__ __forceinline__ float recur(float* row, const float* decay, u32 per_key, const float* k, const float* q, float v,
                                       float beta, u64 keys) {
    float stored = 0.0f;
    for (u64 j = 0; j < keys; ++j) {
        row[j] = row[j] * decay[per_key ? j : 0];
        stored += row[j] * k[j];
    }
    float error = (v - stored) * beta;
    float y = 0.0f;
    for (u64 j = 0; j < keys; ++j) {
        row[j] = row[j] + k[j] * error;
        y += row[j] * q[j];
    }
    return y;
}

#define MAX_DIM 512

// KDA: block `h`, thread `i` < `dim`. Per row: q and k of head h from `mixed` (`q | k | v`, each `heads · dim`), divided by their
// length (q also by sqrt(dim)); decay per key `exp(bound · sigmoid(A[h] · (decays + bias)))`; beta `T(sigmoid(b[h]))`; then
// `out = T((norm · (y · inverse RMS)) · sigmoid(gate))`.
#define DELTA(T)                                                                                                                  \
    extern "C" __global__ void delta_##T(const void* mixed, const void* decays, const void* gates, const void* strengths,        \
                                         const float* decay_scale, const float* bias, const float* norm, float* state,            \
                                         float* states, void* out, u64 rows, u64 heads, u64 dim, float bound, float eps,          \
                                         u32 every_row) {                                                                         \
        __shared__ float q[MAX_DIM], k[MAX_DIM], raw[MAX_DIM], decay[MAX_DIM], y[MAX_DIM];                                        \
        __shared__ float beta, inverse;                                                                                           \
        u64 h = blockIdx.x, i = threadIdx.x, width = heads * dim;                                                                 \
        float* own = state + (h * dim + i) * dim;                                                                                 \
        for (u64 r = 0; r < rows; ++r) {                                                                                          \
            const u64 at = r * 3 * width;                                                                                         \
            if (i == 0) {                                                                                                         \
                for (u64 j = 0; j < dim; ++j) raw[j] = load_##T(mixed, at + h * dim + j);                                         \
                unit(raw, q, dim, 1.0f / __fsqrt_rn((float)dim));                                                                 \
                for (u64 j = 0; j < dim; ++j) raw[j] = load_##T(mixed, at + width + h * dim + j);                                 \
                unit(raw, k, dim, 1.0f);                                                                                          \
                for (u64 j = 0; j < dim; ++j) {                                                                                   \
                    float sum = load_##T(decays, r * width + h * dim + j) + bias[h * dim + j];                                    \
                    decay[j] = expf(bound * sigmoid(decay_scale[h] * sum));                                                       \
                }                                                                                                                 \
                beta = round_##T(sigmoid(load_##T(strengths, r * heads + h)));                                                    \
            }                                                                                                                     \
            __syncthreads();                                                                                                      \
            float v = load_##T(mixed, at + 2 * width + h * dim + i);                                                              \
            y[i] = round_##T(recur(own, decay, 1, k, q, v, beta, dim));                                                           \
            __syncthreads();                                                                                                      \
            if (i == 0) {                                                                                                         \
                float sum = -0.0f;                                                                                                \
                for (u64 j = 0; j < dim; ++j) sum += y[j] * y[j];                                                                 \
                inverse = 1.0f / __fsqrt_rn(sum / (float)dim + eps);                                                              \
            }                                                                                                                     \
            __syncthreads();                                                                                                      \
            float gate = sigmoid(load_##T(gates, r * width + h * dim + i));                                                       \
            store_##T(out, r * width + h * dim + i, (norm[i] * (y[i] * inverse)) * gate);                                         \
            if (every_row) {                                                                                                      \
                float* slot = states + ((r * heads + h) * dim + i) * dim;                                                         \
                for (u64 j = 0; j < dim; ++j) slot[j] = own[j];                                                                   \
            }                                                                                                                     \
            __syncthreads();                                                                                                      \
        }                                                                                                                         \
    }

DELTA(f32)
DELTA(bf16)

// Gated delta: block `h` a value head, thread `i` < `value_dim`. Value head h reads key head `h / group`. Per row: q and k from
// `mixed` (`q | k | v`), divided by their length (q also by sqrt(key_dim)); decay `exp(-exp(A_log[h]) · softplus(a[h] + bias[h]))`;
// beta `T(sigmoid(b[h]))`; `n = T(norm · T(y · inverse RMS))`; `out = T(gate(z) · n)`, with a SiLU or sigmoid gate.
#define GATED(T)                                                                                                                  \
    extern "C" __global__ void gated_##T(const void* mixed, const void* z, const void* strengths, const void* inputs,            \
                                         const float* decay_log, const float* bias, const float* norm, float* state,              \
                                         float* states, void* out, u64 rows, u64 key_heads, u64 value_heads, u64 key_dim,         \
                                         u64 value_dim, float eps, u32 every_row, u32 sigmoid_gate) {                             \
        __shared__ float q[MAX_DIM], k[MAX_DIM], raw[MAX_DIM], y[MAX_DIM];                                                        \
        __shared__ float decay, beta, inverse;                                                                                    \
        u64 h = blockIdx.x, i = threadIdx.x;                                                                                      \
        u64 keys = key_heads * key_dim, values = value_heads * value_dim, channels = 2 * keys + values;                           \
        u64 g = h / (value_heads / key_heads);                                                                                    \
        float* own = state + (h * value_dim + i) * key_dim;                                                                       \
        for (u64 r = 0; r < rows; ++r) {                                                                                          \
            const u64 at = r * channels;                                                                                          \
            if (i == 0) {                                                                                                         \
                for (u64 j = 0; j < key_dim; ++j) raw[j] = load_##T(mixed, at + g * key_dim + j);                                 \
                unit(raw, q, key_dim, 1.0f / __fsqrt_rn((float)key_dim));                                                         \
                for (u64 j = 0; j < key_dim; ++j) raw[j] = load_##T(mixed, at + keys + g * key_dim + j);                          \
                unit(raw, k, key_dim, 1.0f);                                                                                      \
                float input = load_##T(inputs, r * value_heads + h) + bias[h];                                                    \
                decay = expf(-expf(decay_log[h]) * softplus(input));                                                              \
                beta = round_##T(sigmoid(load_##T(strengths, r * value_heads + h)));                                              \
            }                                                                                                                     \
            __syncthreads();                                                                                                      \
            float v = load_##T(mixed, at + 2 * keys + h * value_dim + i);                                                         \
            y[i] = round_##T(recur(own, &decay, 0, k, q, v, beta, key_dim));                                                      \
            __syncthreads();                                                                                                      \
            if (i == 0) {                                                                                                         \
                float sum = -0.0f;                                                                                                \
                for (u64 j = 0; j < value_dim; ++j) sum += y[j] * y[j];                                                           \
                inverse = 1.0f / __fsqrt_rn(sum / (float)value_dim + eps);                                                        \
            }                                                                                                                     \
            __syncthreads();                                                                                                      \
            float n = round_##T(norm[i] * round_##T(y[i] * inverse));                                                             \
            float gate = load_##T(z, r * values + h * value_dim + i);                                                             \
            float scale = sigmoid_gate ? sigmoid(gate) : gate * sigmoid(gate);                                                    \
            store_##T(out, r * values + h * value_dim + i, scale * n);                                                            \
            if (every_row) {                                                                                                      \
                float* slot = states + ((r * value_heads + h) * value_dim + i) * key_dim;                                         \
                for (u64 j = 0; j < key_dim; ++j) slot[j] = own[j];                                                               \
            }                                                                                                                     \
            __syncthreads();                                                                                                      \
        }                                                                                                                         \
    }

GATED(f32)
GATED(bf16)
