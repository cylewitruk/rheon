// Residual streams: plain and hyper-connections, in the CPU backend's arithmetic. Sums that the CPU reduces start from their first
// term.

// Each of `streams` streams of a row starts as the row.
#define REPEAT(T)                                                                                                                 \
    extern "C" __global__ void repeat_##T(const void* x, void* out, u64 rows, u64 streams, u64 hidden) {                          \
        u64 i = index();                                                                                                          \
        if (i >= rows * streams * hidden) return;                                                                                 \
        store_##T(out, i, load_##T(x, (i / (streams * hidden)) * hidden + i % hidden));                                           \
    }

REPEAT(f32)
REPEAT(bf16)

// Channel `c` of a row's merged streams: `T(sum · share)`, the streams summed in order.
#define MERGE(T)                                                                                                                  \
    extern "C" __global__ void merge_##T(const void* streams, void* out, u64 rows, u64 count, u64 hidden, float share) {          \
        u64 i = index();                                                                                                          \
        if (i >= rows * hidden) return;                                                                                           \
        u64 r = i / hidden, c = i % hidden;                                                                                       \
        float sum = load_##T(streams, r * count * hidden + c);                                                                    \
        for (u64 s = 1; s < count; ++s) sum = sum + load_##T(streams, (r * count + s) * hidden + c);                              \
        store_##T(out, i, round_##T(sum * share));                                                                                \
    }

MERGE(f32)
MERGE(bf16)

// A row's mixes, one thread a row: `r = (sum x² / n + eps)^-1/2` from -0; mix `i` is `(w_i · (x · r)) · scale[min(i / s, 2)] +
// base[i]`, or, if `raw`, `((w_i · x) · r) · scale[…] + base[i]`, each product from -0. `pre = sigmoid + mix_eps`, `post = 2 sigmoid`,
// and `comb` a softmax of each row plus `mix_eps`, divided by its column sums plus `mix_eps`, then `rounds - 1` times by its row sums
// and its column sums (columns at least once), each sum from -0.
#define SPLIT(T)                                                                                                                  \
    extern "C" __global__ void split_##T(const void* streams, const float* mix, const float* base, const float* scale,            \
                                         float* pre, float* post, float* comb, u64 rows, u64 s, u64 hidden, float norm_eps,       \
                                         float mix_eps, u64 rounds, u32 raw) {                                                    \
        u64 r = index();                                                                                                          \
        if (r >= rows) return;                                                                                                    \
        const u64 width = s * hidden, at = r * width;                                                                             \
        float squares = -0.0f;                                                                                                    \
        for (u64 j = 0; j < width; ++j) {                                                                                         \
            float v = load_##T(streams, at + j);                                                                                  \
            squares += v * v;                                                                                                     \
        }                                                                                                                         \
        float inverse = 1.0f / sqrtf(squares / (float)width + norm_eps);                                                          \
        float* own = comb + r * s * s;                                                                                            \
        for (u64 m = 0; m < (2 + s) * s; ++m) {                                                                                   \
            float dot = -0.0f;                                                                                                    \
            if (raw) {                                                                                                            \
                for (u64 j = 0; j < width; ++j) dot += mix[m * width + j] * load_##T(streams, at + j);                            \
                dot = dot * inverse;                                                                                              \
            } else {                                                                                                              \
                for (u64 j = 0; j < width; ++j) dot += mix[m * width + j] * (load_##T(streams, at + j) * inverse);                \
            }                                                                                                                     \
            float v = dot * scale[m / s < 2 ? m / s : 2] + base[m];                                                               \
            if (m < s) pre[r * s + m] = sigmoid(v) + mix_eps;                                                                     \
            else if (m < 2 * s) post[r * s + m - s] = 2.0f * sigmoid(v);                                                          \
            else own[m - 2 * s] = v;                                                                                              \
        }                                                                                                                         \
        for (u64 i = 0; i < s; ++i) {                                                                                             \
            float* row = own + i * s;                                                                                             \
            float top = -INFINITY;                                                                                                \
            for (u64 j = 0; j < s; ++j) top = fmaxf(top, row[j]);                                                                 \
            float total = -0.0f;                                                                                                  \
            for (u64 j = 0; j < s; ++j) {                                                                                         \
                row[j] = expf(row[j] - top);                                                                                      \
                total += row[j];                                                                                                  \
            }                                                                                                                     \
            for (u64 j = 0; j < s; ++j) row[j] = row[j] / total + mix_eps;                                                        \
        }                                                                                                                         \
        for (u64 round = 0; round < (rounds > 0 ? rounds : 1); ++round) {                                                         \
            if (round > 0) {                                                                                                      \
                for (u64 i = 0; i < s; ++i) {                                                                                     \
                    float sum = -0.0f;                                                                                            \
                    for (u64 j = 0; j < s; ++j) sum += own[i * s + j];                                                            \
                    for (u64 j = 0; j < s; ++j) own[i * s + j] = own[i * s + j] / (sum + mix_eps);                                \
                }                                                                                                                 \
            }                                                                                                                     \
            for (u64 j = 0; j < s; ++j) {                                                                                         \
                float sum = -0.0f;                                                                                                \
                for (u64 i = 0; i < s; ++i) sum += own[i * s + j];                                                                \
                for (u64 i = 0; i < s; ++i) own[i * s + j] = own[i * s + j] / (sum + mix_eps);                                    \
            }                                                                                                                     \
        }                                                                                                                         \
    }

SPLIT(f32)
SPLIT(bf16)

// Channel `c` of a row's sublayer input before its norm: `T(Σ pre[s] · stream[s])`, in stream order.
#define COLLAPSE(T)                                                                                                               \
    extern "C" __global__ void collapse_##T(const void* streams, const float* pre, void* out, u64 rows, u64 s, u64 hidden) {      \
        u64 i = index();                                                                                                          \
        if (i >= rows * hidden) return;                                                                                           \
        u64 r = i / hidden, c = i % hidden;                                                                                       \
        float sum = pre[r * s] * load_##T(streams, r * s * hidden + c);                                                           \
        for (u64 k = 1; k < s; ++k) sum = sum + pre[r * s + k] * load_##T(streams, (r * s + k) * hidden + c);                     \
        store_##T(out, i, sum);                                                                                                   \
    }

COLLAPSE(f32)
COLLAPSE(bf16)

// Channel `c` of stream `k` of a row after a sublayer: `T(T(T(post[k]) · output) + T(Σ_t T(comb[t][k]) · stream[t]))`, or, if
// `once`, `T(post[k] · output + Σ_t comb[t][k] · stream[t])`; the old streams summed in order.
#define EXPAND(T)                                                                                                                 \
    extern "C" __global__ void expand_##T(const void* streams, const void* output, const float* post, const float* comb,          \
                                          void* next, u64 rows, u64 s, u64 hidden, u32 once) {                                    \
        u64 i = index();                                                                                                          \
        if (i >= rows * s * hidden) return;                                                                                       \
        u64 c = i % hidden, k = (i / hidden) % s, r = i / (s * hidden);                                                           \
        const float* own = comb + r * s * s;                                                                                      \
        if (once) {                                                                                                               \
            float mixed = own[k] * load_##T(streams, r * s * hidden + c);                                                         \
            for (u64 t = 1; t < s; ++t) mixed = mixed + own[t * s + k] * load_##T(streams, (r * s + t) * hidden + c);             \
            float weighed = post[r * s + k] * load_##T(output, r * hidden + c);                                                   \
            store_##T(next, i, weighed + mixed);                                                                                  \
            return;                                                                                                               \
        }                                                                                                                         \
        float mixed = round_##T(own[k]) * load_##T(streams, r * s * hidden + c);                                                  \
        for (u64 t = 1; t < s; ++t) mixed = mixed + round_##T(own[t * s + k]) * load_##T(streams, (r * s + t) * hidden + c);      \
        float weighed = round_##T(round_##T(post[r * s + k]) * load_##T(output, r * hidden + c));                                 \
        store_##T(next, i, weighed + round_##T(mixed));                                                                           \
    }

EXPAND(f32)
EXPAND(bf16)
