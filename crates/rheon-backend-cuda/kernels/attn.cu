// Rotation by position, and reading keys and values (attention), in the CPU backend's arithmetic.

// Each head of each row, its first `2 half` channels turned by `place · frequencies[i]`: the angle is the f32 product, its sine and
// cosine are taken in f64 and rounded to f32; `first cos - second sin` and `second cos + first sin`, in f32. Other channels pass.
#define ROTATE(T)                                                                                                                 \
    extern "C" __global__ void rotate_##T(const void* x, const float* frequencies, const u64* places, void* out, u64 rows,       \
                                          u64 heads, u64 dim, u64 half) {                                                         \
        u64 i = index();                                                                                                          \
        if (i >= rows * heads * dim) return;                                                                                      \
        u64 r = i / (heads * dim), c = i % dim, head = i - c;                                                                     \
        float v = load_##T(x, i);                                                                                                 \
        if (c < 2 * half) {                                                                                                       \
            u64 pair = c % half;                                                                                                  \
            double angle = (double)((float)places[r] * frequencies[pair]);                                                        \
            float sine = (float)sin(angle), cosine = (float)cos(angle);                                                           \
            float first = load_##T(x, head + pair), second = load_##T(x, head + half + pair);                                     \
            v = c < half ? first * cosine - second * sine : second * cosine + first * sine;                                       \
        }                                                                                                                         \
        store_##T(out, i, v);                                                                                                     \
    }

ROTATE(f32)
ROTATE(bf16)

// What a step does to a score.
#define STEP_EACH 0
#define STEP_OFFSET 1
#define STEP_DISTANCE 2

// How many places a key is before its row, below zero after it.
__device__ __forceinline__ float distance(u64 row, u64 key) {
    float far = (float)(row > key ? row - key : key - row);
    return key > row ? -far : far;
}

// What a row reads: reads `starts[r]` to `starts[r + 1]` of `ranges`, each `[begin, end)` of its sequence's keys' rows; the row is at
// `places[r]` in its sequence, and key row `k` at `firsts[r] + k`. Its sequence's keys and values are at the addresses of its spans.
struct Reads {
    const u32* starts;
    const u32* ranges;
    const u64* places;
    const u64* firsts;
};

// Steps from scores to weights: `count` of them, each with its kind, unary code and limits, its three settings, and for offsets and
// distances a value per head.
struct Steps {
    u32 count;
    const u32* kinds;
    const u32* codes;
    const u32* limits;
    const float* settings;
    const float* per_head;
};

__device__ __forceinline__ float stepped(const Steps* steps, float score, u64 head, u64 heads, float distance) {
    for (u32 s = 0; s < steps->count; ++s) {
        switch (steps->kinds[s]) {
            case STEP_EACH:
                score = unary(steps->codes[s], score, steps->settings[3 * (u64)s], steps->settings[3 * (u64)s + 1],
                              steps->settings[3 * (u64)s + 2], steps->limits[s]);
                break;
            case STEP_OFFSET: score = score + steps->per_head[(u64)s * heads + head]; break;
            case STEP_DISTANCE: score = score + steps->per_head[(u64)s * heads + head] * distance; break;
        }
    }
    return score;
}

// The weights of one head of one row, into `weights` from `at[r] + head · reads`: the softmax of the scores `scale (query · key)` after
// the steps, and the sink if there is one, without the sink's: terms `exp(v - top)` in f32 then f64, summed in f64 in order.
#define ATTEND_WEIGHTS(T)                                                                                                         \
    extern "C" __global__ void attend_weights_##T(const void* queries, const u64* key_spans, const u32* starts,                 \
                                                  const u32* ranges, const u64* places, const u64* firsts, u32 count_steps,       \
                                                  const u32* kinds, const u32* codes, const u32* limits, const float* settings,   \
                                                  const float* per_head, const float* sinks, double* weights, const u64* at,      \
                                                  u64 rows, u64 heads, u64 key_heads, u64 width, float scale) {                   \
        Reads reads = {starts, ranges, places, firsts};                                                                           \
        Steps steps = {count_steps, kinds, codes, limits, settings, per_head};                                                    \
        u64 i = index();                                                                                                          \
        if (i >= rows * heads) return;                                                                                            \
        u64 r = i / heads, head = i % heads, kh = head / (heads / key_heads);                                                     \
        u64 query = (r * heads + head) * width;                                                                                   \
        const void* keys = (const void*)key_spans[r];                                                                             \
        u64 count = 0;                                                                                                            \
        for (u32 g = reads.starts[r]; g < reads.starts[r + 1]; ++g) count += reads.ranges[2 * (u64)g + 1] - reads.ranges[2 * (u64)g];      \
        double* own = weights + at[r] + head * count;                                                                             \
        float top = -INFINITY;                                                                                                    \
        u64 j = 0;                                                                                                                \
        for (u32 pass = 0; pass < 2; ++pass) {                                                                                    \
            j = 0;                                                                                                                \
            for (u32 g = reads.starts[r]; g < reads.starts[r + 1]; ++g) {                                                         \
                for (u32 k = reads.ranges[2 * (u64)g]; k < reads.ranges[2 * (u64)g + 1]; ++k, ++j) {                                        \
                    float dot = -0.0f;                                                                                            \
                    for (u64 c = 0; c < width; ++c) {                                                                             \
                        dot += load_##T(queries, query + c) * load_##T(keys, ((u64)k * key_heads + kh) * width + c);              \
                    }                                                                                                             \
                    float far = distance(reads.places[r], reads.firsts[r] + k);                                                   \
                    float v = stepped(&steps, scale * dot, head, heads, far);                                                     \
                    if (pass == 0) top = fmaxf(top, v);                                                                           \
                    else own[j] = (double)expf(v - top);                                                                          \
                }                                                                                                                 \
            }                                                                                                                     \
            if (pass == 0 && sinks) top = fmaxf(top, sinks[head]);                                                                \
        }                                                                                                                         \
        double total = -0.0;                                                                                                      \
        for (u64 n = 0; n < count; ++n) total += own[n];                                                                          \
        if (sinks) total += (double)expf(sinks[head] - top);                                                                      \
        for (u64 n = 0; n < count; ++n) own[n] = own[n] / total;                                                                  \
    }

ATTEND_WEIGHTS(f32)
ATTEND_WEIGHTS(bf16)

// Channel `c` of one head of one row: the sum, from +0 in f64, of each weight times its value, rounded from f64 to T.
#define ATTEND_VALUES(T)                                                                                                          \
    extern "C" __global__ void attend_values_##T(const u64* value_spans, const u32* starts, const u32* ranges,                   \
                                                 const double* weights,                                                           \
                                                 const u64* at, void* out, u64 rows, u64 heads, u64 key_heads, u64 width) {       \
        Reads reads = {starts, ranges, 0, 0};                                                                                     \
        u64 i = index();                                                                                                          \
        if (i >= rows * heads * width) return;                                                                                    \
        u64 r = i / (heads * width), head = (i / width) % heads, c = i % width, kh = head / (heads / key_heads);                 \
        u64 count = 0;                                                                                                            \
        for (u32 g = reads.starts[r]; g < reads.starts[r + 1]; ++g) count += reads.ranges[2 * (u64)g + 1] - reads.ranges[2 * (u64)g];      \
        const double* own = weights + at[r] + head * count;                                                                       \
        const void* values = (const void*)value_spans[r];                                                                         \
        double sum = 0.0;                                                                                                         \
        u64 j = 0;                                                                                                                \
        for (u32 g = reads.starts[r]; g < reads.starts[r + 1]; ++g) {                                                             \
            for (u32 k = reads.ranges[2 * (u64)g]; k < reads.ranges[2 * (u64)g + 1]; ++k, ++j) {                                            \
                sum += own[j] * (double)load_##T(values, ((u64)k * key_heads + kh) * width + c);                                  \
            }                                                                                                                     \
        }                                                                                                                         \
        store_##T(out, i, wide_##T(sum));                                                                                         \
    }

ATTEND_VALUES(f32)
ATTEND_VALUES(bf16)
