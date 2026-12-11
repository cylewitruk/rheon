// Latent attention and its pooled index, in the CPU backend's Native arithmetic.
//
// Each row reads a list of keys: every key up to its own, or, where the index chooses, the blocks it picked, best first, then its
// unfinished block. A row's key `j` is found by `key_of`.

// `x` as `[a, b, width]`, into `out` as `[b, a, width]`.
#define PERMUTE(T)                                                                                                                \
    extern "C" __global__ void permute_##T(const void* x, void* out, u64 a, u64 b, u64 width) {                                  \
        u64 i = index();                                                                                                          \
        if (i >= a * b * width) return;                                                                                           \
        u64 c = i % width, j = (i / width) % b, k = i / (width * b);                                                              \
        store_##T(out, (j * a + k) * width + c, load_##T(x, i));                                                                  \
    }

PERMUTE(f32)
PERMUTE(bf16)

// `T(weight · ((x - mean) · r) + bias)` of each row, `r = (variance + 1e-6)^-1/2`; the mean and variance are sums from -0 in order,
// divided by the width.
#define LAYER_NORM(T)                                                                                                             \
    extern "C" __global__ void layer_norm_##T(const void* x, const float* weight, const float* bias, void* out, u64 rows,       \
                                              u64 width) {                                                                        \
        u64 r = index();                                                                                                          \
        if (r >= rows) return;                                                                                                    \
        const u64 at = r * width;                                                                                                 \
        float sum = -0.0f;                                                                                                        \
        for (u64 c = 0; c < width; ++c) sum += load_##T(x, at + c);                                                               \
        float mean = sum / (float)width;                                                                                          \
        float squares = -0.0f;                                                                                                    \
        for (u64 c = 0; c < width; ++c) {                                                                                         \
            float d = load_##T(x, at + c) - mean;                                                                                 \
            squares += d * d;                                                                                                     \
        }                                                                                                                         \
        float inverse = 1.0f / sqrtf(squares / (float)width + 1e-6f);                                                             \
        for (u64 c = 0; c < width; ++c) {                                                                                         \
            store_##T(out, at + c, weight[c] * ((load_##T(x, at + c) - mean) * inverse) + bias[c]);                               \
        }                                                                                                                         \
    }

LAYER_NORM(f32)
LAYER_NORM(bf16)

// A pooled block's logit of position `p`, channel `c`: its gate plus its offset, or +0 without offsets.
__device__ __forceinline__ float pool_logit(const void* gates, u32 kind, const float* offsets, u64 first, u64 p, u64 dim, u64 c) {
    return load_kind(gates, (first + p) * dim + c, kind) + (offsets ? offsets[p * dim + c] : 0.0f);
}

// Channel `c` of each of `blocks` blocks of `block` positions: `T(softmax(gate + offset) · value)` over the block's positions, values
// and gates bf16 if `bf16_inputs`, else f32, no offsets adding +0; the softmax's top a max from -inf, its sum from -0 and the weighted
// sum from `from`, in order.
#define POOL(T)                                                                                                                   \
    extern "C" __global__ void pool_##T(const void* values, const void* gates, u32 bf16_inputs, const float* offsets, float from,  \
                                        void* out, u64 blocks, u64 block, u64 dim) {                                              \
        u64 i = index();                                                                                                          \
        if (i >= blocks * dim) return;                                                                                            \
        u64 b = i / dim, c = i % dim, first = b * block;                                                                          \
        u32 kind = bf16_inputs ? KIND_BF16 : KIND_F32;                                                                            \
        float top = -INFINITY;                                                                                                    \
        for (u64 p = 0; p < block; ++p) top = fmaxf(top, pool_logit(gates, kind, offsets, first, p, dim, c));                     \
        float total = -0.0f;                                                                                                      \
        for (u64 p = 0; p < block; ++p) total += expf(pool_logit(gates, kind, offsets, first, p, dim, c) - top);                  \
        float sum = from;                                                                                                         \
        for (u64 p = 0; p < block; ++p) {                                                                                         \
            float weight = expf(pool_logit(gates, kind, offsets, first, p, dim, c) - top) / total;                                \
            sum += weight * load_kind(values, (first + p) * dim + c, kind);                                                       \
        }                                                                                                                         \
        store_##T(out, i, sum);                                                                                                   \
    }

POOL(f32)
POOL(bf16)

// What each row reads: `places[r]` is its place, so it has `places[r] + 1` positions; its sequence's latents are at the address
// `spans[r]`. If `picks[r]` is not ALL, the row is chooser `slots[r]`, and reads the blocks `chosen[slots[r] · most ..][.. picks[r]]`,
// best first, then its unfinished block if `tail`.
#define ALL 0xffffffffu

struct Rows {
    const u64* places;
    const u32* picks;
    const u64* slots;
    const u32* chosen;
    u32 most;
    u64 block;
};

// The latent row, of its sequence's, of the `j`th key that row `r` reads.
__device__ __forceinline__ u64 key_of(const Rows* rows, u64 r, u64 j) {
    u32 picks = rows->picks[r];
    if (picks == ALL) return j;
    u64 picked = (u64)picks * rows->block;
    if (j < picked) return (u64)rows->chosen[rows->slots[r] * rows->most + j / rows->block] * rows->block + j % rows->block;
    u64 n = rows->places[r] + 1;
    return n - n % rows->block + (j - picked);
}

// Block `b`'s score for chooser `c`, row `choosers[c]`, whose sequence's pooled keys are at `pooled_spans[r]`, if the block is
// complete: over the index heads, from -0, of
// `(weight · head_scale) · maximum(scale · (query · key), 0)`, each dot product from -0.
#define BLOCK_SCORES(T)                                                                                                           \
    extern "C" __global__ void block_scores_##T(const void* queries, const void* weights, const u64* pooled_spans,               \
                                                const u64* places, const u64* choosers, float* scores, u64 count,                 \
                                                u64 most_blocks, u64 heads, u64 dim, u64 block, float head_scale, float scale) {  \
        u64 i = index();                                                                                                          \
        if (i >= count * most_blocks) return;                                                                                     \
        u64 r = choosers[i / most_blocks], b = i % most_blocks;                                                                   \
        if (b >= (places[r] + 1) / block) return;                                                                                 \
        const void* pooled = (const void*)pooled_spans[r];                                                                        \
        const u64 key = b * dim;                                                                                                  \
        float score = -0.0f;                                                                                                      \
        for (u64 h = 0; h < heads; ++h) {                                                                                         \
            float dot = -0.0f;                                                                                                    \
            for (u64 c = 0; c < dim; ++c) dot += load_##T(queries, (r * heads + h) * dim + c) * load_##T(pooled, key + c);        \
            score += (load_##T(weights, r * heads + h) * head_scale) * maximum(dot * scale, 0.0f);                                \
        }                                                                                                                         \
        scores[i] = score;                                                                                                        \
    }

BLOCK_SCORES(f32)
BLOCK_SCORES(bf16)

// Whether score `a` of block `x` comes before score `b` of block `y`: the higher first, NaN last, the lower block of two equal ones.
__device__ __forceinline__ bool before_block(float a, u32 x, float b, u32 y) {
    if (isnan(a) != isnan(b)) return !isnan(a);
    if (!isnan(a) && a != b) return a > b;
    return x < y;
}

// The best `most` complete blocks of chooser `c`, row `choosers[c]`, in order, into `chosen` from `c · most`. Block numbers fit a
// `u32`, as checked when recorded.
extern "C" __global__ void block_choice(const float* scores, const u64* places, const u64* choosers, u32* chosen, u64 count,
                                        u64 most_blocks, u32 most, u64 block) {
    u64 c = index();
    if (c >= count) return;
    u64 blocks = (places[choosers[c]] + 1) / block;
    u32 held = 0;
    u32* own = chosen + c * most;
    const float* row = scores + c * most_blocks;
    for (u64 b = 0; b < blocks; ++b) {
        u32 at = held;
        while (at > 0 && before_block(row[b], (u32)b, row[own[at - 1]], own[at - 1])) --at;
        if (at >= most) continue;
        for (u32 k = held < most ? held : most - 1; k > at; --k) own[k] = own[k - 1];
        own[at] = (u32)b;
        if (held < most) ++held;
    }
}

// The weights of one head of one row, into `weights` from `at[r] + head · count[r]`: the softmax of `(scale · query) · key` over the
// keys it reads, all `f32`; the top a max from -inf, the sum and dot products from -0.
#define LATENT_WEIGHTS(T)                                                                                                         \
    extern "C" __global__ void latent_weights_##T(const void* queries, const u64* spans, const u64* places, const u32* picks,     \
                                                  const u64* slots, const u32* chosen, u32 most, u64 block,                       \
                                                  const u64* counts,                                                              \
                                                  const u64* at, float* weights, u64 rows, u64 heads, u64 width, float scale) {   \
        Rows reads = {places, picks, slots, chosen, most, block};                                                             \
        u64 i = index();                                                                                                          \
        if (i >= rows * heads) return;                                                                                            \
        u64 head = i / rows, r = i % rows, count = counts[r];                                                                     \
        const u64 query = (head * rows + r) * width;                                                                              \
        const void* latents = (const void*)spans[r];                                                                              \
        float* own = weights + at[r] + head * count;                                                                              \
        float top = -INFINITY;                                                                                                    \
        for (u64 j = 0; j < count; ++j) {                                                                                         \
            const u64 key = key_of(&reads, r, j) * width;                                                                         \
            float dot = -0.0f;                                                                                                    \
            for (u64 c = 0; c < width; ++c) dot += (scale * load_##T(queries, query + c)) * load_##T(latents, key + c);           \
            own[j] = dot;                                                                                                         \
            top = fmaxf(top, dot);                                                                                                \
        }                                                                                                                         \
        float total = -0.0f;                                                                                                      \
        for (u64 j = 0; j < count; ++j) {                                                                                         \
            own[j] = expf(own[j] - top);                                                                                          \
            total += own[j];                                                                                                      \
        }                                                                                                                         \
        for (u64 j = 0; j < count; ++j) own[j] = own[j] / total;                                                                  \
    }

LATENT_WEIGHTS(f32)
LATENT_WEIGHTS(bf16)

// Channel `c` of one head of one row, into `out` as `[heads, rows, width]`: `T(Σ weight · key)` from +0 in `f32`, in order.
#define LATENT_VALUES(T)                                                                                                          \
    extern "C" __global__ void latent_values_##T(const u64* spans, const u64* places, const u32* picks, const u64* slots,        \
                                                 const u32* chosen, u32 most, u64 block, const u64* counts,                       \
                                                 const u64* at,                                                                   \
                                                 const float* weights, void* out, u64 rows, u64 heads, u64 width) {               \
        Rows reads = {places, picks, slots, chosen, most, block};                                                             \
        u64 i = index();                                                                                                          \
        if (i >= rows * heads * width) return;                                                                                    \
        u64 c = i % width, r = (i / width) % rows, head = i / (width * rows), count = counts[r];                                  \
        const float* own = weights + at[r] + head * count;                                                                        \
        const void* latents = (const void*)spans[r];                                                                              \
        float sum = 0.0f;                                                                                                         \
        for (u64 j = 0; j < count; ++j) sum += own[j] * load_##T(latents, key_of(&reads, r, j) * width + c);                      \
        store_##T(out, i, sum);                                                                                                   \
    }

LATENT_VALUES(f32)
LATENT_VALUES(bf16)
