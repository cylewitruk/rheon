// Latent attention and its pooled index, and latent reads by picks, in the CPU backend's Native arithmetic.
//
// The whole op's row reads a list of keys: every key up to its own, or, where the index chooses, the blocks it picked, best first, then
// its unfinished block, as `latent_picks` writes them.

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

// What each row of the whole op reads: `places[r]` is its place, so it has `places[r] + 1` positions. If `picks[r]` is not ALL, the
// row reads the blocks `chosen[r · most ..][.. picks[r]]`, best first, then its unfinished block if `tail`.
#define ALL 0xffffffffu

struct Rows {
    const u64* places;
    const u32* picks;
    const u32* chosen;
    u32 most;
    u64 block;
};

// The latent row, of its sequence's, of the `j`th key that row `r` reads.
__device__ __forceinline__ u64 key_of(const Rows* rows, u64 r, u64 j) {
    u32 picks = rows->picks[r];
    if (picks == ALL) return j;
    u64 picked = (u64)picks * rows->block;
    if (j < picked) return (u64)rows->chosen[r * rows->most + j / rows->block] * rows->block + j % rows->block;
    u64 n = rows->places[r] + 1;
    return n - n % rows->block + (j - picked);
}

// Each row's places that the whole op reads, `width` a row: its first `counts[r]` keys, then UNPICKED.
extern "C" __global__ void latent_picks(const u64* places, const u32* picks, const u32* chosen, u32 most, u64 block, const u64* counts,
                                        u32* out, u64 rows, u64 width) {
    Rows reads = {places, picks, chosen, most, block};
    u64 i = index();
    if (i >= rows * width) return;
    u64 r = i / width, j = i % width;
    out[i] = j < counts[r] ? (u32)key_of(&reads, r, j) : ALL;
}

// A latent read's row `r` reads the keys of its picks `picks[r · width ..][.. counts[r]]`, places of its sequence's latents, which are at
// the address `spans[r]`. Queries and the output are rows of heads of `width` values each.

// The weights of one head of one row, into `weights` from `at[r] + head · count[r]`: the softmax of `(scale · query) · key` over the
// keys it reads, all `f32`; the top a max from -inf, the sum and dot products from -0.
#define LATENT_WEIGHTS(T)                                                                                                         \
    extern "C" __global__ void latent_weights_##T(const void* queries, const u64* spans, const u32* picks, u64 picked,          \
                                                  const u64* counts, const u64* at, float* weights, u64 rows, u64 heads,          \
                                                  u64 width, float scale) {                                                       \
        u64 i = index();                                                                                                          \
        if (i >= rows * heads) return;                                                                                            \
        u64 head = i / rows, r = i % rows, count = counts[r];                                                                     \
        const u64 query = (r * heads + head) * width;                                                                             \
        const void* latents = (const void*)spans[r];                                                                              \
        const u32* own_picks = picks + r * picked;                                                                                \
        float* own = weights + at[r] + head * count;                                                                              \
        float top = -INFINITY;                                                                                                    \
        for (u64 j = 0; j < count; ++j) {                                                                                         \
            const u64 key = (u64)own_picks[j] * width;                                                                            \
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

// Channel `c` of one head of one row: `T(Σ weight · key)` from +0 in `f32`, in order.
#define LATENT_VALUES(T)                                                                                                          \
    extern "C" __global__ void latent_values_##T(const u64* spans, const u32* picks, u64 picked, const u64* counts, const u64* at, \
                                                 const float* weights, void* out, u64 rows, u64 heads, u64 width) {               \
        u64 i = index();                                                                                                          \
        if (i >= rows * heads * width) return;                                                                                    \
        u64 c = i % width, r = (i / width) % rows, head = i / (width * rows), count = counts[r];                                  \
        const float* own = weights + at[r] + head * count;                                                                        \
        const void* latents = (const void*)spans[r];                                                                              \
        const u32* own_picks = picks + r * picked;                                                                                \
        float sum = 0.0f;                                                                                                         \
        for (u64 j = 0; j < count; ++j) sum += own[j] * load_##T(latents, (u64)own_picks[j] * width + c);                         \
        store_##T(out, (r * heads + head) * width + c, sum);                                                                      \
    }

LATENT_VALUES(f32)
LATENT_VALUES(bf16)
