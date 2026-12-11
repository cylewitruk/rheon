// N-gram ids and the keyed gate, in the CPU backend's arithmetic.

// A sequence's token at `place` of its history: its kept tokens' last `real`, then the step's, read through `map` if there is one
// (the step's tokens were checked to be within it).
__device__ __forceinline__ u32 history(const u32* kept, const u32* tokens, const u32* map, u64 context, u64 real, u64 place) {
    if (place < real) return kept[context - real + place];
    u32 token = tokens[place - real];
    return map ? map[token] : token;
}

// The ids of row `at` of a sequence's step, a thread a row, as `NGramHash` says: for each `m` from 2 to `n`, the tokens shifted by up
// to `m - 1` (`fill` past the first known one, or over a `stop` if `stops`) times their multipliers, `xor`ed, then for each of that
// `m`'s tables the remainder by its size plus its offset; in `u64`, which wraps. `hash` holds the `n` multipliers, then the tables'
// sizes, then their offsets.
extern "C" __global__ void ngram_ids(const u32* tokens, const u32* kept, const u32* map, const u64* hash, u32* out, u64 rows, u64 n,
                                     u64 tables, u64 context, u64 real, u32 fill, u32 stop, u32 stops) {
    u64 at = index();
    if (at >= rows) return;
    const u64 ids = (n - 1) * tables;
    const u64 *multipliers = hash, *sizes = hash + n, *offsets = sizes + ids;
    const u64 place = real + at;
    u64 mixed = (u64)history(kept, tokens, map, context, real, place) * multipliers[0];
    bool ended = false;
    u32* own = out + at * ids;
    for (u64 m = 2; m <= n; ++m) {
        const u64 shift = m - 1;
        u32 token = fill;
        if (shift <= place) {
            const u32 prior = history(kept, tokens, map, context, real, place - shift);
            ended = ended || (stops && prior == stop);
            token = ended ? fill : prior;
        }
        mixed ^= (u64)token * multipliers[m - 1];
        for (u64 t = 0; t < tables; ++t) {
            const u64 table = (m - 2) * tables + t;
            own[table] = (u32)(mixed % sizes[table] + offsets[table]);
        }
    }
}

// A sequence's last `context` tokens after its first `real + k` known ones, zeros before the first: token `x` of slot `y`, a thread
// each, where slot `y` holds those after the step's row `y` (`k = y + 1`) if `every_row`, else after its `count` rows.
extern "C" __global__ void ngram_kept(const u32* tokens, const u32* kept, const u32* map, u32* next, u64 slots, u64 context, u64 real,
                                      u64 count, u32 every_row) {
    u64 i = index();
    if (i >= slots * context) return;
    const u64 x = i % context, y = i / context;
    const u64 end = real + (every_row ? y + 1 : count);
    next[i] = end + x < context ? 0u : history(kept, tokens, map, context, real, end + x - context);
}

// Stream `s` of a row plus the row's value, gated by the stream's key, a block a row and stream: thread 0 sums `s · w · key`, `s²` and
// `key²` in channel order from -0, `d = dot · (r(s) · r(key)) · scale`, `r(v) = 1 / sqrt(Σ v² / width + eps)`, the gate
// `sigmoid(copysign(sqrt(max(|d|, least)), d))` (`least` the gate's floor); then each thread writes channels `T(s + g · value)`. A row
// of `keyed` is each stream's key, then the value.
#define KEYED_GATE(T)                                                                                                             \
    extern "C" __global__ void keyed_gate_##T(const float* weights, const void* keyed, const void* streams, void* out, u64 width, \
                                              u64 count, float eps, float least, float scale) {                                   \
        __shared__ float gate;                                                                                                    \
        const u64 row = blockIdx.x / count, stream = blockIdx.x % count;                                                          \
        const u64 first = blockIdx.x * width;                                                                                     \
        const u64 key = (row * (count + 1) + stream) * width, value = (row * (count + 1) + count) * width;                        \
        const float* w = weights + stream * width;                                                                                \
        if (threadIdx.x == 0) {                                                                                                   \
            float dot = -0.0f, own = -0.0f, keys = -0.0f;                                                                         \
            for (u64 i = 0; i < width; ++i) {                                                                                     \
                const float s = load_##T(streams, first + i), k = load_##T(keyed, key + i);                                       \
                dot += s * w[i] * k;                                                                                              \
                own += s * s;                                                                                                     \
                keys += k * k;                                                                                                    \
            }                                                                                                                     \
            const float n = (float)width;                                                                                         \
            const float r = 1.0f / sqrtf(own / n + eps), q = 1.0f / sqrtf(keys / n + eps);                                        \
            const float d = dot * (r * q) * scale;                                                                                \
            gate = sigmoid(copysignf(sqrtf(maximum(fabsf(d), least)), d));                                                        \
        }                                                                                                                         \
        __syncthreads();                                                                                                          \
        for (u64 i = threadIdx.x; i < width; i += blockDim.x) {                                                                   \
            store_##T(out, first + i, load_##T(streams, first + i) + gate * load_##T(keyed, value + i));                          \
        }                                                                                                                         \
    }

KEYED_GATE(f32)
KEYED_GATE(bf16)
