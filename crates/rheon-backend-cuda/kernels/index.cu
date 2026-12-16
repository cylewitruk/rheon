// Scores of an index, picks of the best, maxima of blocks and masks of picked blocks, in the CPU backend's arithmetic.

// `v` rounded to `T` if `replay`, else as it is.
#define REPLAYED(T)                                                                                                               \
    __device__ __forceinline__ float replayed_##T(float v, u32 replay) { return replay ? round_##T(v) : v; }

REPLAYED(f32)
REPLAYED(bf16)

// Scores of `rows` rows, from row `row`, of keys `first..first + count` of their sequence, which `keys` holds: `Σ_h w_h · max(s · (q_h
// · k), 0)`, `w_h = weight_h · scale`, `s` the `inner` scale, each `q_h · k` a sum from -0 in channel order, the heads' terms from +0
// in order, all in f32; each product, scaled product, weight, term and the sum rounded to `T` if `replay`. Row `r` scores keys up to
// `counts[r]`, and -inf past them. Row `r`'s scores are at `out + r · stride`. A thread a row and key.
#define INDEX_SCORES(T)                                                                                                           \
    extern "C" __global__ void index_scores_##T(const void* queries, const void* weights, const void* keys, float* out,          \
                                                const u64* counts, u64 row, u64 rows, u64 count, u64 heads, u64 dim, u64 stride, \
                                                u64 first, float scale, float inner, u32 replay) {                                \
        u64 i = index();                                                                                                          \
        if (i >= rows * count) return;                                                                                            \
        u64 r = row + i / count, k = i % count;                                                                                   \
        if (first + k >= counts[r]) {                                                                                             \
            out[r * stride + first + k] = -INFINITY;                                                                              \
            return;                                                                                                               \
        }                                                                                                                         \
        float total = 0.0f;                                                                                                       \
        for (u64 h = 0; h < heads; ++h) {                                                                                         \
            float dot = -0.0f;                                                                                                    \
            for (u64 c = 0; c < dim; ++c) dot += load_##T(queries, (r * heads + h) * dim + c) * load_##T(keys, k * dim + c);      \
            float w = replayed_##T(load_##T(weights, r * heads + h) * scale, replay);                                             \
            float product = replayed_##T(replayed_##T(dot, replay) * inner, replay);                                              \
            total += replayed_##T(w * maximum(product, 0.0f), replay);                                                            \
        }                                                                                                                         \
        out[r * stride + first + k] = replayed_##T(total, replay);                                                                \
    }

INDEX_SCORES(f32)
INDEX_SCORES(bf16)

// -inf at places `from..from + count` of rows `row..row + rows`, rows `stride` apart.
extern "C" __global__ void scores_past(float* out, u64 row, u64 rows, u64 count, u64 stride, u64 from) {
    u64 i = index();
    if (i >= rows * count) return;
    out[(row + i / count) * stride + from + i % count] = -INFINITY;
}

// A value's bits in the order of their values, `-0` below `+0`; not for NaN.
__device__ __forceinline__ u32 total_order(u32 bits) { return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u); }

__device__ __forceinline__ bool not_a_number(u32 bits) { return (bits & 0x7fffffffu) > 0x7f800000u; }

// The largest of each block of `block` values of each row of `width`, by their bits: the CPU's NaN if one isn't a number, `+0` over
// `-0`, -inf if none. A thread a block.
extern "C" __global__ void row_block_max(const u32* x, u32* out, u64 rows, u64 width, u64 block, u64 blocks) {
    u64 i = index();
    if (i >= rows * blocks) return;
    u64 r = i / blocks, from = (i % blocks) * block, to = from + block < width ? from + block : width;
    u32 top = 0xff800000u;
    bool nan = false;
    for (u64 j = from; j < to; ++j) {
        u32 v = x[r * width + j];
        if (not_a_number(v)) nan = true;
        else if (total_order(v) > total_order(top)) top = v;
    }
    out[i] = nan ? 0x7fc00000u : top;
}

#define PICKED_NONE 0xffffffffu

// Marks each block that row `r` picks, of `keep` picks a row, in `marks`, a word a block of `blocks`, zero before: none for a pick of
// none or one past the blocks. A thread a pick.
extern "C" __global__ void mask_mark(const u32* picks, u32* marks, u64 rows, u64 keep, u64 blocks) {
    u64 i = index();
    if (i >= rows * keep) return;
    u32 pick = picks[i];
    if (pick != PICKED_NONE && pick < blocks) atomicExch(&marks[(i / keep) * blocks + pick], 1u);
}

// Each place of each row: 1 if its block of `block` places is marked, else 0. A thread a place.
extern "C" __global__ void mask_places(const u32* marks, unsigned char* out, u64 rows, u64 places, u64 blocks, u64 block) {
    u64 i = index();
    if (i >= rows * places) return;
    out[i] = marks[(i / places) * blocks + (i % places) / block] != 0 ? 1 : 0;
}

// Whether score `a` of place `x` comes before score `b` of place `y`: the higher first, NaN last, the lower place of two equal ones.
__device__ __forceinline__ bool before_place(float a, u32 x, float b, u32 y) {
    if (isnan(a) != isnan(b)) return !isnan(a);
    if (!isnan(a) && a != b) return a > b;
    return x < y;
}

// Each row's best `keep` of its eligible places, best first (`before_place`), then none: its first `min(counts[row], places)` places,
// and of those, if there is a mask, the ones whose byte isn't zero. A thread a row, which inserts each place into its list in order.
extern "C" __global__ void pick_ranked(const float* scores, const u32* counts, const unsigned char* mask, u32* out, u64 rows,
                                       u64 places, u64 keep) {
    const u64 row = index();
    if (row >= rows) return;
    const float* own = scores + row * places;
    const unsigned char* allowed = mask ? mask + row * places : 0;
    u32* picks = out + row * keep;
    const u64 seen = (u64)counts[row] < places ? (u64)counts[row] : places;
    u64 held = 0;
    for (u64 p = 0; p < seen; ++p) {
        if (allowed && allowed[p] == 0) continue;
        u64 at = held;
        while (at > 0 && before_place(own[p], (u32)p, own[picks[at - 1]], picks[at - 1])) --at;
        if (at >= keep) continue;
        for (u64 k = held < keep ? held : keep - 1; k > at; --k) picks[k] = picks[k - 1];
        picks[at] = (u32)p;
        if (held < keep) ++held;
    }
    for (u64 j = held; j < keep; ++j) picks[j] = PICKED_NONE;
}

// What each row reads, at place `places[r]`: if `slots[r]` isn't ALL_ROWS, its row of `ids` (`keep` a row) from `slots[r]`, up to the
// first id it doesn't see, else its first `min(seen, keep)` blocks; the places of each, in order; then its unfinished block's through
// its own if `tail`; then none, `picks` places in all. A thread a row.
#define ALL_ROWS 0xffffffffffffffffull

extern "C" __global__ void expand_blocks(const u32* ids, const u64* places, const u64* slots, u32* out, u64 rows, u64 keep,
                                         u64 block, u64 picks, u32 tail) {
    const u64 r = index();
    if (r >= rows) return;
    const u64 place = places[r], seen = (place + 1) / block;
    u32* own = out + r * picks;
    u64 written = 0;
    const u64 listed = slots[r] == ALL_ROWS ? (seen < keep ? seen : keep) : keep;
    for (u64 i = 0; i < listed; ++i) {
        const u64 id = slots[r] == ALL_ROWS ? i : (u64)ids[slots[r] * keep + i];
        if (id >= seen) break;
        for (u64 j = 0; j < block; ++j) own[written++] = (u32)(id * block + j);
    }
    if (tail) {
        for (u64 p = seen * block; p <= place; ++p) own[written++] = (u32)p;
    }
    for (; written < picks; ++written) own[written] = PICKED_NONE;
}

// A score's key, from its bits alone: in the order of `rheon_core::rank`, higher first, `-0` as `+0`, every NaN one key below -inf.
__device__ __forceinline__ u32 score_key(u32 bits) {
    if (not_a_number(bits)) return 0;
    return total_order((bits & 0x7fffffffu) == 0 ? 0 : bits);
}

// How many of the block's threads before this one have `flag`, and in `all` how many have it: every thread of the block calls it.
// `warps` is shared scratch of a word a warp.
__device__ __forceinline__ u32 block_scan(bool flag, u32* warps, u32* all) {
    const u32 lane = threadIdx.x % 32, warp = threadIdx.x / 32, count = (blockDim.x + 31) / 32;
    const u32 ballot = __ballot_sync(0xffffffffu, flag);
    if (lane == 0) warps[warp] = __popc(ballot);
    __syncthreads();
    u32 before = __popc(ballot & ((1u << lane) - 1u)), total = 0;
    for (u32 w = 0; w < count; ++w) {
        if (w < warp) before += warps[w];
        total += warps[w];
    }
    __syncthreads();
    *all = total;
    return before;
}

// Each row's best `keep` of its eligible places, ascending by place, then none: its first `min(counts[row], places)` places, and of
// those, if there is a mask, the ones whose byte isn't zero. The `keep`-th largest key (`score_key`) is found by four passes of 8 bits
// over a 256-bin histogram; then the places above it and the earliest at it are written in order, a tile of the block's threads at a
// time. A block a row, of a multiple of 32 threads.
extern "C" __global__ void __launch_bounds__(1024)
    pick_best(const float* scores, const u32* counts, const unsigned char* mask, u32* out, u64 places, u64 keep) {
    __shared__ u32 bins[256];
    __shared__ u32 warps[32];
    __shared__ u32 found;
    __shared__ u64 need, taken;
    const u64 row = blockIdx.x;
    const u32 at = threadIdx.x, threads = blockDim.x;
    const u32* own = (const u32*)scores + row * places;
    const unsigned char* allowed = mask ? mask + row * places : 0;
    u32* picks = out + row * keep;
    const u64 seen = (u64)counts[row] < places ? (u64)counts[row] : places;
    if (at == 0) {
        found = 0;
        need = keep;
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (u32 b = at; b < 256; b += threads) bins[b] = 0;
        __syncthreads();
        const u32 prefix = found;
        for (u64 i = at; i < seen; i += threads) {
            if (allowed && allowed[i] == 0) continue;
            const u32 key = score_key(own[i]);
            if (shift == 24 || (key >> (shift + 8)) == (prefix >> (shift + 8))) atomicAdd(&bins[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (at == 0) {
            if (shift == 24) {
                u64 eligible = 0;
                for (u32 b = 0; b < 256; ++b) eligible += bins[b];
                need = need < eligible ? need : eligible;
                taken = need;
            }
            if (need > 0) {
                u64 above = 0;
                int bin = 255;
                for (; bin > 0; --bin) {
                    if (above + bins[bin] >= need) break;
                    above += bins[bin];
                }
                found |= (u32)bin << shift;
                need -= above;
            }
        }
        __syncthreads();
    }
    const u32 cut = found;
    const u64 ties = need, all = taken;
    u64 tied = 0, written = 0;
    for (u64 base = 0; base < seen && written < all; base += threads) {
        const u64 i = base + at;
        const bool eligible = i < seen && (!allowed || allowed[i] != 0);
        const u32 key = eligible ? score_key(own[i]) : 0;
        u32 equal = 0, chosen = 0;
        const u32 tie = block_scan(eligible && key == cut, warps, &equal);
        const bool kept = eligible && (key > cut || (key == cut && tied + tie < ties));
        const u32 place = block_scan(kept, warps, &chosen);
        if (kept) picks[written + place] = (u32)i;
        tied += equal;
        written += chosen;
    }
    for (u64 j = all + at; j < keep; j += threads) picks[j] = PICKED_NONE;
}
