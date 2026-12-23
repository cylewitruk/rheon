// Stream checked picks in order, with one warp owning one or two heads.
// Keep one tile of the output per lane. Larger heads repeat the full dot for
// each tile, so no head size requires allocating the table of weights.
template<class T, int Heads>
__device__ __forceinline__ void stream_heads(const void* queries, const u64* spans, const u32* picks,
                                             u64 picked, const u64* counts, void* out, u64 heads,
                                             u64 width, float scale) {
    constexpr int Channels = 16;
    constexpr int Tile = Channels * 32;
    u64 tiles = (width + Tile - 1) / Tile;
    u64 groups = (heads + Heads - 1) / Heads;
    u64 group = blockIdx.x / tiles;
    u64 row = group / groups;
    u64 first = (group % groups) * Heads;
    u64 start = (blockIdx.x % tiles) * Tile;
    const void* keys = (const void*)spans[row];
    float top[Heads], total[Heads] = {}, sums[Heads][Channels] = {};
    #pragma unroll
    for (int h = 0; h < Heads; ++h) top[h] = -INFINITY;

    for (u64 p = 0; p < counts[row]; ++p) {
        u64 key = (u64)picks[row * picked + p] * width;
        float dot[Heads] = {}, values[Channels] = {};
        for (u64 base = 0; base < width; base += Tile) {
            #pragma unroll
            for (int i = 0; i < Channels; ++i) {
                u64 c = base + i * 32 + threadIdx.x;
                if (c >= width) continue;
                float v = T::load(keys, key + c);
                if (base == start) values[i] = v;
                #pragma unroll
                for (int h = 0; h < Heads; ++h) {
                    if (first + h >= heads) continue;
                    u64 q = (row * heads + first + h) * width;
                    dot[h] += (scale * T::load(queries, q + c)) * v;
                }
            }
        }

        #pragma unroll
        for (int h = 0; h < Heads; ++h) {
            if (first + h >= heads) continue;
            float score = reductions::sum(dot[h]);
            // Zero mass still multiplies each value, including infinities.
            // Avoid subtracting two negative infinities before the first finite score.
            if (top[h] == -INFINITY && score == -INFINITY) {
                #pragma unroll
                for (int i = 0; i < Channels; ++i) sums[h][i] += 0.0f * values[i];
                continue;
            }
            float next = fmaxf(top[h], score);
            float keep = expf(top[h] - next);
            float add = expf(score - next);
            // Normalize before multiplying the values. An unnormalized
            // numerator can overflow even when the weighted mean is finite.
            float previous = total[h] * keep;
            total[h] = previous + add;
            keep = previous / total[h];
            add /= total[h];
            top[h] = next;
            #pragma unroll
            for (int i = 0; i < Channels; ++i)
                sums[h][i] = sums[h][i] * keep + add * values[i];
        }
    }
    #pragma unroll
    for (int h = 0; h < Heads; ++h) {
        if (first + h >= heads) continue;
        u64 target = (row * heads + first + h) * width;
        #pragma unroll
        for (int i = 0; i < Channels; ++i) {
            u64 c = start + i * 32 + threadIdx.x;
            if (c < width)
                T::store(out, target + c, counts[row] && total[h] == 0.0f ? __uint_as_float(0x7fc00000u) : sums[h][i]);
        }
    }
}

#define STREAM(NAME, T, H) \
extern "C" __global__ void NAME##_##T(const void* q, const u64* spans, const u32* picks, u64 picked, \
                                      const u64* counts, void* out, u64 heads, u64 width, float scale) { \
    stream_heads<Channel_##T, H>(q, spans, picks, picked, counts, out, heads, width, scale); \
}
STREAM(stream, f32, 1)
STREAM(stream, bf16, 1)
STREAM(paired, f32, 2)
STREAM(paired, bf16, 2)
