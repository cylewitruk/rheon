// Four independent accumulators reuse each weight in the original channel order.
template<class T>
__device__ void dense_rows(const void* x, const void* w, u32 kind, const float* bias, void* out, u64 rows,
                           u64 inputs, u64 outputs, u64 x_stride, u64 out_stride) {
    u64 i = index(), first = i / outputs * 4, o = i % outputs;
    if (first >= rows) return;
    float sums[4] = {-0.0f, -0.0f, -0.0f, -0.0f};
    for (u64 c = 0; c < inputs; ++c) {
        float weight = load_kind(w, o * inputs + c, kind);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            if (first + j < rows) sums[j] += weight * T::load(x, (first + j) * x_stride + c);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        if (first + j < rows) T::store(out, (first + j) * out_stride + o, bias ? sums[j] + bias[o] : sums[j]);
}

// One warp per query head. Each lane scores different keys, retaining channel
// order. Only lane zero performs the ordered softmax reductions.
template<class T, class Weight>
__device__ void score_keys(const void* q, const u64* spans, const Reads& reads, const Steps& steps,
                           Weight* own, u64 r, u64 h, u64 heads, u64 khs, u64 width, float scale) {
    u64 kh = h / (heads / khs), first = 0;
    for (u32 g = reads.starts[r]; g < reads.starts[r + 1]; ++g) {
        u64 begin = reads.ranges[2ull * g], end = reads.ranges[2ull * g + 1];
        for (u64 k = begin + threadIdx.x; k < end; k += 32) {
            float dot = -0.0f;
            for (u64 c = 0; c < width; ++c)
                dot += T::load(q, (r * heads + h) * width + c) *
                       T::load((const void*)spans[g], (k * khs + kh) * width + c);
            float far = distance(reads.places[r], reads.firsts[g] + k);
            own[first + k - begin] = stepped(&steps, scale * dot, h, heads, far);
        }
        first += end - begin;
    }
    __syncwarp();
}

// Store the rescale only at a block's last valid pick. Gaps in the logical
// slots affect group boundaries even though they occupy no weight storage.
struct BlockWeight {
    float value, rescale;
    __device__ void operator=(float score) { value = score; rescale = -1.0f; }
};

__device__ float block_softmax(BlockWeight* own, u64 n, const u64* blocks, u32 kind, const float* sinks, u64 h) {
    if (!n) return 1.0f;
    float largest = -1e30f, denominator = 0.0f;
    for (u64 begin = 0; begin < n;) {
        float top = largest;
        u64 end = begin;
        while (end < n && blocks[begin] == blocks[end]) {
            top = maximum(top, own[end].value);
            ++end;
        }
        float rescale = expf(largest - top), sum = -0.0f;
        for (u64 j = begin; j < end; ++j) {
            float v = expf(own[j].value - top);
            sum += v;
            own[j].value = round_kind(v, kind);
        }
        own[end - 1].rescale = rescale;
        denominator = rescale * denominator + sum;
        largest = top;
        begin = end;
    }
    if (sinks) denominator += expf(sinks[h] - largest);
    return denominator;
}

#define SCORE_INPUTS const void* q, const u64* spans, const u32* starts, const u32* ranges, const u64* places, \
    const u64* firsts, u32 count, const u32* kinds, const u32* codes, const u32* limits, const float* settings, \
    const float* per_head, const float* sinks
#define SCORE_SHAPE const u64* at, u64 rows, u64 heads, u64 khs, u64 width, float scale
#define SCORES(T) \
    Reads reads = {starts, ranges, places, firsts}; \
    Steps steps = {count, kinds, codes, limits, settings, per_head}; \
    u64 r = blockIdx.x / heads, h = blockIdx.x % heads; \
    u64 n = read_count(&reads, r); \
    auto* own = weights + at[r] + h * n; \
    score_keys<Channel_##T>(q, spans, reads, steps, own, r, h, heads, khs, width, scale)

#define PARALLEL(T) \
extern "C" __global__ void dense_rows_##T(const void* x, const void* w, u32 kind, const float* bias, void* out, \
                                          u64 rows, u64 inputs, u64 outputs, u64 xs, u64 ys) { \
    dense_rows<Channel_##T>(x, w, kind, bias, out, rows, inputs, outputs, xs, ys); \
} \
extern "C" __global__ void warp_weights_##T(SCORE_INPUTS, double* weights, SCORE_SHAPE, double* norms) { \
    SCORES(T); \
    __shared__ float top; \
    __shared__ double total; \
    if (!threadIdx.x) { \
        top = -INFINITY; \
        for (u64 j = 0; j < n; ++j) top = fmaxf(top, (float)own[j]); \
        if (sinks) top = fmaxf(top, sinks[h]); \
    } \
    __syncwarp(); \
    for (u64 j = threadIdx.x; j < n; j += 32) own[j] = (double)expf((float)own[j] - top); \
    __syncwarp(); \
    if (!threadIdx.x) { \
        total = -0.0; \
        for (u64 j = 0; j < n; ++j) total += own[j]; \
        if (sinks) total += (double)expf(sinks[h] - top); \
        if (norms) { norms[2*(r*heads+h)] = top; norms[2*(r*heads+h)+1] = total; } \
    } \
    __syncwarp(); \
    for (u64 j = threadIdx.x; j < n; j += 32) own[j] /= total; \
} \
extern "C" __global__ void block_weights_##T(SCORE_INPUTS, BlockWeight* weights, SCORE_SHAPE, \
                                             const u64* blocks, u32 kind, float* totals) { \
    SCORES(T); \
    if (!threadIdx.x) totals[blockIdx.x] = block_softmax(own, n, blocks + at[r] / heads, kind, sinks, h); \
} \
extern "C" __global__ void block_values_##T(const u64* spans, const u32* starts, const u32* ranges, \
                                            const BlockWeight* weights, const u64* at, void* out, u64 rows, \
                                            u64 heads, u64 khs, u64 width, const float* totals) { \
    u64 i = index(); \
    if (i >= rows * heads * width) return; \
    Reads reads = {starts, ranges, nullptr, nullptr}; \
    u64 r = i / width / heads, h = i / width % heads, kh = h / (heads / khs); \
    u64 j = at[r] + h * read_count(&reads, r); \
    float sum = 0.0f, product = 0.0f; \
    for (u32 g = starts[r]; g < starts[r + 1]; ++g) { \
        for (u64 k = ranges[2ull * g]; k < ranges[2ull * g + 1]; ++k, ++j) { \
            product += weights[j].value * load_##T((const void*)spans[g], (k * khs + kh) * width + i % width); \
            if (weights[j].rescale != -1.0f) { \
                sum = weights[j].rescale * sum + product; \
                product = 0.0f; \
            } \
        } \
    } \
    store_##T(out, i, sum / totals[i / width]); \
}
PARALLEL(f32)
PARALLEL(bf16)
