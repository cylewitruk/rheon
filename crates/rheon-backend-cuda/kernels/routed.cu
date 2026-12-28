// Softmax uses all experts before selection. Keep the sums and normalization in pick order.
extern "C" __global__ void finish_route(const void* logits, float* scores, u32* out, u64 rows, u64 experts, u64 top,
                                        u32 kind, u32 normalize, float epsilon, float scale, u32 to) {
    u64 r = index();
    if (r >= rows) return;
    float* row = scores + r * experts;
    float peak = -INFINITY;
    for (u64 i = 0; i < experts; ++i) {
        row[i] = load_kind(logits, r * experts + i, kind);
        if (row[i] > peak) peak = row[i];
    }
    float sum = -0.0f;
    for (u64 i = 0; i < experts; ++i) {
        row[i] = expf(row[i] - peak);
        sum += row[i];
    }
    for (u64 i = 0; i < experts; ++i) row[i] /= sum;
    if (top != 0) select_picks(row, nullptr, out + 2 * r * top, experts, top, normalize, epsilon, scale, to);
}

// Three eight-word matrix descriptors per expert. Sort stably so every following
// kernel sees combine order. Invalid picks never enter address arithmetic.
extern "C" __global__ void route_order(const u32* picks, const u64* records, u32* ids, float* weights, u32* failed,
                                       u64 rows, u64 experts, u64 top, u32 by_id) {
    u64 r = index();
    if (r >= rows) return;
    const u32* row = picks + 2 * r * top;
    for (u64 k = 0; k < top; ++k) {
        u32 id = row[k];
        if (id >= experts || id > 65535 || !records[24ull * id]) {
            atomicExch(failed, 1u);
            id = 0xffffffffu;
        }
        u64 j = r * top + k;
        while (by_id && j > r * top && ids[j - 1] > id) {
            ids[j] = ids[j - 1];
            weights[j] = weights[j - 1];
            --j;
        }
        ids[j] = id;
        weights[j] = __uint_as_float(row[top + k]);
    }
}

// Stored products use two sums per group. Rounded products round the fused
// dequantization before each channel's multiply, just like affine_matmul.
template<class T>
__device__ float routed_dot(const u64* m, const void* x, u64 first, u64 o, u64 cols, u32 rounded) {
    u32 kind = (u32)m[3], bits = (u32)m[4];
    float sum = -0.0f;
    if (!bits) {
        for (u64 j = 0; j < cols; ++j)
            sum += load_kind((const void*)m[0], o * cols + j, kind) * T::load(x, first + j);
        return sum;
    }
    const u32* row = (const u32*)m[0] + o * (cols * bits / 32);
    u64 group = m[5], groups = cols / group;
    for (u64 g = 0; g < groups; ++g) {
        u64 at = o * groups + g;
        float scale, bias;
        if (m[7] & 256u) {
            u64 entry = m[6] ? affine_index((const unsigned char*)m[2], (m[7] & 255u) + at * m[6], (u32)m[6]) : 0;
            scale = load_kind((const void*)m[1], 2 * entry, kind);
            bias = load_kind((const void*)m[1], 2 * entry + 1, kind);
        } else {
            scale = load_kind((const void*)m[1], at, kind);
            bias = load_kind((const void*)m[2], at, kind);
        }
        float qx = -0.0f, xs = -0.0f;
        for (u64 j = g * group; j < (g + 1) * group; ++j) {
            float v = T::load(x, first + j), q = quantized(row, j, bits);
            if (rounded) sum += round_bf16(fmaf(scale, q, bias)) * v;
            else {
                qx += q * v;
                xs += v;
            }
        }
        if (!rounded) sum += scale * qx + bias * xs;
    }
    return sum;
}

#define ROUTED(T) \
extern "C" __global__ void routed_product_##T(const u64* records, const u32* ids, const void* x, void* out, \
                                              u64 total, u64 cols, u64 height, u64 repeat, u64 at, u32 rounded) { \
    u64 i = index(); \
    if (i >= total * height) return; \
    u64 p = i / height, id = ids[p]; \
    float dot = id == 0xffffffffu ? 0.0f : routed_dot<Channel_##T>(records + 24 * id + 8 * at, x, \
                                                                   p / repeat * cols, i % height, cols, rounded); \
    store_##T(out, i, dot); \
} \
extern "C" __global__ void routed_sum_##T(const void* products, const float* weights, void* out, u64 rows, u64 width, u64 top) { \
    u64 i = index(); \
    if (i >= rows * width) return; \
    float sum = 0.0f; \
    for (u64 k = 0; k < top; ++k) { \
        u64 p = i / width * top + k; \
        float v = load_##T(products, p * width + i % width); \
        sum = weights ? round_##T(sum + round_##T(weights[p] * v)) : sum + v; \
    } \
    store_##T(out, i, sum); \
}
ROUTED(f32)
ROUTED(bf16)
