// Products and embeddings of matrices in MLX's affine format, in the CPU backend's arithmetic.
//
// A row of `cols` values is one stream of bits in 32-bit words, value `j` at bit `j bits`, low bits first; at 3, 5 and 6 bits a value
// may cross a word. Scales and biases are
// `f32` here, one each per group of `group` values. Stored weights are `scale q + bias`, a product then a sum; rounded and embedded
// weights are the fused `fma(scale, q, bias)`, rounded to bf16 where the scales are bf16. Scales and biases are read in their stored
// type, `kind`.

__device__ __forceinline__ float quantized(const u32* row, u64 j, u32 bits) {
    u64 bit = j * bits;
    u32 shift = (u32)(bit % 32u);
    u32 value = row[bit / 32u] >> shift;
    if (shift + bits > 32u) {
        value |= row[bit / 32u + 1u] << (32u - shift);
    }
    return (float)(value & ((1u << bits) - 1u));
}

// The rounded weight of element `j` of a row whose scales and biases start at `s` and `b`: `bf16(fma(scale, q, bias))`.
__device__ __forceinline__ float rounded_weight(const u32* row, const void* scales, const void* biases, u64 s, u64 j, u32 bits,
                                                u64 group, u32 kind) {
    float scale = load_kind(scales, s + j / group, kind), bias = load_kind(biases, s + j / group, kind);
    return round_bf16(fmaf(scale, quantized(row, j, bits), bias));
}

#define AFFINE(T)                                                                                                                 \
    /* out[r, o] = T(sum over groups of (scale (qx) + bias (sum x)) + bias[o]): each group's two sums from -0 in order, then */   \
    /* the groups' terms from -0 in order; `bias` may be null. */                                                                 \
    extern "C" __global__ void affine_matmul_##T(const void* x, const u32* packed, const void* scales, const void* biases,      \
                                                 const float* bias, void* out, u64 rows, u64 cols, u64 outputs, u32 bits,         \
                                                 u64 group, u32 kind) {                                                                     \
        u64 i = index();                                                                                                          \
        if (i >= rows * outputs) return;                                                                                          \
        u64 r = i / outputs, o = i % outputs, groups = cols / group;                                                              \
        const u32* row = packed + o * (cols * bits / 32);                                                                         \
        float total = -0.0f;                                                                                                      \
        for (u64 g = 0; g < groups; ++g) {                                                                                        \
            float qx = -0.0f, xs = -0.0f;                                                                                         \
            for (u64 k = 0; k < group; ++k) {                                                                                     \
                u64 j = g * group + k;                                                                                            \
                float v = load_##T(x, r * cols + j);                                                                              \
                qx += quantized(row, j, bits) * v;                                                                                \
                xs += v;                                                                                                          \
            }                                                                                                                     \
            float scaled = load_kind(scales, o * groups + g, kind) * qx;                                                                           \
            float offset = load_kind(biases, o * groups + g, kind) * xs;                                                                           \
            total += scaled + offset;                                                                                             \
        }                                                                                                                         \
        store_##T(out, i, bias ? total + bias[o] : total);                                                                        \
    }                                                                                                                             \
    /* out[r, c] = T(sum over o of x[r, o] (scale q + bias)), from +0 in row order. */                                            \
    extern "C" __global__ void affine_matmul_transposed_##T(const void* x, const u32* packed, const void* scales,                 \
                                                            const void* biases, void* out, u64 rows, u64 outputs, u64 cols,       \
                                                            u32 bits, u64 group, u32 kind) {                                      \
        u64 i = index();                                                                                                          \
        if (i >= rows * cols) return;                                                                                             \
        u64 r = i / cols, c = i % cols, groups = cols / group;                                                                    \
        float sum = 0.0f;                                                                                                         \
        for (u64 o = 0; o < outputs; ++o) {                                                                                       \
            const u32* row = packed + o * (cols * bits / 32);                                                                     \
            float stored = load_kind(scales, o * groups + c / group, kind) * quantized(row, c, bits);                                              \
            float weight = stored + load_kind(biases, o * groups + c / group, kind);                                                               \
            sum += load_##T(x, r * outputs + o) * weight;                                                                         \
        }                                                                                                                         \
        store_##T(out, i, sum);                                                                                                   \
    }                                                                                                                             \
    /* out[r] = T(row tokens[r]): fma(scale, q, bias), rounded to bf16 if `round`. The tokens were checked. */                    \
    extern "C" __global__ void affine_embed_##T(const u32* packed, const void* scales, const void* biases, const u32* tokens,   \
                                                void* out, u64 rows, u64 cols, u32 bits, u64 group, u32 kind, u32 round) {        \
        u64 i = index();                                                                                                          \
        if (i >= rows * cols) return;                                                                                             \
        u64 r = i / cols, c = i % cols, groups = cols / group, t = tokens[r];                                                     \
        const u32* row = packed + t * (cols * bits / 32);                                                                         \
        float v = fmaf(load_kind(scales, t * groups + c / group, kind), quantized(row, c, bits),                            \
                       load_kind(biases, t * groups + c / group, kind));                  \
        store_##T(out, i, round ? round_bf16(v) : v);                                                                             \
    }

AFFINE(f32)
AFFINE(bf16)

// Rounded weights, for bf16 activations and scales alone: out[r, o] = bf16(sum of w x from -0, + bias[o]).
extern "C" __global__ void affine_matmul_rounded_bf16(const void* x, const u32* packed, const void* scales, const void* biases,
                                                      const float* bias, void* out, u64 rows, u64 cols, u64 outputs, u32 bits,
                                                      u64 group, u32 kind) {
    u64 i = index();
    if (i >= rows * outputs) return;
    u64 r = i / outputs, o = i % outputs, groups = cols / group;
    const u32* row = packed + o * (cols * bits / 32);
    float sum = -0.0f;
    for (u64 j = 0; j < cols; ++j) {
        sum += rounded_weight(row, scales, biases, o * groups, j, bits, group, kind) * load_bf16(x, r * cols + j);
    }
    store_bf16(out, i, bias ? sum + bias[o] : sum);
}

// The same, transposed: out[r, c] = bf16(sum over o of x[r, o] w[o, c], from +0 in row order).
extern "C" __global__ void affine_matmul_transposed_rounded_bf16(const void* x, const u32* packed, const void* scales,
                                                                 const void* biases, void* out, u64 rows, u64 outputs, u64 cols,
                                                                 u32 bits, u64 group, u32 kind) {
    u64 i = index();
    if (i >= rows * cols) return;
    u64 r = i / cols, c = i % cols, groups = cols / group;
    float sum = 0.0f;
    for (u64 o = 0; o < outputs; ++o) {
        const u32* row = packed + o * (cols * bits / 32);
        sum += load_bf16(x, r * outputs + o) * rounded_weight(row, scales, biases, o * groups, c, bits, group, kind);
    }
    store_bf16(out, i, sum);
}

// A matrix whose scales and biases are a palette, to decode: its palette and indices, the indices' width and the bit the first starts
// at, its groups, the bytes of a scale (2 or 4), and where in the scratch its scales and its biases go, in bytes.
struct Decoding {
    const unsigned char* palette;
    const unsigned char* indices;
    u32 width;
    u32 offset;
    u32 groups;
    u32 size;
    u64 scales;
    u64 biases;
};

// An index spans at most four bytes, including the format's trailing padding.
__device__ __forceinline__ u32 affine_index(const unsigned char* indices, u64 start, u32 width) {
    const unsigned char* p = indices + (start >> 3);
    u32 word = (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
    return (word >> (u32)(start & 7)) & ((1u << width) - 1u);
}

// Group `i % most` of matrix `i / most` of `count`: its entry's scale and bias, their bits as they are. An index lies in the 4 bytes
// from the one it starts in.
extern "C" __global__ void affine_decode(const Decoding* matrices, unsigned char* scratch, u64 count, u64 most) {
    u64 i = index();
    if (i >= count * most) return;
    const Decoding m = matrices[i / most];
    u64 g = i % most;
    if (g >= m.groups) return;
    u64 at = affine_index(m.indices, (u64)m.offset + g * m.width, m.width);
    if (m.size == 2) {
        const u16* entry = (const u16*)m.palette + 2 * at;
        ((u16*)(scratch + m.scales))[g] = entry[0];
        ((u16*)(scratch + m.biases))[g] = entry[1];
    } else {
        const u32* entry = (const u32*)m.palette + 2 * at;
        ((u32*)(scratch + m.scales))[g] = entry[0];
        ((u32*)(scratch + m.biases))[g] = entry[1];
    }
}
