// Products of matrices in small floats with block scales, and rows rounded in blocks, in the CPU backend's arithmetic.
//
// Small floats are `rheon_core::Minifloat`'s, bit for bit: E4M3 (`0x7f` and `0xff` no number), E2M1 (two to a byte, the first in
// the low bits), E8M0 (powers of two, `0xff` no number). A block's scale follows its rule from its largest magnitude raised to the
// floor; each value is divided by it, clamped to the element type's largest and rounded to the nearest, ties to even.

#define MINI_E4M3 0
#define MINI_E2M1 1
#define MINI_E8M0 2

#define RULE_POWER_UP 0
#define RULE_NEAREST 1

// The CPU's `f32::NAN`, which a decoded code that is no number is.
#define MINI_NAN __uint_as_float(0x7fc00000u)

// 2^e, exactly where f32 holds it: zero below its least subnormal, infinite past its largest.
__device__ __forceinline__ float mini_pow2(int e) {
    if (e >= 128) return INFINITY;
    if (e >= -126) return __uint_as_float((u32)(e + 127) << 23);
    if (e >= -149) return __uint_as_float(1u << (u32)(e + 149));
    return 0.0f;
}

// The biased exponent field of `v`.
__device__ __forceinline__ int mini_exponent(float v) { return (int)((__float_as_uint(v) >> 23) & 0xffu); }

__device__ __forceinline__ float mini_largest(u32 kind) {
    return kind == MINI_E4M3 ? 448.0f : kind == MINI_E2M1 ? 6.0f : mini_pow2(127);
}

// Bits of a code, of mantissa, and the exponent's bias of a type with a sign.
__device__ __forceinline__ u64 mini_bits(u32 kind) { return kind == MINI_E2M1 ? 4 : 8; }
__device__ __forceinline__ int mini_mantissa(u32 kind) { return kind == MINI_E4M3 ? 3 : 1; }
__device__ __forceinline__ int mini_bias(u32 kind) { return kind == MINI_E4M3 ? 7 : 1; }

// The value of `code`, exactly. Bits above a code's are ignored.
__device__ __forceinline__ float mini_decode(u32 kind, u32 code) {
    if (kind == MINI_E8M0) {
        code &= 0xffu;
        return code == 0xffu ? MINI_NAN : mini_pow2((int)code - 127);
    }
    u32 top = kind == MINI_E4M3 ? 7u : 3u;
    bool negative = ((code >> top) & 1u) != 0;
    u32 magnitude = code & ((1u << top) - 1u);
    if (kind == MINI_E4M3 && magnitude == 0x7fu) return MINI_NAN;
    int m = mini_mantissa(kind), bias = mini_bias(kind);
    u32 exponent = magnitude >> m, mantissa = magnitude & ((1u << m) - 1u);
    float value = exponent == 0 ? (float)mantissa * mini_pow2(1 - bias - m)
                                : (float)((1u << m) | mantissa) * mini_pow2((int)exponent - bias - m);
    return negative ? -value : value;
}

// The code of `value` rounded to E4M3 or E2M1: to the nearest, ties to even, past the largest saturating to it; zero keeps its
// sign. NaN is E4M3's `0x7f` with its sign, and E2M1's 0.
__device__ __forceinline__ u32 mini_encode(u32 kind, float value) {
    u32 top = kind == MINI_E4M3 ? 7u : 3u;
    u32 sign = signbit(value) ? (1u << top) : 0u;
    if (isnan(value)) return kind == MINI_E4M3 ? (0x7fu | sign) : 0u;
    int m = mini_mantissa(kind), bias = mini_bias(kind);
    int largest = kind == MINI_E4M3 ? 0x7e : 0x7;
    float magnitude = fabsf(value);
    int code;
    if (isinf(magnitude)) {
        code = largest;
    } else if (magnitude < mini_pow2(1 - bias)) {
        // Multiples of the least subnormal; the multiple past the last is the least normal value's code.
        code = (int)rintf(magnitude * mini_pow2(bias - 1 + m));
    } else {
        int e = mini_exponent(magnitude) - 127;
        int steps = (int)rintf(magnitude * mini_pow2(m - e));
        code = ((e + bias) << m) + steps - (1 << m);
    }
    return (u32)(code < largest ? code : largest) | sign;
}

// The code of a scale of type `kind`, past its largest stored as it. E8M0 holds powers of two alone: anything else, and 2^-127, is
// code 0.
__device__ __forceinline__ u32 mini_stored(u32 kind, float scale) {
    float value = fminf(scale, mini_largest(kind));
    if (kind != MINI_E8M0) return mini_encode(kind, value);
    if (isnan(value)) return 0xffu;
    if (value > 0.0f && isfinite(value) && (__float_as_uint(value) & 0x7fffffu) == 0) return (u32)mini_exponent(value);
    return 0u;
}

// A block's scale: its code, and the value its values are divided by and multiplied by, the code's but for an infinite one.
struct BlockScale {
    u32 code;
    float value;
};

// How rows are rounded in blocks: the element and scale types, the values a block, the scale's rule, and the floor.
struct BlockEncoding {
    u32 element;
    u32 kind;
    u64 block;
    u32 rule;
    float floor;
};

// The scale of a block whose largest magnitude, raised to the floor, is `amax`.
__device__ __forceinline__ BlockScale block_scale(BlockEncoding e, float amax) {
    float most = mini_largest(e.element);
    if (e.rule == RULE_POWER_UP) {
        float scaled = amax * (1.0f / most);
        u32 mantissa = __float_as_uint(scaled) & 0x7fffffu;
        float scale = mini_pow2(mini_exponent(scaled) - 127 + (mantissa != 0 ? 1 : 0));
        u32 code = mini_stored(e.kind, scale);
        BlockScale s = {code, isfinite(scale) ? mini_decode(e.kind, code) : scale};
        return s;
    }
    u32 code = mini_stored(e.kind, amax / most);
    BlockScale s = {code, mini_decode(e.kind, code)};
    return s;
}

// The code of `value` in a block of scale `scale`: divided by it, clamped and rounded. `fmaxf` and `fminf` ignore NaN, so that a
// value that is no number becomes the least.
__device__ __forceinline__ u32 block_code(u32 element, float value, float scale) {
    float most = mini_largest(element);
    return mini_encode(element, fminf(fmaxf(value / scale, -most), most));
}

// Code `k` of packed codes of type `kind`.
__device__ __forceinline__ u32 packed_code(const unsigned char* codes, u64 k, u32 kind) {
    if (kind == MINI_E2M1) return (codes[k / 2] >> ((u32)(k % 2) * 4)) & 0xfu;
    return codes[k];
}

#define BLOCKS(T)                                                                                                                 \
    /* The scale of the block of values `first` to `first + block` of `x`: from their largest magnitude, NaN ignored. */          \
    __device__ __forceinline__ BlockScale block_scale_##T(const void* x, u64 first, BlockEncoding e) {                            \
        float amax = 0.0f;                                                                                                        \
        for (u64 k = 0; k < e.block; ++k) amax = fmaxf(amax, fabsf(load_##T(x, first + k)));                                      \
        return block_scale(e, fmaxf(amax, e.floor));                                                                              \
    }                                                                                                                             \
    /* Each of `count` values as packing and unpacking it gives it, but in a block of an infinite scale: a thread a block. */     \
    extern "C" __global__ void round_blocks_##T(const void* x, void* out, u64 count, u32 element, u32 kind, u64 block, u32 rule,  \
                                                float floor) {                                                                    \
        u64 b = index();                                                                                                          \
        if (b >= count / block) return;                                                                                           \
        BlockEncoding e = {element, kind, block, rule, floor};                                                                    \
        u64 first = b * block;                                                                                                    \
        BlockScale s = block_scale_##T(x, first, e);                                                                              \
        for (u64 k = first; k < first + block; ++k) {                                                                             \
            float value = mini_decode(element, block_code(element, load_##T(x, k), s.value)) * s.value;                           \
            store_##T(out, k, isnan(value) ? MINI_NAN : value);                                                                  \
        }                                                                                                                         \
    }                                                                                                                             \
    /* `rows` rows of `cols` values, row r from value `r * stride` of `x` on, packed: each block's codes into `values`, two */    \
    /* to a byte for E2M1, and its scale's code into `scales`, each row's after the row before's. A thread a block. */            \
    extern "C" __global__ void pack_blocks_##T(const void* x, unsigned char* values, unsigned char* scales, u64 rows, u64 cols,   \
                                               u64 stride, u32 element, u32 kind, u64 block, u32 rule, float floor) {             \
        u64 b = index(), per_row = cols / block;                                                                                  \
        if (b >= rows * per_row) return;                                                                                          \
        BlockEncoding e = {element, kind, block, rule, floor};                                                                    \
        u64 first = b / per_row * stride + b % per_row * block;                                                                   \
        BlockScale s = block_scale_##T(x, first, e);                                                                              \
        scales[b] = (unsigned char)s.code;                                                                                        \
        u64 at = b * block;                                                                                                       \
        for (u64 k = 0; k < block; ++k) {                                                                                         \
            u32 code = block_code(element, load_##T(x, first + k), s.value);                                                      \
            if (element != MINI_E2M1) {                                                                                           \
                values[at + k] = (unsigned char)code;                                                                             \
            } else if (k % 2 == 0) {                                                                                              \
                values[(at + k) / 2] = (unsigned char)(code & 0xfu);                                                              \
            } else {                                                                                                              \
                values[(at + k) / 2] |= (unsigned char)((code & 0xfu) << 4);                                                      \
            }                                                                                                                     \
        }                                                                                                                         \
    }                                                                                                                             \
    /* out[r, o] = T(the CPU's `blocks_product` of input row r, packed, and weight row o): each run of columns that shares */     \
    /* both scales, ending at the nearer of their blocks' ends, added from -0 in order, times the input's scale, times the */     \
    /* weight's; the runs added from +0 in order. Weights' scales are E8M0, a row's after the row before's; row r's outputs */    \
    /* start at value `r * stride` of `out`. */                                                                                   \
    extern "C" __global__ void blocks_matmul_##T(const unsigned char* codes, const unsigned char* scales,                         \
                                                 const unsigned char* weights, const unsigned char* weight_scales, void* out,     \
                                                 u64 rows, u64 cols, u64 outputs, u64 stride, u32 input_element, u32 input_kind,  \
                                                 u64 input_block, u32 weight_element, u64 weight_block) {                         \
        u64 i = index();                                                                                                          \
        if (i >= rows * outputs) return;                                                                                          \
        u64 r = i / outputs, o = i % outputs;                                                                                     \
        const unsigned char* x = codes + r * (cols * mini_bits(input_element) / 8);                                               \
        const unsigned char* w = weights + o * (cols * mini_bits(weight_element) / 8);                                            \
        const unsigned char* xs = scales + r * (cols / input_block);                                                              \
        const unsigned char* ws = weight_scales + o * (cols / weight_block);                                                      \
        float sum = 0.0f;                                                                                                         \
        for (u64 at = 0; at < cols;) {                                                                                            \
            u64 end = (at / input_block + 1) * input_block, weight_end = (at / weight_block + 1) * weight_block;                  \
            if (weight_end < end) end = weight_end;                                                                               \
            float run = -0.0f;                                                                                                    \
            for (u64 k = at; k < end; ++k) {                                                                                      \
                run += mini_decode(weight_element, packed_code(w, k, weight_element)) *                                           \
                       mini_decode(input_element, packed_code(x, k, input_element));                                              \
            }                                                                                                                     \
            sum += run * mini_decode(input_kind, xs[at / input_block]) * mini_decode(MINI_E8M0, ws[at / weight_block]);           \
            at = end;                                                                                                             \
        }                                                                                                                         \
        store_##T(out, r * stride + o, sum);                                                                                      \
    }

BLOCKS(f32)
BLOCKS(bf16)
