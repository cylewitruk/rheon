// Matrices, embeddings, norms and functions of each value, in rheon's arithmetic.
//
// Each output is computed by one thread, in the order the CPU backend uses, with contraction to fused multiply-adds off: products,
// sums, norms and functions of two values equal the CPU's bytes. Transcendentals have per-operation accuracy bounds.
// `T` is `f32` or `bf16`; values are computed in `f32` and rounded to `T` where the family says.

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

__device__ __forceinline__ float bf16_value(u16 b) { return __uint_as_float(((u32)b) << 16); }

// To nearest, ties to even; a NaN stays a quiet NaN, as the CPU's `bf16::from_f32`.
__device__ __forceinline__ u16 bf16_of(float v) {
    u32 u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (u16)((u >> 16) | 0x40u);
    }
    return (u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float load_f32(const void* p, u64 i) { return ((const float*)p)[i]; }
__device__ __forceinline__ void store_f32(void* p, u64 i, float v) { ((float*)p)[i] = v; }
__device__ __forceinline__ float round_f32(float v) { return v; }
__device__ __forceinline__ float load_bf16(const void* p, u64 i) { return bf16_value(((const u16*)p)[i]); }
__device__ __forceinline__ void store_bf16(void* p, u64 i, float v) { ((u16*)p)[i] = bf16_of(v); }
__device__ __forceinline__ float round_bf16(float v) { return bf16_value(bf16_of(v)); }

// `v` rounded to `T` if `replay`, else as it is.
#define REPLAYED(T)                                                                                                               \
    __device__ __forceinline__ float replayed_##T(float v, u32 replay) { return replay ? round_##T(v) : v; }

REPLAYED(f32)
REPLAYED(bf16)

// NVRTC has no <math.h>.
#ifndef INFINITY
#define INFINITY __uint_as_float(0x7f800000u)
#endif

__device__ __forceinline__ u64 index() { return (u64)blockIdx.x * blockDim.x + threadIdx.x; }

// An f16 value, exactly.
__device__ __forceinline__ float f16_value(u16 h) {
    u32 sign = ((u32)h & 0x8000u) << 16, exponent = ((u32)h >> 10) & 0x1fu, mantissa = (u32)h & 0x3ffu;
    if (exponent == 0) {
        float v = (float)mantissa * 5.9604644775390625e-8f;  // 2^-24: zero and subnormals, exactly
        return sign ? -v : v;
    }
    if (exponent == 31) return __uint_as_float(sign | 0x7f800000u | (mantissa << 13));
    return __uint_as_float(sign | ((exponent + 112u) << 23) | (mantissa << 13));
}

// How stored values are typed: weights, scales and biases may be any of these.
#define KIND_F32 0
#define KIND_BF16 1
#define KIND_F16 2

__device__ __forceinline__ float load_kind(const void* p, u64 i, u32 kind) {
    if (kind == KIND_BF16) return load_bf16(p, i);
    if (kind == KIND_F16) return f16_value(((const u16*)p)[i]);
    return load_f32(p, i);
}

// The CPU's `maximum` and `minimum`: NaN if the first is.
__device__ __forceinline__ float maximum(float x, float y) { return (isnan(x) || x > y) ? x : y; }
__device__ __forceinline__ float minimum(float x, float y) { return (isnan(x) || x < y) ? x : y; }

// Round a wide exponential to f32 before sigmoid and softmax arithmetic.
// The host also evaluates sigmoid when a route lands in parts.
__device__ __forceinline__ float rounded_exp(float x) { return (float)exp((double)x); }
__device__ __forceinline__ float rounded_tanh(float x) { return (float)tanh((double)x); }
__device__ __forceinline__ float rounded_sigmoid(float v) { return 1.0f / (1.0f + rounded_exp(-v)); }
__device__ __forceinline__ float sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }

// Which function of one value.
#define UNARY_COPY 0
#define UNARY_SILU 1
#define UNARY_SIGMOID 2
#define UNARY_RELU 3
#define UNARY_SQUARE 4
#define UNARY_TANH 5
#define UNARY_SCALE 6
#define UNARY_OFFSET 7
#define UNARY_CLAMP 8

// Which function of two values.
#define BINARY_ADD 0
#define BINARY_MULTIPLY 1

// A function of one value, not rounded; clamp limits are already rounded to the activations' type.
__device__ __forceinline__ float unary(u32 op, float v, float by, float low, float high, u32 limits) {
    switch (op) {
        case UNARY_COPY: return v;
        case UNARY_SILU: return v * sigmoid(v);
        case UNARY_SIGMOID: return sigmoid(v);
        case UNARY_RELU: return maximum(v, 0.0f);
        case UNARY_SQUARE: return v * v;
        case UNARY_TANH: return rounded_tanh(v);
        case UNARY_SCALE: return v * by;
        case UNARY_OFFSET: return v + by;
        case UNARY_CLAMP:
            if (limits & 1u) v = maximum(v, low);
            if (limits & 2u) v = minimum(v, high);
            return v;
    }
    return v;
}

// `v` as f32, or, if that isn't exact, the neighbour whose last bit is one, so that rounding it again is as rounding once.
__device__ __forceinline__ float to_odd(double v) {
    float near = (float)v;
    u32 bits = __float_as_uint(near);
    double back = (double)near;
    if (!isfinite(near) || (bits & 1u) || __double_as_longlong(back) == __double_as_longlong(v)) return near;
    return fabs(back) < fabs(v) ? __uint_as_float(bits + 1) : __uint_as_float(bits - 1);
}

__device__ __forceinline__ float wide_f32(double v) { return (float)v; }
__device__ __forceinline__ float wide_bf16(double v) { return round_bf16(to_odd(v)); }

#define FAMILIES(T)                                                                                                               \
    /* x[r] . w[o], row r from value `first` of `x` on: the sum from -0, in input order. */                                       \
    __device__ __forceinline__ float dense_dot_##T(const void* x, u64 first, const void* w, u32 kind, u64 o, u64 inputs) {        \
        float sum = -0.0f;                                                                                                        \
        for (u64 k = 0; k < inputs; ++k) sum += load_kind(w, o * inputs + k, kind) * load_##T(x, first + k);                      \
        return sum;                                                                                                               \
    }                                                                                                                             \
    /* out[r, o] = T(x[r] . w[o]), row r of `x` from value `r * x_stride` on, of `out` from `r * out_stride`. */                  \
    extern "C" __global__ void matmul_##T(const void* x, const void* w, u32 kind, void* out, u64 rows, u64 inputs, u64 outputs,   \
                                          u64 x_stride, u64 out_stride) {                                                         \
        u64 i = index();                                                                                                          \
        if (i >= rows * outputs) return;                                                                                          \
        u64 r = i / outputs, o = i % outputs;                                                                                     \
        store_##T(out, r * out_stride + o, dense_dot_##T(x, r * x_stride, w, kind, o, inputs));                                   \
    }                                                                                                                             \
    /* out[r, o] = x[r] . w[o] in f32, not rounded. */                                                                            \
    extern "C" __global__ void matmul_wide_##T(const void* x, const void* w, u32 kind, float* out, u64 rows, u64 inputs,          \
                                               u64 outputs) {                                                                     \
        u64 i = index();                                                                                                          \
        if (i >= rows * outputs) return;                                                                                          \
        u64 r = i / outputs, o = i % outputs;                                                                                     \
        out[i] = dense_dot_##T(x, r * inputs, w, kind, o, inputs);                                                                \
    }                                                                                                                             \
    /* out[r, o] = T(x[r] . w[o] + bias[o]). */                                                                                   \
    extern "C" __global__ void matmul_biased_##T(const void* x, const void* w, u32 kind, const float* bias, void* out, u64 rows,  \
                                                 u64 inputs, u64 outputs) {                                                       \
        u64 i = index();                                                                                                          \
        if (i >= rows * outputs) return;                                                                                          \
        u64 r = i / outputs, o = i % outputs;                                                                                     \
        store_##T(out, i, dense_dot_##T(x, r * inputs, w, kind, o, inputs) + bias[o]);                                            \
    }                                                                                                                             \
    /* out[r, c] = T(sum over o of x[r, o] w[o, c]), from +0, in row order. */                                                    \
    extern "C" __global__ void matmul_transposed_##T(const void* x, const void* w, u32 kind, void* out, u64 rows, u64 outputs,    \
                                                     u64 inputs) {                                                                \
        u64 i = index();                                                                                                          \
        if (i >= rows * inputs) return;                                                                                           \
        u64 r = i / inputs, c = i % inputs;                                                                                       \
        float sum = 0.0f;                                                                                                         \
        for (u64 o = 0; o < outputs; ++o) sum += load_##T(x, r * outputs + o) * load_kind(w, o * inputs + c, kind);               \
        store_##T(out, i, sum);                                                                                                   \
    }                                                                                                                             \
    /* out[r] = T(w[tokens[r]]): the tokens were checked. */                                                                      \
    extern "C" __global__ void embed_##T(const void* w, u32 kind, const u32* tokens, void* out, u64 rows, u64 cols) {             \
        u64 i = index();                                                                                                          \
        if (i >= rows * cols) return;                                                                                             \
        u64 r = i / cols, c = i % cols;                                                                                           \
        store_##T(out, i, load_kind(w, (u64)tokens[r] * cols + c, kind));                                                         \
    }                                                                                                                             \
    /* out[r, c] = T(x[r, c] + v[c]), v being the product of a one-column matrix with 1: v[c] 1 + -0. */                          \
    extern "C" __global__ void add_vector_##T(const void* x, const void* v, u32 kind, void* out, u64 rows, u64 width) {           \
        u64 i = index();                                                                                                          \
        if (i >= rows * width) return;                                                                                            \
        float vector = -0.0f + load_kind(v, i % width, kind) * 1.0f;                                                              \
        store_##T(out, i, load_##T(x, i) + vector);                                                                               \
    }                                                                                                                             \
    /* SwiGLU's activation, the inputs clamped to `limit` (rounded to T on the host) if `clamped`: T(T(silu(gate)) up), or */     \
    /* T(silu(gate) up) in f32 if `once`; with `weights`, each row of `inner` values times its weight before it rounds. */        \
    extern "C" __global__ void swiglu_##T(const void* gate, const void* up, void* out, u64 n, float limit, u32 clamped,           \
                                          u32 once, const float* weights, u64 inner) {                                            \
        u64 i = index();                                                                                                          \
        if (i >= n) return;                                                                                                       \
        float g = load_##T(gate, i), u = load_##T(up, i);                                                                         \
        if (clamped) {                                                                                                            \
            g = minimum(g, limit);                                                                                                \
            u = minimum(maximum(u, -limit), limit);                                                                               \
        }                                                                                                                         \
        float silu = g * sigmoid(g);                                                                                              \
        float v = (once ? silu : round_##T(silu)) * u;                                                                            \
        if (weights) v = weights[i / inner] * v;                                                                                  \
        store_##T(out, i, v);                                                                                                     \
    }                                                                                                                             \
    /* Sums of per-pick outputs: row r adds its picks from `starts[r]` to `starts[r + 1]`, in combine order, each output row */   \
    /* `sources[k]` of `outputs`, from +0. With `weights`, each output times `weights[k]`, each product and each sum rounded; */  \
    /* else the outputs as they are, then row r of `shared` if given, in f32, rounded once. */                                    \
    extern "C" __global__ void combine_##T(const void* outputs, const u32* starts, const u32* sources, const float* weights,      \
                                           const void* shared, void* out, u64 rows, u64 width) {                                  \
        u64 i = index();                                                                                                          \
        if (i >= rows * width) return;                                                                                            \
        u64 r = i / width, c = i % width;                                                                                         \
        float sum = 0.0f;                                                                                                         \
        if (weights) {                                                                                                            \
            for (u32 k = starts[r]; k < starts[r + 1]; ++k) {                                                                     \
                sum = round_##T(sum + round_##T(weights[k] * load_##T(outputs, (u64)sources[k] * width + c)));                    \
            }                                                                                                                     \
        } else {                                                                                                                  \
            for (u32 k = starts[r]; k < starts[r + 1]; ++k) sum += load_##T(outputs, (u64)sources[k] * width + c);                \
            if (shared) sum += load_##T(shared, i);                                                                               \
        }                                                                                                                         \
        store_##T(out, i, sum);                                                                                                   \
    }                                                                                                                             \
    /* Scores of a router: scores[r, e] = sigmoid(matrix[e] . x[r]), the sum from -0 in order. */                                \
    extern "C" __global__ void router_scores_##T(const void* x, const float* matrix, float* scores, u64 rows, u64 hidden,        \
                                                 u64 experts) {                                                                   \
        u64 i = index();                                                                                                          \
        if (i >= rows * experts) return;                                                                                          \
        u64 r = i / experts, e = i % experts;                                                                                     \
        float sum = -0.0f;                                                                                                        \
        for (u64 k = 0; k < hidden; ++k) sum += matrix[e * hidden + k] * load_##T(x, r * hidden + k);                             \
        scores[i] = rounded_sigmoid(sum);                                                                                         \
    }                                                                                                                             \
    extern "C" __global__ void binary_##T(u32 op, const void* a, const void* b, void* out, u64 n) {                               \
        u64 i = index();                                                                                                          \
        if (i >= n) return;                                                                                                       \
        float x = load_##T(a, i), y = load_##T(b, i);                                                                             \
        store_##T(out, i, op == BINARY_ADD ? x + y : x * y);                                                                      \
    }                                                                                                                             \
    /* `low` and `high` are rounded to T on the host; `limits` says which are given. */                                           \
    extern "C" __global__ void unary_##T(u32 op, float by, float low, float high, u32 limits, const void* x, void* out, u64 n) {  \
        u64 i = index();                                                                                                          \
        if (i >= n) return;                                                                                                       \
        store_##T(out, i, unary(op, load_##T(x, i), by, low, high, limits));                                                    \
    }                                                                                                                             \
    /* out[r, c] = T(x[r, c] scales[r]); `scales` are T. */                                                                       \
    extern "C" __global__ void scale_rows_##T(const void* scales, const void* x, void* out, u64 rows, u64 width) {                \
        u64 i = index();                                                                                                          \
        if (i >= rows * width) return;                                                                                            \
        store_##T(out, i, load_##T(x, i) * load_##T(scales, i / width));                                                          \
    }                                                                                                                             \
    /* One block a row. Its first thread finds 1 / sqrt(mean(x^2) + eps), the sum from -0 in order; then every thread writes */  \
    /* values: T(w T(x inverse)) if `twice`, else T(x inverse w), w being 1 if there is none. */                                 \
    extern "C" __global__ void rms_norm_##T(const void* x, const float* w, void* out, u64 width, float eps,                       \
                                            u32 twice, u64 groups) {                                                              \
        __shared__ float inverse;                                                                                                 \
        u64 row = blockIdx.x;                                                                                                     \
        const u64 start = row * width;                                                                                            \
        if (threadIdx.x == 0) {                                                                                                   \
            float sum = -0.0f;                                                                                                    \
            for (u64 k = 0; k < width; ++k) {                                                                                     \
                float v = load_##T(x, start + k);                                                                                 \
                sum += v * v;                                                                                                     \
            }                                                                                                                     \
            inverse = 1.0f / __fsqrt_rn(sum / (float)width + eps);                                                                \
        }                                                                                                                         \
        __syncthreads();                                                                                                          \
        const u64 weight_start = groups == 1 ? 0 : (row % groups) * width;                                                        \
        for (u64 k = threadIdx.x; k < width; k += blockDim.x) {                                                                   \
            float v = load_##T(x, start + k) * inverse;                                                                           \
            float weight = w ? w[weight_start + k] : 1.0f;                                                                        \
            store_##T(out, start + k, twice ? weight * round_##T(v) : v * weight);                                                \
        }                                                                                                                         \
    }

FAMILIES(f32)
FAMILIES(bf16)

// `T(weight · ((x - mean) · r) + bias)` of each row, `r = (variance + eps)^-1/2`, without the bias if there is none; the mean and
// variance are sums from -0 in order, divided by the width.
#define LAYER_NORM(T)                                                                                                             \
    extern "C" __global__ void layer_norm_##T(const void* x, const float* weight, const float* bias, void* out, u64 rows,       \
                                              u64 width, float eps) {                                                             \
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
        float inverse = 1.0f / __fsqrt_rn(squares / (float)width + eps);                                                          \
        for (u64 c = 0; c < width; ++c) {                                                                                         \
            float value = weight[c] * ((load_##T(x, at + c) - mean) * inverse);                                                   \
            store_##T(out, at + c, bias ? value + bias[c] : value);                                                               \
        }                                                                                                                         \
    }

LAYER_NORM(f32)
LAYER_NORM(bf16)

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

// Whether (a, ia) comes before (b, ib) among a router's choices: the higher value first, NaN last, the lower id of equals.
__device__ __forceinline__ bool before(float a, u32 ia, float b, u32 ib) {
    bool na = isnan(a), nb = isnan(b);
    if (!na && !nb && a != b) return a > b;
    if (na != nb) return nb;
    return ia < ib;
}

// Round once to a supported stored type, returning an f32.
__device__ __forceinline__ float round_kind(float value, u32 kind) {
    if (kind == KIND_BF16) return round_bf16(value);
    if (kind != KIND_F16) return value;
#ifdef __CUDA_ARCH__
    u16 bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return f16_value(bits);
#else
    return (float)(_Float16)value;
#endif
}

// Select in descending score order, then normalize and scale in that order.
__device__ void select_picks(const float* row, const float* bias, u32* ids, u64 experts, u64 top,
                             u32 normalize, float epsilon, float scale, u32 kind) {
    float* weights = (float*)(ids + top);
    float last = 0.0f;
    u32 last_id = 0;
    for (u64 k = 0; k < top; ++k) {
        bool found = false;
        float best = 0.0f;
        u32 best_id = 0;
        for (u32 e = 0; e < experts; ++e) {
            float v = bias ? row[e] + bias[e] : row[e];
            bool after = k == 0 || before(last, last_id, v, e);
            if (after && (!found || before(v, e, best, best_id))) {
                found = true;
                best = v;
                best_id = e;
            }
        }
        ids[k] = best_id;
        weights[k] = row[best_id];
        last = best;
        last_id = best_id;
    }
    if (normalize) {
        float sum = weights[0];
        for (u64 k = 1; k < top; ++k) sum = sum + weights[k];
        sum = sum + epsilon;
        for (u64 k = 0; k < top; ++k) weights[k] = weights[k] / sum;
    }
    for (u64 k = 0; k < top; ++k) weights[k] = round_kind(weights[k] * scale, kind);
}

extern "C" __global__ void router_picks(const float* scores, const float* bias, u32* out, u64 rows, u64 experts, u64 top,
                                        u32 normalize, float scale) {
    u64 r = index();
    if (r < rows) select_picks(scores + r * experts, bias, out + r * 2 * top, experts, top, normalize, 1e-20f, scale, 0);
}

// A router's logits, rounded once to the second type: out[r, e] = matrix[e] . x[r], the sum from -0 in order, + bias[e] (+0
// without a bias).
#define LOGITS(FROM, TO)                                                                                                          \
    extern "C" __global__ void logits_##FROM##_##TO(const void* x, const float* matrix, const float* bias, void* out, u64 rows,   \
                                                    u64 hidden, u64 experts) {                                                    \
        u64 i = index();                                                                                                          \
        if (i >= rows * experts) return;                                                                                          \
        u64 r = i / experts, e = i % experts;                                                                                     \
        float sum = -0.0f;                                                                                                        \
        for (u64 k = 0; k < hidden; ++k) sum += matrix[e * hidden + k] * load_##FROM(x, r * hidden + k);                          \
        store_##TO(out, i, sum + (bias ? bias[e] : 0.0f));                                                                        \
    }

LOGITS(f32, f32)
LOGITS(f32, bf16)
LOGITS(bf16, f32)
LOGITS(bf16, bf16)

// What a token is when a score isn't a number.
#define NOT_A_NUMBER 0xffffffffu

// Each row's best token: the first of the highest scores; NOT_A_NUMBER if a score isn't a number, or there are none.
#define BEST(T)                                                                                                                   \
    extern "C" __global__ void best_##T(const void* scores, u32* out, u64 rows, u64 width) {                                     \
        u64 r = index();                                                                                                          \
        if (r >= rows) return;                                                                                                    \
        u32 best = NOT_A_NUMBER;                                                                                                  \
        float highest = 0.0f;                                                                                                     \
        for (u64 i = 0; i < width; ++i) {                                                                                         \
            float score = load_##T(scores, r * width + i);                                                                        \
            if (isnan(score)) {                                                                                                   \
                best = NOT_A_NUMBER;                                                                                              \
                break;                                                                                                            \
            }                                                                                                                     \
            if (best == NOT_A_NUMBER || score > highest) {                                                                        \
                best = (u32)i;                                                                                                    \
                highest = score;                                                                                                  \
            }                                                                                                                     \
        }                                                                                                                         \
        out[r] = best;                                                                                                            \
    }

BEST(f32)
BEST(bf16)

// A low-rank term's first product, `h[row][r] = Σ_i a[r][i] · x[row][i]`, over the inputs in order, in f32, as the CPU sums: a thread
// for each `r` of each row.
#define LOW_RANK_DOWN(T)                                                                                                          \
    extern "C" __global__ void low_rank_down_##T(const void* x, const float* a, float* h, u64 rows, u64 inputs, u64 rank) {       \
        u64 at = index();                                                                                                         \
        if (at >= rows * rank) return;                                                                                            \
        u64 row = at / rank, r = at % rank;                                                                                       \
        float sum = -0.0f;                                                                                                        \
        for (u64 i = 0; i < inputs; i++) sum += a[r * inputs + i] * load_##T(x, row * inputs + i);                                \
        h[at] = sum;                                                                                                              \
    }

LOW_RANK_DOWN(f32)
LOW_RANK_DOWN(bf16)

// Its second, `t[row][o] = (Σ_r b[o][r] · h[row][r]) · scale`, over the rank in order, in f32: a thread for each output of each row.
extern "C" __global__ void low_rank_up(const float* h, const float* b, float* t, u64 rows, u64 rank, u64 outputs, float scale) {
    u64 at = index();
    if (at >= rows * outputs) return;
    u64 row = at / outputs, o = at % outputs;
    float sum = -0.0f;
    for (u64 r = 0; r < rank; r++) sum += b[o * rank + r] * h[row * rank + r];
    t[at] = sum * scale;
}

// A term added to a product's output, `T(out + term)`, a zero of the term added as -0.0, which leaves every value's bits but a NaN's.
#define ADD_TERM(T)                                                                                                               \
    extern "C" __global__ void add_term_##T(const float* term, void* out, u64 n) {                                                \
        u64 at = index();                                                                                                         \
        if (at >= n) return;                                                                                                      \
        float added = term[at] == 0.0f ? -0.0f : term[at];                                                                        \
        store_##T(out, at, load_##T(out, at) + added);                                                                            \
    }

ADD_TERM(f32)
ADD_TERM(bf16)
