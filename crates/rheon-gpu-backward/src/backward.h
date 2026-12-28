// The two compilers see the same operands. Metal binds constants by reference and dispatches
// an exact grid. CUDA passes them by value and rounds the grid up to whole blocks.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)
#define G_DEVICE device
#define G_INLINE inline
#define G_SLOT(n) [[buffer(n)]]
#define G_PARAM(T) constant T&
#define G_KERNEL(name, ...) template <int> [[kernel]] void name(__VA_ARGS__, uint i [[thread_position_in_grid]])
#define G_START
typedef ulong grad_size;
typedef uchar grad_byte;
G_INLINE float grad_exp(float x) {
    return precise::exp(x);
}
G_INLINE float grad_log(float x) {
    return precise::log(x);
}
G_INLINE float grad_tanh(float x) {
    return precise::tanh(x);
}
G_INLINE float grad_round(float x, grad_size kind) {
    return kind ? float(bfloat(x)) : x;
}
G_INLINE float grad_load(const device grad_byte* x, grad_size i, grad_size kind) {
    return kind ? float(((const device bfloat*)x)[i]) : ((const device float*)x)[i];
}
#else
#define G_DEVICE
#define G_INLINE __device__ __forceinline__
#define G_SLOT(n)
#define G_PARAM(T) T
#define G_KERNEL(name, ...) extern "C" __global__ void name(__VA_ARGS__, u64 nthreads)
#define G_START                                                                                                          \
    const u64 i = index();                                                                                               \
    if (i >= nthreads) return
typedef u64 grad_size;
typedef unsigned char grad_byte;
G_INLINE float grad_exp(float x) {
    return expf(x);
}
G_INLINE float grad_log(float x) {
    return logf(x);
}
G_INLINE float grad_tanh(float x) {
    return tanhf(x);
}
G_INLINE float grad_round(float x, grad_size kind) {
    return kind ? round_bf16(x) : x;
}
G_INLINE float grad_load(const grad_byte* x, grad_size i, grad_size kind) {
    return load_kind(x, i, (u32)kind);
}
#endif

#define G_READ(n, T, x) const G_DEVICE T* x G_SLOT(n)
#define G_WRITE(n, T, x) G_DEVICE T* x G_SLOT(n)
#define G_SIZE(n, x) G_PARAM(grad_size) x G_SLOT(n)
#define G_FLOAT(n, x) G_PARAM(float) x G_SLOT(n)

// Add each contribution once, after its complete sum.
G_INLINE void grad_put(G_DEVICE float* out, grad_size i, float part, grad_size add) {
    out[i] = add ? out[i] + part : part;
}

G_KERNEL(grad_add, G_READ(0, float, x), G_WRITE(1, float, out), G_SIZE(2, add)) {
    G_START;
    grad_put(out, i, x[i], add);
}

// An absent gradient branch contributes zero without a scratch allocation.
G_KERNEL(grad_zero, G_WRITE(0, float, out)) {
    G_START;
    out[i] = 0.0f;
}

// One writer for each weight. Continue its previous sum in data order.
G_KERNEL(grad_fold, G_READ(0, grad_byte, x), G_READ(1, float, dy), G_WRITE(2, float, sum), G_SIZE(3, rows),
         G_SIZE(4, inputs), G_SIZE(5, outputs), G_SIZE(6, kind)) {
    G_START;
    float v = sum[i];
    for (grad_size r = 0; r < rows; ++r)
        v += dy[r * outputs + i / inputs] * grad_load(x, r * inputs + i % inputs, kind);
    sum[i] = v;
}

// Interpolate from the nearer endpoint, as the CPU's single-tensor Adam does.
G_KERNEL(grad_adam, G_READ(0, float, p), G_READ(1, float, g), G_READ(2, float, m), G_READ(3, float, v),
         G_WRITE(4, float, nm), G_WRITE(5, float, nv), G_WRITE(6, float, np), G_FLOAT(7, w), G_FLOAT(8, decay),
         G_FLOAT(9, keep), G_FLOAT(10, step), G_FLOAT(11, root), G_FLOAT(12, eps)) {
    G_START;
    float d = g[i] - m[i];
    float first = w < 0.5f ? m[i] + w * d : g[i] - d * (1.0f - w);
    float second = v[i] * decay + keep * g[i] * g[i];
    nm[i] = first;
    nv[i] = second;
    np[i] = p[i] + (-step * first) / (sqrt(second) / root + eps);
}

#define G_UINT(n, x) G_PARAM(unsigned int) x G_SLOT(n)

// dY is always float, even when the forward pass read lower precision weights.
G_KERNEL(grad_dense, G_READ(0, grad_byte, w), G_READ(1, float, dy), G_WRITE(2, float, dx), G_SIZE(3, kind),
         G_SIZE(4, outputs), G_SIZE(5, inputs), G_SIZE(6, add)) {
    G_START;
    float sum = 0.0f;
    for (grad_size j = 0; j < outputs; ++j)
        sum += dy[(i / inputs) * outputs + j] * grad_load(w, j * inputs + i % inputs, kind);
    grad_put(dx, i, sum, add);
}

// A packed element touches at most two bytes. Palettes have already been decoded.
G_KERNEL(grad_affine, G_READ(0, grad_byte, w), G_READ(1, grad_byte, s), G_READ(2, grad_byte, b), G_READ(3, float, dy),
         G_WRITE(4, float, dx), G_UINT(5, bits), G_SIZE(6, group_size), G_UINT(7, kind), G_SIZE(8, outputs),
         G_SIZE(9, inputs), G_SIZE(10, add), G_SIZE(11, rounded)) {
    G_START;
    float sum = 0.0f;
    for (grad_size j = 0; j < outputs; ++j) {
        grad_size pos = j * inputs + i % inputs;
        grad_size bit = pos * bits;
        unsigned int q = w[bit / 8];
        if (bit % 8 + bits > 8) q |= (unsigned int)w[bit / 8 + 1] << 8;
        q = (q >> (bit % 8)) & ((1u << bits) - 1);
        float scale = grad_load(s, pos / group_size, kind);
        float bias = grad_load(b, pos / group_size, kind);
#ifdef __METAL_VERSION__
        float weight = rounded ? grad_round(fma(scale, float(q), bias), 1) : scale * float(q) + bias;
#else
        float weight = rounded ? round_bf16(fmaf(scale, float(q), bias)) : scale * float(q) + bias;
#endif
        sum += dy[(i / inputs) * outputs + j] * weight;
    }
    grad_put(dx, i, sum, add);
}

// Finish the gradient of a row with the forward inverse and the ordered inner sum.
G_INLINE void grad_norm_row(const G_DEVICE grad_byte* x, const G_DEVICE float* w, const G_DEVICE float* dy,
                            G_DEVICE float* dx, grad_size row, grad_size width, grad_size group, grad_size groups,
                            grad_size kind, grad_size add, float inv, float inner) {
    float cubed = inv * inv * inv;
    float mean = inner / float(width);
    for (grad_size j = 0; j < width; ++j) {
        float g = groups ? dy[row + j] * w[group + j] : dy[row + j];
        grad_put(dx, row + j, inv * g - grad_load(x, row + j, kind) * cubed * mean, add);
    }
}

// CUDA's ordinary norm also sums the squares from -0 and uses correctly rounded sqrt.
G_KERNEL(grad_norm, G_READ(0, grad_byte, x), G_READ(1, float, w), G_READ(2, float, dy), G_WRITE(3, float, dx),
         G_SIZE(4, width), G_SIZE(5, groups), G_SIZE(6, kind), G_SIZE(7, add), G_FLOAT(8, eps)) {
    G_START;
    grad_size row = i * width, group = groups ? (i % groups) * width : 0;
    float square = -0.0f, inner = 0.0f;
    for (grad_size j = 0; j < width; ++j) {
        float v = grad_load(x, row + j, kind);
        float g = groups ? dy[row + j] * w[group + j] : dy[row + j];
        square += v * v;
        inner += g * v;
    }
#ifdef __METAL_VERSION__
    float inv = 1.0f / precise::sqrt(square / float(width) + eps);
#else
    float inv = 1.0f / __fsqrt_rn(square / float(width) + eps);
#endif
    grad_norm_row(x, w, dy, dx, row, width, group, groups, kind, add, inv, inner);
}

G_KERNEL(grad_norm_with_inverse, G_READ(0, grad_byte, x), G_READ(1, float, w), G_READ(2, float, dy),
         G_READ(3, float, inverses), G_WRITE(4, float, dx), G_SIZE(5, width), G_SIZE(6, groups),
         G_SIZE(7, kind), G_SIZE(8, add)) {
    G_START;
    grad_size row = i * width, group = groups ? (i % groups) * width : 0;
    float inner = 0.0f;
    for (grad_size j = 0; j < width; ++j) {
        float g = groups ? dy[row + j] * w[group + j] : dy[row + j];
        inner += g * grad_load(x, row + j, kind);
    }
    grad_norm_row(x, w, dy, dx, row, width, group, groups, kind, add, inverses[i], inner);
}

G_INLINE float grad_sigmoid(float x) {
#ifdef __METAL_VERSION__
    // Match the forward's sign-symmetric sigmoid before rounding SiLU.
    float y = 1.0f / (1.0f + grad_exp(abs(x)));
    return x < 0 ? y : 1.0f - y;
#else
    return 1.0f / (1.0f + grad_exp(-x));
#endif
}
G_INLINE float grad_silu(float v) {
    float s = grad_sigmoid(v);
    return s * (1.0f + v * (1.0f - s));
}

// A flat part of a clamp stops the gradient even for a nonfinite seed.
G_INLINE float grad_slope(float v, float dy, grad_size op, float lo, float hi) {
    switch (op) {
    case 1:
        return dy * grad_silu(v);
    case 2: {
        float s = grad_sigmoid(v);
        return dy * (s * (1.0f - s));
    }
    case 3:
        return v <= 0 ? 0.0f : dy;
    case 4:
        return dy * (2.0f * v);
    case 5: {
        float t = grad_tanh(v);
        return dy * (1.0f - t * t);
    }
    case 6:
        return dy * lo;
    case 9:
        return v > lo ? dy : 0.0f;
    case 10:
        return v < hi ? dy : 0.0f;
    case 11:
        return v > lo && v < hi ? dy : 0.0f;
    default:
        return dy;
    }
}

G_KERNEL(grad_unary, G_READ(0, grad_byte, x), G_READ(1, float, dy), G_WRITE(2, float, dx), G_SIZE(3, kind),
         G_SIZE(4, add), G_SIZE(5, op), G_FLOAT(6, a), G_FLOAT(7, b)) {
    G_START;
    float lo = op == 6 ? a : grad_round(a, kind);
    grad_put(dx, i, grad_slope(grad_load(x, i, kind), dy[i], op, lo, grad_round(b, kind)), add);
}

// width=1 also covers the gradient of an elementwise product.
G_KERNEL(grad_scale, G_READ(0, grad_byte, s), G_READ(1, float, dy), G_WRITE(2, float, dx), G_SIZE(3, kind),
         G_SIZE(4, add), G_SIZE(5, width)) {
    G_START;
    grad_put(dx, i, dy[i] * grad_load(s, i / width, kind), add);
}

G_KERNEL(grad_dot, G_READ(0, grad_byte, x), G_READ(1, float, dy), G_WRITE(2, float, ds), G_SIZE(3, kind), G_SIZE(4, add),
         G_SIZE(5, width)) {
    G_START;
    float sum = -0.0f;
    for (grad_size j = i * width; j < (grad_size(i) + 1) * width; ++j)
        sum += dy[j] * grad_load(x, j, kind);
    grad_put(ds, i, sum, add);
}

G_KERNEL(grad_swiglu, G_READ(0, grad_byte, gate), G_READ(1, grad_byte, up), G_READ(2, float, dy),
         G_WRITE(3, float, dgate), G_WRITE(4, float, dup), G_SIZE(5, kind), G_SIZE(6, ag), G_SIZE(7, au),
         G_SIZE(8, twice), G_SIZE(9, bounded), G_FLOAT(10, limit)) {
    G_START;
    float g = grad_load(gate, i, kind), u = grad_load(up, i, kind);
    float cap = grad_round(limit, kind);
    bool gate_kept = !bounded || g < cap;
    bool up_kept = !bounded || (u > -cap && u < cap);
    if (bounded) {
        g = g > cap ? cap : g;
        u = u > cap ? cap : (u < -cap ? -cap : u);
    }
    grad_put(dgate, i, gate_kept ? dy[i] * u * grad_silu(g) : 0.0f, ag);
    float factor = g * grad_sigmoid(g);
    grad_put(dup, i, up_kept ? dy[i] * (twice ? grad_round(factor, kind) : factor) : 0.0f, au);
}

// Weight applied before the SwiGLU's last rounding. Sum a row in channel order.
G_KERNEL(grad_activation_weight, G_READ(0, grad_byte, gate), G_READ(1, grad_byte, up),
         G_READ(2, float, da), G_WRITE(3, float, dw), G_SIZE(4, width), G_SIZE(5, kind),
         G_SIZE(6, twice), G_SIZE(7, bounded), G_FLOAT(8, limit)) {
    G_START;
    float cap = grad_round(limit, kind), sum = -0.0f;
    for (grad_size c = 0; c < width; ++c) {
        grad_size at = grad_size(i) * width + c;
        float g = grad_load(gate, at, kind), u = grad_load(up, at, kind);
        if (bounded) {
            g = g > cap ? cap : g;
            u = u > cap ? cap : (u < -cap ? -cap : u);
        }
        float silu = g * grad_sigmoid(g);
        float value = (twice ? grad_round(silu, kind) : silu) * u;
        sum += da[at] * value;
    }
    dw[i] = sum;
}

// Move the named rows bit for bit, with one writer per element.
G_KERNEL(grad_gather, G_READ(0, grad_byte, source), G_READ(1, unsigned int, rows),
         G_WRITE(2, grad_byte, out), G_SIZE(3, width), G_SIZE(4, words)) {
    G_START;
    const grad_size at = grad_size(rows[i / width]) * width + i % width;
    if (words)
        ((G_DEVICE unsigned int*)out)[i] = ((const G_DEVICE unsigned int*)source)[at];
    else
        ((G_DEVICE unsigned short*)out)[i] = ((const G_DEVICE unsigned short*)source)[at];
}

// One row's ordered pullback through scoring and weighing, with its choices fixed.
G_KERNEL(grad_route, G_READ(0, float, scores), G_READ(1, unsigned int, table),
         G_READ(2, float, dw), G_WRITE(3, float, ds), G_SIZE(4, rows), G_SIZE(5, experts),
         G_SIZE(6, mode), G_SIZE(7, norm), G_FLOAT(8, epsilon), G_FLOAT(9, scale)) {
    G_START;
    const grad_size first = table[i], end = table[grad_size(i) + 1];
    const G_DEVICE unsigned int* ids = table + rows + 1;
    const grad_size row = grad_size(i) * experts;
    ds += row;
    const bool native = mode == 1 || mode == 2;
    const bool softmax = mode == 2 || mode == 5;
    const grad_size pick_start = rows * experts * (mode == 0 ? 3 : mode == 3 ? 0 : 1);
    const bool divide = norm == 2 || (norm == 1 && end - first > 1);
    float denom = 1.0f;
    if (native && divide) {
        denom = 0.0f;
        for (grad_size p = first; p != end; ++p) {
            float picked = scores[row + ids[p]];
            denom = p == first ? picked : denom + picked;
        }
        denom += epsilon;
    }

    float weight_dot = 0.0f;
    for (grad_size p = first; p != end; ++p) {
        float right = native ? (divide ? scores[row + ids[p]] / denom : 0.0f) : scores[pick_start + 3 * p + 2];
        if (right != 0.0f) weight_dot += dw[p] * right;
    }
    for (grad_size e = 0; e != experts; ++e) ds[e] = 0.0f;
    float score_dot = 0.0f;
    for (grad_size p = first; p != end; ++p) {
        grad_size e = ids[p];
        grad_size factor = pick_start + 3 * p;
        float diagonal = native ? scale / denom : scores[factor];
        float left = native ? (divide ? -diagonal : 0.0f) : scores[factor + 1];
        float share = diagonal * dw[p];
        if (left != 0.0f) share += left * weight_dot;
        ds[e] += share;
        float right = softmax ? scores[row + e] : mode == 0 ? scores[(row + e) * 3 + 2] : 0.0f;
        if (right != 0.0f) score_dot += share * right;
    }
    for (grad_size e = 0; e != experts; ++e) {
        float score = mode == 3 ? 1.0f : scores[(row + e) * (mode == 0 ? 3 : 1)];
        float diagonal = mode == 1 ? score * (1.0f - score) : score;
        float left = softmax ? -score : mode == 0 ? scores[(row + e) * 3 + 1] : 0.0f;
        float share = ds[e] == 0.0f ? 0.0f : diagonal * ds[e];
        if (left != 0.0f) share += left * score_dot;
        ds[e] = share;
    }
}

// Match the forward projection's contraction on each device.
G_INLINE float grad_madd(float a, float v, float sum) {
#ifdef __METAL_VERSION__
    return fma(a, v, sum);
#else
    return sum + a * v;
#endif
}

// Project activations into an adapter or project its hidden rows back out.
G_KERNEL(grad_project, G_READ(0, grad_byte, x), G_READ(1, float, w), G_WRITE(2, float, y), G_SIZE(3, inputs),
         G_SIZE(4, outputs), G_SIZE(5, kind), G_FLOAT(6, scale)) {
    G_START;
    float sum = -0.0f;
    for (grad_size j = 0; j < inputs; ++j)
        sum = grad_madd(w[(i % outputs) * inputs + j], grad_load(x, (i / outputs) * inputs + j, kind), sum);
    y[i] = sum * scale;
}

// Share the activation across terms, even when their ranks differ.
G_INLINE void grad_stack(grad_size i, const G_DEVICE grad_byte* x, const G_DEVICE float* a, const G_DEVICE float* b,
                         const G_DEVICE float* c, G_DEVICE float* ya, G_DEVICE float* yb, G_DEVICE float* yc,
                         grad_size inputs, grad_size kind, grad_size ra, grad_size rb, grad_size rc) {
    grad_size stride = ra > rb ? ra : rb;
    if (rc > stride) stride = rc;
    grad_size row = i / stride, r = i % stride;
    float sa = -0.0f, sb = -0.0f, sc = -0.0f;
    for (grad_size j = 0; j < inputs; ++j) {
        float v = grad_load(x, row * inputs + j, kind);
        grad_size k = r * inputs + j;
        if (r < ra) sa = grad_madd(a[k], v, sa);
        if (r < rb) sb = grad_madd(b[k], v, sb);
        if (r < rc) sc = grad_madd(c[k], v, sc);
    }
    if (r < ra) ya[row * ra + r] = sa;
    if (r < rb) yb[row * rb + r] = sb;
    if (r < rc) yc[row * rc + r] = sc;
}

G_KERNEL(grad_pair, G_READ(0, grad_byte, x), G_READ(1, float, a), G_READ(2, float, b), G_WRITE(3, float, ya),
         G_WRITE(4, float, yb), G_SIZE(5, inputs), G_SIZE(6, kind), G_SIZE(7, ra), G_SIZE(8, rb)) {
    G_START;
    grad_stack(i, x, a, b, nullptr, ya, yb, nullptr, inputs, kind, ra, rb, 0);
}

G_KERNEL(grad_triple, G_READ(0, grad_byte, x), G_READ(1, float, a), G_READ(2, float, b), G_READ(3, float, c),
         G_WRITE(4, float, ya), G_WRITE(5, float, yb), G_WRITE(6, float, yc), G_SIZE(7, inputs), G_SIZE(8, kind),
         G_SIZE(9, ra), G_SIZE(10, rb), G_SIZE(11, rc)) {
    G_START;
    grad_stack(i, x, a, b, c, ya, yb, yc, inputs, kind, ra, rb, rc);
}

// Both products in the adapter backward use float inputs and row-major float weights.
G_KERNEL(grad_rank, G_READ(0, float, g), G_READ(1, float, w), G_WRITE(2, float, out), G_SIZE(3, inputs),
         G_SIZE(4, outputs), G_SIZE(5, add), G_FLOAT(6, scale)) {
    G_START;
    float sum = -0.0f;
    for (grad_size j = 0; j < outputs; ++j)
        sum += (g[(i / inputs) * outputs + j] * scale) * w[j * inputs + i % inputs];
    grad_put(out, i, sum, add);
}

// The forward and backward use the same compensated sum even for wide vocabularies.
G_INLINE float grad_total(const G_DEVICE grad_byte* scores, grad_size base, grad_size width, grad_size kind, float top) {
    float sum = 0.0f, error = 0.0f;
    for (grad_size j = 0; j < width; ++j) {
        float term = grad_exp(grad_load(scores, base + j, kind) - top) - error;
        float next = sum + term;
        error = (next - sum) - term;
        sum = next;
    }
    return sum;
}

G_KERNEL(grad_stats, G_READ(0, grad_byte, scores), G_READ(1, unsigned int, targets), G_READ(2, float, seeds),
         G_WRITE(3, float, out), G_SIZE(4, width), G_SIZE(5, kind), G_SIZE(6, back), G_SIZE(7, add)) {
    G_START;
    grad_size base = i * width, at = 2 * grad_size(i);
    float dp = 0.0f, ds = 0.0f;
    if (back) {
        dp = seeds[at];
        ds = seeds[at + 1];
        if (dp == 0.0f && ds == 0.0f) {
            for (grad_size j = 0; j < width; ++j) grad_put(out, base + j, 0.0f, add);
            return;
        }
    }
    float top = grad_load(scores, base, kind);
    for (grad_size j = 1; j < width; ++j) {
        float v = grad_load(scores, base + j, kind);
        if (v > top || isnan(v)) top = v;
    }
    float sum = grad_total(scores, base, width, kind, top);
    if (!back) {
        float log_sum = grad_log(sum);
        out[at] = (grad_load(scores, base + targets[i], kind) - top) - log_sum;
        out[at + 1] = isinf(top) ? top : top + log_sum;
        return;
    }
    for (grad_size j = 0; j < width; ++j) {
        float e = grad_exp(grad_load(scores, base + j, kind) - top);
        float p = e / sum, g = 0.0f;
        if (dp != 0) g += dp * (float(j == targets[i]) - p);
        if (ds != 0) g += ds * (isinf(top) ? e : p);
        grad_put(out, base + j, g, add);
    }
}

#ifdef __METAL_VERSION__
typedef float grad_acc;
G_INLINE float grad_setting(unsigned int bits) {
    return as_type<float>(bits);
}
#else
typedef double grad_acc;
G_INLINE float grad_setting(unsigned int bits) {
    return __uint_as_float(bits);
}
#endif

// Replay the score steps at a head, stopping at the input of a requested derivative.
G_INLINE float grad_score(float x, grad_size end, const G_DEVICE unsigned int* steps, const G_DEVICE float* by_head,
                          grad_size heads, grad_size h, float distance) {
    for (grad_size s = 0; s < end; ++s) {
        const G_DEVICE unsigned int* step = steps + 4 * s;
        unsigned int op = step[0];
        float a = grad_setting(step[1]), b = grad_setting(step[2]);
        if (op >= 12) {
            float value = by_head[grad_size(step[3]) * heads + h];
            x = op == 12 ? x + value : grad_madd(value, distance, x);
        } else {
            switch (op) {
            case 1:
                x *= grad_sigmoid(x);
                break;
            case 2:
                x = grad_sigmoid(x);
                break;
            case 3:
                x = x < 0 ? 0.0f : x;
                break;
            case 4:
                x *= x;
                break;
            case 5:
                x = grad_tanh(x);
                break;
            case 6:
                x *= a;
                break;
            case 7:
                x += a;
                break;
            default:
                if ((op == 9 || op == 11) && x < a) x = a;
                if ((op == 10 || op == 11) && x > b) x = b;
            }
        }
    }
    return x;
}

// One ordered mean or dQ term for a score with no transforms.
G_INLINE grad_acc grad_query_term(const G_DEVICE grad_acc* work, grad_size cells, grad_size cell,
                                  const G_DEVICE grad_byte* keys, grad_size key_at, grad_size kind,
                                  float top, grad_acc total, grad_acc mean, float scale, bool expectation) {
    const grad_acc weight = grad_acc(grad_exp(float(work[cell]) - top)) / total;
    const grad_acc dw = work[cells + cell];
    return expectation ? weight * dw : weight * (dw - mean) * scale * grad_load(keys, key_at, kind);
}

// Modes 4 and 5 share one scaled Q·K per visible key. Only mode 4 needs V·dY.
// Mode 0 computes the expectation of dWeight for each query head. Modes 1, 2 and 3
// own tiles of dQ, dK and dV respectively. Each visits its contributors in source
// order, including repeated ranges. No atomics or saved probability matrix.
G_KERNEL(grad_attention, G_READ(0, grad_byte, q), G_READ(1, grad_byte, keys), G_READ(2, grad_byte, values),
         G_READ(3, float, dy), G_READ(4, grad_acc, norms), G_READ(5, grad_size, ranges), G_READ(6, unsigned int, steps),
         G_READ(7, float, by_head), G_WRITE(8, grad_acc, work), G_WRITE(9, grad_byte, out), G_SIZE(10, kind), G_SIZE(11, at),
         G_SIZE(12, start), G_SIZE(13, rows), G_SIZE(14, heads), G_SIZE(15, kh), G_SIZE(16, dk), G_SIZE(17, dv),
         G_SIZE(18, nsteps), G_SIZE(19, mode), G_SIZE(20, add), G_SIZE(21, first),
         G_SIZE(22, key_start), G_SIZE(23, value_start), G_SIZE(24, row0), G_SIZE(25, span),
         G_SIZE(26, carry), G_SIZE(27, more), G_SIZE(28, kv_base), G_SIZE(29, group_heads),
         G_FLOAT(30, scale)) {
    G_START;
    // Scratch is compact within a head group. Tensors and score steps
    // retain their original head strides and absolute head indices.
    const grad_size share = heads / kh, active_heads = group_heads * share;
    const grad_size first_head = (kv_base % kh) * share;
    const grad_size cells = rows * active_heads * span;
    // Modes 6 and 7 specialize the ordered mean and dQ for long, plain reads.
    // Adjacent dQ threads read adjacent channels of the same key.
    if (mode == 6 || mode == 7) {
        const bool expectation = mode == 6;
        const grad_size owner = expectation ? i : i / dk;
        const grad_size r = owner / active_heads, h = first_head + owner % active_heads;
        const grad_size pos = (at + r) * heads + h;
        const float top = float(norms[2 * pos]);
        const grad_acc total = norms[2 * pos + 1];
        const grad_acc mean = expectation ? 0 : work[2 * cells + owner];
        const grad_size from = ranges[row0 + r], to = ranges[row0 + r + 1];

        grad_acc sum = 0;
        for (grad_size j = from + 1; j < to; j += 2) {
            const grad_size begin = ranges[j], length = ranges[j + 1] - begin;
            const grad_size offset = owner * span + (begin - ranges[from]);
            const grad_size key_at = ((key_start + begin) * kh + h / share) * dk + i % dk;

            // Expose independent loads without making separate partial sums.
            grad_size k = 0;
            for (; k < length - length % 8; k += 8) {
#pragma unroll
                for (unsigned int t = 0; t < 8; ++t)
                    sum += grad_query_term(work, cells, offset + k + t, keys, key_at + (k + t) * kh * dk,
                                           kind, top, total, mean, scale, expectation);
            }
            for (; k < length; ++k)
                sum += grad_query_term(work, cells, offset + k, keys, key_at + k * kh * dk,
                                       kind, top, total, mean, scale, expectation);
        }
        if (expectation)
            work[2 * cells + owner] = sum;
        else
            grad_put((G_DEVICE float*)out, pos * dk + i % dk, float(sum), add);
        return;
    }

    if (mode >= 4) {
        const grad_size owner = i / span, r = owner / active_heads;
        const grad_size h = first_head + owner % active_heads;
        const grad_size row = row0 + r, pos = (at + r) * heads + h, kv = h / share;
        const grad_size k = ranges[ranges[row]] + i % span;
        // Skip gaps and padding. Overlapping ranges share a dot, but not a contribution.
        for (grad_size j = ranges[row] + 1; j < ranges[row + 1]; j += 2) {
            if (k < ranges[j] || k >= ranges[j + 1]) continue;
            const grad_size key_at = ((key_start + k) * kh + kv) * dk;
            float dot = 0.0f;
            for (grad_size c = 0; c < dk; ++c) {
                float x = grad_load(q, pos * dk + c, kind), y = grad_load(keys, key_at + c, kind);
                dot = grad_madd(x, y, dot);
            }
            work[i] = dot * scale;
            if (mode == 4) {
                const grad_size value_at = ((value_start + k) * kh + kv) * dv;
                grad_acc dw = 0;
                for (grad_size c = 0; c < dv; ++c)
                    dw += grad_acc(grad_load(values, value_at + c, kind)) * dy[pos * dv + c];
                work[cells + i] = dw;
            }
            break;
        }
        return;
    }

    const bool query = mode < 2;
    const grad_size width = mode == 3 ? dv : dk;
    const grad_size tiles = mode == 0 ? 1 : (width + 7) / 8;
    const grad_size tile = i % tiles * 8;
    const grad_size local_owner = i / tiles;
    // Divide once in the compact grid, then shift into the full tensor.
    const grad_size pitch = query ? active_heads : group_heads;
    const grad_size index = local_owner / pitch, within = local_owner % pitch;
    const grad_size row = query ? index : 0;
    const grad_size head = first_head + (query ? within : within * share);
    const grad_size key_head = head / share;
    const grad_size key = kv_base / kh + index;
    // Partial sums have only this group's heads. Final destinations have all heads.
    const grad_size partial = (kv_base / kh * group_heads + local_owner) * width;
    grad_acc sums[8] = {};
    if (!query && row0 != 0) {
        for (unsigned int c = 0; c < 8 && tile + c < width; ++c)
            sums[c] = work[carry + partial + tile + c];
    }
    for (grad_size r = row; r < (query ? row + 1 : rows); ++r) {
        const grad_size from = ranges[row0 + r], to = ranges[row0 + r + 1];
        // All heads sharing this key see the same range multiplicity.
        grad_size count = (to - from - 1) / 2;
        if (!query) {
            count = 0;
            for (grad_size j = from + 1; j < to; j += 2)
                if (ranges[j] <= key && key < ranges[j + 1]) ++count;
            if (count == 0) continue;
        }
        for (grad_size h = head; h < head + (query ? 1 : share); ++h) {
            const grad_size pos = (at + r) * heads + h;
            const grad_size local_head = r * active_heads + (h - first_head);
            const float top = float(norms[2 * pos]);
            const grad_acc total = norms[2 * pos + 1];
            for (grad_size n = 0; n < count; ++n) {
                const grad_size j = from + 1 + 2 * n;
                const grad_size begin = query ? ranges[j] : key;
                const grad_size end = query ? ranges[j + 1] : key + 1;
                for (grad_size k = begin; k < end; ++k) {
                    const grad_size key_at = ((key_start + k) * kh + key_head) * dk;
                    const grad_size cell = local_head * span + (k - ranges[from]);
                    grad_size a = start + r, b = first + k;
                    float distance = a >= b ? float(a - b) : -float(b - a);
                    float raw = float(work[cell]);
                    float score = grad_score(raw, nsteps, steps, by_head, heads, h, distance);
                    grad_acc weight = grad_acc(grad_exp(score - top)) / total;
                    if (mode == 3) {
                        for (unsigned int c = 0; c < 8 && tile + c < dv; ++c)
                            sums[c] += weight * dy[pos * dv + tile + c];
                        continue;
                    }
                    const grad_acc dw = work[cells + cell];
                    if (mode == 0) {
                        sums[0] += weight * dw;
                        continue;
                    }

                    grad_acc ds = weight * (dw - work[2 * cells + local_head]);
                    bool stopped = false;
                    for (grad_size s = nsteps; s > 0; --s) {
                        const G_DEVICE unsigned int* step = steps + 4 * (s - 1);
                        unsigned int op = step[0];
                        if (op >= 12) continue;
                        float x = grad_score(raw, s - 1, steps, by_head, heads, h, distance);
                        float lo = grad_setting(step[1]), hi = grad_setting(step[2]);
                        if ((op == 3 || op >= 9) && grad_slope(x, 1, op, lo, hi) == 0) {
                            stopped = true;
                            break;
                        }
                        ds *= grad_slope(x, 1, op, lo, hi);
                    }
                    if (stopped) continue;
                    ds *= scale;
                    for (unsigned int c = 0; c < 8 && tile + c < dk; ++c) {
                        float v =
                            query ? grad_load(keys, key_at + tile + c, kind) : grad_load(q, pos * dk + tile + c, kind);
                        sums[c] += ds * v;
                    }
                }
            }
        }
    }
    if (mode == 0) {
        // Keep the mean in the same precision as the dot product it will be subtracted from.
        work[2 * cells + local_owner] = sums[0];
    } else {
        grad_size base = (query ? (at + row) * heads + head : key * kh + key_head) * width;
        for (unsigned int c = 0; c < 8 && tile + c < width; ++c) {
            if (!query && more)
                work[carry + partial + tile + c] = sums[c];
            else
                grad_put((G_DEVICE float*)out, base + tile + c, float(sums[c]), add);
        }
    }
}
