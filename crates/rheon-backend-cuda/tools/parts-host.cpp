// One host thread per lane. All lanes must take the same shuffles. This checks
// the kernel bodies on the CPU, not PTX execution or GPU scheduling.
#include <algorithm>
#include <barrier>
#include <thread>
#include "cuda-host.hpp"

static std::barrier<> lanes(32);
static Dim gridDim;

// Consecutive shuffles cannot overwrite values still in use by a neighbour.
static void __syncwarp() { lanes.arrive_and_wait(); }

template<class T>
static T __shfl_xor_sync(u32 mask, T v, int bit) {
    static T data[32];
    u32 lane = threadIdx.x % 32;
    assert(mask == 0xffffffffu && bit > 0 && bit < 32);
    data[lane] = v;
    __syncwarp();
    T other = data[lane ^ bit];
    __syncwarp();
    return other;
}

#include "../kernels/warp.cu"
#include "../kernels/projections.cu"
#include "../kernels/reductions.cu"
#include "../kernels/stream.cu"
#include "../kernels/attn.cu"
#include "../kernels/parallel.cu"
#include "../kernels/streams.cu"
// Only the sequential route fixture uses this intrinsic.
static void atomicExch(u32* word, u32 v) { *word = v; }
#include "../kernels/routed.cu"
using std::isinf;
// Count activation reads by the host-executed gradient kernels.
static thread_local u64 gradient_reads;
#define load_kind(...) (++gradient_reads, load_kind(__VA_ARGS__))
#include "../../rheon-gpu-backward/src/backward.h"
#undef load_kind

// No inter-warp dependencies. Reuse the 32 workers across a grid.
template<class F>
void launch(u32 blocks, F run, u32 warps = 1) {
    gridDim.x = blocks;
    blockDim.x = warps * 32;
    std::vector<std::thread> workers;
    for (u32 lane = 0; lane < 32; ++lane) {
        workers.emplace_back([&, lane] {
            for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x) {
                for (u32 w = 0; w < warps; ++w) {
                    threadIdx.x = w * 32 + lane;
                    run();
                    __syncwarp();
                }
            }
        });
    }
    for (auto& worker : workers) worker.join();
}

// Dyadic samples keep the unpacked weight reference exact.
static float sample(u32 i) { return (int((i * 16777619u) % 31) - 15) / 16.0f; }

// Ordinary arrays, non-byte-aligned indices, and a zero-bit palette.
static void packed() {
    constexpr u32 cols = 512, outputs = 8, groups = 3, rows = 7, pairs = outputs * cols / 64;
    u32 weight[outputs * cols / 8];
    u16 scale[pairs], bias[pairs], palette[16], x[rows * groups * cols];
    unsigned char indices[(pairs * 3 + 5) / 8 + 4] = {};
    for (u32 i = 0; i < outputs * cols / 8; ++i) weight[i] = i * 2654435761u;
    for (u32 i = 0; i < pairs; ++i) {
        scale[i] = bf16_of(sample(i));
        bias[i] = bf16_of(sample(i + 9));
        if (i < 8) {
            palette[2 * i] = scale[i];
            palette[2 * i + 1] = bias[i];
        }
        for (u32 j = 0; j < 3; ++j) {
            u32 bit = 5 + i * 3 + j;
            indices[bit / 8] |= ((i >> j) & 1) << (bit % 8);
        }
    }
    u64 maps[] = {
        (u64)weight, (u64)scale, (u64)bias, 64, 0,
        (u64)weight, (u64)palette, (u64)indices, 64, 0x10503,
        (u64)weight, (u64)palette, (u64)indices, 64, 0x10000
    };
    for (u32 i = 0; i < rows * groups * cols; ++i) x[i] = bf16_of(sample(i + 99));
    float terms[rows * groups * cols / 8 * 9], offsets[outputs];
    for (u32 i = 0; i < outputs; ++i) offsets[i] = sample(i + 47);
    launch(rows * groups * cols / 256, [&] { warp_prepare(x, terms, rows * groups * cols / 8); });
    for (u32 n : {1u, 2u, rows}) {
        u16 y[rows * groups * outputs];
        launch((n + 3) / 4 * groups, [&] {
            warp_linear(terms, maps, n == 1 ? offsets : nullptr, y, n, groups, cols, outputs);
        }, 8);
        for (u32 r = 0; r < n * groups; ++r) {
            for (u32 o = 0; o < outputs; ++o) {
                double expected = n == 1 ? offsets[o] : 0;
                for (u32 k = 0; k < cols; ++k) {
                    u32 i = o * cols + k;
                    u32 p = i / 64;
                    if (r % groups == 1) p %= 8;
                    if (r % groups == 2) p = 0;
                    u32 v = (weight[i / 8] >> (4 * (k % 8))) & 15;
                    expected += sample(r * cols + k + 99) * (v * sample(p) + sample(p + 9));
                }
                assert(y[r * outputs + o] == bf16_of(float(expected)));
            }
        }
    }
}

// Two maps with different storage kinds, including a tail in the launch.
static void dense() {
    float x[30], w[10], out[12];
    u16 b[10];
    for (u32 i = 0; i < 30; ++i) x[i] = sample(i);
    for (u32 i = 0; i < 10; ++i) {
        w[i] = sample(i + 13);
        b[i] = bf16_of(sample(i + 5));
    }
    u64 maps[] = {(u64)w, KIND_F32, (u64)b, KIND_BF16};
    for (bool transposed : {false, true}) {
        launch(1, [&] { dense_maps_f32(x, maps, out, 3, 2, 5, 2, transposed); });
        for (u32 i = 0; i < 12; ++i) {
            float sum = 0;
            for (u32 k = 0; k < 5; ++k) {
                u32 at = transposed ? 2 * k + i % 2 : (i % 2) * 5 + k;
                sum += x[i / 2 * 5 + k] * sample(at + (i / 2 % 2 ? 5 : 13));
            }
            assert(sum == out[i]);
        }
    }
}

// Non-power-of-two rows and grouped RMS weights, checked in double precision.
static void norms() {
    constexpr u32 width = 67;
    float x[2 * width], w[2 * width], bias[width], y[2 * width];
    u16 b[2 * width], rounded[2 * width], grouped[2 * width];
    float rms_f32[2 * width], inverses_f32[2], inverses_bf16[2];
    for (u32 i = 0; i < 2 * width; ++i) {
        x[i] = sample(i);
        b[i] = bf16_of(x[i]);
        w[i] = sample(i + 41);
        bias[i % width] = sample(i % width + 69);
    }
    launch(2, [&] { warp_layer_f32(x, w, bias, y, 2, width, 1e-5f); });
    launch(2, [&] { warp_rms_bf16(b, w, rounded, width, 1e-5f, 1, 1); });
    launch(2, [&] { warp_rms_bf16(b, w, grouped, width, 1e-5f, 0, 2); });
    launch(2, [&] { warp_rms_f32(x, nullptr, rms_f32, width, 1e-5f, 0, 1); });
    launch(2, [&] { warp_rms_inverse_f32(x, inverses_f32, width, 1e-5f); });
    launch(2, [&] { warp_rms_inverse_bf16(b, inverses_bf16, width, 1e-5f); });
    for (u32 r = 0; r < 2; ++r) {
        double mean = 0, squares = 0;
        for (u32 c = 0; c < width; ++c) {
            double v = x[r * width + c];
            mean += v / width;
            squares += v * v / width;
        }
        for (u32 c = 0; c < width; ++c) {
            u32 i = r * width + c;
            double z = (x[i] - mean) / std::sqrt(squares - mean * mean + 1e-5);
            assert(std::abs(y[i] - (z * w[c] + bias[c])) < 1e-6);
            float rms = float(x[i] / std::sqrt(squares + 1e-5));
            assert(rounded[i] == bf16_of(round_bf16(rms) * w[c]));
            assert(grouped[i] == bf16_of(rms * w[i]));
            assert(rms_f32[i] == x[i] * inverses_f32[r]);
            assert(grouped[i] == bf16_of(x[i] * inverses_bf16[r] * w[i]));
        }
    }
}

// A late NaN invalidates the whole row, and -inf is a valid score.
static void greedy() {
    float x[4 * 65];
    std::fill_n(x, 4 * 65, -INFINITY);
    x[2] = x[32] = 3;
    x[65] = 99;
    x[65 + 63] = NAN;
    x[3 * 65 + 64] = 1;
    u32 out[4];
    launch(4, [&] { warp_best_f32(x, out, 4, 65); });
    assert(out[0] == 2 && out[1] == NOT_A_NUMBER && out[2] == 0 && out[3] == 64);
    launch(1, [&] { warp_best_f32(x, out, 1, 0); });
    assert(out[0] == NOT_A_NUMBER);
}

// A second partial head tile, nonzero row and key offsets, and a masked key.
static void scores() {
    constexpr u32 heads = 37, dim = 9;
    u16 q[2 * heads * dim], w[2 * heads], keys[2 * dim];
    for (u32 i = 0; i < 2 * heads * dim; ++i) q[i] = bf16_of(sample(i));
    for (u32 i = 0; i < 2 * heads; ++i) w[i] = bf16_of(sample(i + 72));
    for (u32 i = 0; i < 2 * dim; ++i) keys[i] = bf16_of(sample(i + 11));
    u64 counts[] = {0, 2};
    for (bool replay : {false, true}) {
        float out[6] = {};
        launch(1, [&] { warp_index_bf16(q, w, keys, out, counts, 1, 1, 2, heads, dim, 3, 1, .137f, .39f, replay, 0); });
        auto cast = [=](float v) { return replay ? round_bf16(v) : v; };
        float sum = 0;
        for (u32 h = heads; h < 2 * heads; ++h) {
            float dot = -0.0f;
            for (u32 c = 0; c < dim; ++c) dot += sample(h * dim + c) * sample(c + 11);
            sum += cast(cast(sample(h + 72) * .137f) * std::max(cast(cast(dot) * .39f), 0.f));
        }
        assert(out[3] == 0 && out[4] == cast(sum) && out[5] == -INFINITY);

        // Interleaved heads round each lane independently before the final reduction.
        for (u32 count : {6u, 19u, 32u, heads}) {
            launch(1, [&] { warp_index_bf16(q, w, keys, out, counts, 1, 1, 2, count, dim, 3, 1, .137f, .39f, replay, 1); });
            float partial[32] = {};
            u32 stride = count < 32 ? 8 : 32;
            for (u32 i = 0; i < count; ++i) {
                u32 h = count + i;
                float dot = -0.0f;
                for (u32 c = 0; c < dim; ++c) dot += sample(h * dim + c) * sample(c + 11);
                float value = cast(cast(sample(h + 72) * .137f) * std::max(cast(cast(dot) * .39f), 0.f));
                partial[i % stride] = cast(value + partial[i % stride]);
            }
            float result = 0;
            if (stride == 8) {
                for (u32 j = 0; j < std::min(count, stride); ++j) result = cast(partial[j] + result);
            } else {
                for (u32 n = 32; n > 1; n /= 2)
                    for (u32 j = 0; j < n/2; ++j) partial[j] = partial[2*j] + partial[2*j+1];
                result = cast(partial[0]);
            }
            assert(out[4] == result && out[5] == -INFINITY);
        }
    }
}

// Compare both schedules and isolated rows with a materialized double softmax.
static void latent(u32 width) {
    constexpr u32 heads = 3, rows = 3;
    const u32 stride = heads * width;
    std::vector<float> q(rows * stride), keys(6 * width), one(q.size()), two(q.size()), cut(q.size());
    for (u32 i = 0; i < q.size(); ++i) q[i] = sample(i + 12);
    for (u32 i = 0; i < keys.size(); ++i) keys[i] = sample(i + 5);
    u64 spans[] = {(u64)keys.data(), (u64)(keys.data() + width), 0}, counts[] = {4, 2, 0};
    u32 picks[] = {0, 2, 3, 5, 1, 4, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u};
    const u32 tiles = (width + 511) / 512;
    launch(rows * heads * tiles, [&] {
        stream_f32(q.data(), spans, picks, 4, counts, one.data(), heads, width, .125f);
    });
    launch(rows * 2 * tiles, [&] {
        paired_f32(q.data(), spans, picks, 4, counts, two.data(), heads, width, .125f);
    });
    for (u32 r = 0; r < rows; ++r) {
        launch(2 * tiles, [&] {
            paired_f32(q.data() + r * stride, spans + r, picks + r * 4, 4, counts + r,
                       cut.data() + r * stride, heads, width, .125f);
        });
        auto value = [&](u32 j, u32 c) { return keys[(picks[4 * r + j] + r) * width + c]; };
        for (u32 h = 0; h < heads; ++h) {
            u32 base = r * stride + h * width;
            double scores[4] = {}, top = -INFINITY, total = 0;
            for (u32 j = 0; j < counts[r]; ++j) {
                for (u32 c = 0; c < width; ++c)
                    scores[j] += .125 * q[base + c] * value(j, c);
                top = std::max(top, scores[j]);
            }
            for (u32 j = 0; j < counts[r]; ++j) total += std::exp(scores[j] - top);
            for (u32 c = 0; c < width; ++c) {
                double sum = 0;
                for (u32 j = 0; j < counts[r]; ++j)
                    sum += std::exp(scores[j] - top) / total * value(j, c);
                assert(std::abs(one[base + c] - sum) < 1e-6);
            }
        }
    }
    assert(one == two && one == cut);
}

// Avoid inf - inf at a leading masked score. All -inf remains undefined.
static void extremes() {
    u16 q[] = {bf16_of(4)}, keys[] = {bf16_of(-2e38f), bf16_of(5)}, out[1];
    u64 spans[] = {(u64)keys}, counts[] = {1};
    u32 picks[] = {0, 1};
    auto run = [&] { paired_bf16(q, spans, picks, 2, counts, out, 1, 1, 1); };
    launch(1, run);
    assert(isnan(bf16_value(out[0])));
    counts[0] = 2;
    launch(1, run);
    assert(out[0] == keys[1]);

    keys[0] = bf16_of(-INFINITY);
    launch(1, run);
    assert(isnan(bf16_value(out[0])));
    std::swap(keys[0], keys[1]);
    launch(1, run);
    assert(isnan(bf16_value(out[0])));

    q[0] = 0;
    keys[0] = keys[1] = bf16_of(2e38f);
    launch(1, run);
    assert(out[0] == keys[0]);
}

// Cross-warp tails, gapped ranges, a sink and a distance step. Wide
// results must match the original two-pass control bit for bit.
static void ordinary() {
    float q = 0.5f, keys[40], slope = -0.1f, sink = 0.25f;
    for (u32 j = 0; j < 40; ++j) keys[j] = sample(j);
    u64 spans[] = {(u64)keys, (u64)keys}, places[] = {42}, firsts[] = {0, 0}, at[] = {0};
    u32 starts[] = {0, 2}, ranges[] = {1, 35, 37, 40}, step = STEP_DISTANCE;
    double want[37], got[37], saved[2], parallel[2];
    blockIdx.x = threadIdx.x = 0;
    attend_weights_f32(&q, spans, starts, ranges, places, firsts, 1, &step, nullptr, nullptr, nullptr, &slope, &sink,
                       want, at, 1, 1, 1, 1, 1, saved);
    launch(1, [&] {
        warp_weights_f32(&q, spans, starts, ranges, places, firsts, 1, &step, nullptr, nullptr, nullptr, &slope, &sink,
                         got, at, 1, 1, 1, 1, 1, parallel);
    });
    assert(std::equal(got, got + 37, want));
    assert(saved[1] > 0 && saved[0] == parallel[0] && saved[1] == parallel[1]);

    // Two nonempty logical blocks separated by an empty one. The last
    // block raises the maximum. Only numerator weights are rounded.
    ranges[1] = 3;
    ranges[3] = 38;
    u64 blocks[] = {0, 0, 2};
    keys[1] = -1; keys[2] = 2; keys[37] = 4;
    BlockWeight terms[3];
    for (u32 kind : {KIND_BF16, KIND_F32, KIND_F16}) {
        float total, result;
        launch(1, [&] {
            block_weights_f32(&q, spans, starts, ranges, places, firsts, 0, nullptr, nullptr, nullptr, nullptr, nullptr,
                              &sink, terms, at, 1, 1, 1, 1, 1, blocks, kind, &total);
        });
        block_values_f32(spans, starts, ranges, terms, at, &result, 1, 1, 1, 1, &total);
        float w = expf(-1.5f), scale = expf(-1.f);
        float den = scale * (w + 1) + 1 + expf(sink - 2);
        assert(total == den && result == (scale * (2 - round_kind(w, kind)) + 4) / den);
    }
}

// Reusing a weight must not alter strides, individual results or the final tail.
static void rows() {
    float x[20], w[6], bias[] = {1, -1}, got[15] = {};
    for (u32 j = 0; j < 20; ++j) x[j] = sample(j);
    for (u32 j = 0; j < 6; ++j) w[j] = sample(j + 33);
    launch(1, [&] { dense_rows_f32(x, w, 0, bias, got, 5, 3, 2, 4, 3); });
    for (u32 r = 0; r < 5; ++r) {
        for (u32 j = 0; j < 2; ++j)
            assert(got[3*r+j] == dense_dot_f32(x, 4*r, w, 0, j, 3) + bias[j]);
        assert(got[3*r+2] == 0);
    }
}

// A dilated window with intermediate snapshots and two streams sharing a value.
static void streams() {
    float x[] = {3, 4}, kept[] = {1, 2}, taps[] = {2, -1}, next[4], out[4];
    launch(1, [&] { short_conv_f32(taps, x, kept, next, out, 2, 1, 2, 2, 2, 1); });
    float expected[] = {2, 3, 3, 4};
    assert(std::equal(next, next + 4, expected));
    assert(out[0] == -sigmoid(-1) && out[1] == 0);

    float keys[] = {0, -1}, value = 2;
    launch(1, [&] { stream_gate_f32(keys, x, &value, out, 2, 2, 1); });
    assert(out[0] == 1 && out[1] == 2 * sigmoid(-2));
    float down[] = {2, -1}, up[] = {0, 1}, weights[] = {0, 0, 0, 0}, low, inject[2], mean;
    launch(1, [&] { stream_low_f32(x, down, weights, &low, inject, 0, 1, 2, 1, 1); });
    launch(1, [&] { stream_mean_f32(x, up, &low, &mean, 0, 1, 2, 1, 1); });
    assert(low == sigmoid(1) && mean == (1.5f + 4 * sigmoid(low)) / 2);
    launch(1, [&] { inject_f32(x, &mean, inject, out, 2, 2, 1); });
    assert(out[0] == 3 + mean && out[1] == 4 + mean);

    const void* segments[] = {kept, x};
    launch(1, [&] { pool_keys_f32(segments, out, 2, 2, 2); });
    assert(out[0] == 2 && out[1] == 3);
    u64 counts[] = {1};
    launch(1, [&] { rectified_f32(segments, x, counts, out, 0, 1, 2, 1, 2, 2); });
    assert(out[0] == 5.5f && out[1] == -INFINITY);
}

// Test sorting, the sticky invalid-pick flag and both affine layouts.
static void routes() {
    float logits[] = {1, 0, 2, 1}, scores[4], weights[3], x[] = {2, -1}, y[3], out;
    u32 packed[6], ids[3], failed = 0;
    finish_route(logits, scores, packed, 1, 4, 3, 0, 1, 0, 1, 0);
    assert(packed[0] == 2 && packed[1] == 0 && packed[2] == 3);
    u64 records[96] = {};
    float w[] = {4, 1};
    records[0] = records[48] = records[72] = (u64)w;
    route_order(packed, records, ids, weights, &failed, 1, 4, 3, 1);
    assert(!failed && ids[0] == 0 && ids[1] == 2 && ids[2] == 3 && weights[1] > weights[0]);
    launch(1, [&] { routed_product_f32(records, ids, x, y, 3, 2, 1, 3, 0, 0); });
    routed_sum_f32(y, weights, &out, 1, 1, 3);
    assert(std::abs(out - 7) < 1e-6f);
    // Repeated ids keep their original weight order when sorted by expert.
    u32 repeated[] = {2, 0, 2, __float_as_uint(.33f), __float_as_uint(-.5f), __float_as_uint(.09f)};
    route_order(repeated, records, ids, weights, &failed, 1, 4, 3, 1);
    assert(!failed && ids[0] == 0 && ids[1] == 2 && ids[2] == 2);
    assert(weights[0] == -.5f && weights[1] == .33f && weights[2] == .09f);
    u32 starts[] = {0, 3}, sources[] = {0, 1, 2};
    float products[] = {-1.37f, 1.77f, 1.77f}, expected;
    u16 narrow[] = {bf16_of(products[0]), bf16_of(products[1]), bf16_of(products[2])};
    u16 actual_bits, expected_bits;
    for (const float* factors : {weights, (float*)nullptr}) {
        combine_f32(products, starts, sources, factors, nullptr, &expected, 1, 1);
        routed_sum_f32(products, factors, &out, 1, 1, 3);
        assert(__float_as_uint(out) == __float_as_uint(expected));
        combine_bf16(narrow, starts, sources, factors, nullptr, &expected_bits, 1, 1);
        routed_sum_bf16(narrow, factors, &actual_bits, 1, 1, 3);
        assert(actual_bits == expected_bits);
    }

    packed[0] = 1; packed[1] = 4;
    route_order(packed, records, ids, weights, &failed, 1, 4, 3, 0);
    assert(failed && ids[0] == ~0u && ids[1] == ~0u);
    launch(1, [&] { routed_product_f32(records, ids, x, y, 3, 2, 1, 3, 0, 0); });
    assert(y[0] == 0 && y[1] == 0 && y[2] == 7);

    u32 values = 0x76543210u, indices = 8;
    u16 pairs[] = {0, 0, bf16_of(.37f), bf16_of(-.125f)}, v[8], want;
    for (u32 i = 0; i < 8; ++i) v[i] = bf16_of(sample(i));
    for (bool palette : {false,true}) {
        u64 m[] = {(u64)&values, palette ? (u64)pairs : (u64)(pairs+2),
                   palette ? (u64)&indices : (u64)(pairs+3), 1, 4, 8, palette ? 1ull : 0ull, palette ? 259ull : 0ull};
        affine_matmul_bf16(v, &values, pairs+2, pairs+3, nullptr, &want, 1, 8, 1, 4, 8, 1);
        assert(bf16_of(routed_dot<Channel_bf16>(m, v, 0, 0, 8, 0)) == want);
        // Constant palettes have no index bits.
        m[1] = (u64)(pairs+2); m[2] = 0; m[6] = 0; m[7] = 256;
        assert(bf16_of(routed_dot<Channel_bf16>(m, v, 0, 0, 8, 0)) == want);
        affine_matmul_rounded_bf16(v, &values, pairs+2, pairs+3, nullptr, &want, 1, 8, 1, 4, 8, 1);
        assert(bf16_of(routed_dot<Channel_bf16>(m, v, 0, 0, 8, 1)) == want);
    }
}

// Execute the scalar CUDA bodies, including the inactive tail of a block.
static void gradients() {
    blockIdx.x = 0;
    float x[] = {2, -1, 3, 4}, dy[] = {2, 1}, sum[] = {1, 2}, dx[4] = {}, product[2] = {};
    auto bytes = [](const float* data) { return reinterpret_cast<const grad_byte*>(data); };
    for (threadIdx.x = 0; threadIdx.x < 32; ++threadIdx.x) {
        grad_fold(bytes(x), dy, sum, 2, 2, 1, 0, 2);
        grad_dense(bytes(x), dy, dx, 0, 1, 2, 0, 4);
        grad_project(bytes(x), x, product, 2, 1, 0, 0.5f, 2);
    }
    assert(sum[0] == 8 && sum[1] == 4);
    assert(dx[0] == 4 && dx[1] == -2 && dx[2] == 2 && dx[3] == -1);
    assert(product[0] == 2.5f && product[1] == 1.0f);

    // Both stacked projections must preserve individual sums for uneven ranks.
    float pair[4], other[2], third[2], folded[4];
    for (threadIdx.x = 0; threadIdx.x < 32; ++threadIdx.x) {
        grad_pair(bytes(x), x, x, pair, other, 2, 0, 2, 1, 4);
        grad_triple(bytes(x), x, x, x, folded, other, third, 2, 0, 2, 1, 1, 4);
    }
    assert(std::equal(pair, pair + 4, folded) && pair[0] == 5 && pair[3] == 25);
    assert(third[0] == 5 && third[1] == 2 && std::equal(other, other + 2, third));

    // Equal logits, first class selected, seeded with minus one for cross-entropy.
    float scores[] = {0, 0}, seeds[] = {-1, 0}, stats[2], ds[2];
    u32 target = 0;
    threadIdx.x = 0;
    grad_stats(bytes(scores), &target, nullptr, stats, 2, 0, 0, 0, 1);
    grad_stats(bytes(scores), &target, seeds, ds, 2, 0, 1, 0, 1);
    assert(stats[0] == -logf(2) && stats[1] == logf(2));
    assert(ds[0] == -0.5f && ds[1] == 0.5f);

    // A packed row [2, 1] and the same product through an adapter transpose.
    grad_byte packed = 0x12;
    float unit = 1, affine[2], rank[2], scaled[2], squared[2], dg[2], du[2], dot;
    for (threadIdx.x = 0; threadIdx.x < 32; ++threadIdx.x) {
        grad_affine(&packed, bytes(&unit), bytes(scores), dy, affine, 4, 2, 0, 1, 2, 0, 0, 2);
        grad_rank(dy, dy, rank, 2, 1, 0, 1, 2);
        grad_scale(bytes(x), dy, scaled, 0, 0, 2, 2);
        grad_dot(bytes(x), dy, &dot, 0, 0, 2, 1);
        grad_unary(bytes(x), dy, squared, 0, 0, 4, 0, 0, 2);
        grad_swiglu(bytes(scores), bytes(x), dy, dg, du, 0, 0, 0, 0, 0, 0, 2);
    }
    assert(affine[0] == 4 && affine[1] == 2 && std::equal(affine, affine + 2, rank));
    assert(scaled[0] == 4 && scaled[1] == 2 && dot == 3);
    assert(squared[0] == 8 && squared[1] == -2);
    assert(dg[0] == 2 && dg[1] == -0.5f && du[0] == 0 && du[1] == 0);

    // At x = 0 with epsilon one, RMS normalization passes the seed through.
    threadIdx.x = 0;
    grad_norm(bytes(scores), nullptr, dy, dx, 2, 0, 0, 0, 1, 1);
    assert(dx[0] == 2 && dx[1] == 1);
    float inverse = 0.25f, explicit_dx[2];
    grad_norm_with_inverse(bytes(scores), nullptr, dy, &inverse, explicit_dx, 2, 0, 0, 0, 1);
    assert(explicit_dx[0] == 0.5f && explicit_dx[1] == 0.25f);
    grad_zero(dx, 1);
    grad_add(dy + 1, dx, 1, 1);
    assert(dx[0] == 1 && dx[1] == 1);

    float m, v, updated;
    grad_adam(x, dy, scores, scores, &m, &v, &updated, 0.5f, 0, 1, 1, 1, 0, 1);
    assert(m == 1 && v == 4 && updated == 1.5f);

    // Two distinct visible keys, each repeated, separated by an unread hole.
    // A zero query assigns equal mass to both. Exercise all 16 tiles per gradient.
    blockDim.x = 32;
    constexpr u64 width = 128;
    float q[width] = {}, keys[4*width] = {}, values[5*width] = {}, seed[width] = {2};
    keys[width] = -1;
    keys[3*width] = 1;
    values[2*width] = 1;
    values[4*width] = 3;
    float dq[width], dk[3*width], dv[3*width];
    double saved[] = {0, 4}, work[] = {-1, -1, -1, -1, -1, -1, -1};
    u64 ranges[] = {2, 11, 0, 2, 3, 0, 1, 2, 3, 0, 1};
    auto pass = [&](u64 mode, float* out, u64 count, u64 reads) {
        gradient_reads = 0;
        for (u64 i = 0; i < (count + 31) / 32 * 32; ++i) {
            blockIdx.x = i / 32;
            threadIdx.x = i % 32;
            grad_attention(bytes(q), bytes(keys), bytes(values), seed, saved, ranges, nullptr, nullptr, work,
                           reinterpret_cast<grad_byte*>(out), 0, 0, 0, 1, 1, 1, width, width, 0, mode, 0, 0,
                           1, 2, 0, 3, 0, 0, 0, 1, 1.0f, count);
        }
        assert(gradient_reads == reads);
    };
    pass(4, dq, 3, 2 * 3 * width); // Q, K and V once per distinct key
    assert(work[1] == -1 && work[4] == -1);
    pass(0, dq, 1, 0);
    pass(1, dq, width / 8, 4 * width); // K once per occurrence
    pass(2, dk, 3 * width / 8, 4 * width); // Q once per occurrence
    pass(3, dv, 3 * width / 8, 0);
    assert(work[6] == 4 && dq[0] == 2 && dk[0] == 0 && dk[2*width] == 0);
    assert(dv[0] == 1 && dv[width] == 0 && dv[2*width] == 1);

    // Scalar query lanes replay every range, including repeats, in order.
    work[6] = -1;
    std::fill_n(dq, width, -1.0f);
    pass(6, dq, 1, 0);
    pass(7, dq, width, 4 * width);
    assert(work[6] == 4 && dq[0] == 2 && dq[width - 1] == 0);

    // One unrolled group and a tail. The unit between opposite large
    // terms must be lost before the tail adds 2, even in double precision.
    u64 dense_ranges[] = {2, 5, 1, 1, 10};
    double dense_norms[] = {0, 16}, dense_work[19] = {};
    dense_work[9] = 0x1p64;
    dense_work[10] = 16;
    dense_work[11] = -0x1p64;
    dense_work[17] = 32;
    // Start at key 1. After cancellation, key 4 contributes -1 and key 9 adds 15.
    float dense_keys[] = {0, 1, 1, 1, 8, 0, 0, 0, 0, 8};
    blockIdx.x = threadIdx.x = 0;
    for (u64 mode : {6, 7})
        grad_attention(bytes(q), bytes(dense_keys), nullptr, seed, dense_norms, dense_ranges, nullptr, nullptr,
                       dense_work, reinterpret_cast<grad_byte*>(dq), 0, 0, 0, 1, 1, 1, 1, 1, 0, mode, 0, 0,
                       0, 0, 0, 9, 0, 0, 0, 1, 1.0f, 1);
    assert(dense_work[18] == 2 && dq[0] == 14);

    pass(5, dv, 3, 2 * 2 * width); // value-only skips V
    pass(3, dv, 3 * width / 8, 0);
    assert(dv[0] == 1 && dv[width] == 0 && dv[2*width] == 1);

    // The first two rows sum to 2^24 + 1. Rounding before the last row loses the unit.
    float seeds3[] = {16777216, 1, -16777216}, result = 2;
    u64 single[] = {4, 7, 10, 13, 0, 0, 1, 0, 0, 1, 0, 0, 1};
    double norms3[] = {0, 1, 0, 1, 0, 1};
    blockIdx.x = 0;
    for (u64 row : {0, 2}) {
        u64 rows = row == 0 ? 2 : 1;
        for (u64 mode : {5, 3}) {
            for (threadIdx.x = 0; threadIdx.x < 32; ++threadIdx.x)
                grad_attention(bytes(q), bytes(keys), nullptr, seeds3, norms3, single, nullptr, nullptr, work,
                               reinterpret_cast<grad_byte*>(&result), 0, row, row, rows, 1, 1, 1, 1, 0, mode, 1, 0,
                               0, 0, row, 1, 2, row == 0, 0, 1, 1.0f, mode == 5 ? rows : 1);
        }
        assert(result == (row == 0 ? 2 : 3));
    }

    // Only the second key head is active. Its two query heads use compact
    // scratch, but must address the original inputs and destinations.
    float grouped_seed[] = {2, 4, 6, 8}, grouped_keys[] = {99, -1, 99, 1};
    float grouped_values[] = {99, 1, 99, 3};
    float grouped_dq[] = {-1, -1, -1, -1}, grouped_dv[] = {-1, -1, -1, -1};
    double normal[] = {0, 2, 0, 2, 0, 2, 0, 2}, grouped_work[14];
    u64 pair_ranges[] = {3, 6, 9, 0, 0, 2, 0, 0, 2};
    auto grouped = [&](u64 mode, float* dst, u64 row, u64 base, u64 count, u64 carry, bool more) {
        for (threadIdx.x = 0; threadIdx.x < count; ++threadIdx.x)
            grad_attention(bytes(q), bytes(grouped_keys), bytes(grouped_values), grouped_seed,
                           normal, pair_ranges, nullptr, nullptr, grouped_work,
                           reinterpret_cast<grad_byte*>(dst), 0, 0, 0, 1, 4, 2, 1, 1, 0, mode,
                           mode == 7, 0, 0, 0, row, 2, carry, more, base, 1, 1.0f, count);
    };
    for (u64 mode : {4, 0, 1, 3}) {
        grouped(mode, mode == 3 ? grouped_dv : grouped_dq, 0, 1, mode == 4 ? 4 : 2, 0, false);
    }
    assert(grouped_dq[0] == -1 && grouped_dq[1] == -1 && grouped_dq[2] == 6 && grouped_dq[3] == 8);
    assert(grouped_dv[0] == -1 && grouped_dv[1] == 7 && grouped_dv[2] == -1 && grouped_dv[3] == 7);

    // Add the same dQ from the second range row with scalar lanes.
    grouped(6, grouped_dq, 1, 1, 2, 0, false);
    grouped(7, grouped_dq, 1, 1, 2, 0, false);
    assert(grouped_dq[0] == -1 && grouped_dq[1] == -1 && grouped_dq[2] == 12 && grouped_dq[3] == 16);

    // Equal keys keep both weights at 1/2 with nonzero queries. Reuse the
    // same input row and its dots to check the second key's compact carry.
    q[2] = 1;
    q[3] = 2;
    grouped_keys[1] = grouped_keys[3] = 0;
    float grouped_dk[] = {-1, -1, -1, -1};
    grouped(4, grouped_dk, 0, 1, 4, 0, false);
    grouped(0, grouped_dk, 0, 1, 2, 0, false);
    grouped(2, grouped_dk, 0, 1, 2, 10, true);
    grouped(3, grouped_dv, 0, 1, 2, 12, true);
    assert(grouped_work[10] == -11 && grouped_work[11] == 11);
    assert(grouped_work[12] == 7 && grouped_work[13] == 7);
    grouped(2, grouped_dk, 1, 3, 1, 10, false);
    grouped(3, grouped_dv, 1, 3, 1, 12, false);
    assert(grouped_dk[1] == -1 && grouped_dk[3] == 22);
    assert(grouped_dv[1] == 7 && grouped_dv[3] == 14);
}

static void routed_gradients() {
    blockIdx.x = 0;
    threadIdx.x = 0;
    auto bytes = [](const float* data) { return reinterpret_cast<const grad_byte*>(data); };
    const float scores[] = {0.2f, 0.3f, 0.5f};
    const unsigned picks[] = {0, 2, 1, 1};
    const float dw[] = {1.0f, 3.0f};
    float logits[3] = {};
    grad_route(scores, picks, dw, logits, 1, 3, 2, 0, 0.0f, 2.0f, 1);
    assert(std::abs(logits[0] + 0.48f) < 1e-6f);
    assert(std::abs(logits[1] - 1.68f) < 1e-6f);
    assert(std::abs(logits[2] + 1.20f) < 1e-6f);

    const unsigned source[] = {0x7fc01234, 0x80000000, 0xdeadbeef};
    const unsigned rows[] = {2, 0, 2};
    unsigned gathered[3] = {};
    for (threadIdx.x = 0; threadIdx.x < 3; ++threadIdx.x) {
        grad_gather(reinterpret_cast<const grad_byte*>(source), rows,
                    reinterpret_cast<grad_byte*>(gathered), 1, 1, 3);
    }
    assert(gathered[0] == source[2] && gathered[1] == source[0] && gathered[2] == source[2]);
    threadIdx.x = 0;

    const float gate[] = {0.0f, 1.0f}, up[] = {3.0f, 2.0f};
    const float da[] = {4.0f, -2.0f};
    float weight = 0.0f;
    grad_activation_weight(bytes(gate), bytes(up), da, &weight, 2, 0, 0, 0, 0.0f, 1);
    assert(std::abs(weight + 4.0f / (1.0f + std::exp(-1.0f))) < 1e-6f);
}

int main() {
    ordinary();
    rows();
    streams();
    routes();
    packed();
    dense();
    norms();
    greedy();
    scores();
    latent(33);
    latent(513);
    extremes();
    gradients();
    routed_gradients();
    puts("CUDA host checks passed for projections, reductions, index scores, attention, streams, routing and gradients");
}
