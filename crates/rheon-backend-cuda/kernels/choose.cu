// Picks chosen with the host chooser's arithmetic, as `rheon_sample::choose_counted` makes them, in one block of 1024 threads.
// The compile options keep subnormals and don't contract products, so every operation rounds as the host's; the guards of the
// Metal kernel, which flushes subnormals, aren't needed.

// `rheon_sample`'s portable `exp`, line for line.
__device__ __forceinline__ float portable_exp(float x) {
    const float LOG2E = 1.44269504088896340736f;
    const float LN2_HI = 0.6933594f;
    const float LN2_LO = -2.1219444e-4f;
    if (isnan(x)) return x;
    if (x > 88.72284f) return INFINITY;
    if (x < -103.97208f) return 0.0f;
    const float k = roundf(x * LOG2E);
    const float r = (x - k * LN2_HI) - k * LN2_LO;
    const float r2 = r * r;
    const float p =
        ((((1.9875691e-4f * r + 1.3981999e-3f) * r + 8.333452e-3f) * r + 4.1665796e-2f) * r + 1.6666665e-1f) * r + 0.5f;
    const float y = p * r2 + r + 1.0f;
    const int ki = (int)k;
    const int half_k = ki / 2;
    return y * __uint_as_float((u32)(half_k + 127) << 23) * __uint_as_float((u32)(ki - half_k + 127) << 23);
}

// Philox 4×32 with 10 rounds, as `rand_philox::philox4x32_10`; lane 0's top 24 bits, as a draw in [0, 1).
__device__ __forceinline__ float philox_draw(u64 seed, u64 position, u32 choice) {
    u32 c0 = (u32)position, c1 = (u32)(position >> 32), c2 = choice, c3 = 0;
    u32 k0 = (u32)seed, k1 = (u32)(seed >> 32);
    for (int round = 0; round < 10; ++round) {
        if (round > 0) {
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;
        }
        const u32 hi0 = __umulhi(0xD2511F53u, c0), lo0 = 0xD2511F53u * c0;
        const u32 hi1 = __umulhi(0xCD9E8D57u, c2), lo1 = 0xCD9E8D57u * c2;
        const u32 n0 = hi1 ^ c1 ^ k0, n2 = hi0 ^ c3 ^ k1;
        c0 = n0;
        c1 = lo1;
        c2 = n2;
        c3 = lo0;
    }
    return (float)(c0 >> 8) * (1.0f / 16777216.0f);
}

#define NO_ID 0xffffffffu

// The order of tempered scores: higher first, then the lower id. Finite scores only; -0 is +0.
__device__ __forceinline__ u64 choice_key(float value, u32 id) {
    const u32 bits = __float_as_uint(value == 0.0f ? 0.0f : value);
    const u32 ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return ((u64)ordered << 32) | (u64)(NO_ID - id);
}

__device__ __forceinline__ float key_value(u64 key) {
    const u32 ordered = (u32)(key >> 32);
    return __uint_as_float((ordered & 0x80000000u) ? (ordered & 0x7fffffffu) : ~ordered);
}

__device__ __forceinline__ u32 key_id(u64 key) { return NO_ID - (u32)(key & 0xffffffffu); }

// Better: higher, or as high with a lower id; an id of NO_ID is nothing.
__device__ __forceinline__ bool better(float v, u32 id, float than, u32 than_id) {
    return id != NO_ID && (than_id == NO_ID || v > than || (v == than && id < than_id));
}

// A choice's settings, as the host packs them.
struct ChoiceSettings {
    u32 width, rows, counted, sampled, top_k;
    float frequency, presence, temperature, top_p, min_p;
    u32 choice, seed_low, seed_high, position_low, position_high;
};

// The choice of the last row of `scores`, written as its pick and a status: 0 a pick, 1 a score that isn't a number, 2 nothing
// left. `tempered` is scratch of `width` floats.
#define CHOOSE(T, BF16)                                                                                                           \
    extern "C" __global__ void __launch_bounds__(1024)                                                                            \
        choose_##T(const void* scores, const u32* counts, float* tempered, u32* out, const ChoiceSettings* settings) {            \
        choose_row<BF16>(scores, settings, counts, tempered, out);                                                                \
    }

template <bool BF16>
__device__ void choose_row(const void* scores, const ChoiceSettings* settings, const u32* counts, float* tempered, u32* out) {
    __shared__ u32 nan_seen, infinite, finite, selected;
    __shared__ u32 histogram[256];
    __shared__ float best_values[32];
    __shared__ u32 best_ids[32];
    __shared__ u32 walk[3];
    __shared__ u64 picked[1024];
    __shared__ float weights[1024];
    const ChoiceSettings s = *settings;
    const u32 at = threadIdx.x, threads = blockDim.x, lane = at % 32, warp = at / 32;
    const u64 row = (u64)(s.rows - 1) * s.width;
    if (at == 0) {
        nan_seen = 0;
        infinite = NO_ID;
        finite = 0;
        selected = 0;
    }
    __syncthreads();

    // 1. The raw row: a NaN fails it, and the lowest +inf is the pick.
    for (u64 i = at; i < s.width; i += threads) {
        const float v = BF16 ? load_bf16(scores, row + i) : load_f32(scores, row + i);
        if (isnan(v)) atomicOr(&nan_seen, 1u);
        else if (v == INFINITY) atomicMin(&infinite, (u32)i);
        tempered[i] = v;
    }
    __syncthreads();
    if (nan_seen != 0 || infinite != NO_ID) {
        if (at == 0) {
            out[0] = nan_seen ? 0 : infinite;
            out[1] = nan_seen ? 1 : 0;
        }
        return;
    }

    // 2. Penalties at the counted ids: a rounded product, then two subtractions. NaN drops out, as -inf does.
    for (u64 j = at; j < s.counted; j += threads) {
        const u32 id = counts[2 * j], count = counts[2 * j + 1];
        // A count of 0 penalizes nothing, as on the host.
        if (id >= s.width || count == 0) continue;
        const float penalized = (tempered[id] - s.frequency * (float)count) - s.presence;
        tempered[id] = isnan(penalized) ? -INFINITY : penalized;
    }
    __syncthreads();

    // The highest remaining score (+inf included), the lower id of a tie.
    float value = -INFINITY;
    u32 id = NO_ID;
    for (u64 i = at; i < s.width; i += threads) {
        const float v = tempered[i];
        if (v != -INFINITY && better(v, (u32)i, value, id)) {
            value = v;
            id = (u32)i;
        }
    }
    for (int step = 16; step > 0; step /= 2) {
        const float other = __shfl_down_sync(0xffffffffu, value, step);
        const u32 other_id = __shfl_down_sync(0xffffffffu, id, step);
        if (better(other, other_id, value, id)) {
            value = other;
            id = other_id;
        }
    }
    if (lane == 0) {
        best_values[warp] = value;
        best_ids[warp] = id;
    }
    __syncthreads();
    value = -INFINITY;
    id = NO_ID;
    for (u32 w = 0; w < (threads + 31) / 32; ++w) {
        if (better(best_values[w], best_ids[w], value, id)) {
            value = best_values[w];
            id = best_ids[w];
        }
    }
    // A penalized greedy pick is that, and nothing left fails it.
    if (s.sampled == 0 || id == NO_ID || value == INFINITY) {
        if (at == 0) {
            const bool one = s.sampled == 0 && id != NO_ID;
            out[0] = one ? id : 0;
            out[1] = one ? 0 : 2;
        }
        return;
    }
    const float largest = value;

    // 3. The largest subtracted, then divided by the temperature; what isn't finite is excluded.
    u32 kept_here = 0;
    for (u64 i = at; i < s.width; i += threads) {
        const float v = tempered[i];
        if (v == -INFINITY) continue;
        const float quotient = __fdiv_rn(v - largest, s.temperature);
        if (isfinite(quotient)) {
            tempered[i] = quotient;
            ++kept_here;
        } else {
            tempered[i] = -INFINITY;
        }
    }
    atomicAdd(&finite, kept_here);
    __syncthreads();
    const u32 finite_count = finite;
    if (finite_count == 0) {
        if (at == 0) {
            out[0] = 0;
            out[1] = 2;
        }
        return;
    }

    // 4. Top-k: the k highest keys, by a radix select from the top byte, then sorted.
    const u32 k = min(s.top_k, finite_count);
    u64 prefix = 0, mask = 0;
    u32 need = k;
    for (int shift = 56; shift >= 0; shift -= 8) {
        for (u32 b = at; b < 256; b += threads) histogram[b] = 0;
        __syncthreads();
        for (u64 i = at; i < s.width; i += threads) {
            const float v = tempered[i];
            if (v == -INFINITY) continue;
            const u64 key = choice_key(v, (u32)i);
            if ((key & mask) == prefix) atomicAdd(&histogram[(u32)(key >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (at == 0) {
            u32 above = 0;
            int bin = 255;
            for (; bin > 0; --bin) {
                if (above + histogram[bin] >= need) break;
                above += histogram[bin];
            }
            walk[0] = (u32)bin;
            walk[1] = above;
            walk[2] = histogram[bin];
        }
        __syncthreads();
        prefix |= (u64)walk[0] << shift;
        mask |= (u64)0xffu << shift;
        need -= walk[1];
        // Every key of this bin is needed: the lowest key with the prefix is the threshold.
        const bool all = walk[2] == need;
        __syncthreads();
        if (all) break;
    }
    for (u64 i = at; i < s.width; i += threads) {
        const float v = tempered[i];
        if (v == -INFINITY) continue;
        const u64 key = choice_key(v, (u32)i);
        if (key >= prefix) picked[atomicAdd(&selected, 1u)] = key;
    }
    __syncthreads();
    u32 n = 1;
    while (n < k) n *= 2;
    for (u32 i = k + at; i < n; i += threads) picked[i] = 0;
    __syncthreads();
    // A bitonic sort, highest key first.
    for (u32 size = 2; size <= n; size *= 2) {
        for (u32 stride = size / 2; stride > 0; stride /= 2) {
            for (u32 i = at; i < n; i += threads) {
                const u32 other = i ^ stride;
                if (other > i) {
                    const bool descending = (i & size) == 0;
                    const u64 a = picked[i], b = picked[other];
                    if (descending ? (a < b) : (a > b)) {
                        picked[i] = b;
                        picked[other] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (at != 0) return;

    // 5 to 7, in order on one thread: softmax by the portable exp, top-p, min-p, and the draw.
    const float first = key_value(picked[0]);
    float sum = 0.0f;
    for (u32 i = 0; i < k; ++i) {
        weights[i] = portable_exp(key_value(picked[i]) - first);
        sum += weights[i];
    }
    u32 kept = 0;
    float running = 0.0f;
    for (u32 i = 0; i < k; ++i) {
        ++kept;
        running += __fdiv_rn(weights[i], sum);
        if (running >= s.top_p) break;
    }
    const float floor_p = s.min_p * __fdiv_rn(weights[0], sum);
    float total = 0.0f;
    for (u32 i = 0; i < kept; ++i) {
        const float p = __fdiv_rn(weights[i], sum);
        if (p >= floor_p) total += p;
    }
    const u64 seed = ((u64)s.seed_high << 32) | s.seed_low;
    const u64 position = ((u64)s.position_high << 32) | s.position_low;
    const float target = philox_draw(seed, position, s.choice) * total;
    running = 0.0f;
    u32 last = NO_ID;
    for (u32 i = 0; i < kept; ++i) {
        const float p = __fdiv_rn(weights[i], sum);
        if (p < floor_p) continue;
        last = key_id(picked[i]);
        running += p;
        if (running > target) {
            out[0] = last;
            out[1] = 0;
            return;
        }
    }
    out[0] = last == NO_ID ? 0 : last;
    out[1] = last == NO_ID ? 2 : 0;
}

CHOOSE(f32, false)
CHOOSE(bf16, true)
