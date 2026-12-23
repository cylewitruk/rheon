// Indirect 4-bit SwiGLU products. A task has fused::task::WORDS words, including
// three six-word matrix descriptions and a pick's row, weight and destination.
namespace warp_experts {
constexpr u32 words = 23, row = 20, weight = 21, dest = 22;

// Nine planes of 32 terms per 256 inputs. Adjacent lanes read adjacent words.
__device__ __forceinline__ void prepare(float* out, u64 chunk, const float* x) {
    float* t = out + (chunk / 32) * 288 + chunk % 32;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        t[j * 32] = x[j] * __uint_as_float(0x3f800000u - ((j % 4) << 25));
    }
    t[256] = ((x[0]+x[1]) + (x[2]+x[3])) + ((x[4]+x[5]) + (x[6]+x[7]));
}

// One lane_step from rheon_quant_mlx::fused. Keep the multiply and explicit FMAs distinct.
__device__ __forceinline__ float step(float sum, const float* t, u32 w, float scale, float bias) {
    float dot = t[0] * (float)(w & 15);
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
        u32 halfword = i < 4 ? w : w >> 16;
        dot = fmaf(t[i * 32], (float)(halfword & (15u << (4 * (i % 4)))), dot);
    }
    return fmaf(scale, dot, fmaf(t[256], bias, sum));
}

// Pointers are independent for a standalone projection and offsets into a lease for experts.
struct Matrix {
    const u32* packed;
    const u16* first;
    const unsigned char* second;
    u32 group;
    bool paletted;
    u32 bits;
    u32 offset;
};

// Share one weight load across the active rows without changing any lane's order.
template<int N>
__device__ __forceinline__ void project(Matrix m, const float* const* terms, u32 count,
                                         u64 cols, u64 output, float* sums) {
    const u32* packed = m.packed;
    const u16* first = m.first;
    const unsigned char* second = m.second;
    bool paletted = m.paletted;
    u32 bits = m.bits, offset = m.offset;
    // Groups are powers of two. Each word covers eight weights.
    u32 group_shift = __ffs((int)m.group) - 4;
    u32 lane = threadIdx.x % 32;
    for (u64 tile = 0; tile < cols / 256; ++tile) {
        u64 at = (u64)output * (cols / 8) + (u64)tile * 32 + lane;
        u32 w = packed[at];
        u64 group = at >> group_shift;
        float scale, bias;
        if (paletted) {
            u32 entry = affine_index(second, offset + group * bits, bits);
            scale = bf16_value(first[2 * entry]);
            bias = bf16_value(first[2 * entry + 1]);
        } else {
            scale = bf16_value(first[group]);
            bias = bf16_value(((const u16*)second)[group]);
        }
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            if (i < count) sums[i] = step(sums[i], terms[i] + (u64)tile * 288, w, scale, bias);
        }
    }

    #pragma unroll
    for (int i = 0; i < N; ++i) {
        if (i < count) {
            #pragma unroll
            for (int mask = 1; mask <= 16; mask *= 2)
                sums[i] += __shfl_xor_sync(0xffffffffu, sums[i], mask);
        }
    }
}

// One warp computes the same output column for up to N picks of one expert.
// Gate and up read the original input row. Down reads the pick's activation.
template<int N, bool Down>
__device__ __forceinline__ void product(const u32* tasks, u32 count, const float* input,
                                         u32 cols, u32 output, u32 matrix, float* sums) {
    const unsigned char* base = (const unsigned char*)((u64)tasks[0] | ((u64)tasks[1] << 32));
    const u32* m = tasks + 2 + matrix * 6;
    const u32* packed = (const u32*)(base + m[0]);
    const u16* first = (const u16*)(base + m[2]);
    const unsigned char* second = base + m[3];
    u32 lane = threadIdx.x % 32;
    const float* terms[N];
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        sums[i] = 0.0f;
        if (i < count) {
            u64 source = tasks[i * words + (Down ? dest : row)];
            terms[i] = input + source * (cols / 256) * 288 + lane;
        }
    }

    Matrix view = {packed, first, second, m[5], m[1] != 0, m[4], 0};
    project<N>(view, terms, count, cols, output, sums);
}

// Both paths round at precisely the same points, including a BF16 clamp limit.
__device__ __forceinline__ float activate(float gate, float up, float w, const float* silu,
                                          u32 flags, float limit) {
    gate = round_bf16(gate);
    up = round_bf16(up);
    if (flags & 1) {
        gate = minimum(gate, limit);
        up = minimum(maximum(up, -limit), limit);
    }
    float s = silu[bf16_of(gate)];
    float value = ((flags & 2) ? round_bf16(s) : s) * up;
    return round_bf16(w * value);
}

// Eight warps per block. Each tile header names the first task and its live pick count.
template<int N, bool Fuse>
__device__ __forceinline__ void gate_up(const u32* all, const u32* tiles, const float* input,
                                        float* out, u32 hidden, u32 inner, const float* silu,
                                        u32 flags, float limit) {
    u32 tile = blockIdx.x / (inner / 8);
    u32 start = (blockIdx.x % (inner / 8)) * 8;
    u32 warp = threadIdx.x / 32;
    const u32* tasks = all + (u64)tiles[2 * tile] * words;
    u32 count = tiles[2 * tile + 1];
    float gate[N], up[N];
    product<N, false>(tasks, count, input, hidden, start + warp, 0, gate);
    product<N, false>(tasks, count, input, hidden, start + warp, 1, up);

    __shared__ float values[N][8];
    if (threadIdx.x % 32 == 0) {
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            if (i >= count) continue;
            const u32* task = tasks + i * words;
            if (Fuse) {
                values[i][warp] = activate(gate[i], up[i], __uint_as_float(task[weight]), silu, flags, limit);
            } else {
                u64 at = (u64)task[dest] * 2 * inner + start + warp;
                out[at] = gate[i];
                out[at + inner] = up[i];
            }
        }
    }
    if (Fuse) {
        __syncthreads();
        if (threadIdx.x == 0) {
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                if (i < count) prepare(out, ((u64)tasks[i * words + dest] * inner + start) / 8, values[i]);
            }
        }
    }
}

// One warp per output and tile of picks, with the same sum order as gate and up.
template<int N>
__device__ __forceinline__ void down(const u32* all, const u32* tiles, const float* input,
                                     u16* out, u32 hidden, u32 inner) {
    u32 tile = blockIdx.x / (hidden / 8);
    u32 column = (blockIdx.x % (hidden / 8)) * 8 + threadIdx.x / 32;
    const u32* tasks = all + (u64)tiles[2 * tile] * words;
    u32 count = tiles[2 * tile + 1];
    float sums[N];
    product<N, true>(tasks, count, input, inner, column, 2, sums);
    if (threadIdx.x % 32 == 0) {
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            if (i < count) out[(u64)tasks[i * words + dest] * hidden + column] = bf16_of(sums[i]);
        }
    }
}
} // namespace warp_experts

// One thread prepares eight inputs. Both widths are multiples of 256.
extern "C" __global__ void warp_prepare(const u16* x, float* out, u64 chunks) {
    u64 chunk = index();
    if (chunk >= chunks) return;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = bf16_value(x[chunk * 8 + i]);
    warp_experts::prepare(out, chunk, v);
}

// The separate activation stage of the four-launch variants.
extern "C" __global__ void warp_activate(const u32* tasks, const float* sums, float* out, u32 inner,
                                         const float* silu, u32 flags, float limit, u64 chunks) {
    using namespace warp_experts;
    u64 chunk = index();
    if (chunk >= chunks) return;
    u64 pick = chunk / (inner / 8);
    float w = __uint_as_float(tasks[pick * words + weight]);
    u64 start = chunk * 8 + pick * inner;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        v[i] = activate(sums[start+i], sums[start+inner+i], w, silu, flags, limit);
    prepare(out, chunk, v);
}

#define WARP_GATE(name, n, fuse) \
extern "C" __global__ void name(const u32* tasks, const u32* tiles, const float* input, float* out, \
                                u32 hidden, u32 inner, const float* silu, u32 flags, float limit) { \
    warp_experts::gate_up<n, fuse>(tasks, tiles, input, out, hidden, inner, silu, flags, limit); \
}
WARP_GATE(warp_gate, 1, false)
WARP_GATE(warp_gate_grouped, 4, false)
WARP_GATE(warp_fused, 1, true)
WARP_GATE(warp_fused_grouped, 4, true)

#define WARP_DOWN(name, n) \
extern "C" __global__ void name(const u32* tasks, const u32* tiles, const float* input, u16* out, u32 hidden, u32 inner) { \
    warp_experts::down<n>(tasks, tiles, input, out, hidden, inner); \
}
WARP_DOWN(warp_down, 1)
WARP_DOWN(warp_down_grouped, 4)
