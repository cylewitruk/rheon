// Packed BF16 forward products. The five words of each group hold three device
// pointers, its group size and the optional palette's bit width and starting bit.
extern "C" __global__ void warp_linear(const float* prepared, const u64* matrices,
                                       const float* bias, u16* out, u64 rows, u64 groups,
                                       u64 inputs, u64 outputs) {
    u64 block = blockIdx.x;
    u64 column = (block % (outputs / 8)) * 8 + threadIdx.x / 32;
    u64 tile = block / (outputs / 8);
    u64 group = tile % groups;
    u64 first = (tile / groups) * 4;
    u32 count = rows - first < 4 ? (u32)(rows - first) : 4;
    const u64* m = matrices + 5 * group;
    warp_experts::Matrix view = {
        (const u32*)m[0], (const u16*)m[1], (const unsigned char*)m[2],
        (u32)m[3], m[4] != 0, (u32)m[4] & 255u, (u32)(m[4] >> 8) & 255u
    };

    float sums[4] = {};
    const float* terms[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < count) {
            u64 source = (first + i) * groups + group;
            terms[i] = prepared + source * (inputs / 256) * 288 + threadIdx.x % 32;
        }
    }
    warp_experts::project<4>(view, terms, count, inputs, column, sums);
    if (threadIdx.x % 32 == 0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < count) {
                u64 target = ((first + i) * groups + group) * outputs + column;
                out[target] = bf16_of(bias ? sums[i] + bias[column] : sums[i]);
            }
        }
    }
}

// Dense maps operate directly on interleaved groups. Preserve both original
// starting zeros and channel order, including for transposed matrices.
#define DENSE_MAPS(T) \
extern "C" __global__ void dense_maps_##T(const void* x, const u64* matrices, void* out, \
                                         u64 rows, u64 groups, u64 inputs, u64 outputs, u32 transpose) { \
    u64 i = index(); \
    if (i >= rows * groups * outputs) return; \
    u64 g = (i / outputs) % groups, column = i % outputs; \
    const void* weight = (const void*)matrices[g * 2]; \
    u32 kind = (u32)matrices[g * 2 + 1]; \
    u64 start = (i / outputs) * inputs; \
    float sum = 0.0f; \
    if (transpose) { \
        for (u64 k = 0; k < inputs; ++k) \
            sum += load_##T(x, start + k) * load_kind(weight, k * outputs + column, kind); \
    } else { \
        sum = dense_dot_##T(x, start, weight, kind, column, inputs); \
    } \
    store_##T(out, i, sum); \
}
DENSE_MAPS(f32)
DENSE_MAPS(bf16)
