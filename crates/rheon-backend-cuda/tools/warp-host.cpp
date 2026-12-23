// Compile the actual CUDA bodies for a serial check. Only lane zero consumes a
// reduction, and only thread zero reads shared memory after the gate barrier.
// Descending thread order therefore satisfies every dependency of those results.
// This deliberately cannot test synchronization, scheduling or device math.
#include "cuda-host.hpp"

static unsigned shuffle;

// Save each lane's partial sum before this stride. Only the upper neighbour
// contributes to lane zero's subtree. Never use the other half of the tree.
static float __shfl_xor_sync(u32 active, float v, int mask) {
    static float partials[8 * 5][32];
    unsigned lane = threadIdx.x % 32;
    assert(active == 0xffffffffu && shuffle < 8 * 5 && mask == 1 << (shuffle % 5));
    float* before = partials[shuffle++];
    before[lane] = v;
    return lane & mask ? 0.0f : before[lane ^ mask];
}
#include "../kernels/warp.cu"

// The test drives each block in isolation.
template<class F>
void launch(u32 blocks, F run) {
    for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x) {
        for (u32 i = blockDim.x; i > 0; --i) {
            threadIdx.x = i - 1;
            shuffle = 0;
            run();
        }
    }
}

// Read a typed array from the Rust fixture.
template<class T>
std::vector<T> read_values(size_t n) {
    std::vector<T> data(n);
    if (fread(data.data(), sizeof(T), n, stdin) != n) std::abort();
    return data;
}

// Replace fixture record numbers with host pointers and execute both activation paths.
int main() {
    auto header = read_values<u32>(10);
    u32 rows = header[0], hidden = header[1], inner = header[2], picks = header[3], tiles = header[4];
    u32 flags = header[5], bytes = header[7], records = header[8];
    float limit = __uint_as_float(header[6]);
    bool grouped = header[9];
    auto silu = read_values<float>(65536);
    auto x = read_values<u16>(rows * hidden);
    auto data = read_values<unsigned char>(bytes * records);
    auto tasks = read_values<u32>(picks * warp_experts::words + tiles * 2);
    for (u32 i = 0; i < picks; ++i) {
        u32* task = tasks.data() + i * warp_experts::words;
        assert(task[0] < records && task[1] == 0);
        u64 address = (u64)(data.data() + bytes * task[0]);
        task[0] = (u32)address;
        task[1] = (u32)(address >> 32);
    }
    const u32* groups = tasks.data() + picks * warp_experts::words;
    std::vector<float> input(rows * hidden / 8 * 9);
    launch((rows * hidden / 8 + 255) / 256, [&] {
        warp_prepare(x.data(), input.data(), rows * hidden / 8);
    });
    for (bool fuse : {false, true}) {
        std::vector<float> sums(2 * picks * inner), act(picks * inner / 8 * 9);
        std::vector<u16> out(picks * hidden);
        auto gate = fuse ? (grouped ? warp_fused_grouped : warp_fused)
                         : (grouped ? warp_gate_grouped : warp_gate);
        launch(tiles * (inner / 8), [&] {
            gate(tasks.data(), groups, input.data(), fuse ? act.data() : sums.data(),
                 hidden, inner, fuse ? silu.data() : nullptr, flags, limit);
        });
        if (!fuse) launch((picks * inner / 8 + 255) / 256, [&] {
            warp_activate(tasks.data(), sums.data(), act.data(), inner, silu.data(), flags, limit, picks * inner / 8);
        });
        launch(tiles * (hidden / 8), [&] {
            (grouped ? warp_down_grouped : warp_down)(tasks.data(), groups, act.data(), out.data(), hidden, inner);
        });
        if (fwrite(out.data(), sizeof(u16), out.size(), stdout) != out.size()) return 1;
    }
}
