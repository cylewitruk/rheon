// Exercise scalar CUDA source without a driver. This cannot test device scheduling.
#include "cuda-host.hpp"

int main() {
    // The low five bits selected by this index span two words.
    u32 packed[] = {0x80000000u, 5};
    assert(quantized(packed, 6, 5) == 22);
    assert(bf16_of(__uint_as_float(0x3f808000u)) == 0x3f80);
    assert(bf16_of(__uint_as_float(0x3f818000u)) == 0x3f82);

    float scores[] = {-1.f, 2.f, 2.f, 0.f, NAN, 3.f};
    u32 picks[] = {0, 0, 42};
    for (threadIdx.x = 0; threadIdx.x < 3; ++threadIdx.x)
        best_f32(scores, picks, 2, 3);
    assert(picks[0] == 1 && picks[1] == 0xffffffffu && picks[2] == 42);
}
