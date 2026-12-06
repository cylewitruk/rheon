// Picks chosen by plan 29's arithmetic, as `rheon_sample::choose` makes them.

// A product that is added is rounded first, as on the host.
#pragma METAL fp contract(off)

// `rheon_sample`'s portable `exp`, line for line.
inline float portable_exp(float x) {
  const float LOG2E = 1.44269504088896340736f;
  const float LN2_HI = 0.6933594f;
  const float LN2_LO = -2.1219444e-4f;
  if (isnan(x)) {
    return x;
  }
  if (x > 88.72284f) {
    return INFINITY;
  }
  if (x < -103.97208f) {
    return 0.0f;
  }
  const float k = metal::round(x * LOG2E);
  const float r = (x - k * LN2_HI) - k * LN2_LO;
  const float r2 = r * r;
  const float p =
      ((((1.9875691e-4f * r + 1.3981999e-3f) * r + 8.333452e-3f) * r + 4.1665796e-2f) * r + 1.6666665e-1f) * r + 0.5f;
  const float y = p * r2 + r + 1.0f;
  const int ki = int(k);
  const int half_k = ki / 2;
  return y * as_type<float>(uint(half_k + 127) << 23) * as_type<float>(uint(ki - half_k + 127) << 23);
}

// Philox 4×32 with 10 rounds, as `rand_philox::philox4x32_10`.
inline uint4 philox(uint4 ctr, uint2 key) {
  const uint M0 = 0xD2511F53u;
  const uint M1 = 0xCD9E8D57u;
  for (int round = 0; round < 10; round++) {
    if (round > 0) {
      key.x += 0x9E3779B9u;
      key.y += 0xBB67AE85u;
    }
    const uint hi0 = metal::mulhi(M0, ctr.x);
    const uint lo0 = M0 * ctr.x;
    const uint hi1 = metal::mulhi(M1, ctr.z);
    const uint lo1 = M1 * ctr.z;
    ctr = uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
  }
  return ctr;
}

// The draw in [0, 1) for `position` and `choice`: lane 0's top 24 bits.
inline float draw(ulong seed, ulong position, uint choice) {
  const uint4 out = philox(uint4(uint(position), uint(position >> 32), choice, 0u), uint2(uint(seed), uint(seed >> 32)));
  return float(out.x >> 8) * (1.0f / 16777216.0f);
}
