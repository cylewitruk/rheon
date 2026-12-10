// Products with matrices of small floats, a scale per 32 values of a row, whose input rounds in blocks of 32 as `blocks.metal` rounds
// it: each run of 32 products of codes summed in `f32`, times the input's scale, then the weight's; the runs added in any order.

// Values a run: of the input's blocks and the weights'.
constant uint RUN = 32;

// Weights' element types, as `blocks.metal` numbers them.
constant uint WEIGHTS_E4M3 = 0;

// Sizes of a product: rows of the input, its width, the outputs, the weights' element type, and the rows of the input and of the
// output that a row is apart from the next (one, but for groups that take turns, as many as there are).
struct Product {
  uint rows;
  uint inputs;
  uint outputs;
  uint weights;
  uint stride;
};

// The values of every code of the weights' element type and of the input's, decoded once a threadgroup.
struct Tables {
  float weights[256];
  float inputs[256];
};

inline void fill(threadgroup Tables& tables, uint weights, uint inputs, uint thread_at, uint threads) {
  for (uint code = thread_at; code < 256; code += threads) {
    tables.weights[code] = decode(weights == WEIGHTS_E4M3 ? E4M3 : E2M1, weights == WEIGHTS_E4M3 ? code : code & 0xf);
    tables.inputs[code] = decode(inputs, inputs == E2M1 ? code & 0xf : code);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// The order runs' sums are added in, by every product: lane `l` of 32 adds runs `l`, `l + 32`, … from zero, in order, and the lanes'
// sums are added as a butterfly, lanes `l` and `l ^ 16`, then `l ^ 8`, … `l ^ 1`.
constant uint LANES = 32;
constant uint LEVELS = 5;

// The lanes' sums `sum` added by the butterfly, the total in every lane.
inline float butterfly(float sum) {
  for (ushort apart = LANES / 2; apart > 0; apart /= 2) {
    sum += simd_shuffle_xor(sum, apart);
  }
  return sum;
}

// Whether a listed product writes two outputs (else one).
constant bool BOTH [[function_constant(1)]];

// A matrix of a listed product: its codes and scales; where its rows start in the input and in the output; which output it writes
// (0 or 1); and how many rows it takes.
struct Listed {
  const device uchar* codes;
  const device uchar* scales;
  ulong x_row;
  ulong out_row;
  uint out;
  uint rows;
};

static_assert(sizeof(Listed) == 40, "as the host writes it");

// A listed matrix's rows: the input's and the output's from where they start, and the sizes of its product.
template <typename T>
struct Placed {
  const device uchar* x_codes;
  const device uchar* x_scales;
  device T* out;
  Product p;
};

template <typename T>
inline Placed<T> placed(
    const Listed entry,
    constant Product& p,
    const device uchar* x_codes,
    const device uchar* x_scales,
    device T* first,
    device T* second) {
  Product own = p;
  own.rows = entry.rows;
  device T* out = BOTH && entry.out == 1 ? second : first;
  return Placed<T>{
      x_codes + entry.x_row * p.inputs,
      x_scales + entry.x_row * (p.inputs / RUN),
      out + entry.out_row * p.outputs,
      own};
}

// `out[r, o] = T(Σ_runs (Σ_j w[o, j] x[r, j]) · s_x[r, run] · s_w[o, run])` for `R` rows and `O` outputs a SIMD group, each lane
// adding one run of 32 at a time: the input's codes and scales packed by `b` (`x_codes`, `x_scales`).
// A threadgroup has `groups` SIMD groups along the outputs; the grid's second dimension is tiles of `R` rows. Each output gets
// `blocks_prefill`'s sequence of operations: a run's 32 products' multiply-adds from zero, in order; times the input's scale, then the
// weight's; the runs' sums added in the lanes' order.
template <typename T, int R, int O>
inline void product_rows(
    const device uchar* x_codes,
    const device uchar* x_scales,
    const device uchar* w_codes,
    const device uchar* w_scales,
    device T* out,
    constant Blocks& b,
    const Product p,
    threadgroup Tables& tables,
    uint first_out,
    uint first_row,
    uint lane) {
  if (first_out >= p.outputs) {
    return;
  }
  const uint runs = p.inputs / RUN;
  const uint run_bytes = p.weights == WEIGHTS_E4M3 ? RUN : RUN / 2;
  const size_t row_bytes = size_t(runs) * run_bytes;
  float totals[R][O];
  for (int r = 0; r < R; r++) {
    for (int o = 0; o < O; o++) {
      totals[r][o] = 0.0f;
    }
  }
  float codes[RUN];
  for (uint run = lane; run < runs; run += LANES) {
    for (int r = 0; r < R; r++) {
      const uint row = first_row + uint(r);
      if (row >= p.rows) {
        break;
      }
      const size_t at = size_t(row) * p.stride * p.inputs + size_t(run) * RUN;
      const float x_scale = decode(b.kind, x_scales[size_t(row) * p.stride * runs + run]);
      for (uint j = 0; j < RUN; j++) {
        codes[j] = tables.inputs[x_codes[at + j]];
      }
      for (int o = 0; o < O; o++) {
        const uint output = first_out + uint(o);
        if (output >= p.outputs) {
          break;
        }
        const device uchar* w = w_codes + size_t(output) * row_bytes + size_t(run) * run_bytes;
        const float w_scale = decode(E8M0, w_scales[size_t(output) * runs + run]);
        float sum = 0.0f;
        if (p.weights == WEIGHTS_E4M3) {
          const device uchar4* four = (const device uchar4*)w;
          for (uint j = 0; j < RUN / 4; j++) {
            const uchar4 c = four[j];
            sum = fma(tables.weights[c.x], codes[4 * j], sum);
            sum = fma(tables.weights[c.y], codes[4 * j + 1], sum);
            sum = fma(tables.weights[c.z], codes[4 * j + 2], sum);
            sum = fma(tables.weights[c.w], codes[4 * j + 3], sum);
          }
        } else {
          const device uchar4* four = (const device uchar4*)w;
          for (uint j = 0; j < RUN / 8; j++) {
            const uchar4 c = four[j];
            const uchar bytes[4] = {c.x, c.y, c.z, c.w};
            for (uint k = 0; k < 4; k++) {
              sum = fma(tables.weights[bytes[k] & 0xf], codes[8 * j + 2 * k], sum);
              sum = fma(tables.weights[bytes[k] >> 4], codes[8 * j + 2 * k + 1], sum);
            }
          }
        }
        // Rounded before it is added, as `blocks_prefill` adds it.
        const float scaled = sum * x_scale * w_scale;
        totals[r][o] += scaled;
      }
    }
  }
  for (int r = 0; r < R; r++) {
    for (int o = 0; o < O; o++) {
      totals[r][o] = butterfly(totals[r][o]);
    }
  }
  if (lane != 0) {
    return;
  }
  for (int r = 0; r < R; r++) {
    const uint row = first_row + uint(r);
    for (int o = 0; o < O; o++) {
      const uint output = first_out + uint(o);
      if (row < p.rows && output < p.outputs) {
        out[size_t(row) * p.stride * p.outputs + output] = written<T>(totals[r][o]);
      }
    }
  }
}

// A matrix's product with rows of `x`, by `product_rows`. A threadgroup has `groups` SIMD groups along the outputs; the grid's second
// dimension is tiles of `R` rows.
template <typename T, int R, int O>
[[kernel]] void blocks_product(
    const device uchar* x_codes [[buffer(1)]],
    const device uchar* x_scales [[buffer(2)]],
    const device uchar* w_codes [[buffer(3)]],
    const device uchar* w_scales [[buffer(4)]],
    device T* out [[buffer(5)]],
    constant Blocks& b [[buffer(6)]],
    constant Product& p [[buffer(7)]],
    uint2 group_at [[threadgroup_position_in_grid]],
    uint thread_at [[thread_index_in_threadgroup]],
    uint2 threads [[threads_per_threadgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup Tables tables;
  fill(tables, p.weights, b.element, thread_at, threads.x * threads.y);
  product_rows<T, R, O>(
      x_codes, x_scales, w_codes, w_scales, out, b, p, tables, (group_at.x * groups + group) * O, group_at.y * R, lane);
}

// Products of several matrices of one shape, each with its own rows, which follow each other in `x` and in its output: an entry of
// `list` a matrix, the grid's third dimension.
template <typename T, int R, int O>
[[kernel]] void blocks_listed(
    const device uchar* x_codes [[buffer(1)]],
    const device uchar* x_scales [[buffer(2)]],
    const device Listed* list [[buffer(3)]],
    device T* first [[buffer(4)]],
    device T* second [[buffer(5), function_constant(BOTH)]],
    constant Blocks& b [[buffer(6)]],
    constant Product& p [[buffer(7)]],
    uint3 group_at [[threadgroup_position_in_grid]],
    uint thread_at [[thread_index_in_threadgroup]],
    uint3 threads [[threads_per_threadgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup Tables tables;
  fill(tables, p.weights, b.element, thread_at, threads.x * threads.y * threads.z);
  const Listed entry = list[group_at.z];
  if (group_at.y * R >= entry.rows) {
    return;
  }
  const Placed<T> at = placed(entry, p, x_codes, x_scales, first, second);
  product_rows<T, R, O>(
      at.x_codes, at.x_scales, entry.codes, entry.scales, at.out, b, at.p, tables, (group_at.x * groups + group) * O,
      group_at.y * R, lane);
}

// Four E4M3 codes, a byte each of `word`, low byte first, as their values: each code's bits placed in a `half`'s are its value over
// 2^8, exactly, subnormals included. The two codes of no number aren't NaN here: `no_number` tells them.
inline half4 e4m3_values(uint word) {
  const uint low = ((word & 0x7f) << 7) | ((word & 0x80) << 8) | ((word & 0x7f00) << 15) | ((word & 0x8000) << 16);
  const uint high = ((word >> 16) & 0x7f) << 7 | ((word >> 16) & 0x80) << 8 | ((word >> 16) & 0x7f00) << 15 | ((word >> 16) & 0x8000) << 16;
  return half4(as_type<half2>(low), as_type<half2>(high)) * half(256);
}

// Whether any of four E4M3 codes, a byte each of `word`, is of no number: its low 7 bits all set carry into its top bit.
inline bool no_number(uint word) {
  return (((word & 0x7f7f7f7fu) + 0x01010101u) & 0x80808080u) != 0;
}

// Eight E2M1 codes, a nibble each of `word`, low nibble first, as their values, into `to[0]` and `to[1]`: each code's bits placed in
// a `half`'s are its value over 2^14, exactly.
inline void e2m1_values(uint word, thread half4* to) {
  ushort bits[8];
  for (uint i = 0; i < 8; i++) {
    const uint code = (word >> (4 * i)) & 0xf;
    bits[i] = ushort(((code & 8) << 12) | ((code & 7) << 9));
  }
  to[0] = half4(as_type<half>(bits[0]), as_type<half>(bits[1]), as_type<half>(bits[2]), as_type<half>(bits[3])) * half(16384);
  to[1] = half4(as_type<half>(bits[4]), as_type<half>(bits[5]), as_type<half>(bits[6]), as_type<half>(bits[7])) * half(16384);
}

// Rows and outputs of `prefill_tile`'s tiles, and the values its staged rows (or columns) are apart, past 32 to keep apart its
// threadgroup memory's banks.
constant uint TILE = 32;
constant uint PAD = 40;

// Stores four values `PAD` apart: down a column of a tile stored by columns.
inline void stage_down(threadgroup half* to, half4 values) {
  for (uint j = 0; j < 4; j++) {
    to[j * PAD] = values[j];
  }
}

// An E8M0 code's value, 2^(code - 127), from its bits; code 255 isn't a number.
inline float e8m0_value(uint code) {
  return code == 0 ? as_type<float>(0x400000u) : code == 0xff ? NAN : as_type<float>(code << 23);
}

// A scale's value: E8M0's from its bits, others' decoded.
inline float scale_value(uint kind, uint code) {
  return kind == E8M0 ? e8m0_value(code) : decode(kind, code);
}

// A staging thread's codes and scales of a run, read ahead: 8 of a row of the input and of the weights, and their scales' codes. Rows and outputs past the end read nothing.
struct Fetched {
  uint2 x;
  uint2 w;
  uint x_scale;
  uint w_scale;
};

inline Fetched fetch(
    uint run,
    const device uchar* x_row,
    const device uchar* x_scales,
    const device uchar* w_row,
    const device uchar* w_scales,
    bool row_held,
    bool held,
    bool e4m3,
    uint load_at) {
  Fetched f = {uint2(0), uint2(0), 0, 0};
  if (row_held) {
    f.x = *(const device uint2*)(x_row + size_t(run) * RUN + load_at);
    f.x_scale = x_scales[run];
  }
  if (held) {
    f.w = e4m3 ? *(const device uint2*)(w_row + size_t(run) * RUN + load_at)
               : uint2(*(const device uint*)(w_row + size_t(run) * (RUN / 2) + load_at / 2), 0);
    f.w_scale = w_scales[run];
  }
  return f;
}

// `blocks_product`'s arithmetic for prompts, tiled: 32 outputs by 32 rows a threadgroup of four SIMD groups, each 16 by 16. Each
// run's 32 × 32 codes of the weights and of the input are decoded once into threadgroup memory, and each SIMD group multiplies its
// two fragments of weights by its two of inputs, every operand used twice; the input's tile is stored by columns, so that a lane
// reads its two rows' values at once. Each output gets `blocks_product`'s sequence of operations: four multiply-adds of 8 from
// zero, weights by inputs, in order, which are the 32 products' multiply-adds in order on the GPUs the tests qualify; times the
// input's scale, then the weight's; the runs' sums added in the lanes' order, its residues of 32 taken in the order of their bits
// reversed, so that each pair the butterfly adds is complete when its second half is.
template <typename T>
inline void prefill_tile(
    const device uchar* x_codes,
    const device uchar* x_scales,
    const device uchar* w_codes,
    const device uchar* w_scales,
    device T* out,
    constant Blocks& b,
    const Product p,
    threadgroup half* ws,
    threadgroup half* xs,
    threadgroup float* w_run_scales,
    threadgroup float* x_run_scales,
    threadgroup atomic_uint* unnumbered,
    uint2 tile,
    uint thread_at,
    uint group,
    uint lane) {
  const uint first_out = tile.x * TILE, first_row = tile.y * TILE;
  const uint runs = p.inputs / RUN;
  const uint run_bytes = p.weights == WEIGHTS_E4M3 ? RUN : RUN / 2;
  const size_t row_bytes = size_t(runs) * run_bytes;
  // This SIMD group's outputs `so` and rows `sr`; a lane's two values of each 8 × 8: output `fm`, rows `fn` and `fn + 1`.
  const uint so = (group % 2) * 16, sr = (group / 2) * 16;
  const short qid = short(lane / 4);
  const short fm = (qid & 4) + short((lane / 2) % 4);
  const short fn = (qid & 2) * 2 + short(lane % 2) * 2;
  // A thread loads 8 values of a row of each tile: row `thread_at / 4`, from `(thread_at % 4) * 8`.
  const uint load_row = thread_at / 4, load_at = (thread_at % 4) * 8;
  const uint row = first_row + load_row, output = first_out + load_row;
  const bool row_held = row < p.rows, held = output < p.outputs, e4m3 = p.weights == WEIGHTS_E4M3;
  // The thread's row of the input's codes and scales, and output's of the weights'.
  const device uchar* x_row = x_codes + size_t(row_held ? row : 0) * p.stride * p.inputs;
  const device uchar* x_row_scales = x_scales + size_t(row_held ? row : 0) * p.stride * runs;
  const device uchar* w_row = w_codes + size_t(held ? output : 0) * row_bytes;
  const device uchar* w_row_scales = w_scales + size_t(held ? output : 0) * runs;
  // The next run's codes and scales, read while this one is staged and multiplied.
  uint fetched = 0;
  Fetched next = fetch(0, x_row, x_row_scales, w_row, w_row_scales, row_held, held, e4m3, load_at);
  // Each tree level's pending sum; the root once every residue is in.
  float2 levels[LEVELS][2][2];
  // Whether a staging thread's output's weights held a code of no number; each output with one is NaN, as the vector form's chain of
  // multiply-adds gives it. Inputs hold none: rounding clamps NaN to the largest.
  bool seen_w = false;
  if (thread_at < TILE) {
    atomic_store_explicit(&unnumbered[thread_at], 0u, memory_order_relaxed);
  }
  float2 total[2][2];
  for (uint leaf = 0; leaf < LANES; leaf++) {
    float2 partial[2][2] = {{float2(0), float2(0)}, {float2(0), float2(0)}};
    for (uint run = reverse_bits(leaf) >> (32 - LEVELS); run < runs; run += LANES) {
      const Fetched now =
          fetched == run ? next : fetch(run, x_row, x_row_scales, w_row, w_row_scales, row_held, held, e4m3, load_at);
      {
        const uint following = run + LANES < runs ? run + LANES
                                : leaf + 1 < LANES ? reverse_bits(leaf + 1) >> (32 - LEVELS)
                                                   : runs;
        if (following < runs) {
          next = fetch(following, x_row, x_row_scales, w_row, w_row_scales, row_held, held, e4m3, load_at);
          fetched = following;
        }
      }
      {
        const float x_scale = row_held ? scale_value(b.kind, now.x_scale) : 0.0f;
        stage_down(xs + load_at * PAD + load_row, e4m3_values(now.x.x));
        stage_down(xs + (load_at + 4) * PAD + load_row, e4m3_values(now.x.y));
        if (load_at == 0) {
          x_run_scales[load_row] = x_scale;
        }
        const float w_scale = held ? e8m0_value(now.w_scale) : 0.0f;
        half4 values[2] = {half4(0), half4(0)};
        if (e4m3) {
          seen_w |= no_number(now.w.x) || no_number(now.w.y);
          values[0] = e4m3_values(now.w.x);
          values[1] = e4m3_values(now.w.y);
        } else {
          e2m1_values(now.w.x, values);
        }
        *(threadgroup half4*)(ws + load_row * PAD + load_at) = values[0];
        *(threadgroup half4*)(ws + load_row * PAD + load_at + 4) = values[1];
        if (load_at == 0) {
          w_run_scales[load_row] = w_scale;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // This lane's scales: of outputs `so + 8a + fm`, and of rows `sr + 8r + fn` and the next.
      float w_scale[2], x_scale[2][2];
      for (uint i = 0; i < 2; i++) {
        w_scale[i] = w_run_scales[so + 8 * i + uint(fm)];
        x_scale[i][0] = x_run_scales[sr + 8 * i + uint(fn)];
        x_scale[i][1] = x_run_scales[sr + 8 * i + uint(fn) + 1];
      }
      simdgroup_matrix<float, 8, 8> sums[2][2];
      for (uint a = 0; a < 2; a++) {
        for (uint r = 0; r < 2; r++) {
          sums[a][r] = simdgroup_matrix<float, 8, 8>(0);
        }
      }
      for (uint k = 0; k < RUN; k += 8) {
        simdgroup_matrix<float, 8, 8> weights[2], inputs[2];
        for (uint i = 0; i < 2; i++) {
          // A lane's two values of each: weights of output `fm`, at `k + fn` and `k + fn + 1`; the input's at `k + fm`, of rows `fn`
          // and `fn + 1`, its rows being the columns here.
          const threadgroup half* w_at = ws + (so + 8 * i + uint(fm)) * PAD + k + uint(fn);
          reinterpret_cast<thread float2&>(weights[i].thread_elements()) = float2(*(const threadgroup half2*)w_at);
          const threadgroup half* x_at = xs + (k + uint(fm)) * PAD + sr + 8 * i + uint(fn);
          reinterpret_cast<thread float2&>(inputs[i].thread_elements()) = float2(*(const threadgroup half2*)x_at);
        }
        for (uint a = 0; a < 2; a++) {
          for (uint r = 0; r < 2; r++) {
            simdgroup_multiply_accumulate(sums[a][r], weights[a], inputs[r], sums[a][r]);
          }
        }
      }
      for (uint a = 0; a < 2; a++) {
        for (uint r = 0; r < 2; r++) {
          const float2 run_sum = reinterpret_cast<thread float2&>(sums[a][r].thread_elements());
          // Rounded before it is added, as `blocks_product` adds it.
          const float2 scaled = float2(run_sum.x * x_scale[r][0] * w_scale[a], run_sum.y * x_scale[r][1] * w_scale[a]);
          partial[a][r] += scaled;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Into the tree: a pair's sum moves up a level, as the lanes' butterfly adds it.
    for (uint level = 0; level < LEVELS; level++) {
      if (((leaf >> level) & 1) == 0) {
        for (uint a = 0; a < 2; a++) {
          for (uint r = 0; r < 2; r++) {
            levels[level][a][r] = partial[a][r];
          }
        }
        break;
      }
      for (uint a = 0; a < 2; a++) {
        for (uint r = 0; r < 2; r++) {
          partial[a][r] = levels[level][a][r] + partial[a][r];
        }
      }
    }
    if (leaf == LANES - 1) {
      for (uint a = 0; a < 2; a++) {
        for (uint r = 0; r < 2; r++) {
          total[a][r] = partial[a][r];
        }
      }
    }
  }
  if (seen_w) {
    atomic_store_explicit(&unnumbered[load_row], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const auto marked = [&](uint at) { return atomic_load_explicit(&unnumbered[at], memory_order_relaxed) != 0; };
  for (uint a = 0; a < 2; a++) {
    const uint output = first_out + so + 8 * a + uint(fm);
    const bool unnumbered_weights = marked(so + 8 * a + uint(fm));
    for (uint r = 0; r < 2; r++) {
      const uint row = first_row + sr + 8 * r + uint(fn);
      const float2 sums = unnumbered_weights ? float2(NAN) : total[a][r];
      if (output < p.outputs && row < p.rows) {
        out[size_t(row) * p.stride * p.outputs + output] = written<T>(sums.x);
      }
      if (output < p.outputs && row + 1 < p.rows) {
        out[size_t(row + 1) * p.stride * p.outputs + output] = written<T>(sums.y);
      }
    }
  }
}

// A matrix's product with rows of `x`, by `prefill_tile`: a threadgroup of four SIMD groups a tile, the grid tiles of outputs by
// tiles of rows.
template <typename T>
[[kernel]] void blocks_prefill(
    const device uchar* x_codes [[buffer(1)]],
    const device uchar* x_scales [[buffer(2)]],
    const device uchar* w_codes [[buffer(3)]],
    const device uchar* w_scales [[buffer(4)]],
    device T* out [[buffer(5)]],
    constant Blocks& b [[buffer(6)]],
    constant Product& p [[buffer(7)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint thread_at [[thread_index_in_threadgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  // The codes' values, which `half` holds exactly.
  threadgroup half ws[TILE * PAD];
  threadgroup half xs[TILE * PAD];
  threadgroup float w_run_scales[TILE];
  threadgroup float x_run_scales[TILE];
  threadgroup atomic_uint unnumbered[TILE];
  prefill_tile<T>(
      x_codes, x_scales, w_codes, w_scales, out, b, p, ws, xs, w_run_scales, x_run_scales, unnumbered, tile, thread_at, group,
      lane);
}

// The same for listed matrices, as `blocks_listed` takes them: an entry of `list` a matrix, the grid's third dimension.
template <typename T>
[[kernel]] void blocks_prefill_listed(
    const device uchar* x_codes [[buffer(1)]],
    const device uchar* x_scales [[buffer(2)]],
    const device Listed* list [[buffer(3)]],
    device T* first [[buffer(4)]],
    device T* second [[buffer(5), function_constant(BOTH)]],
    constant Blocks& b [[buffer(6)]],
    constant Product& p [[buffer(7)]],
    uint3 tile [[threadgroup_position_in_grid]],
    uint thread_at [[thread_index_in_threadgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half ws[TILE * PAD];
  threadgroup half xs[TILE * PAD];
  threadgroup float w_run_scales[TILE];
  threadgroup float x_run_scales[TILE];
  threadgroup atomic_uint unnumbered[TILE];
  const Listed entry = list[tile.z];
  if (tile.y * TILE >= entry.rows) {
    return;
  }
  const Placed<T> at = placed(entry, p, x_codes, x_scales, first, second);
  prefill_tile<T>(
      at.x_codes, at.x_scales, entry.codes, entry.scales, at.out, b, at.p, ws, xs, w_run_scales, x_run_scales, unnumbered,
      tile.xy,
      thread_at, group, lane);
}

// A value of a matrix of `blocks_qualify`'s trial `trial`: `which` of the three, at `[i, j]`, from a hash; of either sign, with
// exponents 2^-12 to 2^12, so that sums in another order give other bytes.
inline float trial_value(uint trial, uint which, uint i, uint j) {
  const uint h = (trial * 977u + which * 131u + i * 8u + j + 1u) * 2654435761u;
  const uint exponent = 115u + (h >> 24) % 25u;
  return as_type<float>((h & 0x80000000u) | (exponent << 23) | (h & 0x7fffffu));
}

// Whether a SIMD group's 8 × 8 products are what `prefill_tile` takes them for, on this GPU: a lane holds row `fm`, columns `fn` and
// `fn + 1` of each matrix, and each output is the chain of multiply-adds over `k`, in order, from the accumulator. Each lane writes
// whether any of its values in 64 trials differed. `T` is the matrices' type, `float`.
template <typename T>
[[kernel]] void blocks_qualify(device uint* differed [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
  const uint qid = lane / 4;
  const uint fm = (qid & 4) + (lane / 2) % 4;
  const uint fn = (qid & 2) * 2 + (lane % 2) * 2;
  uint wrong = 0;
  for (uint trial = 0; trial < 64; trial++) {
    simdgroup_matrix<T, 8, 8> m[3];
    for (uint which = 0; which < 3; which++) {
      reinterpret_cast<thread float2&>(m[which].thread_elements()) =
          float2(trial_value(trial, which, fm, fn), trial_value(trial, which, fm, fn + 1));
    }
    simdgroup_multiply_accumulate(m[2], m[0], m[1], m[2]);
    const float2 got = reinterpret_cast<thread float2&>(m[2].thread_elements());
    for (uint e = 0; e < 2; e++) {
      float want = trial_value(trial, 2, fm, fn + e);
      for (uint k = 0; k < 8; k++) {
        want = fma(trial_value(trial, 0, fm, k), trial_value(trial, 1, k, fn + e), want);
      }
      wrong |= uint(as_type<uint>(want) != as_type<uint>(got[e]));
    }
  }
  differed[lane] = wrong;
}
