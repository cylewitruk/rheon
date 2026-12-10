// Copyright © 2023-2024 Apple Inc. MIT License: see MLX's notice at the head of this source.
//
// Modified by rheon: MLX's `GEMVKernel::run` (gemv.h), with rheon's patches to it, for a tile of `R` rows that share each read of the
// matrix. Each row keeps `gemv`'s lanes, loop over the inputs and its tail, shuffle tree, threadgroup sum and cast, so its outputs are
// the bytes `gemv` gives it alone. Compiled after gemv.h and without a contraction pragma, so its sums compile as `gemv`'s do.

// Whether the launch's last tile has fewer rows than the others: only then are rows checked against the tile's.
constant bool rows_partial_given [[function_constant(360)]];
constant bool rows_partial = is_function_constant_defined(rows_partial_given) && rows_partial_given;

// As `GEMVKernel::load_safe`: the values of `src` from `offset` up to `size`, zeros past it.
template <typename T, typename U, int TN>
METAL_FUNC void rows_load_safe(const device T* src, thread U dst[TN], const int offset, const int size) {
  if (offset + TN <= size) {
    MLX_MTL_PRAGMA_UNROLL
    for (int tn = 0; tn < TN; tn++) {
      dst[tn] = static_cast<U>(src[offset + tn]);
    }
  } else {
    MLX_MTL_PRAGMA_UNROLL
    for (int tn = 0; tn < TN; tn++) {
      dst[tn] = offset + tn < size ? static_cast<U>(src[offset + tn]) : U(0);
    }
  }
}

// A matrix's weights as stored, rows `ld` values apart.
template <typename T, int TN>
struct PlainWeights {
  const device T* mat;
  int ld;

  METAL_FUNC void at(const int row) {
    mat += size_t(row) * ld;
  }

  // Row `tm` after the first, columns `bn` on.
  METAL_FUNC void load(const int tm, const int bn, thread T inter[TN]) const {
    MLX_MTL_PRAGMA_UNROLL
    for (int tn = 0; tn < TN; tn++) {
      inter[tn] = mat[tm * ld + bn + tn];
    }
  }

  // The same, zeros past `size`.
  METAL_FUNC void load_safe(const int tm, const int bn, const int size, thread T inter[TN]) const {
    rows_load_safe<T, T, TN>(&mat[tm * ld], inter, bn, size);
  }
};

// An escaped `bf16` matrix's weights (rheon_core::escaped), decoded as read. A SIMD group's 32 lanes read four weights each of one
// block of 128 in a row, so a prefix sum over the group finds each lane's escapes; every lane of the group takes part, also one past
// the matrix. An escape's index is clamped to the escapes, and a matrix without escapes reads exponents[7], a zero.
struct EscapedWeights {
  const device uchar* fractions;
  const device uchar* codes;
  const device uint* blocks;
  const device uint* starts;
  const device uchar* escapes;
  const device uchar* exponents;
  uint count;
  int cols;
  int row;

  METAL_FUNC void at(const int first) {
    row = first;
  }

  METAL_FUNC void decode(const int tm, const int bn, const bool here, thread bfloat16_t inter[4]) const {
    const ulong r = ulong(row + tm);
    uint word = 0;
    if (here) {
      const device uchar* row_codes = codes + r * ulong(cols / 8 * 3);
      const ulong bit = ulong(bn) * 3;
      word = (uint(row_codes[bit / 8]) | (uint(row_codes[bit / 8 + 1]) << 8)) >> (bit % 8);
    }
    uint found = 0;
    MLX_MTL_PRAGMA_UNROLL
    for (int i = 0; i < 4; i++) {
      found += ((word >> (3 * i)) & 7) == 7 ? 1 : 0;
    }
    const uint before = simd_prefix_exclusive_sum(found);
    if (!here) {
      MLX_MTL_PRAGMA_UNROLL
      for (int i = 0; i < 4; i++) {
        inter[i] = bfloat16_t(0);
      }
      return;
    }
    ulong at = ulong(starts[r]) + ulong(blocks[r * ulong(cols / 128) + ulong(bn / 128)]) + ulong(before);
    const device uchar* fraction = fractions + r * ulong(cols) + ulong(bn);
    MLX_MTL_PRAGMA_UNROLL
    for (int i = 0; i < 4; i++) {
      const uint code = (word >> (3 * i)) & 7;
      uchar exponent;
      if (code == 7) {
        exponent = count == 0 ? exponents[7] : escapes[min(at, ulong(count - 1))];
        at++;
      } else {
        exponent = exponents[code];
      }
      const uchar f = fraction[i];
      const ushort bits = ushort((ushort(f & 0x80) << 8) | (ushort(exponent) << 7) | ushort(f & 0x7f));
      inter[i] = as_type<bfloat16_t>(bits);
    }
  }

  METAL_FUNC void load(const int tm, const int bn, thread bfloat16_t inter[4]) const {
    decode(tm, bn, true, inter);
  }

  METAL_FUNC void load_safe(const int tm, const int bn, const int size, thread bfloat16_t inter[4]) const {
    decode(tm, bn, bn < size, inter);
  }
};

template <
    typename T,
    const int BM,
    const int BN,
    const int SM,
    const int SN,
    const int TM,
    const int TN,
    const int R,
    typename AccT = typename DefaultAccT<T>::type>
struct GemvRows {
  using acc_type = AccT;

  MLX_MTL_CONST int threadsM = BM * SM;
  MLX_MTL_CONST int threadsN = BN * SN;
  MLX_MTL_CONST int blockM = threadsM * TM;
  MLX_MTL_CONST int blockN = threadsN * TN;
  // Each row of the tile has its own sums across SIMD groups.
  MLX_MTL_CONST int tgp_row = BN > 1 ? BN * (blockM + TM) : 0;
  MLX_MTL_CONST int tgp_mem_size = tgp_row * R;

  static_assert(SM * SN == 32, "a SIMD group has 32 threads");
  static_assert(SN == 4 || SN == 8 || SN == 16 || SN == 32, "a block is 4, 8, 16 or 32 threads wide");

  template <typename Weights>
  static METAL_FUNC void run(
      Weights weights,
      const device T* in_vec,
      device T* out_vec,
      const int in_vec_size,
      const int out_vec_size,
      const int64_t in_stride,
      const int rows_here,
      threadgroup AccT* tgp_memory,
      uint3 tid,
      uint simd_gid,
      uint simd_lid) {
    thread AccT result[R][TM];
    MLX_MTL_PRAGMA_UNROLL
    for (int r = 0; r < R; r++) {
      MLX_MTL_PRAGMA_UNROLL
      for (int tm = 0; tm < TM; tm++) {
        result[r][tm] = 0;
      }
    }
    thread T inter[TN];
    thread AccT v_coeff[R][TN];

    const int thrM = SN != 32 ? simd_lid / SN : 0;
    const int thrN = SN != 32 ? simd_lid % SN : int(simd_lid);

    const int sgN = BN != 1 ? (simd_gid % BN) : 0;

    const int simdM = BN != 1 ? SM * (simd_gid / BN) : int(SM * simd_gid);
    const int simdN = BN != 1 ? SN * (simd_gid % BN) : 0;

    int bm = (simdM + thrM) * TM;
    int bn = (simdN + thrN) * TN;

    int out_row = tid.x * blockM + bm;
    if (out_row >= out_vec_size)
      return;

    // The tail SIMD group moves back inside the matrix, and writes only the outputs no other one writes.
    const int first_row = out_row;
    out_row = out_row + TM <= out_vec_size ? out_row : out_vec_size - TM;

    weights.at(out_row);

    constexpr const uniform<int> loop_stride = make_uniform(blockN);
    const uniform<int> in_size = make_uniform(in_vec_size);
    const uniform<int> n_iter = in_size / loop_stride;
    const uniform<int> last_iter = loop_stride * n_iter;
    const uniform<int> leftover = in_size - last_iter;

    for (int i = 0; i < n_iter; ++i) {
      // A partial tile's missing rows take zeros, read nothing, and are never written.
      MLX_MTL_PRAGMA_UNROLL
      for (int r = 0; r < R; r++) {
        const bool here = !rows_partial || r < rows_here;
        const device T* row = in_vec + (here ? r : 0) * in_stride;
        MLX_MTL_PRAGMA_UNROLL
        for (int tn = 0; tn < TN; tn++) {
          v_coeff[r][tn] = here ? static_cast<AccT>(row[bn + tn]) : AccT(0);
        }
      }

      MLX_MTL_PRAGMA_UNROLL
      for (int tm = 0; tm < TM; tm++) {
        weights.load(tm, bn, inter);
        MLX_MTL_PRAGMA_UNROLL
        for (int r = 0; r < R; r++) {
          MLX_MTL_PRAGMA_UNROLL
          for (int tn = 0; tn < TN; tn++) {
            result[r][tm] += inter[tn] * v_coeff[r][tn];
          }
        }
      }

      bn += blockN;
    }

    if (leftover > 0) {
      MLX_MTL_PRAGMA_UNROLL
      for (int r = 0; r < R; r++) {
        if (!rows_partial || r < rows_here) {
          rows_load_safe<T, AccT, TN>(in_vec + r * in_stride, v_coeff[r], bn, in_size);
        } else {
          MLX_MTL_PRAGMA_UNROLL
          for (int tn = 0; tn < TN; tn++) {
            v_coeff[r][tn] = AccT(0);
          }
        }
      }

      MLX_MTL_PRAGMA_UNROLL
      for (int tm = 0; tm < TM; tm++) {
        weights.load_safe(tm, bn, in_size, inter);
        MLX_MTL_PRAGMA_UNROLL
        for (int r = 0; r < R; r++) {
          MLX_MTL_PRAGMA_UNROLL
          for (int tn = 0; tn < TN; tn++) {
            result[r][tm] += inter[tn] * v_coeff[r][tn];
          }
        }
      }
    }

    MLX_MTL_PRAGMA_UNROLL
    for (int r = 0; r < R; r++) {
      MLX_MTL_PRAGMA_UNROLL
      for (int tm = 0; tm < TM; tm++) {
        MLX_MTL_PRAGMA_UNROLL
        for (ushort sn = (SN / 2); sn >= 1; sn >>= 1) {
          result[r][tm] += simd_shuffle_down(result[r][tm], sn);
        }
      }
    }

    // Across SIMD groups, in order, each row in its own scratch; every thread reaches the barrier.
    if (BN > 1) {
      if (thrN == 0) {
        MLX_MTL_PRAGMA_UNROLL
        for (int r = 0; r < R; r++) {
          threadgroup AccT* tgp_results = tgp_memory + r * tgp_row + sgN * (blockM + TM) + bm;
          MLX_MTL_PRAGMA_UNROLL
          for (int tm = 0; tm < TM; tm++) {
            tgp_results[tm] = result[r][tm];
          }
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (thrN == 0 && sgN == 0) {
        MLX_MTL_PRAGMA_UNROLL
        for (int r = 0; r < R; r++) {
          threadgroup AccT* tgp_results = tgp_memory + r * tgp_row + bm;
          MLX_MTL_PRAGMA_UNROLL
          for (int sgn = 1; sgn < BN; sgn++) {
            MLX_MTL_PRAGMA_UNROLL
            for (int tm = 0; tm < TM; tm++) {
              result[r][tm] += tgp_results[sgn * (blockM + TM) + tm];
            }
          }
        }
      }
    }

    if (simdN == 0 && thrN == 0) {
      MLX_MTL_PRAGMA_UNROLL
      for (int r = 0; r < R; r++) {
        MLX_MTL_PRAGMA_UNROLL
        for (int tm = 0; tm < TM; tm++) {
          if ((!rows_partial || r < rows_here) && out_row + tm >= first_row) {
            out_vec[r * out_vec_size + out_row + tm] = static_cast<T>(result[r][tm]);
          }
        }
      }
    }
  }
};

// Rows `tid.z × R` to `tid.z × R + R` of `in_vec`'s `rows`, `in_stride` values apart (`vector_batch_stride[0]`), times `mat`.
template <
    typename T,
    const int BM,
    const int BN,
    const int SM,
    const int SN,
    const int TM,
    const int TN,
    const int R>
[[kernel, max_total_threads_per_threadgroup(BM * BN * 32)]] void gemv_rows(
    const device T* mat [[buffer(0)]],
    const device T* in_vec [[buffer(1)]],
    device T* out_vec [[buffer(3)]],
    const constant int& in_vec_size [[buffer(4)]],
    const constant int& out_vec_size [[buffer(5)]],
    const constant int& matrix_ld [[buffer(6)]],
    const constant int& rows [[buffer(7)]],
    const constant int64_t* vector_batch_stride [[buffer(11)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  using kernel_t = GemvRows<T, BM, BN, SM, SN, TM, TN, R>;
  threadgroup typename kernel_t::acc_type tgp_memory[kernel_t::tgp_mem_size == 0 ? 1 : kernel_t::tgp_mem_size];
  const int64_t in_stride = vector_batch_stride[0];
  in_vec += int64_t(tid.z) * R * in_stride;
  out_vec += int64_t(tid.z) * R * out_vec_size;
  const int rows_here = min(R, rows - int(tid.z) * R);
  const PlainWeights<T, TN> weights{mat, matrix_ld};
  kernel_t::run(weights, in_vec, out_vec, in_vec_size, out_vec_size, in_stride, rows_here, tgp_memory, tid, simd_gid, simd_lid);
}

// Whether an escaped matrix bound directly has escapes; otherwise its escapes aren't bound, and none is read.
constant bool escapes_bound_given [[function_constant(362)]];
constant bool escapes_bound = is_function_constant_defined(escapes_bound_given) && escapes_bound_given;

// Whether a listed launch writes two outputs, `first` and `second`; otherwise only `first` is bound.
constant bool listed_both_given [[function_constant(361)]];
constant bool listed_both = is_function_constant_defined(listed_both_given) && listed_both_given;

// A tile of a listed launch: its matrix, the first of its rows of `x`, which output it writes and its first row there, and its rows.
template <typename T>
struct Listed {
  const device T* mat;
  ulong x_row;
  ulong out_row;
  uint out;
  uint rows;
};

static_assert(sizeof(Listed<float>) == 32, "as the host writes it");

// Tile `tid.z` of `tiles`, each with a matrix of its own of `out_vec_size × in_vec_size`, `matrix_ld` values apart; rows of `x` are
// `in_vec_size` values apart, and of each output `out_vec_size`. Each tile is `gemv_rows`' tile with that matrix alone.
template <
    typename T,
    const int BM,
    const int BN,
    const int SM,
    const int SN,
    const int TM,
    const int TN,
    const int R>
[[kernel, max_total_threads_per_threadgroup(BM * BN * 32)]] void gemv_listed(
    const device Listed<T>* tiles [[buffer(0)]],
    const device T* x [[buffer(1)]],
    device T* first [[buffer(2)]],
    device T* second [[buffer(3), function_constant(listed_both)]],
    const constant int& in_vec_size [[buffer(4)]],
    const constant int& out_vec_size [[buffer(5)]],
    const constant int& matrix_ld [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  using kernel_t = GemvRows<T, BM, BN, SM, SN, TM, TN, R>;
  threadgroup typename kernel_t::acc_type tgp_memory[kernel_t::tgp_mem_size == 0 ? 1 : kernel_t::tgp_mem_size];
  const Listed<T> tile = tiles[tid.z];
  const int64_t in_stride = in_vec_size;
  const device T* in_vec = x + int64_t(tile.x_row) * in_stride;
  device T* out_vec = first;
  if (listed_both && tile.out != 0) {
    out_vec = second;
  }
  out_vec += int64_t(tile.out_row) * out_vec_size;
  const PlainWeights<T, TN> weights{tile.mat, matrix_ld};
  kernel_t::run(weights, in_vec, out_vec, in_vec_size, out_vec_size, in_stride, int(tile.rows), tgp_memory, tid, simd_gid, simd_lid);
}

// `gemv_rows` of an escaped `bf16` matrix, read in place: its six parts at 0, 2, 8, 9, 10 and 12, its escapes' count at 13.
template <
    typename T,
    const int BM,
    const int BN,
    const int SM,
    const int SN,
    const int TM,
    const int TN,
    const int R>
[[kernel, max_total_threads_per_threadgroup(BM * BN * 32)]] void gemv_rows_escaped(
    const device uchar* fractions [[buffer(0)]],
    const device T* in_vec [[buffer(1)]],
    const device uchar* codes [[buffer(2)]],
    device T* out_vec [[buffer(3)]],
    const constant int& in_vec_size [[buffer(4)]],
    const constant int& out_vec_size [[buffer(5)]],
    const constant int& rows [[buffer(7)]],
    const device uint* blocks [[buffer(8)]],
    const device uint* starts [[buffer(9)]],
    const device uchar* escapes [[buffer(10), function_constant(escapes_bound)]],
    const constant int64_t* vector_batch_stride [[buffer(11)]],
    const device uchar* exponents [[buffer(12)]],
    const constant uint& count [[buffer(13)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(SN == 32 && TN == 4, "an escaped matrix's SIMD group reads a block of 128");
  using kernel_t = GemvRows<T, BM, BN, SM, SN, TM, TN, R>;
  threadgroup typename kernel_t::acc_type tgp_memory[kernel_t::tgp_mem_size == 0 ? 1 : kernel_t::tgp_mem_size];
  const int64_t in_stride = vector_batch_stride[0];
  in_vec += int64_t(tid.z) * R * in_stride;
  out_vec += int64_t(tid.z) * R * out_vec_size;
  const int rows_here = min(R, rows - int(tid.z) * R);
  const device uchar* bound = exponents;
  if (escapes_bound) {
    bound = escapes;
  }
  const EscapedWeights weights{fractions, codes, blocks, starts, bound, exponents, count, in_vec_size, 0};
  kernel_t::run(weights, in_vec, out_vec, in_vec_size, out_vec_size, in_stride, rows_here, tgp_memory, tid, simd_gid, simd_lid);
}

// A tile of a listed launch of escaped matrices: the matrix's six parts and its escapes' count, then as `Listed`.
struct ListedEscaped {
  const device uchar* fractions;
  const device uchar* codes;
  const device uint* blocks;
  const device uint* starts;
  const device uchar* escapes;
  const device uchar* exponents;
  ulong x_row;
  ulong out_row;
  uint out;
  uint rows;
  uint count;
  uint unused;
};

static_assert(sizeof(ListedEscaped) == 80, "as the host writes it");

// `gemv_listed` of escaped matrices.
template <
    typename T,
    const int BM,
    const int BN,
    const int SM,
    const int SN,
    const int TM,
    const int TN,
    const int R>
[[kernel, max_total_threads_per_threadgroup(BM * BN * 32)]] void gemv_listed_escaped(
    const device ListedEscaped* tiles [[buffer(0)]],
    const device T* x [[buffer(1)]],
    device T* first [[buffer(2)]],
    device T* second [[buffer(3), function_constant(listed_both)]],
    const constant int& in_vec_size [[buffer(4)]],
    const constant int& out_vec_size [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(SN == 32 && TN == 4, "an escaped matrix's SIMD group reads a block of 128");
  using kernel_t = GemvRows<T, BM, BN, SM, SN, TM, TN, R>;
  threadgroup typename kernel_t::acc_type tgp_memory[kernel_t::tgp_mem_size == 0 ? 1 : kernel_t::tgp_mem_size];
  const ListedEscaped tile = tiles[tid.z];
  const int64_t in_stride = in_vec_size;
  const device T* in_vec = x + int64_t(tile.x_row) * in_stride;
  device T* out_vec = first;
  if (listed_both && tile.out != 0) {
    out_vec = second;
  }
  out_vec += int64_t(tile.out_row) * out_vec_size;
  const EscapedWeights weights{
      tile.fractions, tile.codes, tile.blocks, tile.starts, tile.escapes, tile.exponents, tile.count, in_vec_size, 0};
  kernel_t::run(weights, in_vec, out_vec, in_vec_size, out_vec_size, in_stride, int(tile.rows), tgp_memory, tid, simd_gid, simd_lid);
}

// An escaped `bf16` matrix of `rows × cols`, decoded into `out`: a SIMD group a block of 128 weights of a row, (`tid.x`, `tid.y`)
// the block and the row.
template <typename T>
[[kernel]] void decode_escaped(
    const device uchar* fractions [[buffer(0)]],
    const device uchar* codes [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant int& cols [[buffer(4)]],
    const device uint* blocks [[buffer(8)]],
    const device uint* starts [[buffer(9)]],
    const device uchar* escapes [[buffer(10), function_constant(escapes_bound)]],
    const device uchar* exponents [[buffer(12)]],
    const constant uint& count [[buffer(13)]],
    uint2 tid [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const device uchar* bound = exponents;
  if (escapes_bound) {
    bound = escapes;
  }
  EscapedWeights weights{fractions, codes, blocks, starts, bound, exponents, count, cols, 0};
  weights.at(int(tid.y));
  const int bn = int(tid.x) * 128 + int(simd_lid) * 4;
  thread bfloat16_t values[4];
  weights.load(0, bn, values);
  device T* row = out + ulong(tid.y) * ulong(cols) + ulong(bn);
  for (int i = 0; i < 4; i++) {
    row[i] = values[i];
  }
}

// Pick `tid.z` of a route on the device, `top` a row, its expert's matrix found in `places`, `stride` words an expert: one address for
// a plain matrix; six and the escape count for an escaped one. Gate and up read row `pick / top` of `x`, down (`own`) row `pick`; the
// output is the pick's, unweighted. An expert that isn't there gives zeros.
template <typename T, const int BM, const int BN, const int SM, const int SN, const int TM, const int TN, bool own, bool escaped>
[[kernel, max_total_threads_per_threadgroup(BM * BN * 32)]] void gemv_routed(
    const device ulong* places [[buffer(0)]],
    const device T* x [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int& in_vec_size [[buffer(3)]],
    const constant int& out_vec_size [[buffer(4)]],
    const device uint* route [[buffer(5)]],
    const constant int& top [[buffer(6)]],
    const constant int& experts [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 local [[thread_position_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  using kernel_t = GemvRows<T, BM, BN, SM, SN, TM, TN, 1>;
  threadgroup typename kernel_t::acc_type tgp_memory[kernel_t::tgp_mem_size == 0 ? 1 : kernel_t::tgp_mem_size];
  constexpr int stride = escaped ? 7 : 1;
  const uint pick = tid.z;
  const uint row = pick / uint(top);
  const uint id = route[size_t(row) * 2 * top + pick % uint(top)];
  device T* out_vec = out + int64_t(pick) * out_vec_size;
  const bool there = id < uint(experts) && places[size_t(id) * stride] != 0;
  if (!there) {
    // Zeros for this threadgroup's outputs.
    constexpr int outputs = BM * SM * TM;
    const int threads = BM * BN * 32;
    const int first = int(local.z) * (BN * 32) + int(local.y) * 32 + int(local.x);
    for (int at = first; at < outputs; at += threads) {
      const int o = int(tid.x) * outputs + at;
      if (o < out_vec_size) {
        out_vec[o] = T(0);
      }
    }
    return;
  }
  const device ulong* place = places + size_t(id) * stride;
  const device T* in_vec = x + int64_t(own ? pick : row) * in_vec_size;
  const uint3 group = uint3(tid.x, tid.y, 0);
  if constexpr (escaped) {
    static_assert(SN == 32 && TN == 4, "an escaped matrix's SIMD group reads a block of 128");
    const EscapedWeights weights{
        (const device uchar*)place[0],
        (const device uchar*)place[1],
        (const device uint*)place[2],
        (const device uint*)place[3],
        (const device uchar*)place[4],
        (const device uchar*)place[5],
        uint(place[6]),
        in_vec_size,
        0};
    kernel_t::run(weights, in_vec, out_vec, in_vec_size, out_vec_size, in_vec_size, 1, tgp_memory, group, simd_gid, simd_lid);
  } else {
    const PlainWeights<T, TN> weights{(const device T*)place[0], in_vec_size};
    kernel_t::run(weights, in_vec, out_vec, in_vec_size, out_vec_size, in_vec_size, 1, tgp_memory, group, simd_gid, simd_lid);
  }
}
