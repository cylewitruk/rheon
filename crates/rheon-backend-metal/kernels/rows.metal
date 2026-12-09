// Copyright © 2023-2024 Apple Inc. MIT License: see MLX's notice at the head of this source.
//
// Modified by rheon: MLX's `GEMVKernel::run` (gemv.h), with rheon's patches to it, for a tile of `R` rows that share each read of the
// matrix. Each row keeps `gemv`'s lanes, loop over the inputs and its tail, shuffle tree, threadgroup sum and cast, so its outputs are
// the bytes `gemv` gives it alone. Compiled after gemv.h and without a contraction pragma, so its sums compile as `gemv`'s do.

// Whether the launch's last tile has fewer rows than the others: only then are rows checked against the tile's.
constant bool rows_partial_given [[function_constant(360)]];
constant bool rows_partial = is_function_constant_defined(rows_partial_given) && rows_partial_given;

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

  // As `GEMVKernel::load_safe`: the values up to `size`, zeros past it.
  template <typename U>
  static METAL_FUNC void load_safe(const device T* src, thread U dst[TN], const int offset, const int size) {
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

  static METAL_FUNC void run(
      const device T* mat,
      const device T* in_vec,
      device T* out_vec,
      const int in_vec_size,
      const int out_vec_size,
      const int matrix_ld,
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

    mat += size_t(out_row) * matrix_ld;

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

      int mat_offset = 0;
      MLX_MTL_PRAGMA_UNROLL
      for (int tm = 0; tm < TM; tm++) {
        MLX_MTL_PRAGMA_UNROLL
        for (int tn = 0; tn < TN; tn++) {
          inter[tn] = mat[mat_offset + bn + tn];
        }
        MLX_MTL_PRAGMA_UNROLL
        for (int r = 0; r < R; r++) {
          MLX_MTL_PRAGMA_UNROLL
          for (int tn = 0; tn < TN; tn++) {
            result[r][tm] += inter[tn] * v_coeff[r][tn];
          }
        }
        mat_offset += matrix_ld;
      }

      bn += blockN;
    }

    if (leftover > 0) {
      MLX_MTL_PRAGMA_UNROLL
      for (int r = 0; r < R; r++) {
        if (!rows_partial || r < rows_here) {
          load_safe<AccT>(in_vec + r * in_stride, v_coeff[r], bn, in_size);
        } else {
          MLX_MTL_PRAGMA_UNROLL
          for (int tn = 0; tn < TN; tn++) {
            v_coeff[r][tn] = AccT(0);
          }
        }
      }

      MLX_MTL_PRAGMA_UNROLL
      for (int tm = 0; tm < TM; tm++) {
        load_safe<T>(&mat[tm * matrix_ld], inter, bn, in_size);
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
  kernel_t::run(
      mat, in_vec, out_vec, in_vec_size, out_vec_size, matrix_ld, in_stride, rows_here, tgp_memory, tid, simd_gid, simd_lid);
}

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
  kernel_t::run(
      tile.mat, in_vec, out_vec, in_vec_size, out_vec_size, matrix_ld, in_stride, int(tile.rows), tgp_memory, tid, simd_gid, simd_lid);
}
