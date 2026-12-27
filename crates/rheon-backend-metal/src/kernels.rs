//! MLX's kernels, compiled when they are first used.

use std::{
    borrow::Cow,
    collections::HashMap,
    fmt::{self, Write as _},
    ptr::NonNull,
    sync::{Mutex, PoisonError},
};

use objc2::{
    available,
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLArgumentBuffersTier, MTLCompileOptions, MTLComputePipelineDescriptor,
    MTLComputePipelineState, MTLDataType, MTLDevice, MTLFunctionConstantValues, MTLLanguageVersion,
    MTLLibrary as _, MTLMathFloatingPointFunctions, MTLMathMode, MTLPipelineOption,
};
use rheon_core::{Error, Result};

/// The native operation that failed while building a kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompileStage {
    /// Compile the source library.
    Library,
    /// Specialize the function with its constants.
    Function,
    /// Create the compute pipeline.
    Pipeline,
}

/// Loading or compiling a Metal kernel failed.
#[derive(Debug, thiserror::Error)]
pub enum KernelError {
    /// The embedded function no longer matches its template.
    #[error("{function} doesn't read as expected")]
    Function {
        /// Embedded kernel function.
        function: &'static str,
    },
    /// Generating the source failed.
    #[error("cannot format kernel source: {source}")]
    Format {
        /// Underlying failure.
        source: fmt::Error,
    },
    /// An embedded header is missing.
    #[error("no header {path}")]
    Header {
        /// Embedded header path.
        path: String,
    },
    /// An embedded patch does not apply.
    #[error("a patch to {path} doesn't apply")]
    Patch {
        /// Embedded header path.
        path: String,
    },
    #[cfg(test)]
    /// A test injected a compilation failure.
    #[error("{kernel} is broken")]
    Broken {
        /// Specialized kernel name.
        kernel: String,
    },
    /// The OS does not support the required language version.
    #[error("Metal kernels before macOS 15")]
    Version,
    /// The device cannot read arguments by address.
    #[error("GPUs that read nothing by address")]
    Addresses,
    /// A kernel requires a 32-lane SIMD group.
    #[error("pipeline width {actual}, expected 32")]
    Simd {
        /// Observed value.
        actual: usize,
    },
    /// Metal rejected the library, function constants or pipeline.
    #[error("cannot build {kernel} at {stage:?}: {source}")]
    Compile {
        /// Specialized kernel name.
        kernel: String,
        /// Pipeline construction stage.
        stage: CompileStage,
        /// Underlying failure.
        source: Retained<NSError>,
    },
}

/// A compiled kernel.
pub type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// Embeds headers by their path below MLX's kernels.
macro_rules! headers {
    ($($path:literal),* $(,)?) => {
        &[$(($path, include_str!(concat!("../vendor/mlx/kernels/", $path)))),*]
    };
}

/// MLX's license, which has to come with its kernels, also in binaries.
const LICENSE: &str = include_str!("../vendor/mlx/LICENSE");

const HEADERS: &[(&str, &str)] = headers![
    "bf16.h",
    "bf16_math.h",
    "complex.h",
    "defines.h",
    "fp4.h",
    "fp8.h",
    "fp_quantized.h",
    "gemv.h",
    "logging.h",
    "quantized.h",
    "quantized_utils.h",
    "softmax.h",
    "steel/defines.h",
    "steel/gemm/gemm.h",
    "steel/gemm/kernels/steel_gemm_fused.h",
    "steel/gemm/kernels/steel_gemm_splitk.h",
    "steel/gemm/loader.h",
    "steel/gemm/mma.h",
    "steel/gemm/params.h",
    "steel/gemm/transforms.h",
    "steel/utils.h",
    "steel/utils/integral_constant.h",
    "steel/utils/type_traits.h",
    "utils.h",
];

/// A change to a header, where MLX's code isn't defined. None changes an answer.
struct Patch {
    path: &'static str,
    old: &'static str,
    new: &'static str,
}

const PATCHES: &[Patch] = &[
    // `qmv_impl` moves the last tile back over outputs that another SIMD group writes too.
    Patch {
        path: "quantized.h",
        old: "      if (simd_lid == 0) {
        y[row] = static_cast<T>(result[row]);
      }
    }
  }
}

// Affine analog of fp_qmv_wide.",
        new: "      if (simd_lid == 0 && used_out_row + row >= out_row) {
        y[row] = static_cast<T>(result[row]);
      }
    }
  }
}

// Affine analog of fp_qmv_wide.",
    },
    // `fp_qmv_impl` moves the last tile back over outputs that another SIMD group writes too.
    Patch {
        path: "fp_quantized.h",
        old: "      if (simd_lid == 0) {
        if constexpr (has_global_scale) {
          y[row] = static_cast<T>(result[row] * inv_scale_enc);
        } else {
          y[row] = static_cast<T>(result[row]);
        }
      }
    }
  }
}

// Quantized matrix-vector for a small batch",
        new: "      if (simd_lid == 0 && used_out_row + row >= out_row) {
        if constexpr (has_global_scale) {
          y[row] = static_cast<T>(result[row] * inv_scale_enc);
        } else {
          y[row] = static_cast<T>(result[row]);
        }
      }
    }
  }
}

// Quantized matrix-vector for a small batch",
    },
    // `qvm_impl` reads the weights of lanes without an input.
    Patch {
        path: "quantized.h",
        old: "  thread vec_w w_local;\n",
        new: "  thread vec_w w_local = {};\n",
    },
    // Both vector kernels move the last tile back over outputs that others write too.
    Patch {
        path: "gemv.h",
        old: "    out_row = out_row + TM <= out_vec_size ? out_row : out_vec_size - TM;

    // Advance matrix
    mat += size_t(out_row) * matrix_ld;

    constexpr const uniform<int> loop_stride = make_uniform(blockN);",
        new: "    const int first_row = out_row;
    out_row = out_row + TM <= out_vec_size ? out_row : out_vec_size - TM;

    // Advance matrix
    mat += size_t(out_row) * matrix_ld;

    constexpr const uniform<int> loop_stride = make_uniform(blockN);",
    },
    Patch {
        path: "gemv.h",
        old: "        } else {
          out_vec[out_row + tm] = static_cast<T>(result[tm]);
        }",
        new: "        } else if (out_row + tm >= first_row) {
          out_vec[out_row + tm] = static_cast<T>(result[tm]);
        }",
    },
    Patch {
        path: "gemv.h",
        old: "    int out_col = tid.x * blockN + bn;

    constexpr const uniform<int> loop_stride = make_uniform(blockM);",
        new: "    int out_col = tid.x * blockN + bn;
    const int first_col = out_col;

    constexpr const uniform<int> loop_stride = make_uniform(blockM);",
    },
    Patch {
        path: "gemv.h",
        old: "        } else {
          out_vec[out_col + j] = static_cast<T>(result[j]);
        }",
        new: "        } else if (out_col + j >= first_col) {
          out_vec[out_col + j] = static_cast<T>(result[j]);
        }",
    },
    // A barrier that only some threads reach, and that doesn't cover the memory they share.
    Patch {
        path: "gemv.h",
        old: "          tgp_results[tm] = result[tm];
        }

        threadgroup_barrier(mem_flags::mem_none);

        if (sgN == 0) {
          MLX_MTL_PRAGMA_UNROLL
          for (int sgn = 1; sgn < BN; sgn++) {",
        new: "          tgp_results[tm] = result[tm];
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (thrN == 0) {
        if (sgN == 0) {
          MLX_MTL_PRAGMA_UNROLL
          for (int sgn = 1; sgn < BN; sgn++) {",
    },
    // In a short tile, lanes without data form pointers past it.
    Patch {
        path: "steel/gemm/loader.h",
        old: "  const device T* src;

  struct alignas",
        new: "  const device T* src;
  size_t at;

  struct alignas",
    },
    Patch {
        path: "steel/gemm/loader.h",
        old: "        src(src_ + bi * src_ld + bj) {}",
        new: "        src(src_),
        at(bi * src_ld + bj) {}",
    },
    Patch {
        path: "steel/gemm/loader.h",
        old: "          *((const device ReadVector*)(&src[i * src_ld]));",
        new: "          *((const device ReadVector*)(&src[at + i * src_ld]));",
    },
    Patch {
        path: "steel/gemm/loader.h",
        old: "        tmp_val[j] = src[(tmp_idx[j] ? i * src_ld + j : 0)];",
        new: "        tmp_val[j] = src[at + (tmp_idx[j] ? i * src_ld + j : 0)];",
    },
    Patch {
        path: "steel/gemm/loader.h",
        old: "    src += tile_stride;",
        new: "    at += tile_stride;",
    },
    Patch {
        path: "quantized.h",
        old: "  const device T* scales;
  const device T* biases;

  QuantizedBlockLoader(",
        new: "  const device T* scales;
  const device T* biases;
  size_t at;
  size_t group_at;

  QuantizedBlockLoader(",
    },
    // `QuantizedBlockLoader` multiplies a row's place up before it divides it down to bytes, which overflows 32 bits first.
    Patch {
        path: "quantized.h",
        old: "                          : BROWS * src_ld * bytes_per_pack / pack_factor),",
        new: "                          : int(size_t(BROWS) * src_ld * bytes_per_pack / pack_factor)),",
    },
    Patch {
        path: "quantized.h",
        old: "        src(src_ + bi * src_ld * bytes_per_pack / pack_factor +
            bj * bytes_per_pack),
        scales(scales_ + bi * src_ld / group_size),
        biases(biases_ + bi * src_ld / group_size) {}",
        new: "        src(src_),
        scales(scales_),
        biases(biases_),
        at(size_t(bi) * src_ld * bytes_per_pack / pack_factor + bj * bytes_per_pack),
        group_at(bi * src_ld / group_size) {}",
    },
    Patch {
        path: "quantized.h",
        old: "    T scale = *scales;
    T bias = *biases;
    for (int i = 0; i < n_reads; i++) {
      dequantize<T, pack_factor, bits>(
          src + i * bytes_per_pack, scale, bias, dst + i * pack_factor);",
        new: "    T scale = scales[group_at];
    T bias = biases[group_at];
    for (int i = 0; i < n_reads; i++) {
      dequantize<T, pack_factor, bits>(
          src + at + i * bytes_per_pack, scale, bias, dst + i * pack_factor);",
    },
    Patch {
        path: "quantized.h",
        old: "    T scale = *scales;
    T bias = *biases;
    for (int i = 0; i < n_reads; i++) {
      dequantize<T, pack_factor, bits>(
          (device uint8_t*)(src + i * bytes_per_pack),",
        new: "    T scale = scales[group_at];
    T bias = biases[group_at];
    for (int i = 0; i < n_reads; i++) {
      dequantize<T, pack_factor, bits>(
          (device uint8_t*)(src + at + i * bytes_per_pack),",
    },
    Patch {
        path: "quantized.h",
        old: "    src += tile_stride;
    if (reduction_dim == 1) {
      if (group_steps > 1) {
        group_step_cnt++;
        if (group_step_cnt == group_steps) {
          group_step_cnt = 0;
          scales++;
          biases++;
        }
      } else {
        scales++;
        biases++;
      }
    } else {
      scales += group_stride;
      biases += group_stride;
    }",
        new: "    at += tile_stride;
    if (reduction_dim == 1) {
      if (group_steps > 1) {
        group_step_cnt++;
        if (group_step_cnt == group_steps) {
          group_step_cnt = 0;
          group_at++;
        }
      } else {
        group_at++;
      }
    } else {
      group_at += group_stride;
    }",
    },
    Patch {
        path: "steel/gemm/mma.h",
        old: "    // Adjust for simdgroup and thread location
    D += sm * ldd + sn;
    dst_tile_dims -= short2(sn, sm);

    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;

    Ctile.template store_safe<U, WM, WN>(D, ldd, dst_tile_dims);
  }

  /* Apply epilogue */
  template <typename UnaryEpilogue>
  METAL_FUNC void apply_epilogue(
      thread const UnaryEpilogue& epilogue_op) thread {
    // Loop over all simdgroup tiles
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(Ctile)::kElemsPerTile; i++) {
      Ctile.elems()[i] = epilogue_op.apply(Ctile.elems()[i]);",
        new: "    // Adjust for simdgroup and thread location
    dst_tile_dims -= short2(sn, sm);

    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;
    D += sm * ldd + sn;

    Ctile.template store_safe<U, WM, WN>(D, ldd, dst_tile_dims);
  }

  /* Apply epilogue */
  template <typename UnaryEpilogue>
  METAL_FUNC void apply_epilogue(
      thread const UnaryEpilogue& epilogue_op) thread {
    // Loop over all simdgroup tiles
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(Ctile)::kElemsPerTile; i++) {
      Ctile.elems()[i] = epilogue_op.apply(Ctile.elems()[i]);",
    },
    // A barrier for speed alone, that only some threads reach.
    Patch {
        path: "gemv.h",
        old: "        // Adding a threadgroup_barrier improves performance slightly
        // This is possibly it may help exploit cache better
        threadgroup_barrier(mem_flags::mem_none);

        MLX_MTL_PRAGMA_UNROLL
        for (int tm = 0; tm < TM; tm++) {
          v_coeff[tm] = static_cast<AccT>(in_vec[bm + tm]);
        }",
        new: "        MLX_MTL_PRAGMA_UNROLL
        for (int tm = 0; tm < TM; tm++) {
          v_coeff[tm] = static_cast<AccT>(in_vec[bm + tm]);
        }",
    },
    // Arguments that aren't there unless a constant says so.
    Patch {
        path: "steel/gemm/kernels/steel_gemm_fused.h",
        old: "  const TransformAdd<AccumType, AccumType> epilogue_op_add(
      addmm_params->alpha, addmm_params->beta);
  const TransformAxpby<AccumType, AccumType> epilogue_op_axpby(
      addmm_params->alpha, addmm_params->beta);",
        new: "  const TransformAdd<AccumType, AccumType> epilogue_op_add(
      use_out_source ? addmm_params->alpha : 1.0f,
      use_out_source ? addmm_params->beta : 0.0f);
  const TransformAxpby<AccumType, AccumType> epilogue_op_axpby(
      use_out_source ? addmm_params->alpha : 1.0f,
      use_out_source ? addmm_params->beta : 0.0f);",
    },
];

/// Lanes' places in a row, for [`LANES`].
const PLACES: (&str, &str) = (
    "  typedef float U;\n",
    "  typedef float U;

  const int lane_w = simd_lid * packs_per_thread * bytes_per_pack;
  const int lane_g = simd_lid / scale_step_per_thread;
  const int lane_x = simd_lid * values_per_thread;
",
);

/// The functions of `quantized.h` whose lanes form pointers for inputs that they may not have, and what is replaced in each, wherever
/// it is: they keep the pointers of their threadgroup's part, and add a lane's place where it reads. `qvm_impl` also forms its part's
/// pointers only for a part that it has.
const LANES: [(&str, &[(&str, &str)]); 3] = [
    (
        "METAL_FUNC void qmv_impl(",
        &[
            PLACES,
            (
                "out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;",
                "out_row * in_vec_size_w;",
            ),
            (
                "used_out_row * in_vec_size_w +
        simd_lid * packs_per_thread * bytes_per_pack;",
                "used_out_row * in_vec_size_w;",
            ),
            (
                "in_vec_size_g + simd_lid / scale_step_per_thread;",
                "in_vec_size_g;",
            ),
            (
                "x += tid.x * in_vec_size + simd_lid * values_per_thread;",
                "x += tid.x * in_vec_size;",
            ),
            ("bits>(x, x_thread)", "bits>(x + lane_x, x_thread)"),
            (
                "          x, x_thread, remaining)",
                "          x + lane_x, x_thread, remaining)",
            ),
            (
                "(ws + row * in_vec_size_w)",
                "(ws + lane_w + row * in_vec_size_w)",
            ),
            (
                "scales + row * in_vec_size_g",
                "scales + lane_g + row * in_vec_size_g",
            ),
            (
                "biases + row * in_vec_size_g",
                "biases + lane_g + row * in_vec_size_g",
            ),
        ],
    ),
    (
        "METAL_FUNC void qmv_fast_impl(",
        &[
            PLACES,
            (
                "out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;",
                "out_row * in_vec_size_w;",
            ),
            (
                "in_vec_size_g + simd_lid / scale_step_per_thread;",
                "in_vec_size_g;",
            ),
            (
                "x += tid.x * in_vec_size + simd_lid * values_per_thread;",
                "x += tid.x * in_vec_size;",
            ),
            ("bits>(x, x_thread)", "bits>(x + lane_x, x_thread)"),
            (
                "(ws + src * in_vec_size_w)",
                "(ws + lane_w + src * in_vec_size_w)",
            ),
            (
                "scales + src * in_vec_size_g",
                "scales + lane_g + src * in_vec_size_g",
            ),
            (
                "biases + src * in_vec_size_g",
                "biases + lane_g + src * in_vec_size_g",
            ),
        ],
    ),
    (
        "METAL_FUNC void qvm_impl(",
        &[
            (
                "  ws += out_col * bytes_per_pack / pack_factor + simd_lid * out_vec_size_w;
  scales += out_col / group_size + simd_lid * out_vec_size_g;
  biases += out_col / group_size + simd_lid * out_vec_size_g;
  x += tid.x * in_vec_stride + simd_lid;
  y += tid.x * out_vec_size + out_col;

  if (out_col >= out_vec_size) {
    return;
  }
",
                "  if (out_col >= out_vec_size) {
    return;
  }

  ws += out_col * bytes_per_pack / pack_factor;
  scales += out_col / group_size;
  biases += out_col / group_size;
  x += tid.x * in_vec_stride;
  y += tid.x * out_vec_size + out_col;

  size_t lane_w = size_t(simd_lid) * out_vec_size_w;
  size_t lane_g = size_t(simd_lid) * out_vec_size_g;
  int lane_x = simd_lid;
",
            ),
            ("x_local = *x;", "x_local = x[lane_x];"),
            ("scale = *scales;", "scale = scales[lane_g];"),
            ("bias = *biases;", "bias = biases[lane_g];"),
            (
                "w_local = *((device vec_w*)ws);",
                "w_local = *((device vec_w*)(ws + lane_w));",
            ),
            (
                "      x += block_size;
      scales += block_size * out_vec_size_g;
      biases += block_size * out_vec_size_g;
      ws += block_size * out_vec_size_w;",
                "      lane_x += block_size;
      lane_g += block_size * out_vec_size_g;
      lane_w += block_size * out_vec_size_w;",
            ),
        ],
    ),
];

/// `text` with the changes of [`LANES`].
fn keep_rows(text: &str) -> Result<String> {
    let mut text = text.to_string();
    for (function, changes) in LANES {
        let unexpected = || Error::contract(KernelError::Function { function });
        let start = text.find(function).ok_or_else(unexpected)?;
        let end = start + text[start..].find("\n}\n").ok_or_else(unexpected)?;
        let mut body = text[start..end].to_string();
        for (old, new) in changes {
            if !body.contains(old) {
                return Err(unexpected());
            }
            body = body.replace(old, new);
        }
        text.replace_range(start..end, &body);
    }
    Ok(text)
}

/// Where MLX's headers include each other from.
const PREFIX: &str = "#include \"mlx/backend/metal/kernels/";

/// The headers that define a family of kernels, in the order MLX includes them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Family {
    /// Quantized products.
    #[cfg_attr(not(feature = "quant-mlx"), allow(dead_code))]
    Quantized,
    /// Quantized products of rows that each have a matrix of their own.
    #[cfg_attr(not(feature = "quant-mlx"), allow(dead_code))]
    Picked,
    /// rheon's quantized products, for any number of rows.
    #[cfg_attr(not(feature = "quant-mlx"), allow(dead_code))]
    Fused,
    /// rheon's decoding of palettes.
    #[cfg_attr(not(feature = "quant-mlx"), allow(dead_code))]
    Palette,
    /// The sum of a product's parts.
    SplitSum,
    /// Dense products of one row.
    Vector,
    /// rheon's dense forward products of tiles of rows that share each read of the matrix, each row with `Vector`'s arithmetic.
    Rows,
    /// rheon's embeddings and sums.
    Elementwise,
    /// Training gradients and statistics.
    Backward,
    /// rheon's norms, after MLX's.
    Norm,
    /// rheon's layer norms.
    LayerNorm,
    /// Dense products as [`Vector`](Self::Vector) has them, of a matrix whose rows and columns are exchanged.
    Exchanged,
    /// rheon's activations.
    Ffn,
    /// rheon's routes and rows of experts.
    Moe,
    /// Products with a matrix that is computed.
    Matrix,
    /// Softmax.
    Softmax,
    /// rheon's attention.
    Attn,
    /// rheon's reading of keys and values, by places or by picks.
    Attend,
    /// rheon's residuals.
    Residual,
    /// Work that nobody needs.
    Awake,
    /// rheon's choices of picks.
    Choose,
    /// rheon's rows in blocks of small floats.
    Blocks,
    /// rheon's products with matrices of small floats in blocks.
    #[cfg_attr(not(feature = "quant-fp"), allow(dead_code))]
    Fp,
    /// MLX's products with matrices of small floats in blocks, which add otherwise than the format: a diagnostic.
    #[cfg_attr(not(feature = "quant-fp"), allow(dead_code))]
    FpMlx,
    /// rheon's recurrences.
    Ssm,
}

impl Family {
    /// MLX's headers.
    const fn roots(self) -> &'static [&'static str] {
        match self {
            Self::Vector | Self::Exchanged | Self::Rows => &["gemv.h"],
            Self::Backward
            | Self::Elementwise
            | Self::Norm
            | Self::LayerNorm
            | Self::Ffn
            | Self::Moe
            | Self::Attn
            | Self::Attend
            | Self::Residual
            | Self::Awake
            | Self::Choose
            | Self::Blocks
            | Self::Fp
            | Self::Fused
            | Self::Palette
            | Self::Ssm => &[],
            Self::Softmax => &["defines.h", "utils.h", "softmax.h"],
            Self::Matrix => &[
                "utils.h",
                "steel/gemm/gemm.h",
                "steel/gemm/kernels/steel_gemm_fused.h",
            ],
            Self::Quantized | Self::Picked => &[
                "utils.h",
                "steel/gemm/gemm.h",
                "quantized_utils.h",
                "quantized.h",
            ],
            Self::FpMlx => &[
                "utils.h",
                "steel/gemm/gemm.h",
                "quantized_utils.h",
                "fp_quantized.h",
            ],
            Self::SplitSum => &[
                "utils.h",
                "steel/gemm/gemm.h",
                "steel/gemm/kernels/steel_gemm_splitk.h",
            ],
        }
    }
}

/// The source of one of rheon's files of kernels, after what they share.
macro_rules! own {
    ($name:literal) => {
        concat!(
            include_str!("../kernels/prelude.metal"),
            include_str!(concat!("../kernels/", $name, ".metal"))
        )
    };
}

impl Family {
    /// rheon's own source.
    const fn own(self) -> &'static str {
        match self {
            Self::Backward => rheon_gpu_backward::SOURCE,
            Self::Elementwise => own!("elementwise"),
            Self::Norm => include_str!("../kernels/rms_norm.metal"),
            Self::LayerNorm => own!("layer_norm"),
            Self::Ffn => own!("ffn"),
            Self::Moe => own!("moe"),
            Self::Residual => own!("residual"),
            Self::Awake => own!("awake"),
            Self::Choose => own!("choose"),
            Self::Blocks => own!("blocks"),
            Self::Fp => concat!(
                include_str!("../kernels/prelude.metal"),
                include_str!("../kernels/blocks.metal"),
                include_str!("../kernels/fp.metal")
            ),
            Self::Fused => concat!(
                include_str!("../kernels/prelude.metal"),
                include_str!("../kernels/palette.metal"),
                include_str!("../kernels/fused.metal")
            ),
            Self::Palette => own!("palette"),
            Self::Ssm => own!("ssm"),
            Self::Attn => own!("attn"),
            Self::Attend => own!("attend"),
            Self::Picked => include_str!("../kernels/picked.metal"),
            // After gemv.h, whose helpers it uses, and without the prelude, whose types MLX's headers define too.
            Self::Rows => include_str!("../kernels/rows.metal"),
            Self::Quantized
            | Self::FpMlx
            | Self::SplitSum
            | Self::Vector
            | Self::Exchanged
            | Self::Matrix
            | Self::Softmax => "",
        }
    }

    /// Whether the kernels divide their work by the width of a SIMD group.
    const fn needs_simd(self) -> bool {
        match self {
            Self::Quantized
            | Self::FpMlx
            | Self::Picked
            | Self::Fused
            | Self::SplitSum
            | Self::Vector
            | Self::Rows
            | Self::Exchanged
            | Self::Norm
            | Self::LayerNorm
            | Self::Moe
            | Self::Matrix
            | Self::Softmax
            | Self::Attn
            | Self::Attend
            | Self::Residual
            | Self::Elementwise
            | Self::Choose
            | Self::Blocks
            | Self::Fp
            | Self::Ssm => true,
            Self::Backward | Self::Ffn | Self::Awake | Self::Palette => false,
        }
    }
}

/// One instance of a kernel template.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Kernel {
    family: Family,
    template: &'static str,
    arguments: String,
    /// Function constants, by index.
    constants: Vec<(usize, bool)>,
}

impl Kernel {
    /// Instance `template<arguments>`.
    pub fn new(family: Family, template: &'static str, arguments: &[String]) -> Self {
        Self {
            family,
            template,
            arguments: arguments.join(", "),
            constants: Vec::new(),
        }
    }

    /// The template's name.
    pub const fn template(&self) -> &'static str {
        self.template
    }

    /// Whether it finds matrices by their addresses.
    fn reads_addresses(&self) -> bool {
        match self.family {
            Family::Picked => true,
            Family::Fused => self.template != "fused_rows",
            Family::Palette => !matches!(self.template, "list_picked" | "decode_palette"),
            Family::Rows => matches!(
                self.template,
                "gemv_listed" | "gemv_listed_escaped" | "gemv_routed"
            ),
            _ => false,
        }
    }

    /// The same instance with function constants, by index.
    pub fn with_constants(mut self, constants: &[(usize, bool)]) -> Self {
        self.constants = constants.into();
        self
    }

    /// Source that defines this instance as the function [`NAME`].
    fn source(&self) -> Result<String> {
        let mut source = format!("/*\n{LICENSE}*/\n");
        let mut included = Vec::new();
        for root in self.family.roots() {
            include(root, &mut included, &mut source)?;
        }
        if self.family == Family::Exchanged {
            source = exchange(&source)?;
        }
        source.push_str(self.family.own());
        writeln!(
            source,
            "\ntemplate [[host_name(\"{NAME}\")]] [[kernel]] decltype({self}) {self};"
        )
        .map_err(|e| Error::contract(KernelError::Format { source: e }))?;
        Ok(source)
    }

    /// Its pipeline's label: the instance and its function constants, as `attend_blocks<bfloat16_t;32;32>(351=1;352=0;354=1)`,
    /// without the commas that `MTL_SHADER_VALIDATION_DISABLE_PIPELINES` separates labels by.
    fn label(&self) -> String {
        let instance = format!("{}<{}>", self.template, self.arguments.replace(", ", ";"));
        if self.constants.is_empty() {
            return instance;
        }
        let constants: Vec<String> = (self.constants.iter())
            .map(|&(index, value)| format!("{index}={}", u8::from(value)))
            .collect();
        format!("{instance}({})", constants.join(";"))
    }
}

impl fmt::Display for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}<{}>", self.template, self.arguments)
    }
}

/// `gemv_t` for a matrix that is stored by outputs: each of its reads takes the same value from its other place.
fn exchange(source: &str) -> Result<String> {
    let old = "mat[size_t(bm + tm) * marix_ld + out_col + tn]";
    if source.matches(old).count() != 2 {
        return Err(Error::contract(KernelError::Function {
            function: "gemv_t",
        }));
    }
    Ok(source.replace(old, "mat[size_t(out_col + tn) * marix_ld + bm + tm]"))
}

const NAME: &str = "rheon_kernel";

/// Threads in a SIMD group.
const SIMD: usize = 32;

/// Appends header `path` after those it includes, each once, without the includes that this resolves.
fn include(path: &str, included: &mut Vec<String>, out: &mut String) -> Result<()> {
    if included.iter().any(|done| done == path) {
        return Ok(());
    }
    included.push(path.into());
    let (_, text) = HEADERS
        .iter()
        .find(|(name, _)| *name == path)
        .ok_or_else(|| Error::contract(KernelError::Header { path: path.into() }))?;
    let mut text = Cow::Borrowed(*text);
    for patch in PATCHES.iter().filter(|patch| patch.path == path) {
        if text.matches(patch.old).count() != 1 {
            return Err(Error::contract(KernelError::Patch { path: path.into() }));
        }
        text = text.replace(patch.old, patch.new).into();
    }
    if path == "quantized.h" {
        text = keep_rows(&text)?.into();
    }
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(PREFIX) {
            include(rest.trim_end().trim_end_matches('"'), included, out)?;
        } else if line.trim() != "#pragma once" {
            out.push_str(line);
            out.push('\n');
        }
    }
    Ok(())
}

/// The kernels compiled so far for one device.
#[derive(Debug)]
pub struct Kernels {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    /// Whether kernels can read by address, as the device says once.
    addresses: bool,
    compiled: Mutex<HashMap<Kernel, Pipeline>>,
    /// Whether the SIMD groups' matrices compute as tiled kernels take them to, once it's asked.
    tiles: Mutex<Option<bool>>,
    /// A template that fails.
    #[cfg(test)]
    broken: Mutex<Option<&'static str>>,
}

impl Kernels {
    /// No kernels yet.
    pub fn new(device: Retained<ProtocolObject<dyn MTLDevice>>) -> Self {
        Self {
            addresses: device.argumentBuffersSupport() == MTLArgumentBuffersTier::Tier2,
            device,
            compiled: Mutex::default(),
            tiles: Mutex::default(),
            #[cfg(test)]
            broken: Mutex::default(),
        }
    }

    /// Whether the SIMD groups' matrices compute as tiled kernels take them to: `qualify`'s answer, asked once, others
    /// waiting.
    pub fn tiles(&self, qualify: impl FnOnce() -> Result<bool>) -> Result<bool> {
        let mut tiles = self.tiles.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(tiles) = *tiles {
            return Ok(tiles);
        }
        let qualified = qualify()?;
        *tiles = Some(qualified);
        Ok(qualified)
    }

    /// The names of the kernels compiled so far.
    #[cfg(all(test, feature = "quant-mlx"))]
    pub fn names(&self) -> Vec<String> {
        let compiled = self.compiled.lock().unwrap_or_else(PoisonError::into_inner);
        compiled.keys().map(Kernel::to_string).collect()
    }

    /// The same device's kernels, as a device that reads nothing by address has them.
    #[cfg(test)]
    pub fn without_addresses(&self) -> Self {
        Self {
            addresses: false,
            ..Self::new(self.device.clone())
        }
    }

    /// Makes kernels fail from now on: one, or all of a template.
    #[cfg(test)]
    pub fn break_kernel(&self, name: &'static str) {
        *self.broken.lock().unwrap_or_else(PoisonError::into_inner) = Some(name);
    }

    /// Whether kernels can read by address.
    pub const fn read_addresses(&self) -> bool {
        self.addresses
    }

    /// `kernel`, compiled.
    pub fn get(&self, kernel: Kernel) -> Result<Pipeline> {
        #[cfg(test)]
        if (self.broken.lock().unwrap_or_else(PoisonError::into_inner))
            .is_some_and(|broken| [kernel.template, &kernel.to_string()].contains(&broken))
        {
            return Err(Error::backend(KernelError::Broken {
                kernel: kernel.to_string(),
            }));
        }
        let mut compiled = self.compiled.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(pipeline) = compiled.get(&kernel) {
            return Ok(pipeline.clone());
        }
        let pipeline = autoreleasepool(|_| self.compile(&kernel))?;
        compiled.insert(kernel, pipeline.clone());
        Ok(pipeline)
    }

    fn compile(&self, kernel: &Kernel) -> Result<Pipeline> {
        let failed = |stage, source| {
            Error::backend(KernelError::Compile {
                kernel: kernel.to_string(),
                stage,
                source,
            })
        };
        if !available!(macos = 15.0) {
            return Err(Error::capability(KernelError::Version));
        }
        if kernel.reads_addresses() && !self.read_addresses() {
            return Err(Error::capability(KernelError::Addresses));
        }
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version3_2);
        options.setMathMode(MTLMathMode::Safe);
        options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        let source = NSString::from_str(&kernel.source()?);
        let library = self
            .device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .map_err(|e| failed(CompileStage::Library, e))?;
        let constants = MTLFunctionConstantValues::new();
        for (index, value) in &kernel.constants {
            // SAFETY: a Metal `bool` is a byte, and Metal copies it.
            unsafe {
                constants.setConstantValue_type_atIndex(
                    NonNull::from(value).cast(),
                    MTLDataType::Bool,
                    *index,
                );
            }
        }
        let function = library
            .newFunctionWithName_constantValues_error(&NSString::from_str(NAME), &constants)
            .map_err(|e| failed(CompileStage::Function, e))?;
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(&function));
        descriptor.setLabel(Some(&NSString::from_str(&kernel.label())));
        let pipeline = self
            .device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &descriptor,
                MTLPipelineOption::None,
                None,
            )
            .map_err(|e| failed(CompileStage::Pipeline, e))?;
        if kernel.family.needs_simd() && pipeline.threadExecutionWidth() != SIMD {
            return Err(Error::capability(KernelError::Simd {
                actual: pipeline.threadExecutionWidth(),
            }));
        }
        Ok(pipeline)
    }
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use super::{Family, HEADERS, Kernel};

    #[test]
    fn vendored_files_match_their_checksums() {
        let vendor = concat!(env!("CARGO_MANIFEST_DIR"), "/vendor/mlx");
        let check = Command::new("/usr/bin/shasum")
            .args(["-a", "256", "-c", "--strict", "SHA256SUMS"])
            .current_dir(vendor)
            .output()
            .unwrap();
        assert!(
            check.status.success(),
            "{}",
            String::from_utf8_lossy(&check.stdout)
        );
        let sums = include_str!("../vendor/mlx/SHA256SUMS");
        let listed: Vec<_> = sums
            .lines()
            .filter_map(|line| line.split_once("  kernels/"))
            .map(|(_, path)| path)
            .collect();
        let embedded: Vec<_> = HEADERS.iter().map(|(path, _)| *path).collect();
        assert_eq!(listed, embedded);
    }

    #[test]
    fn labels_name_the_instance_and_its_constants_without_commas() {
        let plain = Kernel::new(Family::Attend, "attend", &["float".into(), "64".into()]);
        assert_eq!(plain.label(), "attend<float;64>");

        let constants = Kernel::new(
            Family::Attend,
            "attend_blocks",
            &["bfloat16_t".into(), "32".into(), "32".into()],
        )
        .with_constants(&[(351, true), (352, false), (354, true)]);
        assert_eq!(
            constants.label(),
            "attend_blocks<bfloat16_t;32;32>(351=1;352=0;354=1)"
        );
    }

    #[test]
    fn sources_are_patched() {
        let kernel = Kernel::new(Family::Quantized, "some_kernel", &["float".into()]);
        let source = kernel.source().unwrap();
        for fixed in [
            "simd_lid == 0 && used_out_row + row >= out_row",
            "thread vec_w w_local = {};",
            "        src(src_),\n        at(bi * src_ld + bj) {}",
            "(&src[at + i * src_ld])",
            "src[at + (tmp_idx[j] ? i * src_ld + j : 0)]",
            "    at += tile_stride;\n  }",
            "    at += tile_stride;\n    if (reduction_dim == 1) {",
            "        group_at(bi * src_ld / group_size) {}",
            "        at(size_t(bi) * src_ld * bytes_per_pack / pack_factor + bj * bytes_per_pack),",
            ": int(size_t(BROWS) * src_ld * bytes_per_pack / pack_factor)),",
            "          src + at + i * bytes_per_pack, scale",
            "(src + at + i * bytes_per_pack),",
            "      return;\n    D += sm * ldd + sn;",
        ] {
            assert_eq!(source.matches(fixed).count(), 1, "{fixed}");
        }
        assert_eq!(source.matches("bits>(x + lane_x, x_thread)").count(), 4);
        assert_eq!(
            source
                .matches("(ws + lane_w + row * in_vec_size_w)")
                .count(),
            4
        );
        assert_eq!(
            source
                .matches("(ws + lane_w + src * in_vec_size_w)")
                .count(),
            2
        );
        for (fixed, count) in [
            (
                "  if (out_col >= out_vec_size) {\n    return;\n  }\n\n  ws += ",
                1,
            ),
            ("x_local = x[lane_x];", 3),
            ("scale = scales[lane_g];", 3),
            ("bias = biases[lane_g];", 3),
            ("w_local = *((device vec_w*)(ws + lane_w));", 3),
            ("      lane_x += block_size;", 2),
            ("      lane_g += block_size * out_vec_size_g;", 2),
            ("      lane_w += block_size * out_vec_size_w;", 2),
        ] {
            assert_eq!(source.matches(fixed).count(), count, "{fixed}");
        }
        for gone in [
            "src(src_ + bi",
            "scales++",
            "src += tile_stride",
            "ws += block_size * out_vec_size_w",
        ] {
            assert_eq!(source.matches(gone).count(), 0, "{gone}");
        }
        let kernel = Kernel::new(Family::Vector, "some_kernel", &["float".into()]);
        let source = kernel.source().unwrap();
        for fixed in [
            "const int first_row = out_row;\n    out_row = ",
            "} else if (out_row + tm >= first_row) {\n          out_vec[out_row + tm] =",
            "const int first_col = out_col;\n",
            "} else if (out_col + j >= first_col) {\n          out_vec[out_col + j] =",
            "      threadgroup_barrier(mem_flags::mem_threadgroup);\n\n      if (thrN == 0) {\n        if (sgN == 0)",
        ] {
            assert_eq!(source.matches(fixed).count(), 1, "{fixed}");
        }
        assert!(!source.contains("Adding a threadgroup_barrier improves"));
    }

    #[test]
    fn exchanged_sources_read_a_matrix_the_other_way_round() {
        let source = |family| {
            let kernel = Kernel::new(family, "some_kernel", &["float".into()]);
            kernel.source().unwrap()
        };
        let (plain, other) = (source(Family::Vector), source(Family::Exchanged));
        let reads = [
            "mat[size_t(bm + tm) * marix_ld + out_col + tn]",
            "mat[size_t(out_col + tn) * marix_ld + bm + tm]",
        ];
        assert_eq!(reads.map(|read| plain.matches(read).count()), [2, 0]);
        assert_eq!(reads.map(|read| other.matches(read).count()), [0, 2]);
        assert_eq!(other.replace(reads[1], reads[0]), plain);
    }

    #[test]
    fn sources_hold_each_header_once_and_the_instance() {
        for family in [Family::Quantized, Family::Picked, Family::SplitSum] {
            let kernel = Kernel::new(
                family,
                "some_kernel",
                &["float", "64", "true"].map(String::from),
            );
            let source = kernel.source().unwrap();
            assert!(source.contains("Permission is hereby granted"));
            assert!(!source.contains("#include \""));
            assert_eq!(source.matches("typedef bfloat bfloat16_t;").count(), 1);
            assert_eq!(source.matches("struct BlockLoader {").count(), 1);
            assert!(source.ends_with(
                "template [[host_name(\"rheon_kernel\")]] [[kernel]] decltype(some_kernel<float, 64, true>) \
                 some_kernel<float, 64, true>;\n"
            ));
        }
    }
}
