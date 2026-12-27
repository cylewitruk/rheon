//! Forward commands use the expert stream and its allocation grants.

use std::sync::Arc;

use rheon_core::{DType, Error, Profile, Result, TensorDesc, backend::Backend as _};
use rheon_layers::{attn::RotateParams, base::check_tokens};
use rheon_queue::{access::Use, worker::HostCheck};

use crate::{Backend, Batch, Buffer, VulkanError, memory::Allocation, moe::Call};

/// A compiled module. The ordinal indexes the device's pipeline table.
#[derive(Clone, Copy)]
pub enum Kernel {
    /// Token history, gated streams and hyper-connections.
    Streams,
    /// Scores, masks and block selection.
    Index,
    /// Causal convolution, delta recurrence and output gates.
    Recurrent,
    /// Products, gathers, norms and pointwise arithmetic.
    Base,
    /// Copies including offsets and lengths smaller than one word.
    Copy,
    /// Position rotations and ordinary attention.
    Attention,
    /// Packed and grouped products.
    Matrix,
    /// Router scores, route ordering and combine.
    Route,
    /// Adapter products, gradients, loss and optimizer updates.
    Training,
    /// Attention gradients over variable source ranges.
    AttentionBack,
}

impl Kernel {
    /// Pipeline construction order.
    pub const ALL: [Self; 10] = [
        Self::Streams,
        Self::Index,
        Self::Recurrent,
        Self::Base,
        Self::Copy,
        Self::Attention,
        Self::Matrix,
        Self::Route,
        Self::Training,
        Self::AttentionBack,
    ];

    /// The smallest storage width each module accesses.
    pub fn available(self, short: bool, byte: bool) -> bool {
        match self {
            Self::Recurrent
            | Self::Streams
            | Self::Base
            | Self::Attention
            | Self::Route
            | Self::Training
            | Self::AttentionBack => short,
            Self::Copy => byte,
            Self::Matrix | Self::Index => short && byte,
        }
    }

    /// Which missing capability to report for an unavailable pipeline.
    pub fn storage(self) -> &'static str {
        match self {
            Kernel::Recurrent
            | Kernel::Streams
            | Kernel::Base
            | Kernel::Attention
            | Kernel::Route
            | Kernel::Training
            | Kernel::AttentionBack => "16-bit operands",
            Kernel::Copy => "byte copies",
            Kernel::Matrix | Kernel::Index => "8-bit and 16-bit operands",
        }
    }

    /// Validated SPIR-V for this program.
    pub fn module(self) -> &'static [u8] {
        match self {
            Self::Recurrent => include_bytes!(concat!(env!("OUT_DIR"), "/ssm.spv")),
            Self::Index => include_bytes!(concat!(env!("OUT_DIR"), "/index.spv")),
            Self::Streams => include_bytes!(concat!(env!("OUT_DIR"), "/streams.spv")),
            Self::Base => include_bytes!(concat!(env!("OUT_DIR"), "/base.spv")),
            Self::Attention => include_bytes!(concat!(env!("OUT_DIR"), "/attn.spv")),
            Self::Matrix => include_bytes!(concat!(env!("OUT_DIR"), "/matrix.spv")),
            Self::Route => include_bytes!(concat!(env!("OUT_DIR"), "/route.spv")),
            Self::Training => include_bytes!(concat!(env!("OUT_DIR"), "/training.spv")),
            Self::AttentionBack => include_bytes!(concat!(env!("OUT_DIR"), "/attention_back.spv")),
            Self::Copy => include_bytes!(concat!(env!("OUT_DIR"), "/copy.spv")),
        }
    }
}

/// Work owned by one part of a batch.
pub enum Command {
    /// An affine expert call with its tiles and optional scheduling hint.
    Experts(Call),
    /// An ordinary compute dispatch.
    Forward(Dispatch),
}

impl Command {
    /// Every direct and indirect use, held through completion.
    pub fn memory(&self) -> &[(Arc<Allocation>, Use)] {
        match self {
            Self::Experts(call) => &call.memory,
            Self::Forward(dispatch) => &dispatch.memory,
        }
    }
}

/// A validation boundary between completed work and its consumers.
pub enum Check {
    /// Snapshot and validate one tile of indexed attention.
    Picks(crate::picked::Tile),
    /// A guarded shader detected an invalid indirect index.
    Index(Arc<Allocation>, &'static str),
    /// Coefficients depend on a queued buffer. Compute only after its producer.
    Turns {
        frequencies: Arc<Allocation>,
        turns: Arc<Allocation>,
        positions: Vec<usize>,
        sign: f32,
    },
    /// Snapshot token IDs and validate the exact bytes the gather will use.
    Tokens {
        source: Arc<Allocation>,
        checked: Arc<Allocation>,
        limit: usize,
    },
}

impl HostCheck for Check {
    fn run(&self) -> Result<()> {
        match self {
            Self::Picks(tile) => tile.prepare(),
            Self::Index(flag, what) => {
                if flag.read_with(|bytes| bytes.iter().any(|b| *b != 0))? {
                    return Err(mismatch(what));
                }
                Ok(())
            }
            Self::Turns {
                frequencies,
                turns,
                positions,
                sign,
            } => {
                let values = frequencies.read_with(|bytes| {
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|f| f32::from_le_bytes(*f))
                        .collect::<Vec<_>>()
                })?;
                turns.write_with(0, turns.len, |bytes| {
                    let mut pairs = bytes.as_chunks_mut::<8>().0.iter_mut();
                    for &position in positions {
                        for &freq in &values {
                            let (sin, cos) = RotateParams::turn(position, freq, *sign);
                            let pair = pairs.next().expect("checked rotation dimensions");
                            pair[..4].copy_from_slice(&sin.to_le_bytes());
                            pair[4..].copy_from_slice(&cos.to_le_bytes());
                        }
                    }
                    Ok(())
                })
            }
            Self::Tokens {
                source,
                checked,
                limit,
            } => {
                // End the read grant before acquiring another, even on the same mapped page.
                let ids = source.read_with(<[u8]>::to_vec)?;
                check_tokens(&ids, *limit)?;
                checked.write(0, &ids)
            }
        }
    }
}

/// Snapshot validated IDs so gathers and token statistics read exactly the checked bytes.
pub fn checked_tokens(
    backend: &Backend,
    batch: &mut Batch,
    ids: &Buffer,
    limit: usize,
) -> Result<Buffer> {
    owns(backend, &ids.0)?;
    let checked = backend.alloc_unset(&TensorDesc::new(DType::U8, [ids.0.len]))?;
    batch.check(Check::Tokens {
        source: Arc::clone(&ids.0),
        checked: Arc::clone(&checked.0),
        limit,
    });
    Ok(checked)
}

/// A checked dispatch with the scalar layout in kernels/forward.glsl.
pub struct Dispatch {
    pub kernel: Kernel,
    pub groups: u32,
    pub push: [u8; 128],
    memory: Vec<(Arc<Allocation>, Use)>,
}

/// Storage type code used by the forward modules.
pub fn kind(dtype: DType) -> Result<u32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::BF16 => Ok(1),
        DType::F16 => Ok(2),
        _ => Err(Error::capability(VulkanError::Type(dtype))),
    }
}

/// The supported activation types.
pub fn activation(dtype: DType) -> Result<u32> {
    match dtype {
        DType::F32 | DType::BF16 => kind(dtype),
        _ => Err(Error::capability(VulkanError::Type(dtype))),
    }
}

/// A shader argument whose range is one unsigned word.
pub fn word(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::capability(VulkanError::Width))
}

/// An optional buffer with a declared access mode.
pub type Binding<'a> = Option<(&'a Arc<Allocation>, Use)>;

/// Check identity while recording, also for operands used only by a host check.
pub fn owns(backend: &Backend, slot: &Allocation) -> Result<()> {
    if Arc::ptr_eq(&backend.device, slot.device()) {
        Ok(())
    } else {
        Err(Error::contract(VulkanError::Foreign))
    }
}

/// Encode up to eight addresses and twelve scalar arguments. The grid strides over the rest.
pub fn dispatch(
    backend: &Backend,
    batch: &mut Batch,
    kernel: Kernel,
    count: usize,
    op: u32,
    bindings: &[Binding<'_>],
    args: &[u32],
) -> Result<()> {
    indirect(backend, batch, kernel, count, op, bindings, args, &[])
}

/// Additional allocations referenced through a device address table.
#[expect(
    clippy::too_many_arguments,
    reason = "direct and indirect bindings of a dispatch"
)]
pub fn indirect(
    backend: &Backend,
    batch: &mut Batch,
    kernel: Kernel,
    count: usize,
    op: u32,
    bindings: &[Binding<'_>],
    args: &[u32],
    extra: &[Binding<'_>],
) -> Result<()> {
    backend.device.forward(kernel)?;
    let mut push = [0; 128];
    // Reserve the retained fallback address when the push block is partially filled.
    let mut memory =
        Vec::with_capacity(bindings.len() + extra.len() + usize::from(bindings.len() < 8));
    assert!(bindings.len() <= 8 && args.len() <= 12);
    let mut present = 0u32;
    // Some drivers speculate physical loads across uniform branches. Back
    // absent slots with one retained scalar and clamp their indices in GLSL.
    let mut padding = false;
    for (index, bytes) in push[..64].as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let address = if let Some(&(slot, mode)) = bindings.get(index).and_then(Option::as_ref) {
            present |= 1 << index;
            owns(backend, slot)?;
            memory.push((Arc::clone(slot), mode));
            slot.address()
        } else {
            padding = true;
            backend.silu.address()
        };
        *bytes = address.to_le_bytes();
    }
    if padding && !memory.iter().any(|(s, _)| Arc::ptr_eq(s, &backend.silu)) {
        memory.push((Arc::clone(&backend.silu), Use::Read));
    }
    for &(slot, mode) in extra.iter().flatten() {
        owns(backend, slot)?;
        memory.push((Arc::clone(slot), mode));
    }
    if count == 0 {
        return Ok(());
    }
    push[76..80].copy_from_slice(&present.to_le_bytes());
    push[64..72].copy_from_slice(&(count as u64).to_le_bytes());
    push[72..76].copy_from_slice(&op.to_le_bytes());
    for (bytes, value) in push[80..].as_chunks_mut::<4>().0.iter_mut().zip(args) {
        bytes.copy_from_slice(&value.to_le_bytes());
    }
    let limit = backend.device.limits.groups[0].min(u32::MAX / 64);
    let groups = word(count.div_ceil(64).min(limit as usize))?;
    batch.launch(Command::Forward(Dispatch {
        kernel,
        groups,
        push,
        memory,
    }));
    Ok(())
}

/// Shader input covering the entire allocation.
#[expect(clippy::unnecessary_wraps, reason = "bindings include absent operands")]
pub fn read(buffer: &Buffer) -> Binding<'_> {
    Some((&buffer.0, Use::Read))
}

/// Shader output or mutable state.
#[expect(clippy::unnecessary_wraps, reason = "bindings include absent operands")]
pub fn write(buffer: &Buffer) -> Binding<'_> {
    Some((&buffer.0, Use::Write))
}

/// Invalid size, alignment or shape of a forward operand.
pub fn mismatch(what: &'static str) -> Error {
    Error::mismatch(VulkanError::Operand(what))
}

/// A little-endian table of shader words. Empty tables have no consumers.
pub fn table(backend: &Backend, words: &[u64]) -> Result<Buffer> {
    // Write the mapped slot directly, including a valid word for an absent list.
    let words = if words.is_empty() { &[0][..] } else { words };
    let len = size_of_val(words);
    let buffer = backend.alloc_unset(&TensorDesc::new(DType::U8, [len]))?;
    buffer.0.write_with(0, len, |bytes| {
        for (slot, word) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(words) {
            *slot = word.to_le_bytes();
        }
        Ok(())
    })?;
    Ok(buffer)
}

/// Native is the supported arithmetic profile for these kernels.
pub fn native(profile: Profile) -> Result<()> {
    if profile == Profile::Native {
        Ok(())
    } else {
        Err(Error::capability(VulkanError::Replay))
    }
}
