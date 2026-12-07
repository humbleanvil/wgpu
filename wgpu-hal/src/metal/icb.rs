//! Lowering of fixed-count multi-draws to Metal indirect command buffers.
//!
//! A multi-draw records the execution of an ICB into the current render
//! pass immediately; the compute work that fills the ICB from the indirect
//! argument buffer is deferred to [`encode_deferred_icb_generation`], which
//! wgpu-core schedules ahead of the pass so the pass is never split.
//!
//! [`encode_deferred_icb_generation`]: super::CommandEncoder::encode_deferred_icb_generation

use super::command::WORD_SIZE;
use alloc::{sync::Arc, vec::Vec};
use core::{ptr::NonNull, time::Duration};
use std::time::Instant;
use wgpu_sync::Mutex;

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLArgumentEncoder, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLFunction, MTLIndexType,
    MTLIndirectCommandBuffer, MTLIndirectCommandBufferDescriptor,
    MTLIndirectCommandBufferExecutionRange, MTLIndirectCommandType, MTLLibrary, MTLPrimitiveType,
    MTLRenderCommandEncoder, MTLRenderPipelineState, MTLRenderStages, MTLResource,
    MTLResourceOptions, MTLResourceUsage, MTLSamplerState, MTLSize, MTLTexture,
};

/// Minimum `draw_count` for which lowering a fixed-count multi-draw to an
/// indirect command buffer pays off.
///
/// Measured with a paced frame loop (three frames in flight, ICBs from the
/// pool) on A10X, A12, A14, A18 Pro and M4 Max: below this the per-draw
/// indirect loop is cheaper on both the CPU and the GPU on every one of them,
/// and from here the ICB path's CPU cost stays flat while the loop's grows
/// with every draw. The CPU crossover sits between 256 and 1024 draws
/// depending on the device.
const ICB_MIN_DRAW_COUNT: u32 = 512;

/// `maxVertexBufferBindCount` for ICB descriptors that inherit the encoder's
/// buffers.
///
/// Metal's documentation makes the count irrelevant when buffers are
/// inherited, and Apple3, Apple7, Apple8 and Apple9 GPUs (A10X, A14, A18 Pro,
/// M4 Max) do accept 0. An A12 (Apple5, iOS 18.7) does not: with a count of
/// 0, 16 or 30 -- anything that leaves out a vertex-buffer slot the inherited
/// pipeline reads -- executing the ICB fails its command buffer with a GPU
/// address fault (`kIOGPUCommandBufferCallbackErrorPageFault`). No validation
/// layer catches it and this backend does not surface command-buffer errors,
/// so the pass's draws silently vanish; 31 is healthy. wgpu binds vertex
/// buffers from the top of the 31-slot argument table, so only the full table
/// covers every layout.
///
/// Draw ICBs keep a fragment count of 0: the same A12 draws correctly with a
/// fragment-stage buffer at slot 0 or 5 and a count of 0, as do the A14, A18
/// Pro and M4 Max, while a count of 31 grows every A12 command from 1610 to
/// 2114 bytes. Mesh ICBs only exist on Apple9, where the full table costs
/// nothing, so they use it for every stage.
const ICB_MAX_INHERITED_BUFFER_BIND_COUNT: usize = 31;

/// Upper bound on the memory one indirect command buffer may take, and so on
/// the draw count the ICB path accepts: larger multi-draws take the per-draw
/// loop. Metal's feature tables list no ICB size limit, but every command is
/// sized for the full inherited state, measured with `allocatedSize`:
///
/// | GPU                         | draw   | indexed |
/// |-----------------------------|--------|---------|
/// | A10X (Apple3, tvOS 26.6)    | 1477 B | 1489 B  |
/// | A12 (Apple5, iOS 18.7)      | 1609 B | 1621 B  |
/// | A14 (Apple7, iOS 26.5)      |  656 B |  672 B  |
/// | M4 Max (Apple9, macOS 27)   |  673 B |  693 B  |
///
/// (mesh-task commands cost 1277 B on the M4 Max), so 64 MiB holds about 40K
/// commands on Apple3 and Apple5 and 100K on Apple7 and later. The bound is
/// checked before allocating because the driver does not fail gracefully at
/// its own limit: an allocation past ~4 GiB returns nil on iOS and tvOS but
/// crashes the process on macOS 27.
const ICB_MAX_BYTES: u64 = 64 << 20;

/// Bounds on the per-device pool of indirect command buffers: entries kept,
/// and the total memory they may retain.
const ICB_POOL_MAX_ENTRIES: usize = 8;
const ICB_POOL_MAX_BYTES: u64 = 128 << 20;

/// How long a pooled ICB may go unused before it is released. A multi-draw
/// that recurs every frame reuses its ICB long before this, so only memory an
/// app has stopped using is given back.
const ICB_POOL_IDLE_RELEASE: Duration = Duration::from_secs(2);

/// [`IcbDrawKind::tag`] values. Each kind has its own ICB descriptor, and ICBs
/// are only reused for the same kind.
pub(super) const ICB_KIND_DRAW: u8 = 0;
const ICB_KIND_DRAW_INDEXED: u8 = 1;
const ICB_KIND_MESH: u8 = 2;
const ICB_KIND_MESH_INDEXED: u8 = 3;

// Primitive-topology tags passed to the ICB generation kernels.
// `render_command` in MSL needs the topology per draw, and `MTLPrimitiveType`
// isn't guaranteed stable as an ABI, so we define our own values; they must
// match the `WgpuIcbPrimitiveType` enum in `shaders/icb_generation.metal`.
const ICB_PRIMITIVE_POINT: u32 = 0;
const ICB_PRIMITIVE_LINE: u32 = 1;
const ICB_PRIMITIVE_LINE_STRIP: u32 = 2;
const ICB_PRIMITIVE_TRIANGLE: u32 = 3;
const ICB_PRIMITIVE_TRIANGLE_STRIP: u32 = 4;

const ICB_GENERATION_SHADER: &str = include_str!("./shaders/icb_generation.metal");

const ICB_MESH_GENERATION_SHADER: &str = include_str!("./shaders/icb_mesh_generation.metal");
const ICB_MESH_INDEXED_GENERATION_SHADER: &str =
    include_str!("./shaders/icb_mesh_generation_indexed.metal");

#[repr(C)]
#[derive(Clone, Copy)]
struct CommandLocalGpuBinding {
    address: u64,
    stage: u32,
    slot: u32,
}

/// Compute pipelines that translate indirect-draw argument sequences into ICB
/// commands, compiled once per device by [`IcbContext::new`].
#[derive(Clone, Debug)]
pub(super) struct IcbCommandPipelines {
    draw: IcbCommandPipeline,
    indexed_u16: IcbCommandPipeline,
    indexed_u32: IcbCommandPipeline,
    /// Clamps a GPU-resident draw count into an ICB execution range.
    execution_range: IcbCommandPipeline,
    /// Clamps/zeroes indirect args for count draws that can't use an ICB.
    clamp: IcbCommandPipeline,
    /// Present when the adapter reports mesh ICB support and the kernel
    /// compiled; see `PrivateCapabilities::indirect_command_buffers_mesh`.
    mesh: Option<IcbCommandPipeline>,
    /// Non-inheriting mesh ICB kernel that replays bound resources and supplies
    /// the first-active-stage command ordinal.
    mesh_indexed: Option<IcbCommandPipeline>,
}

#[derive(Clone, Debug)]
struct IcbCommandPipeline {
    function: Retained<ProtocolObject<dyn MTLFunction>>,
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

struct IcbArgumentEncoderState {
    encoder: Retained<ProtocolObject<dyn MTLArgumentEncoder>>,
    encoded_length: usize,
}

impl IcbArgumentEncoderState {
    fn new(pipeline: &IcbCommandPipeline) -> Self {
        let encoder = unsafe { pipeline.function.newArgumentEncoderWithBufferIndex(0) };
        let encoded_length = encoder.encodedLength();
        Self {
            encoder,
            encoded_length,
        }
    }
}

#[derive(Default)]
pub(super) struct IcbArgumentEncoderCache {
    draw: Option<IcbArgumentEncoderState>,
    indexed_u16: Option<IcbArgumentEncoderState>,
    indexed_u32: Option<IcbArgumentEncoderState>,
    mesh: Option<IcbArgumentEncoderState>,
    mesh_indexed: Option<IcbArgumentEncoderState>,
}

impl IcbArgumentEncoderCache {
    // MTLArgumentEncoder mutates its bound argument buffer state. Cache it per
    // command encoder to avoid per multi-draw allocation without sharing that
    // mutable state between command encoders.
    fn draw(&mut self, pipeline: &IcbCommandPipeline) -> &IcbArgumentEncoderState {
        self.draw
            .get_or_insert_with(|| IcbArgumentEncoderState::new(pipeline))
    }

    fn indexed_u16(&mut self, pipeline: &IcbCommandPipeline) -> &IcbArgumentEncoderState {
        self.indexed_u16
            .get_or_insert_with(|| IcbArgumentEncoderState::new(pipeline))
    }

    fn indexed_u32(&mut self, pipeline: &IcbCommandPipeline) -> &IcbArgumentEncoderState {
        self.indexed_u32
            .get_or_insert_with(|| IcbArgumentEncoderState::new(pipeline))
    }

    fn mesh(&mut self, pipeline: &IcbCommandPipeline) -> &IcbArgumentEncoderState {
        self.mesh
            .get_or_insert_with(|| IcbArgumentEncoderState::new(pipeline))
    }

    fn mesh_indexed(&mut self, pipeline: &IcbCommandPipeline) -> &IcbArgumentEncoderState {
        self.mesh_indexed
            .get_or_insert_with(|| IcbArgumentEncoderState::new(pipeline))
    }
}

impl IcbCommandPipelines {
    fn make_pipeline_from_library(
        shared: &super::AdapterShared,
        library: &ProtocolObject<dyn MTLLibrary>,
        name: &str,
    ) -> Result<IcbCommandPipeline, crate::DeviceError> {
        let function = library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| {
                log::error!("Metal ICB generation function '{name}' was not found");
                crate::DeviceError::Unexpected
            })?;
        let pipeline = shared
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|err| {
                log::error!("failed to create Metal ICB generation pipeline '{name}': {err}");
                crate::DeviceError::Unexpected
            })?;

        Ok(IcbCommandPipeline { function, pipeline })
    }

    fn make_library(
        shared: &super::AdapterShared,
        source: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, crate::DeviceError> {
        super::device::compile_msl_library(
            &shared.device,
            shared.private_caps.msl_version,
            false,
            source,
        )
        .map_err(|err| {
            log::error!("failed to compile Metal ICB generation shader: {err}");
            crate::DeviceError::Unexpected
        })
    }

    fn new(shared: &super::AdapterShared) -> Result<Self, crate::DeviceError> {
        let library = Self::make_library(shared, ICB_GENERATION_SHADER)?;

        // The mesh kernel is built alongside the draw kernels whenever the
        // adapter reports mesh ICB support. If it fails only the mesh path is
        // lost (the helpers have logged why); the draw kernels stay usable.
        let mesh = if shared.private_caps.indirect_command_buffers_mesh {
            Self::make_library(shared, ICB_MESH_GENERATION_SHADER)
                .and_then(|library| {
                    Self::make_pipeline_from_library(shared, &library, "wgpu_generate_mesh_mdi_icb")
                })
                .ok()
        } else {
            None
        };
        // Keep this translation unit independent from the ordinary inheriting
        // mesh kernel. A compiler or pipeline failure must not disable mesh
        // ICBs that do not read the experimental command ordinal.
        let mesh_indexed = if shared.private_caps.indirect_command_buffers_mesh {
            Self::make_library(shared, ICB_MESH_INDEXED_GENERATION_SHADER)
                .and_then(|library| {
                    Self::make_pipeline_from_library(
                        shared,
                        &library,
                        "wgpu_generate_mesh_mdi_icb_indexed",
                    )
                })
                .ok()
        } else {
            None
        };

        Ok(Self {
            draw: Self::make_pipeline_from_library(shared, &library, "wgpu_generate_mdi_icb")?,
            indexed_u16: Self::make_pipeline_from_library(
                shared,
                &library,
                "wgpu_generate_indexed_mdi_icb_u16",
            )?,
            indexed_u32: Self::make_pipeline_from_library(
                shared,
                &library,
                "wgpu_generate_indexed_mdi_icb_u32",
            )?,
            execution_range: Self::make_pipeline_from_library(
                shared,
                &library,
                "wgpu_generate_mdi_execution_range",
            )?,
            clamp: Self::make_pipeline_from_library(shared, &library, "wgpu_clamp_mdi_args")?,
            mesh,
            mesh_indexed,
        })
    }
}

/// Which ICB generation kernel a deferred multi-draw needs, along with the
/// draw-time state that kernel consumes.
pub(super) enum IcbDrawKind {
    Draw,
    DrawIndexed {
        index_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
        index_offset: wgt::BufferAddress,
        raw_index_type: MTLIndexType,
    },
    DrawMeshTasks {
        /// Object (task) and mesh threadgroup sizes of the pipeline bound at
        /// draw time, `[object_x, object_y, object_z, mesh_x, mesh_y, mesh_z]`.
        threadgroup_sizes: [u32; 6],
    },
    DrawMeshTasksIndexed {
        threadgroup_sizes: [u32; 6],
        buffers: Vec<super::CommandLocalBuffer>,
        index_stage: u32,
        index_slot: u32,
        index_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    },
}

/// A multi-draw whose ICB execution has been recorded into the render pass but
/// whose generation compute has not been encoded yet; drained by
/// `encode_deferred_multi_draws`.
pub(super) struct IcbGenerationRequest {
    kind: IcbDrawKind,
    pipeline_state: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    /// The ICB, with its argument buffer already encoded at draw time; its
    /// capacity is at least `draw_count`.
    allocation: IcbAllocation,
    /// Buffer holding the packed indirect draw arguments.
    args_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    args_offset: wgt::BufferAddress,
    draw_count: u32,
    /// One of the `ICB_PRIMITIVE_*` values; unused for mesh draws.
    primitive_type_value: u32,
    command_local_table: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    command_local_buffers: Vec<super::CommandLocalBuffer>,
    command_local_resources: Vec<super::CommandLocalResource>,
    command_local_samplers: Vec<super::CommandLocalSampler>,
    command_local_binding_count: u32,
}

/// One deferred piece of pre-pass work queued by a multi-draw.
pub(super) enum DeferredMultiDraw {
    /// Fill an ICB that executes with a fixed, CPU-known draw count.
    Icb(IcbGenerationRequest),
    /// Fill an ICB that executes with a GPU-computed range clamped from a
    /// count buffer (`multi_draw_*_indirect_count`).
    IcbCount {
        request: IcbGenerationRequest,
        count_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
        count_offset: wgt::BufferAddress,
    },
    /// Clamp/zero indirect args into a private buffer that a fixed-length
    /// per-draw loop consumes: the count-draw fallback for pipelines that
    /// can't execute inside an ICB, and for counts past the ICB memory bound.
    ClampedArgs {
        dst_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
        src_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
        src_offset: wgt::BufferAddress,
        count_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
        count_offset: wgt::BufferAddress,
        max_count: u32,
        words_per_draw: u32,
    },
}

impl DeferredMultiDraw {
    fn icb_request(&self) -> Option<&IcbGenerationRequest> {
        match self {
            DeferredMultiDraw::Icb(request) | DeferredMultiDraw::IcbCount { request, .. } => {
                Some(request)
            }
            DeferredMultiDraw::ClampedArgs { .. } => None,
        }
    }
}
impl IcbDrawKind {
    /// Which ICB descriptor (command type and bind counts) a draw kind needs;
    /// ICBs are only ever reused for the same tag.
    fn tag(&self) -> u8 {
        match self {
            IcbDrawKind::Draw => ICB_KIND_DRAW,
            IcbDrawKind::DrawIndexed { .. } => ICB_KIND_DRAW_INDEXED,
            IcbDrawKind::DrawMeshTasks { .. } => ICB_KIND_MESH,
            IcbDrawKind::DrawMeshTasksIndexed { .. } => ICB_KIND_MESH_INDEXED,
        }
    }
}

/// An indirect command buffer and the argument buffer through which the
/// generation kernels address it. Its memory counts towards
/// `HalCounters::indirect_command_buffer_memory` from creation until it is
/// freed, wherever that happens: evicted or released from the pool, or
/// dropped with a pass that was never submitted.
pub(super) struct IcbAllocation {
    icb: Retained<ProtocolObject<dyn MTLIndirectCommandBuffer>>,
    argument_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    execution_range: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    kind_tag: u8,
    /// Command capacity the ICB was created with.
    capacity: u32,
    /// Memory the ICB and its auxiliary buffers occupy.
    bytes: u64,
    counters: Arc<wgt::HalCounters>,
}

#[cfg(send_sync)]
unsafe impl Send for IcbAllocation {}
#[cfg(send_sync)]
unsafe impl Sync for IcbAllocation {}

impl IcbAllocation {
    fn new(
        icb: Retained<ProtocolObject<dyn MTLIndirectCommandBuffer>>,
        argument_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
        kind_tag: u8,
        capacity: u32,
        counters: &Arc<wgt::HalCounters>,
    ) -> Self {
        let bytes = icb.allocatedSize() as u64 + argument_buffer.allocatedSize() as u64;
        counters.indirect_command_buffer_memory.add(bytes as isize);
        Self {
            icb,
            argument_buffer,
            execution_range: None,
            kind_tag,
            capacity,
            bytes,
            counters: Arc::clone(counters),
        }
    }

    fn execution_range(
        &mut self,
        shared: &super::AdapterShared,
    ) -> Option<&ProtocolObject<dyn MTLBuffer>> {
        if self.execution_range.is_none() {
            let buffer = shared.device.newBufferWithLength_options(
                size_of::<MTLIndirectCommandBufferExecutionRange>(),
                MTLResourceOptions::StorageModePrivate,
            )?;
            buffer.setLabel(shared.hal_label("wgpu ICB execution range").as_deref());
            let bytes = buffer.allocatedSize() as u64;
            self.bytes += bytes;
            self.counters
                .indirect_command_buffer_memory
                .add(bytes as isize);
            self.execution_range = Some(buffer);
        }
        self.execution_range.as_deref()
    }
}

impl core::fmt::Debug for IcbAllocation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("IcbAllocation")
            .field("kind_tag", &self.kind_tag)
            .field("capacity", &self.capacity)
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl Drop for IcbAllocation {
    fn drop(&mut self) {
        self.counters
            .indirect_command_buffer_memory
            .sub(self.bytes as isize);
    }
}

/// An [`IcbAllocation`] waiting in [`IcbContext::pool`] for reuse.
///
/// Creating an ICB is the dominant CPU cost of the whole lowering (hundreds of
/// microseconds for a few thousand commands, growing with the count), so ICBs
/// are recycled: a multi-draw takes the smallest pooled ICB of its kind that
/// holds its draws, and the command buffer that executes it puts it back when
/// it completes. Entries unused for [`ICB_POOL_IDLE_RELEASE`] are released.
#[derive(Debug)]
struct PooledIcb {
    allocation: IcbAllocation,
    /// When the ICB came back to the pool.
    idle_since: Instant,
}

/// Objects a submitted command buffer must keep alive; see
/// [`super::CommandBuffer::_icb_resources`]. Dropped with that command buffer.
/// The `encode_deferred_multi_draws` contract makes that no earlier than the
/// completion of the pass that executes the ICB, which is when the ICB can
/// safely return to the pool.
#[derive(Debug)]
pub(super) struct IcbExecutionResources {
    context: Arc<IcbContext>,
    allocation: Option<IcbAllocation>,
    _pipeline_state: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    /// Clamped arguments, freed with the command buffer rather than pooled.
    _extra: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    _textures: Vec<Retained<ProtocolObject<dyn MTLTexture>>>,
    _samplers: Vec<Retained<ProtocolObject<dyn MTLSamplerState>>>,
}

impl Drop for IcbExecutionResources {
    fn drop(&mut self) {
        if let Some(allocation) = self.allocation.take() {
            self.context.release(allocation);
        }
    }
}

/// Per-device state of the ICB lowering. [`IcbContext::new`] sets it up when
/// the device is opened, so recording a multi-draw never compiles, probes or
/// measures anything.
pub(super) struct IcbContext {
    pipelines: IcbCommandPipelines,
    /// Whether the device passed the execution probe, so multi-draws may run
    /// through ICBs. When it didn't, the context only serves the GPU-clamped
    /// argument copy that count draws fall back to.
    executes_render_icbs: bool,
    /// Bytes Metal allocates per ICB command, indexed by [`IcbDrawKind::tag`];
    /// 0 for a kind this device does not lower.
    bytes_per_command: [u64; 4],
    /// Indirect command buffers awaiting reuse; see [`PooledIcb`].
    pool: Mutex<Vec<PooledIcb>>,
    /// The device's counters, which report the ICBs' memory.
    counters: Arc<wgt::HalCounters>,
}

impl core::fmt::Debug for IcbContext {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("IcbContext")
            .field("bytes_per_command", &self.bytes_per_command)
            .finish_non_exhaustive()
    }
}

impl IcbContext {
    /// Sets up the ICB lowering for a device opened on `shared` with
    /// `features`, or returns `None` when every multi-draw keeps the per-draw
    /// loop: the lowering is off for this adapter (always under
    /// `STRICT_WEBGPU_COMPLIANCE`), a generation kernel fails to compile, or
    /// the device fails the execution probe and doesn't need the kernels for
    /// `MULTI_DRAW_INDIRECT_COUNT`.
    pub(super) fn new(
        shared: &super::AdapterShared,
        features: wgt::Features,
        counters: Arc<wgt::HalCounters>,
    ) -> Option<Self> {
        let caps = &shared.private_caps;
        if !caps.indirect_command_buffers_rendering {
            return None;
        }
        // Apple's feature tables don't predict whether a device executes
        // GPU-generated render ICBs (see the notes in `adapter.rs`), so run
        // one and read the pixel back.
        let executes_render_icbs = super::icb_probe::supports_render_icb(
            &shared.device,
            caps.msl_version,
            caps.indirect_command_buffers_optimize,
        );
        if !executes_render_icbs {
            log::debug!(
                "Metal did not execute the render ICB probe correctly, so multi-draws \
                 will use the per-draw loop"
            );
            if !features.contains(wgt::Features::MULTI_DRAW_INDIRECT_COUNT) {
                return None;
            }
        }
        let mut pipelines = IcbCommandPipelines::new(shared).ok()?;
        let mut bytes_per_command = [0; 4];
        if !executes_render_icbs {
            return Some(Self {
                pipelines,
                executes_render_icbs,
                bytes_per_command,
                pool: Mutex::new(Vec::new()),
                counters,
            });
        }
        for kind_tag in [ICB_KIND_DRAW, ICB_KIND_DRAW_INDEXED] {
            bytes_per_command[usize::from(kind_tag)] =
                sample_bytes_per_command(&shared.device, kind_tag)?;
        }
        if pipelines.mesh.is_some() {
            match sample_bytes_per_command(&shared.device, ICB_KIND_MESH) {
                Some(bytes) => bytes_per_command[usize::from(ICB_KIND_MESH)] = bytes,
                None => pipelines.mesh = None,
            }
        }
        if pipelines.mesh_indexed.is_some() {
            match sample_bytes_per_command(&shared.device, ICB_KIND_MESH_INDEXED) {
                Some(bytes) => bytes_per_command[usize::from(ICB_KIND_MESH_INDEXED)] = bytes,
                None => pipelines.mesh_indexed = None,
            }
        }
        log::debug!(
            "Metal will run multi-draws of {ICB_MIN_DRAW_COUNT} or more draws through \
             indirect command buffers (mesh tasks: {})",
            pipelines.mesh.is_some(),
        );
        Some(Self {
            pipelines,
            executes_render_icbs,
            bytes_per_command,
            pool: Mutex::new(Vec::new()),
            counters,
        })
    }

    /// Whether render pipelines need an ICB-capable variant on this device.
    pub(super) fn executes_render_icbs(&self) -> bool {
        self.executes_render_icbs
    }
    /// Takes the smallest pooled ICB of `kind_tag` that holds `draw_count`
    /// commands, leaving the larger ones for larger draws.
    fn take_pooled(&self, kind_tag: u8, draw_count: u32) -> Option<IcbAllocation> {
        let mut pool = self.pool.lock();
        let index = pool
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                entry.allocation.kind_tag == kind_tag && entry.allocation.capacity >= draw_count
            })
            .min_by_key(|(_, entry)| entry.allocation.capacity)
            .map(|(index, _)| index)?;
        Some(pool.swap_remove(index).allocation)
    }

    /// Returns an ICB whose execution has completed to the pool, or frees it
    /// when it doesn't fit.
    fn release(&self, allocation: IcbAllocation) {
        if allocation.bytes > ICB_POOL_MAX_BYTES {
            return;
        }
        let now = Instant::now();
        let mut pool = self.pool.lock();
        Self::release_idle_entries(&mut pool, now);
        let mut total: u64 = pool.iter().map(|entry| entry.allocation.bytes).sum();
        while pool.len() >= ICB_POOL_MAX_ENTRIES || total + allocation.bytes > ICB_POOL_MAX_BYTES {
            // Make room by evicting the smallest entry, unless this one is
            // smaller still: large ICBs are the expensive ones to recreate.
            let Some((index, smallest)) = pool
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.allocation.bytes)
                .map(|(index, entry)| (index, entry.allocation.bytes))
            else {
                break;
            };
            if smallest >= allocation.bytes {
                return;
            }
            total -= smallest;
            pool.swap_remove(index);
        }
        pool.push(PooledIcb {
            allocation,
            idle_since: now,
        });
    }

    /// Frees the pooled ICBs that have gone unused for
    /// [`ICB_POOL_IDLE_RELEASE`]. The queue calls this on every submission, so
    /// a rendering app gets the memory back within a few seconds of its last
    /// multi-draw; one that stops submitting keeps at most
    /// [`ICB_POOL_MAX_BYTES`] until it submits again.
    pub(super) fn release_idle(&self) {
        let mut pool = self.pool.lock();
        if !pool.is_empty() {
            Self::release_idle_entries(&mut pool, Instant::now());
        }
    }

    fn release_idle_entries(pool: &mut Vec<PooledIcb>, now: Instant) {
        pool.retain(|entry| {
            now.saturating_duration_since(entry.idle_since) < ICB_POOL_IDLE_RELEASE
        });
    }

    /// Whether mesh-task multi-draws lower to ICBs on this device.
    pub(super) fn lowers_mesh_draws(&self) -> bool {
        self.executes_render_icbs && self.pipelines.mesh.is_some()
    }

    /// Whether a mesh pipeline can be admitted if it consumes the experimental
    /// first-active-stage command ordinal.
    pub(super) fn lowers_mesh_command_index(&self) -> bool {
        self.executes_render_icbs && self.pipelines.mesh_indexed.is_some()
    }

    /// The largest complete mesh-ordinal multi-draw accepted by this device,
    /// using the same sampled command size and byte bound as ICB allocation.
    pub(super) fn mesh_command_index_count_limit(&self) -> Option<u32> {
        if !self.lowers_mesh_command_index() {
            return None;
        }
        mesh_command_index_count_limit(self.bytes_per_command[usize::from(ICB_KIND_MESH_INDEXED)])
    }
}

fn mesh_command_index_count_limit(bytes_per_command: u64) -> Option<u32> {
    if bytes_per_command == 0 {
        return None;
    }
    let count = max_commands_per_icb(bytes_per_command).min(crate::MAX_MESH_COMMAND_INDEX_COUNT);
    (count > 0).then_some(count)
}

fn max_commands_per_icb(bytes_per_command: u64) -> u32 {
    u32::try_from(ICB_MAX_BYTES / bytes_per_command.max(1)).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod mesh_command_index_tests {
    use super::{mesh_command_index_count_limit, ICB_MAX_BYTES};

    #[test]
    fn ordinal_limit_uses_sampled_bytes_and_experiment_cap() {
        assert_eq!(mesh_command_index_count_limit(1), Some(4096));
        assert_eq!(mesh_command_index_count_limit(ICB_MAX_BYTES), Some(1));
        assert_eq!(mesh_command_index_count_limit(ICB_MAX_BYTES + 1), None);
        assert_eq!(mesh_command_index_count_limit(0), None);
    }
}

/// Bytes Metal allocates per command in ICBs of `kind_tag`, measured from a
/// small sample allocation since no API reports it ahead of time (see
/// [`ICB_MAX_BYTES`]). `None` if even the sample cannot be allocated.
fn sample_bytes_per_command(device: &ProtocolObject<dyn MTLDevice>, kind_tag: u8) -> Option<u64> {
    const SAMPLE_COMMANDS: usize = 512;
    let sample = unsafe {
        device.newIndirectCommandBufferWithDescriptor_maxCommandCount_options(
            &icb_descriptor(kind_tag),
            SAMPLE_COMMANDS,
            MTLResourceOptions::StorageModePrivate,
        )
    }?;
    // Rounding up keeps the bound conservative.
    Some(
        (sample.allocatedSize() as u64)
            .div_ceil(SAMPLE_COMMANDS as u64)
            .max(1),
    )
}

/// The descriptor for ICBs of `kind_tag`. The execution probe uses the same
/// one, so a fault that depends on the descriptor fails the probe (and leaves
/// multi-draws on the per-draw loop) instead of a draw.
pub(super) fn icb_descriptor(kind_tag: u8) -> Retained<MTLIndirectCommandBufferDescriptor> {
    let descriptor = MTLIndirectCommandBufferDescriptor::new();
    descriptor.setInheritPipelineState(kind_tag != ICB_KIND_MESH_INDEXED);
    descriptor.setInheritBuffers(kind_tag != ICB_KIND_MESH_INDEXED);
    match kind_tag {
        ICB_KIND_DRAW => {
            descriptor.setCommandTypes(MTLIndirectCommandType::Draw);
            descriptor.setMaxVertexBufferBindCount(ICB_MAX_INHERITED_BUFFER_BIND_COUNT);
            descriptor.setMaxFragmentBufferBindCount(0);
        }
        ICB_KIND_DRAW_INDEXED => {
            descriptor.setCommandTypes(MTLIndirectCommandType::DrawIndexed);
            descriptor.setMaxVertexBufferBindCount(ICB_MAX_INHERITED_BUFFER_BIND_COUNT);
            descriptor.setMaxFragmentBufferBindCount(0);
        }
        _ => {
            descriptor.setCommandTypes(MTLIndirectCommandType::DrawMeshThreadgroups);
            descriptor.setMaxFragmentBufferBindCount(ICB_MAX_INHERITED_BUFFER_BIND_COUNT);
            unsafe {
                descriptor.setMaxObjectBufferBindCount(ICB_MAX_INHERITED_BUFFER_BIND_COUNT);
                descriptor.setMaxMeshBufferBindCount(ICB_MAX_INHERITED_BUFFER_BIND_COUNT);
            }
        }
    }
    descriptor
}

impl super::CommandEncoder {
    fn icb_primitive_type_value(
        raw_primitive_type: MTLPrimitiveType,
    ) -> Result<u32, crate::DeviceError> {
        match raw_primitive_type {
            MTLPrimitiveType::Point => Ok(ICB_PRIMITIVE_POINT),
            MTLPrimitiveType::Line => Ok(ICB_PRIMITIVE_LINE),
            MTLPrimitiveType::LineStrip => Ok(ICB_PRIMITIVE_LINE_STRIP),
            MTLPrimitiveType::Triangle => Ok(ICB_PRIMITIVE_TRIANGLE),
            MTLPrimitiveType::TriangleStrip => Ok(ICB_PRIMITIVE_TRIANGLE_STRIP),
            _ => Err(crate::DeviceError::Unexpected),
        }
    }

    /// Dispatch size for a generation kernel: one thread per draw, in
    /// threadgroups of `threadExecutionWidth` threads, rounded up so every
    /// draw is covered. The kernels ignore threads past `draw_count`.
    fn icb_generation_threadgroups(
        pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
        draw_count: u32,
    ) -> (MTLSize, MTLSize) {
        let threads_per_threadgroup = pipeline.threadExecutionWidth().max(1);
        let threadgroup_count = (draw_count as usize).div_ceil(threads_per_threadgroup);
        (
            MTLSize {
                width: threadgroup_count,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: threads_per_threadgroup,
                height: 1,
                depth: 1,
            },
        )
    }

    /// Everything fallible about lowering `draw_count` commands to an ICB:
    /// check the device and the bound pipeline support it, bound the ICB's
    /// memory, take an ICB from the pool or create one, and encode its
    /// argument buffer. Returns the request and the pipeline state to execute
    /// it under; `None` means the caller must record a per-draw loop instead,
    /// and nothing has been recorded.
    unsafe fn prepare_icb_request(
        &mut self,
        kind: IcbDrawKind,
        buffer: &super::Buffer,
        offset: wgt::BufferAddress,
        draw_count: u32,
    ) -> Option<(
        IcbGenerationRequest,
        Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    )> {
        // Both are fixed when the device and the pipeline are created; see
        // `IcbContext::new` and `create_render_pipeline`.
        let context = self.icb.clone()?;
        if !context.executes_render_icbs {
            return None;
        }
        let icb_pipeline_state = self.state.render_pipeline_icb.clone()?;
        let pipeline_state = matches!(&kind, IcbDrawKind::DrawMeshTasksIndexed { .. })
            .then(|| icb_pipeline_state.clone());

        let (argument_encoder, label) = match kind {
            IcbDrawKind::Draw => (
                self.temp
                    .icb_argument_encoders
                    .draw(&context.pipelines.draw),
                "wgpu multi_draw_indirect ICB",
            ),
            IcbDrawKind::DrawIndexed { raw_index_type, .. } => {
                let cache = &mut self.temp.icb_argument_encoders;
                let state = match raw_index_type {
                    MTLIndexType::UInt16 => cache.indexed_u16(&context.pipelines.indexed_u16),
                    MTLIndexType::UInt32 => cache.indexed_u32(&context.pipelines.indexed_u32),
                    _ => return None,
                };
                (state, "wgpu multi_draw_indexed_indirect ICB")
            }
            IcbDrawKind::DrawMeshTasks { .. } => {
                let pipeline = context.pipelines.mesh.as_ref()?;
                (
                    self.temp.icb_argument_encoders.mesh(pipeline),
                    "wgpu multi_draw_mesh_tasks_indirect ICB",
                )
            }
            IcbDrawKind::DrawMeshTasksIndexed { .. } => {
                let pipeline = context.pipelines.mesh_indexed.as_ref()?;
                (
                    self.temp.icb_argument_encoders.mesh_indexed(pipeline),
                    "wgpu multi_draw_mesh_tasks command-index ICB",
                )
            }
        };

        let primitive_type_value = match kind {
            IcbDrawKind::DrawMeshTasks { .. } | IcbDrawKind::DrawMeshTasksIndexed { .. } => 0,
            _ => match Self::icb_primitive_type_value(self.state.raw_primitive_type) {
                Ok(value) => value,
                Err(_) => return None,
            },
        };

        // Bound the ICB's memory before touching the pool or the allocator:
        // Metal sizes every command for the full inherited state, so a large
        // draw count is a large allocation on every GPU (see `ICB_MAX_BYTES`).
        let kind_tag = kind.tag();
        let bytes_per_command = context.bytes_per_command[usize::from(kind_tag)];
        let max_commands = max_commands_per_icb(bytes_per_command);
        if draw_count > max_commands {
            return None;
        }

        let allocation = match context.take_pooled(kind_tag, draw_count) {
            Some(allocation) => allocation,
            None => {
                // Power-of-two capacities keep the pool reusable across
                // nearby draw counts, within the memory bound; only the first
                // `draw_count` commands are ever generated or executed.
                let capacity = draw_count
                    .checked_next_power_of_two()
                    .unwrap_or(u32::MAX)
                    .min(max_commands);
                let icb = unsafe {
                    self.shared
                        .device
                        .newIndirectCommandBufferWithDescriptor_maxCommandCount_options(
                            &icb_descriptor(kind_tag),
                            capacity as usize,
                            MTLResourceOptions::StorageModePrivate,
                        )
                }?;
                // Label the ICB so GPU captures and profilers attribute the
                // executed draws to wgpu's multi-draw lowering rather than an
                // anonymous ICB.
                icb.setLabel(self.shared.hal_label(label).as_deref());

                // Encode the ICB handle into an argument buffer for the
                // generation kernel; it stays valid for the ICB's whole life.
                let argument_buffer = self.shared.device.newBufferWithLength_options(
                    argument_encoder.encoded_length,
                    MTLResourceOptions::StorageModeShared,
                )?;
                argument_buffer.setLabel(
                    self.shared
                        .hal_label("wgpu ICB generation arguments")
                        .as_deref(),
                );
                unsafe {
                    argument_encoder
                        .encoder
                        .setArgumentBuffer_offset(Some(&argument_buffer), 0);
                    argument_encoder
                        .encoder
                        .setIndirectCommandBuffer_atIndex(Some(&icb), 0);
                }
                IcbAllocation::new(icb, argument_buffer, kind_tag, capacity, &context.counters)
            }
        };

        if let Some(pipeline_state) = pipeline_state.as_ref() {
            unsafe {
                argument_encoder
                    .encoder
                    .setArgumentBuffer_offset(Some(&allocation.argument_buffer), 0);
                argument_encoder
                    .encoder
                    .setRenderPipelineState_atIndex(Some(pipeline_state), 1);
            }
        }

        let (command_local_table, command_local_buffers, command_local_binding_count) =
            if let IcbDrawKind::DrawMeshTasksIndexed { ref buffers, .. } = kind {
                let binding_count = u32::try_from(buffers.len()).ok()?;
                let table_size = buffers
                    .len()
                    .checked_mul(size_of::<CommandLocalGpuBinding>())?
                    .max(size_of::<CommandLocalGpuBinding>());
                let table = self.shared.device.newBufferWithLength_options(
                    table_size,
                    MTLResourceOptions::StorageModeShared,
                )?;
                let entries = unsafe {
                    core::slice::from_raw_parts_mut(
                        table.contents().cast::<CommandLocalGpuBinding>().as_ptr(),
                        buffers.len(),
                    )
                };
                let mut retained = Vec::with_capacity(buffers.len());
                for (entry, binding) in entries.iter_mut().zip(buffers) {
                    *entry = CommandLocalGpuBinding {
                        address: binding.address,
                        stage: binding.stage,
                        slot: binding.slot?,
                    };
                    retained.push(binding.clone());
                }
                (Some(table), retained, binding_count)
            } else {
                (None, Vec::new(), 0)
            };

        let is_mesh_command_index = matches!(&kind, IcbDrawKind::DrawMeshTasksIndexed { .. });
        let request = IcbGenerationRequest {
            kind,
            pipeline_state,
            allocation,
            args_buffer: buffer.raw.clone(),
            args_offset: offset,
            draw_count,
            primitive_type_value,
            command_local_table,
            command_local_buffers,
            command_local_resources: if is_mesh_command_index {
                self.state.command_local_resources.clone()
            } else {
                Vec::new()
            },
            command_local_samplers: if is_mesh_command_index {
                self.state.command_local_samplers.clone()
            } else {
                Vec::new()
            },
            command_local_binding_count,
        };
        Some((request, icb_pipeline_state))
    }
    /// Record the `useResource` calls every ICB execution path needs.
    fn use_icb_resources(
        encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        request: &IcbGenerationRequest,
    ) {
        // The ICB itself is deliberately declared with the stage-less
        // `useResource:usage:`: it is consumed by command ingestion rather
        // than by a shader stage, and declaring it stage-scoped has been
        // observed to break execution on Apple silicon (draws silently do
        // nothing). Ordering against the generation write is established by
        // `executeCommandsInBuffer` referencing the ICB directly.
        #[expect(deprecated)]
        encoder.useResource_usage(
            ProtocolObject::from_ref(&*request.allocation.icb),
            MTLResourceUsage::Read,
        );
        if let IcbDrawKind::DrawIndexed {
            ref index_buffer, ..
        } = request.kind
        {
            // The generated commands reference the index buffer via a
            // device pointer baked in at generation time, which residency
            // tracking can't see. Unlike the ICB, this is an ordinary
            // vertex-stage read, so the stage-scoped variant is correct.
            encoder.useResource_usage_stages(
                ProtocolObject::from_ref(&**index_buffer),
                MTLResourceUsage::Read,
                MTLRenderStages::Vertex,
            );
        }
        if let IcbDrawKind::DrawMeshTasksIndexed {
            ref index_buffer,
            index_stage,
            ..
        } = request.kind
        {
            let stage = match index_stage {
                0 => MTLRenderStages::Object,
                1 => MTLRenderStages::Mesh,
                _ => return,
            };
            encoder.useResource_usage_stages(
                ProtocolObject::from_ref(&**index_buffer),
                MTLResourceUsage::Read,
                stage,
            );
            for binding in &request.command_local_buffers {
                let stage = match binding.stage {
                    0 => MTLRenderStages::Object,
                    1 => MTLRenderStages::Mesh,
                    2 => MTLRenderStages::Fragment,
                    _ => continue,
                };
                encoder.useResource_usage_stages(
                    ProtocolObject::from_ref(&*binding.raw),
                    binding.uses,
                    stage,
                );
            }
            for resource in &request.command_local_resources {
                let stage = match resource.stage {
                    0 => MTLRenderStages::Object,
                    1 => MTLRenderStages::Mesh,
                    2 => MTLRenderStages::Fragment,
                    _ => continue,
                };
                encoder.useResource_usage_stages(
                    ProtocolObject::from_ref(&*resource.raw),
                    resource.uses,
                    stage,
                );
            }
        }
    }

    /// Try to lower a fixed-count multi-draw to a Metal indirect command
    /// buffer.
    ///
    /// This records the ICB's execution into the current render encoder
    /// immediately; the compute work that fills the ICB from `args_buffer` is
    /// queued on [`super::CommandEncoder::deferred_multi_draws`] and encoded
    /// by [`encode_deferred_multi_draws`](crate::CommandEncoder::encode_deferred_multi_draws)
    /// into the command buffer wgpu-core schedules *before* this pass, so the
    /// render pass is never split. Everything fallible happens up front:
    /// returns `false` with nothing recorded when the ICB path is unavailable,
    /// leaving the caller to record the per-draw indirect loop instead.
    pub(super) unsafe fn defer_multi_draw_via_icb(
        &mut self,
        kind: IcbDrawKind,
        buffer: &super::Buffer,
        offset: wgt::BufferAddress,
        draw_count: u32,
    ) -> bool {
        if draw_count < ICB_MIN_DRAW_COUNT {
            return false;
        }
        let Some((request, icb_pipeline_state)) =
            (unsafe { self.prepare_icb_request(kind, buffer, offset, draw_count) })
        else {
            return false;
        };
        // Record execution into the render pass now; the ICB contents become
        // defined when the deferred generation runs, in a command buffer the
        // queue executes before this one.
        let pipeline = self.state.render_pipeline.as_ref().unwrap();
        let encoder = self.state.render.as_ref().unwrap();
        encoder.setRenderPipelineState(&icb_pipeline_state);
        Self::use_icb_resources(encoder, &request);
        unsafe {
            encoder.executeCommandsInBuffer_withRange(
                &request.allocation.icb,
                NSRange {
                    location: 0,
                    length: draw_count as usize,
                },
            );
        }
        encoder.setRenderPipelineState(pipeline);

        self.deferred_multi_draws
            .push(DeferredMultiDraw::Icb(request));
        true
    }

    /// Try to lower a `multi_draw_*_indirect_count` to a Metal indirect
    /// command buffer executed with a GPU-computed range.
    ///
    /// Like [`Self::defer_multi_draw_via_icb`], but the ICB holds `max_count`
    /// commands and is executed through an execution-range buffer that a
    /// deferred kernel fills with `min(count, max_count)`, keeping the draw
    /// count entirely on the GPU. Commands past the real count are neither
    /// generated nor executed, so no reset is needed. No draw-count threshold
    /// applies: there is no cheaper correct lowering for count draws.
    pub(super) unsafe fn defer_count_multi_draw_via_icb(
        &mut self,
        kind: IcbDrawKind,
        buffer: &super::Buffer,
        offset: wgt::BufferAddress,
        count_buffer: &super::Buffer,
        count_offset: wgt::BufferAddress,
        max_count: u32,
    ) -> bool {
        let Some((mut request, icb_pipeline_state)) =
            (unsafe { self.prepare_icb_request(kind, buffer, offset, max_count) })
        else {
            return false;
        };
        if request.allocation.execution_range(&self.shared).is_none() {
            return false;
        }
        let range_buffer = request.allocation.execution_range.as_ref().unwrap();

        let pipeline = self.state.render_pipeline.as_ref().unwrap();
        let encoder = self.state.render.as_ref().unwrap();
        encoder.setRenderPipelineState(&icb_pipeline_state);
        Self::use_icb_resources(encoder, &request);
        #[expect(deprecated)]
        encoder.useResource_usage(
            ProtocolObject::from_ref(&**range_buffer),
            MTLResourceUsage::Read,
        );
        unsafe {
            encoder.executeCommandsInBuffer_indirectBuffer_indirectBufferOffset(
                &request.allocation.icb,
                range_buffer,
                0,
            );
        }
        encoder.setRenderPipelineState(pipeline);

        self.deferred_multi_draws.push(DeferredMultiDraw::IcbCount {
            request,
            count_buffer: count_buffer.raw.clone(),
            count_offset,
        });
        true
    }

    /// Count-draw fallback for pipelines that can't execute inside an ICB and
    /// for counts past the ICB memory bound: queue a kernel that copies
    /// `min(count, max_count)` argument structs from `buffer` into a private
    /// buffer and zeroes the rest, so a fixed `max_count`-length per-draw loop
    /// over the result is correct. Returns that buffer, or `None` (with the
    /// reason logged) when the draw cannot be recorded at all; nothing has
    /// been queued in that case, and the caller records no draws.
    pub(super) unsafe fn defer_clamped_count_args(
        &mut self,
        buffer: &super::Buffer,
        offset: wgt::BufferAddress,
        count_buffer: &super::Buffer,
        count_offset: wgt::BufferAddress,
        max_count: u32,
        words_per_draw: u32,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, crate::DeviceError> {
        // `Adapter::open` fails when a device with `MULTI_DRAW_INDIRECT_COUNT`
        // can't get the kernels, so only a device wrapped from a raw handle
        // ends up here without them; there is no lowering without them.
        if self.icb.is_none() {
            log::error!(
                "Metal multi-draw support kernels are unavailable; a \
                 multi_draw_*_indirect_count call is not recorded"
            );
            return Err(crate::DeviceError::Unexpected);
        }
        let length = max_count as usize * words_per_draw as usize * WORD_SIZE;
        let Some(dst_buffer) = self
            .shared
            .device
            .newBufferWithLength_options(length, MTLResourceOptions::StorageModePrivate)
        else {
            log::error!(
                "Metal could not allocate {length} bytes for clamped multi-draw \
                 arguments; a multi_draw_*_indirect_count call is not recorded"
            );
            return Err(crate::DeviceError::OutOfMemory);
        };
        dst_buffer.setLabel(
            self.shared
                .hal_label("wgpu clamped multi-draw args")
                .as_deref(),
        );

        self.deferred_multi_draws
            .push(DeferredMultiDraw::ClampedArgs {
                dst_buffer: dst_buffer.clone(),
                src_buffer: buffer.raw.clone(),
                src_offset: offset,
                count_buffer: count_buffer.raw.clone(),
                count_offset,
                max_count,
                words_per_draw,
            });
        Ok(dst_buffer)
    }

    /// Encode the generation (and, where it pays, optimize) work for every
    /// multi-draw queued since the last call; see the module documentation.
    pub(super) unsafe fn encode_deferred_icb_generation(&mut self) {
        if self.deferred_multi_draws.is_empty() {
            return;
        }
        // Work is only queued when the encoder has a context.
        let Some(context) = self.icb.clone() else {
            return;
        };
        // wgpu-core records this right after the pass's texture-init fix-ups,
        // which may have left a blit encoder open, and the hal contract allows
        // an open acceleration-structure encoder here too. Metal aborts the
        // process if a second encoder is created while one is encoding.
        self.leave_acceleration_structure_builder();
        self.leave_blit();
        let pipelines = &context.pipelines;

        // No reset pass: the generation kernels write every command in the
        // executed range, calling `reset()` on the slots whose draw is empty,
        // and count draws execute a GPU-clamped range that excludes the rest.

        // A single labeled compute encoder holds every generation dispatch
        // for the pass, which keeps encoder switches minimal and gives GPU
        // captures/profilers one legible "ICB generation" node per pass.
        let raw = self.raw_cmd_buf.as_ref().unwrap();
        let compute = raw.computeCommandEncoder().unwrap();
        compute.setLabel(
            self.shared
                .hal_label("wgpu multi-draw ICB generation")
                .as_deref(),
        );
        for draw in &self.deferred_multi_draws {
            match draw {
                DeferredMultiDraw::Icb(request) | DeferredMultiDraw::IcbCount { request, .. } => {
                    if let DeferredMultiDraw::IcbCount {
                        count_buffer,
                        count_offset,
                        ..
                    } = draw
                    {
                        let range_buffer = request.allocation.execution_range.as_ref().unwrap();
                        compute.setComputePipelineState(&pipelines.execution_range.pipeline);
                        unsafe {
                            compute.setBuffer_offset_atIndex(
                                Some(count_buffer),
                                *count_offset as usize,
                                0,
                            );
                            compute.setBuffer_offset_atIndex(Some(range_buffer), 0, 1);
                            compute.setBytes_length_atIndex(
                                NonNull::from(&request.draw_count).cast(),
                                size_of::<u32>(),
                                2,
                            );
                        }
                        let single = MTLSize {
                            width: 1,
                            height: 1,
                            depth: 1,
                        };
                        compute.dispatchThreadgroups_threadsPerThreadgroup(single, single);
                    }
                    let pipeline = match request.kind {
                        IcbDrawKind::Draw => &pipelines.draw,
                        IcbDrawKind::DrawIndexed { raw_index_type, .. } => {
                            if raw_index_type == MTLIndexType::UInt16 {
                                &pipelines.indexed_u16
                            } else {
                                &pipelines.indexed_u32
                            }
                        }
                        // Mesh requests are only queued when the mesh kernel exists.
                        IcbDrawKind::DrawMeshTasks { .. } => pipelines.mesh.as_ref().unwrap(),
                        IcbDrawKind::DrawMeshTasksIndexed { .. } => {
                            pipelines.mesh_indexed.as_ref().unwrap()
                        }
                    };
                    compute.setComputePipelineState(&pipeline.pipeline);
                    unsafe {
                        compute.setBuffer_offset_atIndex(
                            Some(&request.allocation.argument_buffer),
                            0,
                            0,
                        );
                        compute.setBuffer_offset_atIndex(
                            Some(&request.args_buffer),
                            request.args_offset as usize,
                            1,
                        );
                        let count_index = match request.kind {
                            IcbDrawKind::Draw => {
                                compute.setBytes_length_atIndex(
                                    NonNull::from(&request.primitive_type_value).cast(),
                                    size_of::<u32>(),
                                    2,
                                );
                                3
                            }
                            IcbDrawKind::DrawIndexed {
                                ref index_buffer,
                                index_offset,
                                ..
                            } => {
                                compute.setBuffer_offset_atIndex(
                                    Some(index_buffer),
                                    index_offset as usize,
                                    2,
                                );
                                compute.setBytes_length_atIndex(
                                    NonNull::from(&request.primitive_type_value).cast(),
                                    size_of::<u32>(),
                                    3,
                                );
                                4
                            }
                            IcbDrawKind::DrawMeshTasks {
                                ref threadgroup_sizes,
                            } => {
                                compute.setBytes_length_atIndex(
                                    NonNull::new(threadgroup_sizes.as_ptr().cast_mut().cast())
                                        .unwrap(),
                                    size_of::<[u32; 6]>(),
                                    2,
                                );
                                3
                            }
                            IcbDrawKind::DrawMeshTasksIndexed {
                                ref threadgroup_sizes,
                                index_stage,
                                index_slot,
                                ref index_buffer,
                                ..
                            } => {
                                compute.setBytes_length_atIndex(
                                    NonNull::new(threadgroup_sizes.as_ptr().cast_mut().cast())
                                        .unwrap(),
                                    size_of::<[u32; 6]>(),
                                    2,
                                );
                                let table = request.command_local_table.as_ref().unwrap();
                                compute.setBuffer_offset_atIndex(Some(table), 0, 4);
                                compute.setBytes_length_atIndex(
                                    NonNull::from(&request.command_local_binding_count).cast(),
                                    size_of::<u32>(),
                                    5,
                                );
                                let index_location = [index_stage, index_slot];
                                compute.setBytes_length_atIndex(
                                    NonNull::from(&index_location).cast(),
                                    size_of::<[u32; 2]>(),
                                    6,
                                );
                                compute.setBuffer_offset_atIndex(Some(index_buffer), 0, 7);
                                compute.useResource_usage(
                                    ProtocolObject::from_ref(&**table),
                                    MTLResourceUsage::Read,
                                );
                                for binding in &request.command_local_buffers {
                                    compute.useResource_usage(
                                        ProtocolObject::from_ref(&*binding.raw),
                                        MTLResourceUsage::Read,
                                    );
                                }
                                compute.useResource_usage(
                                    ProtocolObject::from_ref(&**index_buffer),
                                    MTLResourceUsage::Write,
                                );
                                8
                            }
                        };
                        if matches!(draw, DeferredMultiDraw::IcbCount { .. }) {
                            // The serial encoder makes the clamped length visible to generation.
                            compute.setBuffer_offset_atIndex(
                                request.allocation.execution_range.as_deref(),
                                core::mem::offset_of!(
                                    MTLIndirectCommandBufferExecutionRange,
                                    length
                                ),
                                count_index,
                            );
                        } else {
                            compute.setBytes_length_atIndex(
                                NonNull::from(&request.draw_count).cast(),
                                size_of::<u32>(),
                                count_index,
                            );
                        }
                        compute.useResource_usage(
                            ProtocolObject::from_ref(&*request.allocation.icb),
                            MTLResourceUsage::Write,
                        );
                    }
                    let (threadgroups, threads_per_threadgroup) =
                        Self::icb_generation_threadgroups(&pipeline.pipeline, request.draw_count);
                    compute.dispatchThreadgroups_threadsPerThreadgroup(
                        threadgroups,
                        threads_per_threadgroup,
                    );
                }
                DeferredMultiDraw::ClampedArgs {
                    dst_buffer,
                    src_buffer,
                    src_offset,
                    count_buffer,
                    count_offset,
                    max_count,
                    words_per_draw,
                } => {
                    compute.setComputePipelineState(&pipelines.clamp.pipeline);
                    unsafe {
                        compute.setBuffer_offset_atIndex(Some(dst_buffer), 0, 0);
                        compute.setBuffer_offset_atIndex(Some(src_buffer), *src_offset as usize, 1);
                        compute.setBuffer_offset_atIndex(
                            Some(count_buffer),
                            *count_offset as usize,
                            2,
                        );
                        compute.setBytes_length_atIndex(
                            NonNull::from(max_count).cast(),
                            size_of::<u32>(),
                            3,
                        );
                        compute.setBytes_length_atIndex(
                            NonNull::from(words_per_draw).cast(),
                            size_of::<u32>(),
                            4,
                        );
                    }
                    let (threadgroups, threads_per_threadgroup) = Self::icb_generation_threadgroups(
                        &pipelines.clamp.pipeline,
                        max_count * words_per_draw,
                    );
                    compute.dispatchThreadgroups_threadsPerThreadgroup(
                        threadgroups,
                        threads_per_threadgroup,
                    );
                }
            }
        }
        compute.endEncoding();

        // Let Metal strip inherited state the generated commands don't need.
        // This halves ICB execution time on Apple3 and costs 5-10% on every
        // later Apple GPU measured, so it runs only where it pays.
        if self.shared.private_caps.indirect_command_buffers_optimize
            && self
                .deferred_multi_draws
                .iter()
                .any(|draw| draw.icb_request().is_some())
        {
            let group = self.shared.hal_label("wgpu optimize multi-draw ICBs");
            let blit = self.enter_blit();
            if let Some(ref group) = group {
                blit.pushDebugGroup(group);
            }
            for draw in &self.deferred_multi_draws {
                let Some(request) = draw.icb_request() else {
                    continue;
                };
                unsafe {
                    blit.optimizeIndirectCommandBuffer_withRange(
                        &request.allocation.icb,
                        NSRange {
                            location: 0,
                            length: request.draw_count as usize,
                        },
                    );
                }
            }
            if group.is_some() {
                blit.popDebugGroup();
            }
        }
        self.leave_blit();

        // Drain rather than take so the request vector keeps its allocation
        // for the next pass.
        self.deferred_multi_draw_resources
            .extend(self.deferred_multi_draws.drain(..).map(|draw| match draw {
                DeferredMultiDraw::Icb(request) | DeferredMultiDraw::IcbCount { request, .. } => {
                    let pipeline_state = request.pipeline_state.clone();
                    let mut extra = request
                        .command_local_buffers
                        .iter()
                        .map(|binding| binding.raw.clone())
                        .collect::<Vec<_>>();
                    if let Some(table) = request.command_local_table.as_ref() {
                        extra.push(table.clone());
                    }
                    if let IcbDrawKind::DrawMeshTasksIndexed {
                        ref index_buffer, ..
                    } = request.kind
                    {
                        extra.push(index_buffer.clone());
                    }
                    IcbExecutionResources {
                        context: context.clone(),
                        allocation: Some(request.allocation),
                        _pipeline_state: pipeline_state,
                        _extra: extra,
                        _textures: request
                            .command_local_resources
                            .into_iter()
                            .map(|resource| resource.raw)
                            .collect(),
                        _samplers: request
                            .command_local_samplers
                            .into_iter()
                            .map(|sampler| sampler.raw)
                            .collect(),
                    }
                }
                DeferredMultiDraw::ClampedArgs { dst_buffer, .. } => IcbExecutionResources {
                    context: context.clone(),
                    allocation: None,
                    _pipeline_state: None,
                    _extra: alloc::vec![dst_buffer],
                    _textures: Vec::new(),
                    _samplers: Vec::new(),
                },
            }));
    }
}
