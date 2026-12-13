use crate::op::{NodeId, ScalarOp};
use proxima_numeric::DType;
use proxima_numeric::block_layout::BlockLayout;
use proxima_numeric::{NumericError, NumericPolicy, NumericRewrite};

/// Every fault [`shape::infer`](crate::shape::infer) and the rest of the
/// crate can raise, from a malformed program to a spec that will not parse.
///
/// Every structural variant names the node it was found at. A program that
/// infers has in-range backwards references, consistent arity, an
/// accumulator wide enough for its reduce, and resolvable shapes — which is
/// what lets [`bind::bind`](crate::bind::bind) and
/// [`cpu::evaluate_with_binder`](crate::cpu::evaluate_with_binder) walk it without re-checking.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TensorError {
    #[error("host tensor reservation {requested} bytes exceeds limit {limit} bytes")]
    HostTensorLimit { requested: u64, limit: u64 },

    #[error("node {node} host tensor reservation overflows")]
    HostTensorSizeOverflow { node: NodeId },
    #[error("node {0} references node {1}, which is not defined yet")]
    NodeOutOfRange(NodeId, NodeId),

    #[error("node {0} references itself")]
    Cycle(NodeId),

    #[error("node {node} has {found} operands but its body takes {expected}")]
    ArityMismatch {
        node: NodeId,
        found: usize,
        expected: usize,
    },

    #[error("node {0} is an elementwise op with no operands")]
    EmptyElementwise(NodeId),

    #[error("node {node} reduces {element:?} into {accumulator:?}, which overflows")]
    NarrowAccumulator {
        node: NodeId,
        element: DType,
        accumulator: DType,
    },

    #[error("node {node} projects iteration dim {dim}, which its map does not declare")]
    IterDimOutOfRange { node: NodeId, dim: u16 },

    #[error("program has no expressions")]
    Empty,

    #[error("symbol `?{symbol}` is not bound in the provided symbol table")]
    UnboundSymbol { symbol: u16 },

    #[error("node {node} disagrees with itself on iteration dim {dim}: {left} vs {right}")]
    ExtentMismatch {
        node: NodeId,
        dim: u16,
        left: u64,
        right: u64,
    },

    #[error("node {node} iteration dim {dim} has no operand that constrains it")]
    UnconstrainedDim { node: NodeId, dim: u16 },

    #[error("node {node} dim {dim} reaches an index outside the operand's extent")]
    IndexOutOfBounds { node: NodeId, dim: u16 },

    #[error(
        "node {node} reads operand {operand} through a pattern axis {dim} past the operand's rank"
    )]
    PatternAxisPastRank {
        node: NodeId,
        operand: NodeId,
        dim: u16,
    },

    #[error("node {node} cannot be bound to an executable op: {reason}")]
    NotLowerable { node: NodeId, reason: &'static str },

    #[error("node {node} lowered an activation dot with no registered kernel for (weight, activation) layouts {layouts:?}")]
    ActivationDotUnregistered {
        node: NodeId,
        // boxed: two inline layouts would grow every `TensorError` past the size clippy allows an `Err`
        layouts: alloc::boxed::Box<(BlockLayout, BlockLayout)>,
    },

    #[error("node {node} lowered a position tile for weight layout {layout:?}, which has no registered decoder")]
    PositionTileUnregistered {
        node: NodeId,
        // boxed for the same reason as `ActivationDotUnregistered`
        layout: alloc::boxed::Box<BlockLayout>,
    },

    #[error("bound f32 node {node} cannot read packed operand {operand}")]
    BoundF32PackedOperand { node: NodeId, operand: NodeId },

    #[error("bound f32 node {node} cannot evaluate gathered operand {operand}")]
    BoundF32GatherOperand { node: NodeId, operand: NodeId },

    #[error("output {0} does not name a node in the program")]
    UnknownOutput(NodeId),

    #[error(
        "the shapes cover {covered} nodes but the partition reads {needed}; infer the whole program"
    )]
    ShapesShort { needed: usize, covered: usize },

    #[error("node {node} reads a {found:?} slot where {expected:?} is required")]
    FormatMismatch {
        node: NodeId,
        expected: DType,
        found: DType,
    },

    #[error("node {node} has no slot to read")]
    SlotMissing { node: NodeId },

    #[error("input {input} element {index} is byte {byte}, which is neither 0 nor 1")]
    InvalidBoolByte {
        input: alloc::string::String,
        index: usize,
        byte: u8,
    },

    #[error("node {node} cannot store a value that {dtype:?} does not represent")]
    NotRepresentable { node: NodeId, dtype: DType },

    /// An integer row refused a word because the evaluator's compute word names integers
    /// exactly only below `limit`; past it a sum has already rounded to a neighbour.
    #[error(
        "node {node} cannot store a value past {limit} in {dtype:?}: the compute word holds integers exactly only below {limit}"
    )]
    PastExactLimit {
        node: NodeId,
        dtype: DType,
        limit: u64,
    },

    #[error("node {node} is {dtype:?}, a layout the scalar codec cannot narrow to: {cause}")]
    LayoutRefused {
        node: NodeId,
        dtype: DType,
        cause: NumericError,
    },

    #[error("expected {expected} input operands but got {found}")]
    InputCountMismatch { expected: usize, found: usize },

    /// [`cpu::evaluate_named_with_binder`](crate::cpu::evaluate_named_with_binder) binds `Op::Input`
    /// by name, so an input with no name (`Op::Input::name` is `None`) has
    /// nothing to bind by.
    #[error("node {0} is an input with no name; evaluate_named binds by name")]
    UnnamedInput(NodeId),

    /// A name [`cpu::evaluate_named_with_binder`](crate::cpu::evaluate_named_with_binder)'s program
    /// requires was not present in the caller-supplied `named` bindings.
    #[error("no binding supplied for input `{0}`")]
    UnboundInputName(alloc::string::String),

    #[error("tensor plan rejected: {0}")]
    InvalidPlan(alloc::string::String),

    #[error("node {node} input has {found} elements but its shape needs {expected}")]
    InputSizeMismatch {
        node: NodeId,
        expected: usize,
        found: usize,
    },

    /// [`cpu::QuantizedBlock::element_count`](crate::cpu::QuantizedBlock::element_count)
    /// found a packed buffer whose byte length is not a whole multiple of its
    /// own codec's block size — never a legitimate on-disk GGUF payload (a
    /// partial trailing block), only ever bytes that are corrupt, truncated,
    /// or bound to the wrong codec.
    #[error(
        "{codec} packed block is {bytes} bytes, not a whole multiple of its {block_bytes}-byte block"
    )]
    PackedBlockBytesNotAMultiple {
        codec: &'static str,
        bytes: usize,
        block_bytes: usize,
    },

    /// A strided expert stack (`QuantizedBlock::PackedStrided`) reached a
    /// consumer that reads a block as one contiguous run; only the gathered
    /// reduce honours the stride.
    #[error("strided expert stack `{consumer}` cannot be read as one contiguous packed block")]
    StridedBlockUnsupported { consumer: &'static str },

    #[error("map `{0}` is not `operand->iteration` notation")]
    MalformedMap(alloc::string::String),

    #[error("map `{notation}` projects `{letter}`, which the iteration space lacks")]
    UnknownIndexLetter {
        notation: alloc::string::String,
        letter: char,
    },

    // `UnknownNode` is raised by `spec::primitives::produced_dtype`, which every
    // forward builder shares, so it exists at the alloc tier; the three below carry
    // free-form text from the TOML graph spec, which is `config`-only.
    #[error("spec references node `{0}` before it is defined")]
    UnknownNode(alloc::string::String),

    #[cfg(feature = "config")]
    #[error("node `{node}` has {inputs} inputs but {maps} maps")]
    SpecArityMismatch {
        node: alloc::string::String,
        inputs: usize,
        maps: usize,
    },

    #[cfg(feature = "config")]
    #[error("extent `{0}` is not a number or a `?n` symbol")]
    MalformedExtent(alloc::string::String),

    #[cfg(feature = "config")]
    #[error("op {node} has no spec form: {reason}")]
    NoConfigFace { node: NodeId, reason: &'static str },

    #[error(
        "node {node} gathers indices from a node with dtype {dtype:?}, which is not an integer type"
    )]
    NonIntegerIndices { node: NodeId, dtype: DType },

    #[error(
        "norm count node {node} is {dtype:?}; a mean of squares divides its f64 sum by an f64 count (spec::count_constant)"
    )]
    NormCountNotFloat64 { node: NodeId, dtype: DType },

    #[error("node {node} gathered_dim {dim} is out of range for the operand's rank")]
    GatheredDimOutOfRange { node: NodeId, dim: u16 },

    #[error("node {node} gather fetched index {index}, which is out of range for extent {extent}")]
    GatherIndexOutOfRange {
        node: NodeId,
        index: i64,
        extent: u64,
    },

    #[error("node {node} gather index at buffer position {position} is not an exact integer")]
    GatherIndexNotIntegral { node: NodeId, position: u64 },

    /// Gather indices ride in f32 buffers (see [`crate::map::IndexMap::Computed`]
    /// and `cpu.rs`'s module docs for why), and f32's 24-bit mantissa cannot
    /// represent every integer above `2^24` (16,777,216) exactly — a gathered
    /// dim wider than that could silently address the wrong row. Lifting this
    /// ceiling means adding a separate integer-buffer path; until then, this
    /// is a loud rejection instead of a silent wrong answer.
    #[error(
        "node {node} gathers a dim with extent {extent}, past 2^24 (16777216), the largest \
         integer an f32 index can represent exactly"
    )]
    GatherExtentExceedsExactFloat { node: NodeId, extent: u64 },

    /// An integer index holds only the rows its own range does: a gathered axis wider than
    /// that would wrap or truncate a fetched index onto a different row, so it is refused
    /// rather than read.
    #[error(
        "node {node} gathers a dim with extent {extent}, past the largest row a {dtype:?} index holds"
    )]
    GatherExtentExceedsIndexRange {
        node: NodeId,
        extent: u64,
        dtype: DType,
    },

    /// A GPU backend carries every value in one device word, a float, so a fetched index is
    /// exact only up to that word's significand: a wider gathered axis would silently address
    /// a neighbouring row.
    #[error(
        "node {node} gathers a dim with extent {extent}, past what a device word holds exactly"
    )]
    GatherExtentExceedsDeviceWord { node: NodeId, extent: u64 },

    /// [`crate::cpu::ExpertSource`]'s own shape guard: an entry's
    /// `out_dim`/`in_dim` must agree with the program's own resolved
    /// `rows`/`k` for the gathered reduce it is bound to -- a mismatch means
    /// the entry was swapped in for the wrong expert or the wrong layer,
    /// never a silent wrong-shape read.
    #[error(
        "node {node} expert {expert} source entry shape {entry_out}x{entry_in} does not match \
         the program's declared expert shape {expected_out}x{expected_in}"
    )]
    ExpertSourceShapeMismatch {
        node: NodeId,
        expert: u32,
        entry_out: u32,
        entry_in: u32,
        expected_out: u32,
        expected_in: u32,
    },

    /// [`crate::cpu::expert_entries_from_stack`]'s own bind-time guard: a
    /// contiguous stack's packed byte length must divide evenly by
    /// `expert_count`, the same block-aligned-by-construction contract
    /// [`proxima_gguf::restack::plan_stack`] already establishes for the
    /// stack itself -- re-checked here rather than trusted blind, so a
    /// corrupt or mis-sized stack is a typed rejection, never a
    /// misaligned alias into the wrong expert's bytes.
    #[error("expert stack of {bytes} bytes does not evenly divide by expert_count {expert_count}")]
    ExpertStackNotAligned { expert_count: usize, bytes: usize },

    /// [`crate::cpu::expert_entries_from_stack`]'s own empty-payload guard:
    /// zero packed bytes divides evenly by any nonzero `expert_count` (`0 %
    /// n == 0`), so [`Self::ExpertStackNotAligned`]'s own check passes and
    /// `per_expert_bytes` resolves to `0` -- slicing an empty stack into
    /// `expert_count` zero-width chunks has no expert bytes to alias, so
    /// this is a typed rejection rather than a chunk width of `0` (which a
    /// bare `chunks_exact` call would panic on).
    #[error("expert stack for expert_count {expert_count} carries zero packed bytes")]
    EmptyExpertPayload { expert_count: usize },

    /// A chunk of a threaded nest never completed: the background pool
    /// caught and discarded a worker panic (see
    /// `prime::os::background::worker`'s `catch_unwind`) rather than
    /// resuming it, so this is the closest sound signal a caller gets — a
    /// scheduling failure, not a fault in the tensor program.
    #[error("nest chunk {chunk} of a threaded run did not complete: {reason}")]
    ThreadedChunkFailed {
        chunk: usize,
        reason: alloc::string::String,
    },

    /// The background thread pool backing a threaded nest could not be
    /// built (OS thread-spawn failure — resource exhaustion).
    #[error("nest thread pool unavailable: {0}")]
    ThreadedPoolUnavailable(alloc::string::String),

    /// The typed elementwise interpreter ([`crate::cpu::evaluate_typed_with_binder`])
    /// rejects a body/dtype combination it cannot execute correctly: a
    /// transcendental (`exp`/`ln`/`sqrt`/`tanh`/`reciprocal`) on an integer
    /// dtype, or [`ScalarOp::Negate`] on an unsigned dtype (no representable
    /// negative). Raised at the node that names the bad combination, not a
    /// blanket rejection of the whole program.
    #[error("node {node} applies {op:?} to dtype {dtype:?}, which does not support it")]
    UnsupportedScalarOp {
        node: NodeId,
        op: ScalarOp,
        dtype: DType,
    },

    /// A [`ScalarOp::BitCast`] between formats of unequal width: a reinterpretation reads the same
    /// bytes, so the operand's format and the node's own must be the same size.
    #[error(
        "node {node} bitcasts {from:?} ({from_bytes} bytes) to {target:?} ({target_bytes} bytes)"
    )]
    BitCastWidth {
        node: NodeId,
        from: DType,
        target: DType,
        from_bytes: usize,
        target_bytes: usize,
    },

    /// An integer [`ScalarOp::Divide`] hit a divisor of zero, or the one
    /// signed overflow case (`T::MIN / -1`) `checked_div` also refuses —
    /// unlike float division, neither has a representable result.
    #[error("node {node} integer division is undefined (division by zero, or T::MIN / -1)")]
    CheckedDivisionFailed { node: NodeId },

    /// The fused decode path's row byte length
    /// is not a whole multiple of `Q4_K`'s packed super-block size, or the
    /// activation length does not match the declared reduction width.
    #[error("quantized matmul shape mismatch: {reason}")]
    QuantizedShapeMismatch { reason: &'static str },

    /// [`crate::spec::gqa_forward_program`]'s routed-FFN branch needs
    /// `1 <= expert_used_count <= expert_count`: zero experts selected per
    /// token is a config that can never route, and selecting more experts
    /// than exist has no meaning.
    #[error(
        "moe routing needs 1 <= expert_used_count <= expert_count, got expert_count={expert_count} \
         expert_used_count={expert_used_count}"
    )]
    InvalidExpertConfig {
        expert_count: u32,
        expert_used_count: u32,
    },

    /// A [`crate::bind::BoundOpKind::BlockQuantize`] whose block layout the layout-driven encoder cannot
    /// produce, e.g. sub-blocks or a stored min.
    #[error("block quantize at node {node} cannot encode its layout: {cause}")]
    BlockQuantizeLayout {
        node: NodeId,
        cause: proxima_gguf::quant::QuantError,
    },

    /// A packed-weight product reads a `BlockQuantize` activation but the weight codec has no
    /// byte-code int8 dot, so the CPU refuses instead of dequantizing it.
    #[error(
        "node {node} reads a quantized activation against a {codec} weight, which has no int8 dot"
    )]
    ActivationQuantizedWeightCodec {
        node: NodeId,
        /// canonical format name, e.g. `q4_0`; the format itself is 676 bytes and would grow every `TensorError`
        codec: &'static str,
    },

    /// A node reads a `BlockQuantize` int8 activation through a path that cannot decode its bytes
    /// (gathered or expert-sourced weight, a dense f32 weight, a non-matching axis order, the
    /// arena or parallel interpreters), so it refuses rather than reading the bytes as f32.
    #[error("node {node} reads quantized activation {activation} through a path with no int8 dot")]
    QuantizedActivationUnserved { node: NodeId, activation: NodeId },

    /// [`crate::spec::stack_selected_routes`] casts its `routes` slice length
    /// to a `u32` `Op::Iota` extent; a caller that hands it more than
    /// `u32::MAX` selected routes has no valid axis to stack them onto.
    #[error("stack_selected_routes got {route_count} routes, which does not fit a u32 axis extent")]
    TooManySelectedRoutes { route_count: usize },

    /// [`crate::spec::stack_selected_routes`] was called with zero selected
    /// routes: there is nothing to stack onto the selected axis.
    #[error("stack_selected_routes got zero selected routes")]
    NoSelectedRoutes,

    /// [`crate::spec::append_moe_ffn`]'s
    /// per-round accumulators ended empty after combining every round's
    /// output: `expert_count`/`expert_used_count` already passed
    /// [`Self::InvalidExpertConfig`]'s check, so this reports an internal
    /// invariant violation, never a caller-supplied bad config.
    #[error(
        "moe combine produced no weighted output despite expert_count={expert_count} \
         expert_used_count={expert_used_count}"
    )]
    MoeAccumulatorEmpty {
        expert_count: u32,
        expert_used_count: u32,
    },

    #[error("expert payload arena is invalid: {reason}")]
    InvalidExpertPayloadArena { reason: &'static str },

    /// [`crate::align::AlignedBuffer::new`]'s requested element count does
    /// not fit a `usize` byte length, or the caller-supplied `page_size` is
    /// not a valid `Layout` alignment (not a power of two, or the rounded
    /// byte length overflows `isize::MAX`) — a caller-controlled allocation
    /// request, never a plain out-of-memory condition.
    #[error("aligned buffer allocation rejected: {reason}")]
    AlignedAllocationRejected { reason: &'static str },

    /// `crate::spec::causal_conv1d`'s window width: a zero-tap convolution
    /// has no weights to sum and no window to derive causality from.
    #[error("short convolution needs l_cache >= 1, got {l_cache}")]
    InvalidConvConfig { l_cache: u32 },

    /// `crate::spec::causal_conv1d`'s tap stride: a zero dilation collapses
    /// every tap onto the current position, so there is no window to derive.
    #[error("short convolution needs dilation >= 1, got {dilation}")]
    InvalidConvDilation { dilation: u32 },

    /// `crate::spec::causal_conv1d_with_history`'s channel axes: x's channels
    /// span one or two trailing axes, read through one affine expression that
    /// resolves the innermost axis by its declared length and the outer one by
    /// the operand's split.
    #[error("short convolution supports one or two channel axes, got {axes}")]
    InvalidConvChannelAxes { axes: usize },

    /// [`crate::spec::LayerKind::from_tensor_names`] found neither an
    /// attention marker (`blk.{layer}.attn_q.weight`) nor a short-convolution
    /// marker (`blk.{layer}.shortconv.conv.weight`) among the tensor names it
    /// was given for this block — GGUF carries no `layer_types` metadata key,
    /// so tensor presence is the only ground truth, and this is what an
    /// unrecognised or malformed checkpoint layout looks like.
    #[error("block {layer} has neither an attention nor a short-convolution tensor marker")]
    UndeterminedLayerKind { layer: u32 },

    /// [`crate::spec::scheduled_forward_program_with_experts`]'s `schedule`
    /// must name exactly one [`crate::spec::LayerSchedule`] per block.
    #[error("schedule has {found} entries but block_count is {expected}")]
    LayerScheduleCountMismatch { expected: u32, found: usize },

    /// [`crate::spec::build_forward`] rebuilds one root per layer by zipping
    /// the schedule against the cache roots its engine returned (one per
    /// layer that owns a KV cache); this fires only when the two counts
    /// disagree, which is an engine that pushed a different number of roots
    /// than the schedule declares cache-owning layers.
    #[error(
        "engine produced {produced} cache roots, schedule declares {expected} cache-owning layers"
    )]
    CacheRootsCountMismatch { produced: usize, expected: usize },

    /// [`crate::spec::recurrent_interval_forward_program`]'s own dense/SSM layer split
    /// (`(layer + 1) % full_attention_interval != 0`, llama.cpp's hybrid-model source's own
    /// `load_arch_hparams` default) divides by this value; zero has no
    /// meaningful modulus.
    #[error("full_attention_interval must be >= 1, got {full_attention_interval}")]
    InvalidFullAttentionInterval { full_attention_interval: u32 },

    /// [`crate::spec::append_attention_mixer`]'s `value_source ==
    /// ValueSource::SharedWithKey` reads this layer's OWN raw `K` projection
    /// as `V` -- a shape only meaningful when `key_source ==
    /// KeySource::Projected` actually built that local `K`. Gemma 4 E2B's
    /// cross-layer shared-KV shape (`key_source == KeySource::Shared`) has
    /// no local `K` to reuse this way; a schedule combining the two is
    /// malformed.
    #[error(
        "attention mixer combines ValueSource::SharedWithKey with a cross-layer KeySource::Shared -- no local K to reuse as V"
    )]
    SharedWithKeyRequiresProjectedKey,

    /// [`crate::spec::scheduled_forward_program_with_experts`]'s per-layer
    /// `key_source_kind`/`value_source_kind: SharedFromLayer(source)` names
    /// a source layer whose own `K`/`V` this pass has not yet computed --
    /// either the source index is `>=` the current layer (forward
    /// reference) or the named layer never ran as an owning attention layer
    /// (`LayerKind::ShortConv`, or itself another `SharedFromLayer`).
    #[error(
        "layer {layer} names shared-KV source layer {source_layer}, which has no own-KV to reuse"
    )]
    SharedKvSourceNotAvailable { layer: u32, source_layer: u32 },

    /// [`crate::spec::scheduled_single_range_cached_forward_program_with_experts`]'s merged-cache decode
    /// forward has no cross-layer `stored_kv` pass yet -- unlike
    /// [`crate::spec::scheduled_forward_program_with_experts`] (the prefill
    /// engine this crate's shared-KV worked-example targets), this cached
    /// forward scores against a MERGED multi-round cache per layer, so
    /// wiring `ValueSourceKind::SharedFromLayer` here needs the merged
    /// cache's own source-layer's merged K/V, not a same-pass NodeId --
    /// separate forward-graph work, not yet built.
    #[error(
        "layer {layer} names ValueSourceKind::SharedFromLayer({source_layer}), unsupported in the merged-cache decode forward"
    )]
    SharedKvUnsupportedInCachedForward { layer: u32, source_layer: u32 },

    /// A bind fusion pass returned fewer ops of a fused kind than it was given
    /// and did not absorb that kind: an earlier pass's fusion was lost.
    #[error("bind pass `{pass}` dropped a `{kind}` op an earlier pass fused")]
    FusionPassDroppedFusedOp {
        pass: &'static str,
        kind: &'static str,
    },

    /// [`proxima_numeric::admit`] rejected a rewrite: `granted` does not
    /// grant every permission `rewrite`'s
    /// [`proxima_numeric::NumericRewrite::required_permissions`] names.
    #[error("{rewrite:?} needs permissions {required:?}, granted {granted:?}")]
    NumericPolicyTooStrict {
        rewrite: NumericRewrite,
        required: NumericPolicy,
        granted: NumericPolicy,
    },

    /// Any other numeric failure, carried through unchanged so the tensor layer
    /// never invents a second spelling for a numeric error.
    #[error(transparent)]
    Numeric(NumericError),

    /// `crate::shape::fold_iteration_extents` re-derives a [`crate::op::Reduce`]'s
    /// iteration extents from its already-resolved operand shape and does not
    /// thread the symbol table needed to resolve a [`crate::map::AxisIndex::len`]
    /// override — see that function's own doc. A `len`-marked axis on a
    /// reduce's `in_map` is rejected here rather than silently read from the
    /// operand's on-disk width, which would be wrong whenever `len` differs
    /// from it (the exact prefix-read case `len` exists for).
    #[error(
        "node {node} reduce iteration dim {dim} declares a len override, which reduce folding does not consult"
    )]
    ReduceLenAxisUnsupported { node: NodeId, dim: u16 },

    /// [`crate::map::AxisIndex::len_target_axis`] found zero or more than
    /// one `coeff == 1` term on an axis that declares `len` -- a multi-term
    /// address (`i+j@2`, `2*i+3*p@2`) with no single "plain" contribution
    /// has no iteration axis `len` can unambiguously describe.
    #[error(
        "node {node} operand axis {dim} declares a len override but its address has no single term len can describe"
    )]
    AmbiguousLenAxis { node: NodeId, dim: u16 },

    /// A program builder was asked for an architecture feature its own
    /// signature cannot express -- `feature` names the caller-visible flag
    /// (e.g. `"qk_norm"`), never a silent lowering of the request to the
    /// nearest supported shape. Raised, not worked around, so a caller that
    /// ignores the return value gets a compile-visible `Result` to ignore
    /// rather than a structurally wrong program with no error at all.
    #[error("{builder} does not support {feature}")]
    UnsupportedInBuilder {
        builder: &'static str,
        feature: &'static str,
    },

    /// [`crate::spec::append_delta_net_mixer_with_taps`]'s own `s` (sequence)
    /// axis reduces away with `ScalarOp::Add` before the delta-net
    /// recurrence step -- correct only when `s == 1` (one position per
    /// evaluation; every decode step and every synthetic test so far). A
    /// caller whose leading `x` axis is a statically-known `s > 1` (a
    /// multi-token prefill batched into one evaluation) would otherwise SUM
    /// across positions silently rather than run the recurrence once per
    /// position -- raised here instead of producing a wrong program.
    #[error(
        "{op} sums its sequence axis (s = {s}) instead of stepping through it; only s == 1 is supported per evaluation"
    )]
    SingleTokenStepOnly { op: &'static str, s: u64 },

    /// A caller-provided buffer at the GDN recurrent prefill boundary did
    /// not match the exact tensor extent implied by the scan shape.
    #[error("gdn prefill buffer `{buffer}` has {found} elements but needs {expected}")]
    GdnPrefillBufferSizeMismatch {
        buffer: &'static str,
        expected: usize,
        found: usize,
    },

    /// A GDN recurrent prefill shape contained a zero dimension or its
    /// element-count multiplication overflowed `usize`.
    #[error("invalid gdn prefill scan shape: {reason}")]
    InvalidGdnPrefillShape { reason: &'static str },

    /// A backend that only computes the contiguous, `kv_heads == heads` GDN
    /// layout was handed a scan outside it; refused with the shape and strides
    /// rather than reading query/key at the wrong offsets.
    #[error(
        "gdn prefill scan unsupported by {backend}: positions={positions} key_dim={key_dim} value_dim={value_dim} heads={heads} kv_heads={kv_heads} query_key_head_stride={head_stride} query_key_dim_stride={dim_stride} (needs kv_heads == heads, head stride 1, dim stride {heads})"
    )]
    UnsupportedGdnPrefillLayout {
        backend: &'static str,
        positions: usize,
        key_dim: usize,
        value_dim: usize,
        heads: usize,
        kv_heads: usize,
        head_stride: usize,
        dim_stride: usize,
    },

    /// [`crate::spec::sliding_pattern_descriptor_from_gguf`] needed a metadata key or
    /// tensor directory entry the header does not carry (or carries with an
    /// unsupported wire type); `name` is the key or tensor name.
    #[error("gguf header has no usable entry named {name:?}")]
    MissingGgufEntry { name: alloc::string::String },

    /// A per-layer metadata array's length is not the declared `block_count`.
    #[error(
        "gguf metadata key {key:?} has {found} per-layer values, expected block_count {expected}"
    )]
    GgufPerLayerLengthMismatch {
        key: alloc::string::String,
        expected: usize,
        found: usize,
    },

    /// `<arch>.expert_gating_func` named a routing function this engine has no
    /// implementation for (llama.cpp's `llama_expert_gating_func_type` values
    /// `SOFTMAX_WEIGHT` = 3 and `SQRT_SOFTPLUS` = 4). Serving the family
    /// profile's default instead would route with different math than the
    /// checkpoint was trained with.
    #[error(
        "expert_gating_func {value} has no routing function in this engine (only softmax = 1 and sigmoid = 2 are implemented)"
    )]
    GgufUnsupportedExpertGating { value: u32 },

    /// The attention graph carries one head width for K and V, so a checkpoint
    /// whose `attention.value_length` differs from `attention.key_length` cannot
    /// be expressed. Refusing names both widths; silently attending at the key
    /// width would compute the wrong values.
    #[error(
        "{kind} attention.value_length {value_length} differs from attention.key_length {key_length}: this engine carries one head width for K and V"
    )]
    GgufUnequalValueWidth {
        kind: &'static str,
        key_length: u32,
        value_length: u32,
    },

    /// `token_embd.weight`'s element count does not divide by `embedding_length`,
    /// so no vocab size exists.
    #[error(
        "token_embd.weight has {elements} elements, which does not divide evenly by embedding_length {embedding}"
    )]
    GgufVocabShapeMismatch { elements: u64, embedding: u32 },
}

impl From<NumericError> for TensorError {
    fn from(error: NumericError) -> Self {
        match error {
            NumericError::PolicyTooStrict {
                rewrite,
                required,
                granted,
            } => Self::NumericPolicyTooStrict {
                rewrite,
                required,
                granted,
            },
            other => Self::Numeric(other),
        }
    }
}
