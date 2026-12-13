//! `NodeProto` -> [`proxima_tensor::Op`] lowering: the graph-composition
//! layer this crate's own module doc (see [`crate`]) says the parser never
//! performs. Every function here composes the closed op algebra
//! ([`Op::Input`]/[`Op::Elementwise`]/[`Op::Reduce`]/[`Op::Iota`]/
//! [`Op::Constant`], 17 [`ScalarOp`] bodies, [`IndexMap`] addressing) --
//! see `proxima-tensor/src/op.rs` and `proxima-tensor/src/map.rs` for that
//! vocabulary, and `proxima-tensor/src/spec.rs` (`matmul`/`softmax`/
//! `rmsnorm`) for the composition pattern this module follows. No new `Op`
//! form, `ScalarOp`, or `IndexMap` variant is added here -- an operator this
//! module cannot compose is a documented gap ([`LowerError`]), never a
//! reason to extend the target ISA.
//!
//! # Shape
//!
//! [`lower_graph`] is a pure function over an already-parsed [`GraphProto`]:
//! no IO, no partial progress, one call in, one [`Lowered`] program out --
//! it does not need to be a [`Pipe`](proxima_primitives::pipe::Pipe) of its
//! own, since `In -> Result<Out, Err>` is already exactly this function's
//! shape and a one-shot transform gains nothing from the trait's
//! composition machinery. It walks `graph.node` once, in the order ONNX's
//! own spec requires (every node's inputs are produced by an earlier node,
//! a graph input, or an initializer) -- the same backwards-reference
//! discipline [`Op`]'s own doc describes for the program it builds, so no
//! separate topological sort is needed.
//!
//! # Value environment
//!
//! `Value` tracks, per ONNX value name, the [`NodeId`] that produces it
//! and its shape (concrete `u64` extents -- symbolic/dynamic ONNX
//! dimensions are out of scope for this pass, see [`LowerError::UnsupportedShape`]).
//! Initializers become named [`Op::Input`] leaves up front (matching
//! `proxima-tensor`'s own convention -- see `spec.rs`'s `symbolic_leaf`/
//! `input_leaf` -- of binding weights by name via
//! `proxima_tensor::cpu::evaluate_named` (a `std`-gated evaluator this
//! crate's `alloc`-only dependency on `proxima-tensor` does not compile in,
//! so this doc names it in prose rather than an intra-doc link) rather than
//! folding literal tensor
//! data into the program); [`Op::Constant`] is reserved for the
//! rank-0 broadcast scalars this module's own compositions need (Relu's
//! `0`, Sigmoid's `1`, Gemm's `alpha`/`beta`), exactly the role its own doc
//! describes.

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_numeric::{
    DType, NumericFormat, SignEncoding, Specials, decode_blocks, float_layout_codec,
};
pub use proxima_tensor::Lowered;
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{
    AxisIndex, AxisTerm, Extent, IndexMap, IndexPattern, Keep, NodeId, Op, Reduce, ReduceInit,
    ScalarOp, ShapeTable, append, projection,
};
use thiserror::Error;

use crate::messages::{
    AttributeProto, DimensionValue, GraphProto, NodeProto, TensorProto, TypeValue, ValueInfoProto,
};
use crate::sized::ONNX_ELEMENT_NAMES;
use crate::types::DataType;

pub use map_input::{MapKeys, MapValues};
pub use string_tensor::{NamedStrings, StringTensor, decode_string_tensor};

mod affine_grid;
mod attention;
mod batch_norm;
mod bitcast;
mod bitwise;
mod causal_conv;
mod col2im;
mod compress;
mod conv_integer;
mod deform_conv;
mod det;
mod dft;
mod dft_blue;
mod dft_frame;
mod dft_generic;
mod dft_half;
mod dft_irfft;
mod dft_octal;
mod dft_pass;
mod dft_plan;
mod dft_radb;
mod dft_radbg;
mod dft_radf;
mod dft_radfg;
mod dft_radix;
mod dft_real;
mod dft_realblue;
mod dft_star;
mod dft_twiddle;
mod einsum;
mod extra;
mod flex_attention;
mod function;
mod generate;
mod gradient;
mod grid_sample;
mod image_decoder;
mod integer_fold;
mod linear_attention;
mod loss;
mod map_input;
mod matmul_integer;
mod mel_weight_matrix;
mod ml;
mod ml_cast_map;
mod ml_classifier;
mod ml_classifier_post;
mod ml_dict_vectorizer;
mod ml_imputer;
mod ml_linear;
mod ml_normalizer;
mod ml_scaler;
mod ml_svm;
mod ml_svm_classifier;
mod ml_svm_classifier_label;
mod ml_svm_coupling;
mod ml_svm_kernel;
mod ml_svm_platt;
mod ml_vectorizer;
mod ml_zip_map;
mod movement;
mod non_max_suppression;
mod non_zero;
mod optimizer;
mod pow;
mod qlinear_conv;
mod qlinear_matmul;
mod quantize;
mod recurrence;
mod requantize;
mod resize;
mod roi_align;
mod roi_pool;
mod rotary;
mod scatter;
mod seeded;
mod seeded_multinomial;
mod seeded_normal;
mod seeded_uniform;
mod sequence;
mod stft;
mod string_normalizer;
mod string_split;
mod string_tensor;
mod tensor_scatter;
mod tfidf;
mod topk;
mod tree_ensemble;
mod tree_ensemble_classifier;
mod tree_ensemble_legacy;
mod tree_ensemble_regressor;
mod tree_ensemble_unroll;
mod unique;
mod unpool;

/// Everything that can go wrong lowering a parsed ONNX graph into a
/// [`proxima_tensor::Op`] program. Distinct from
/// [`crate::error::OnnxError`], which is about malformed protobuf bytes --
/// every error here is raised against an already-*valid* parse that this
/// pass cannot, or does not yet, compose.
#[derive(Debug, Error)]
pub enum LowerError {
    /// `op_type` has no lowering in this module -- either a genuine
    /// RISC-sufficiency gap (the current op algebra cannot express it) or a
    /// deferred one (expressible, not yet implemented). See this crate's
    /// `lower` module doc for the running list.
    #[error("node {name:?}: op_type {op_type:?} has no lowering to proxima_tensor::Op")]
    UnsupportedOp { name: String, op_type: String },

    #[error("node {name:?} (op_type {op_type:?}) references unknown value {value:?}")]
    UnknownValue {
        name: String,
        op_type: String,
        value: String,
    },

    #[error("node {name:?} (op_type {op_type:?}) is missing required input at position {index}")]
    MissingInput {
        name: String,
        op_type: String,
        index: usize,
    },

    #[error("node {name:?} (op_type {op_type:?}) has an unsupported shape: {reason}")]
    UnsupportedShape {
        name: String,
        op_type: String,
        reason: String,
    },

    #[error(
        "initializer {name:?} declares data_type {data_type} with no float_data/raw_data payload this lowering can decode"
    )]
    UndecodableInitializer { name: String, data_type: i32 },

    #[error("onnx element type {data_type} has no numeric format in onnx-element-types.toml")]
    UnknownElementType { data_type: i32 },

    #[error("graph {name:?} has no nodes")]
    EmptyGraph { name: String },

    /// The RISC-sufficiency boundary this module's control-flow lowering
    /// hits and does not cross: a pure-dataflow `Vec<Op>` with
    /// backwards-only references (`op.rs:9-11`) has no runtime branch and
    /// no back-edge, so an iteration count (`Loop`'s trip count or its
    /// per-iteration `cond`) that is only known from *computed data* has no
    /// representation in this ISA. Distinct from [`Self::UnsupportedShape`]:
    /// that variant names a gap this pass could close by composing more of
    /// the existing algebra; this one names a gap the algebra itself cannot
    /// close without becoming a different kind of machine (a VM with jumps),
    /// which is out of scope for a dataflow program. See this module's own
    /// doc for the `If`/`Scan`/`Loop` classification this error is raised
    /// from.
    #[error(
        "node {name:?} (op_type {op_type:?}) needs control flow this dataflow ISA cannot express: {reason}"
    )]
    DataDependentControlFlow {
        name: String,
        op_type: String,
        reason: String,
    },
}

/// One ONNX value's lowering state: which [`NodeId`] produces it and its
/// concrete shape.
///
/// `view` is `None` for every physically produced value (an `Op` whose own
/// iteration space equals `shape`). [`lower_unsqueeze`] is the one producer
/// that sets it: `Unsqueeze` only inserts size-1 axes, so binding its output
/// to a *new* `Op::Elementwise` would leave that inserted axis with no
/// operand pinning its extent -- `shape::infer` requires every iteration
/// axis be covered by at least one operand, which a single-operand reshape
/// can never satisfy for a genuinely new axis. Instead `view` aliases
/// straight to the pre-Unsqueeze `node`, recording which of *its* real axes
/// (`Some`) or which are purely virtual padding (`None`) each logical axis
/// of `shape` is, so [`operand_pattern`] can build the consuming op's
/// `IndexPattern` directly against the real node -- exactly the
/// `projection(3, &[0, 2])`-shaped pattern `lower::matmul2d` already builds
/// by hand for this same broadcast shape.
#[derive(Debug, Clone)]
struct Value {
    node: NodeId,
    shape: Vec<u64>,
    view: Option<Vec<Option<u16>>>,
    /// Set by [`lower_flatten`] and [`reshape_merge_boundary`] when `shape`
    /// merges REAL, non-1 axes of `node` that `view` (a 1:1 real-axis
    /// correspondence, see [`Value`]'s own doc above) cannot express -- the
    /// plain `Flatten`-into-`Gemm` case a LeNet-style export produces
    /// (`[N, C, H, W] -> [N, C*H*W]`).
    /// `(real_shape, groups)`: `node`'s REAL physical shape, and one run
    /// length per logical axis of `shape` (`groups[axis]` consecutive real
    /// axes, in order, make up that logical axis; a run of 0 is a unit axis).
    /// [`lower_gemm`] and [`lower_matmul`] read this: rather than
    /// materializing a new physically-reshaped node (which the *read* side
    /// of this algebra has no primitive for -- `IndexMap::Computed` gathers
    /// one axis at a time, never merges several), it widens the matmul's own
    /// iteration space with one axis per real trailing (`K`) axis and
    /// addresses `node` directly at its real rank, exactly the way
    /// convolution's own `h*stride + r*dilation` already sums multiple
    /// [`AxisTerm`]s into one operand axis -- see [`gemm_operand_pattern`].
    flatten_source: Option<(Vec<u64>, Vec<usize>)>,
}

/// Decoded tensor payloads by name: the element form of a graph initializer
/// ([`decode_initializers`]) and of a pinned lower-time input
/// ([`lower_graph_pinned_with_values`]).
pub type NamedTensors = BTreeMap<String, Vec<ConstantLiteral>>;

/// The lower-time structure of a sequence or optional graph input for one
/// test data set: lengths, element shapes and presence are pinned, the
/// element data stay live inputs named `<input>[i]`.
#[derive(Debug, Clone, PartialEq)]
pub enum InputStructure {
    /// A tensor payload of this shape.
    Tensor(Vec<u64>),
    /// A sequence of tensors, one shape per element.
    Sequence(Vec<Vec<u64>>),
    /// An optional: `None` is absent, `Some` holds the payload structure.
    Optional(Option<Box<InputStructure>>),
    /// A string tensor: dims and elements, both lower-time.
    Strings(StringTensor),
    /// A map: its keys are lower-time, its values a live input named `<input>.values`.
    Map { keys: MapKeys, values: MapValues },
}

/// [`InputStructure`] by graph input name.
pub type NamedStructures = BTreeMap<String, InputStructure>;

/// Every lower-time-constant side table [`lower_node`] and its callees
/// thread through the whole pass, bundled into one struct purely to keep
/// each function's own argument count within `clippy::too_many_arguments`
/// -- four independently-evolving pieces of state (decoded initializer
/// data, `Constant`-node-folded scalars/arrays/shapes) that happen to
/// always travel together, never a new domain concept.
#[derive(Default)]
struct FoldState {
    /// Decoded `TensorProto` payloads for every graph initializer, keyed by
    /// name -- read-only after [`lower_graph_pinned`]'s own initializer
    /// loop populates it.
    initializer_data: BTreeMap<String, Vec<f32>>,
    /// A uniform `Constant` node's own scalar value (see [`lower_constant`]),
    /// the fast path [`constant_scalar_value`] checks first.
    constant_values: BTreeMap<String, f32>,
    /// The element type of every lower-time constant -- an initializer, a
    /// pinned graph input or a `Constant` node's output -- as
    /// [`onnx_dtype_to_op_dtype`] reads it from the tensor's own
    /// `data_type`. The decoded values above are all `f32`; this is where
    /// the type they had on the wire survives for an op that takes its
    /// output type from a constant input (`Range`'s `start`).
    constant_dtypes: BTreeMap<String, DType>,
    /// The ONNX element type id a graph input or initializer declares.
    /// [`FoldState::constant_dtypes`] cannot serve `CastLike`: it holds the
    /// folded [`DType`] (every float width alike) and only for constants,
    /// while `like` is a live graph input.
    element_types: BTreeMap<String, i32>,
    /// Every per-element `Constant`/`Shape`/`Gather`/`Unsqueeze`/`Concat`
    /// fold this pass can name without a live `Op` -- see [`lower_shape`]'s
    /// own doc for the chain this exists to carry.
    constant_arrays: BTreeMap<String, Vec<f32>>,
    /// A sequence value by name: its elements in order, each an ordinary
    /// [`Value`]. A sequence has no IR node of its own; its length is a
    /// lower-time fact.
    sequences: BTreeMap<String, Vec<Value>>,
    /// A string tensor by name: its dims and elements, lower-time only. It has
    /// no IR node and no element type in the numeric format table.
    strings: NamedStrings,
    /// A map input's lower-time keys by name; its values are the leaf (or fold string tensor)
    /// named `<name>.values`.
    maps: BTreeMap<String, MapKeys>,
    /// Names of optionals known to hold no value at lower time. A present
    /// optional is its payload bound under its own name.
    absent: BTreeSet<String>,
    /// The ORIGINAL (pre-flattening) shape behind a [`FoldState::constant_arrays`]
    /// entry -- only [`lower_constant`] populates it and only
    /// [`lower_slice`]'s constant-tensor fallback reads it (see that
    /// function's own doc for why a flat array alone is not enough there).
    constant_tensor_shapes: BTreeMap<String, Vec<u64>>,
    /// `(name, data)` pairs this pass materializes for [`Lowered::initializers`]
    /// -- every graph initializer up front, plus any constant-tensor leaf
    /// [`lower_slice`]'s own materializing fallback or the graph-output
    /// fallback below appends later.
    initializers: Vec<(String, Vec<f32>)>,
    /// The same entries as [`Lowered::initializer_bytes`], pushed beside every
    /// `initializers` push.
    initializer_bytes: Vec<(String, DType, Vec<u8>)>,
    /// The incremental shape stage over `program[..shaped]`: a `Gradient` node pushes only the
    /// ops appended since the last one and reads the shapes, so no gradient re-infers the whole
    /// program. The lowerer only appends to `program` between gradient nodes.
    shape_table: ShapeTable,
    /// How many leading ops of `program` `shape_table` has already judged.
    shaped: usize,
}

/// Lower a parsed ONNX [`GraphProto`] into a [`proxima_tensor::Op`] program.
///
/// Composes, never invents: every branch below builds an `Op::Elementwise`/
/// `Op::Reduce`/`Op::Constant` composition over what
/// `proxima-tensor/src/spec.rs` already establishes as this ISA's
/// vocabulary (`matmul` is `Reduce(+)` over `Elementwise(*)`; `softmax` is
/// two reduces and three elementwise ops -- this module's `lower_softmax`
/// is that same shape). See this module's own doc for the value-tracking
/// discipline and the crate doc for the coverage table.
pub fn lower_graph(graph: &GraphProto<'_>) -> Result<Lowered, LowerError> {
    lower_graph_pinned(graph, &BTreeMap::new())
}

/// [`lower_graph`], plus a lower-time binding for every symbolic
/// (`DimensionValue::Param`) graph-input dimension named in `pins` --
/// ONNX's own convention for a batch/sequence axis a model exports
/// unresolved (`"batch_size"`/`"sequence_length"` are BERT-family
/// exporters' usual names). `pins` keys are the dimension's `Param` name,
/// values the concrete extent this lowering should bind it to; a symbolic
/// dimension whose name is absent from `pins` still raises
/// [`LowerError::UnsupportedShape`] exactly as [`lower_graph`] does today.
/// This is the one place pinning happens -- `value_info_shape` reads
/// `pins` directly rather than the caller mutating the parsed
/// [`GraphProto`] beforehand (which would require an owned, mutable copy
/// of borrowed proto data the parser never produces).
pub fn lower_graph_pinned(
    graph: &GraphProto<'_>,
    pins: &BTreeMap<&str, u64>,
) -> Result<Lowered, LowerError> {
    let decoded = decode_initializers(graph)?;
    lower_graph_pinned_decoded(graph, pins, &decoded)
}

/// Every initializer of `graph` decoded to f32, by name: the per-weight work
/// [`lower_graph_pinned`] repeats on each call. A caller lowering one graph at
/// several pinned shapes decodes once here and passes the result to
/// [`lower_graph_pinned_decoded`] for each shape.
pub fn decode_initializers(
    graph: &GraphProto<'_>,
) -> Result<BTreeMap<String, Vec<f32>>, LowerError> {
    graph
        .initializer
        .iter()
        .map(|tensor| Ok((tensor.name.to_string(), decode_numeric_tensor(tensor)?)))
        .collect()
}

/// [`lower_graph_pinned`] over initializers [`decode_initializers`] already
/// decoded from the same `graph`.
pub fn lower_graph_pinned_decoded(
    graph: &GraphProto<'_>,
    pins: &BTreeMap<&str, u64>,
    decoded: &BTreeMap<String, Vec<f32>>,
) -> Result<Lowered, LowerError> {
    lower_graph_pinned_values_decoded(graph, pins, decoded, &BTreeMap::new())
}

/// [`lower_graph_pinned`], plus a value for every graph input the lowering
/// reads only at lower time ([`lower_time_inputs`]): ONNX node tests feed
/// `Reshape`'s shape, `Slice`'s bounds or a reduction's axes as runtime
/// inputs, so each is pinned by value the way a symbolic dimension is pinned
/// by extent. `values` maps an input name to its decoded tensor
/// ([`decode_initializers`]'s element form); a pinned input becomes fold data
/// exactly as a real initializer does, holds no leaf and is absent from
/// [`Lowered::graph_inputs`]. A lower-time input missing from `values` is an
/// error naming the input and the slot that reads it.
pub fn lower_graph_pinned_with_values(
    graph: &GraphProto<'_>,
    pins: &BTreeMap<&str, u64>,
    values: &NamedTensors,
) -> Result<Lowered, LowerError> {
    let decoded = decode_initializers(graph)?;
    lower_graph_pinned_values_decoded(graph, pins, &decoded, values)
}

/// [`lower_graph_pinned_with_values`] over initializers
/// [`decode_initializers`] already decoded from the same `graph`; the form
/// [`lower_graph_pinned_decoded`] delegates to with no pinned values.
pub fn lower_graph_pinned_values_decoded(
    graph: &GraphProto<'_>,
    pins: &BTreeMap<&str, u64>,
    decoded: &NamedTensors,
    pinned_values: &NamedTensors,
) -> Result<Lowered, LowerError> {
    let no_structures = NamedStructures::new();
    lower_graph_pinned_structured(graph, pins, decoded, (pinned_values, &no_structures))
}

/// [`lower_graph_pinned_values_decoded`] with the per-data-set structure of
/// every sequence or optional graph input. A sequence or optional input
/// missing from `structures` is an error naming the input.
pub fn lower_graph_pinned_structured(
    graph: &GraphProto<'_>,
    pins: &BTreeMap<&str, u64>,
    decoded: &NamedTensors,
    structured: (&NamedTensors, &NamedStructures),
) -> Result<Lowered, LowerError> {
    lower_graph_with_strings(graph, pins, decoded, structured).map(|(lowered, _)| lowered)
}

/// [`lower_graph_pinned_structured`], plus every string tensor the graph
/// computes, by name. A string tensor has no IR node, so a string graph output
/// is not in [`Lowered::graph_outputs`]; it is read from the returned
/// [`NamedStrings`].
pub fn lower_graph_with_strings(
    graph: &GraphProto<'_>,
    pins: &BTreeMap<&str, u64>,
    decoded: &NamedTensors,
    structured: (&NamedTensors, &NamedStructures),
) -> Result<(Lowered, NamedStrings), LowerError> {
    lower_graph_with_maps(graph, pins, decoded, structured)
        .map(|(lowered, strings, _)| (lowered, strings))
}

/// The lower-time keys of every map by name: a map graph input under its own name, and each map a
/// `ZipMap` sequence holds under `<output>[i]`, the same index its values carry in
/// [`Lowered::graph_outputs`].
pub type NamedMapKeys = BTreeMap<String, MapKeys>;

/// [`lower_graph_with_strings`], plus the keys of every map by name. A map has no IR node, so a
/// `ZipMap` output's values are the `<output>[i]` graph outputs and its keys are read from the
/// returned [`NamedMapKeys`], as a string output is read from [`NamedStrings`].
pub fn lower_graph_with_maps(
    graph: &GraphProto<'_>,
    pins: &BTreeMap<&str, u64>,
    decoded: &NamedTensors,
    (pinned_values, structures): (&NamedTensors, &NamedStructures),
) -> Result<(Lowered, NamedStrings, NamedMapKeys), LowerError> {
    let (mut program, mut values) = (Vec::new(), BTreeMap::new());
    let mut fold = FoldState::default();
    let inputs = (graph, pins, decoded, (pinned_values, structures));
    let graph_inputs = bind_leaves(inputs, &mut program, &mut values, &mut fold)?;
    let matmul_names = lower_nodes(graph, &mut program, &mut values, &mut fold)?;
    let (graph_outputs, graph_output_shapes) =
        bind_graph_outputs(graph, &mut program, &values, &mut fold)?;
    let lowered = Lowered {
        program,
        initializers: fold.initializers,
        initializer_bytes: fold.initializer_bytes,
        graph_inputs,
        graph_outputs,
        graph_output_shapes,
        matmul_names,
    };
    Ok((lowered, fold.strings, fold.maps))
}

/// The graph's pinned values, initializers and live inputs, in that order;
/// returns the live input names.
fn bind_leaves(
    (graph, pins, decoded, (pinned_values, structures)): (
        &GraphProto<'_>,
        &BTreeMap<&str, u64>,
        &NamedTensors,
        (&NamedTensors, &NamedStructures),
    ),
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
) -> Result<Vec<String>, LowerError> {
    record_element_types(graph, fold);
    let pinned_inputs = bind_pinned_inputs(graph, pinned_values, fold)?;
    bind_initializers(graph, decoded, program, values, fold)?;
    let inputs = (graph, pins, &pinned_inputs, structures);
    bind_graph_inputs(inputs, program, values, fold)
}

// the wire element type of every graph input and initializer, for ops that read a type from an operand
fn record_element_types(graph: &GraphProto<'_>, fold: &mut FoldState) {
    let declared = graph.input.iter().filter_map(|input| {
        let TypeValue::Tensor(tensor_type) = input.r#type.as_ref()?.value.as_ref()? else {
            return None;
        };
        Some((input.name, tensor_type.elem_type))
    });
    let initialized = graph
        .initializer
        .iter()
        .map(|tensor| (tensor.name, tensor.data_type));
    for (name, element_type) in declared.chain(initialized) {
        fold.element_types.insert(name.to_string(), element_type);
    }
}

/// Appends an `Op::Input` leaf named `name` and records it in `values`.
fn bind_input_leaf(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    name: &str,
    dtype: DType,
    shape: Vec<u64>,
) {
    let extents = shape.iter().map(|&extent| Extent::Static(extent as u32));
    let leaf = Op::Input {
        dtype,
        shape: extents.collect(),
        name: Some(name.to_string()),
    };
    let node = append(program, leaf);
    values.insert(name.to_string(), Value::leaf(node, shape));
}

impl Value {
    fn leaf(node: NodeId, shape: Vec<u64>) -> Self {
        let (view, flatten_source) = (None, None);
        Self {
            node,
            shape,
            view,
            flatten_source,
        }
    }
}

/// Records every initializer as fold data and, unless it is read only in a
/// constant slot, as a live leaf. A slot-only initializer needs no leaf: it
/// would sit dead in `program`, and a non-`Float32` dead leaf (real `Reshape`
/// shape tensors are `int64`) trips `cpu::reject_non_float32`'s whole-program
/// scan, which does not prune unreachable nodes.
fn bind_initializers(
    graph: &GraphProto<'_>,
    decoded: &NamedTensors,
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
) -> Result<(), LowerError> {
    let slot_only = slot_only_names(graph);
    for tensor in &graph.initializer {
        let live = !slot_only.contains(tensor.name);
        bind_initializer(tensor, decoded, live, program, values, fold)?;
    }
    Ok(())
}

fn bind_initializer(
    tensor: &TensorProto<'_>,
    decoded: &NamedTensors,
    live: bool,
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
) -> Result<(), LowerError> {
    let name = tensor.name.to_string();
    let data = decoded.get(tensor.name).cloned();
    let data = data.ok_or_else(|| undecodable(tensor))?;
    fold.initializer_data.insert(name.clone(), data.clone());
    let dtype = onnx_dtype_to_op_dtype(tensor.data_type);
    fold.constant_dtypes.insert(name.clone(), dtype);
    fold.constant_tensor_shapes
        .insert(name.clone(), tensor_shape(tensor));
    if live {
        bind_input_leaf(program, values, tensor.name, dtype, tensor_shape(tensor));
        let format = element_format(tensor.data_type)?;
        let payload_dtype = format.to_dtype().ok_or_else(|| undecodable(tensor))?;
        fold.initializer_bytes.push((
            name.clone(),
            payload_dtype,
            initializer_payload(tensor, &format),
        ));
        fold.initializers.push((name, data));
    }
    Ok(())
}

fn undecodable(tensor: &TensorProto<'_>) -> LowerError {
    LowerError::UndecodableInitializer {
        name: tensor.name.to_string(),
        data_type: tensor.data_type,
    }
}

/// A live leaf for every graph input that is neither an initializer nor
/// pinned by value; returns their names in graph order.
fn bind_graph_inputs(
    (graph, pins, pinned_inputs, structures): (
        &GraphProto<'_>,
        &BTreeMap<&str, u64>,
        &BTreeSet<&str>,
        &NamedStructures,
    ),
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
) -> Result<Vec<String>, LowerError> {
    let mut graph_inputs = Vec::new();
    for input in &graph.input {
        if values.contains_key(input.name) || pinned_inputs.contains(input.name) {
            continue;
        }
        if map_input::is_map_type(input) {
            let bound = (&mut *program, &mut *values);
            graph_inputs.extend(map_input::bind_map_input(
                graph, input, structures, bound, fold,
            )?);
            continue;
        }
        if string_tensor::is_string_type(input.r#type.as_ref()) {
            bind_string_graph_input(input, structures, fold)?;
            continue;
        }
        if is_structured_type(input) {
            let structure = pinned_structure(input, structures)?;
            let dtype = live_leaf_dtype(graph, input, structured_leaf_dtype(input)?)?;
            let leaves = bind_structured_input(input, structure, dtype, program, values, fold)?;
            graph_inputs.extend(leaves);
            continue;
        }
        bind_live_input(graph, pins, input, program, values)?;
        graph_inputs.push(input.name.to_string());
    }
    Ok(graph_inputs)
}

// a string input is always lower-time: its pinned strings become fold data, never a leaf
fn bind_string_graph_input(
    input: &ValueInfoProto<'_>,
    structures: &NamedStructures,
    fold: &mut FoldState,
) -> Result<(), LowerError> {
    match pinned_structure(input, structures)? {
        InputStructure::Strings(strings) => {
            string_tensor::bind_string_input(fold, input.name, strings);
            Ok(())
        }
        other => Err(LowerError::UnsupportedShape {
            name: input.name.to_string(),
            op_type: "graph_input".to_string(),
            reason: format!("string input pinned as {other:?}, not as strings"),
        }),
    }
}

fn is_structured_type(input: &ValueInfoProto<'_>) -> bool {
    let value = input
        .r#type
        .as_ref()
        .and_then(|declared| declared.value.as_ref());
    matches!(value, Some(TypeValue::Sequence(_) | TypeValue::Optional(_)))
}

fn pinned_structure<'a>(
    input: &ValueInfoProto<'_>,
    structures: &'a NamedStructures,
) -> Result<&'a InputStructure, LowerError> {
    structures
        .get(input.name)
        .ok_or_else(|| LowerError::UnsupportedShape {
            name: input.name.to_string(),
            op_type: "graph_input".to_string(),
            reason: "sequence, optional or map input has no pinned structure for this data set"
                .to_string(),
        })
}

/// The element type under a sequence or optional wrapper chain.
fn structured_leaf_dtype(input: &ValueInfoProto<'_>) -> Result<DType, LowerError> {
    let mut current = input.r#type.as_ref();
    while let Some(TypeValue::Sequence(inner) | TypeValue::Optional(inner)) =
        current.and_then(|declared| declared.value.as_ref())
    {
        current = Some(inner);
    }
    match current.and_then(|declared| declared.value.as_ref()) {
        Some(TypeValue::Tensor(tensor_type)) => Ok(onnx_dtype_to_op_dtype(tensor_type.elem_type)),
        _ => Err(LowerError::UnsupportedShape {
            name: input.name.to_string(),
            op_type: "graph_input".to_string(),
            reason: "sequence or optional elements must be tensors".to_string(),
        }),
    }
}

/// Binds one live leaf per tensor element, named `<input>[i]` for a
/// sequence and `<input>` for a tensor payload; returns the leaf names in
/// feed order. An absent optional is recorded in [`FoldState::absent`] and
/// binds nothing.
fn bind_structured_input(
    input: &ValueInfoProto<'_>,
    structure: &InputStructure,
    dtype: DType,
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
) -> Result<Vec<String>, LowerError> {
    Ok(match structure {
        InputStructure::Tensor(shape) => {
            bind_input_leaf(program, values, input.name, dtype, shape.clone());
            alloc::vec![input.name.to_string()]
        }
        InputStructure::Sequence(shapes) => {
            let names = (0..shapes.len())
                .map(|index| format!("{}[{index}]", input.name))
                .collect::<Vec<_>>();
            for (name, shape) in names.iter().zip(shapes) {
                bind_input_leaf(program, values, name, dtype, shape.clone());
            }
            let elements = names.iter().filter_map(|name| values.get(name).cloned());
            fold.sequences
                .insert(input.name.to_string(), elements.collect());
            names
        }
        InputStructure::Optional(None) => {
            fold.absent.insert(input.name.to_string());
            Vec::new()
        }
        InputStructure::Optional(Some(payload)) => {
            bind_structured_input(input, payload, dtype, program, values, fold)?
        }
        InputStructure::Strings(strings) => {
            string_tensor::bind_string_input(fold, input.name, strings);
            Vec::new()
        }
        InputStructure::Map { .. } => {
            return Err(LowerError::UnsupportedShape {
                name: input.name.to_string(),
                op_type: "graph_input".to_string(),
                reason: "a map pinned under a sequence or optional input".to_string(),
            });
        }
    })
}

/// Rebinds `to` to whatever sequence or absent-optional `from` names; true
/// when `from` was one. A tensor is not moved here: it needs its own node.
fn forward(fold: &mut FoldState, from: &str, to: &str) -> bool {
    if let Some(sequence) = fold.sequences.get(from).cloned() {
        fold.sequences.insert(to.to_string(), sequence);
        return true;
    }
    if let Some(strings) = fold.strings.get(from).cloned() {
        fold.strings.insert(to.to_string(), strings);
        return true;
    }
    if fold.absent.contains(from) {
        fold.absent.insert(to.to_string());
        return true;
    }
    false
}

// `graph_input_feeds_gather_indices` picks the dtype: `cpu::reject_non_float32`
// exempts an `Int32` node only as a `Computed.indices` reference, so an
// `attention_mask` declared `int64` but used as elementwise arithmetic stays f32.
fn bind_live_input(
    graph: &GraphProto<'_>,
    pins: &BTreeMap<&str, u64>,
    input: &ValueInfoProto<'_>,
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
) -> Result<(), LowerError> {
    let shape = value_info_shape(input, pins)?;
    let dtype = live_leaf_dtype(graph, input, value_info_dtype(input))?;
    bind_input_leaf(program, values, input.name, dtype, shape);
    Ok(())
}

/// The element type a live graph-input leaf is bound at: the declared type
/// when the input feeds `Gather` indices, else the pipeline width, with the
/// graph output retagging to the declared type. One rule for tensor inputs
/// and for the elements of a sequence input.
fn live_leaf_dtype(
    graph: &GraphProto<'_>,
    input: &ValueInfoProto<'_>,
    declared: DType,
) -> Result<DType, LowerError> {
    if graph_input_feeds_gather_indices(graph, input.name) {
        return Ok(declared);
    }
    if graph_input_feeds_exact_row(graph, input.name) {
        return Ok(declared_output_dtype(input)?.unwrap_or(declared));
    }
    Ok(DType::FLOAT32)
}

/// Whether `name` is an operand of a node whose body runs only in an exact element row
/// ([`ScalarOp::runs_only_in_exact_row`], read through [`bitwise::exact_row_body`]): its leaf is
/// bound at the declared element, so the evaluator is fed the exact bits and the body computes in
/// that element's own row.
fn graph_input_feeds_exact_row(graph: &GraphProto<'_>, name: &str) -> bool {
    graph
        .node
        .iter()
        .any(|node| bitwise::feeds_exact_row(node) && node.input.contains(&name))
}

/// Lowers every node in order; returns the `MatMul` outputs by node id.
fn lower_nodes(
    graph: &GraphProto<'_>,
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
) -> Result<Vec<(NodeId, String)>, LowerError> {
    let mut matmul_names = Vec::new();
    for (position, node) in graph.node.iter().enumerate() {
        let is_graph_output = node
            .output
            .first()
            .is_some_and(|name| graph.output.iter().any(|output| output.name == *name));
        if node.op_type == "Range" && !is_graph_output && integer_fold::fold_range(fold, node) {
            continue;
        }
        lower_in_scope(program, values, fold, &graph.node[..position], node)?;
        if node.op_type == "MatMul"
            && let Some(output_name) = node.output.first()
            && let Some(value) = values.get(*output_name)
        {
            matmul_names.push((value.node, (*output_name).to_string()));
        }
    }
    Ok(matmul_names)
}

type GraphOutputs = Vec<(String, NodeId)>;
type GraphOutputShapes = Vec<(String, Vec<u64>)>;

/// The node and logical shape of every declared graph output. An output that is
/// itself a lower-time constant (a `Shape`/`Gather`/`Concat` fold chain) has no
/// live `Op`, so one is materialized as a named leaf.
fn bind_graph_outputs(
    graph: &GraphProto<'_>,
    program: &mut Vec<Op>,
    values: &BTreeMap<String, Value>,
    fold: &mut FoldState,
) -> Result<(GraphOutputs, GraphOutputShapes), LowerError> {
    let (mut graph_outputs, mut graph_output_shapes) = (Vec::new(), Vec::new());
    for output in &graph.output {
        if fold.strings.contains_key(output.name) {
            continue;
        }
        if let Some(elements) = structured_output_elements(output, fold) {
            for (index, element) in elements.iter().enumerate() {
                let name = format!("{}[{index}]", output.name);
                graph_outputs.push((name.clone(), retag_graph_output(program, output, element)?));
                graph_output_shapes.push((name, element.shape.clone()));
            }
            continue;
        }
        let (node, shape) = bind_graph_output(graph, output, program, values, fold)?;
        graph_outputs.push((output.name.to_string(), node));
        graph_output_shapes.push((output.name.to_string(), shape));
    }
    Ok((graph_outputs, graph_output_shapes))
}

/// The elements a sequence output expands to, one `<output>[i]` entry each;
/// an absent optional expands to none. `None` for an ordinary tensor output.
fn structured_output_elements(output: &ValueInfoProto<'_>, fold: &FoldState) -> Option<Vec<Value>> {
    if fold.absent.contains(output.name) {
        return Some(Vec::new());
    }
    fold.sequences.get(output.name).cloned()
}

fn bind_graph_output(
    graph: &GraphProto<'_>,
    output: &ValueInfoProto<'_>,
    program: &mut Vec<Op>,
    values: &BTreeMap<String, Value>,
    fold: &mut FoldState,
) -> Result<(NodeId, Vec<u64>), LowerError> {
    match lookup_by_name(values, output.name, "graph_output", graph.name) {
        Ok(value) => Ok((
            retag_graph_output(program, output, value)?,
            value.shape.clone(),
        )),
        Err(_) => {
            let (leaf, shape) = materialize_output(graph, output.name, program, fold)?;
            let folded = Value {
                node: leaf,
                shape: shape.clone(),
                view: None,
                flatten_source: None,
            };
            Ok((retag_graph_output(program, output, &folded)?, shape))
        }
    }
}

/// The element type a graph output declares, through [`element_format`]: `None` when the output
/// carries no tensor type, an [`LowerError::UnknownElementType`] when its id maps to no dtype.
fn declared_output_dtype(output: &ValueInfoProto<'_>) -> Result<Option<DType>, LowerError> {
    let mut current = output.r#type.as_ref();
    while let Some(TypeValue::Sequence(inner) | TypeValue::Optional(inner)) =
        current.and_then(|type_proto| type_proto.value.as_ref())
    {
        current = Some(inner);
    }
    let Some(TypeValue::Tensor(tensor_type)) =
        current.and_then(|type_proto| type_proto.value.as_ref())
    else {
        return Ok(None);
    };
    element_dtype(tensor_type.elem_type).map(Some)
}

/// The ONNX wire element type id of a `Dropout` `mask` output.
const MASK_ELEMENT_TYPE: i32 = 9;

/// The [`DType`] an ONNX element type id maps to, through [`element_format`].
fn element_dtype(data_type: i32) -> Result<DType, LowerError> {
    element_format(data_type)?
        .to_dtype()
        .ok_or(LowerError::UnknownElementType { data_type })
}

/// The node a graph output binds to: the value's own node when it already carries the declared
/// element type, else an `Identity` elementwise at that type, the conversion node a `Cast`
/// lowers to ([`retag_input`]).
fn retag_graph_output(
    program: &mut Vec<Op>,
    output: &ValueInfoProto<'_>,
    value: &Value,
) -> Result<NodeId, LowerError> {
    let Some(declared) = declared_output_dtype(output)? else {
        return Ok(value.node);
    };
    if program[value.node.0 as usize].dtype() == declared {
        return Ok(value.node);
    }
    let reader = NodeProto {
        name: output.name,
        op_type: "graph_output",
        ..NodeProto::default()
    };
    let read = physical_read(&reader, &[value])?;
    let pattern = IndexMap::Affine(read.patterns[0].clone());
    Ok(build_elementwise_dtype(
        program,
        declared,
        ScalarOp::Identity,
        alloc::vec![(value.node, pattern)],
    ))
}

/// A named leaf plus `initializers` entry for a graph output that only
/// exists as folded constant data, with that data's shape.
fn materialize_output(
    graph: &GraphProto<'_>,
    name: &str,
    program: &mut Vec<Op>,
    fold: &mut FoldState,
) -> Result<(NodeId, Vec<u64>), LowerError> {
    let (shape, flat) = folded_output(graph, name, fold)?;
    let node = bind_folded_leaf(program, fold, name, &shape, flat);
    Ok((node, shape))
}

fn folded_output(
    graph: &GraphProto<'_>,
    name: &str,
    fold: &FoldState,
) -> Result<(Vec<u64>, Vec<ConstantLiteral>), LowerError> {
    let flat = resolve_constant_array(
        name,
        &fold.initializer_data,
        &fold.constant_values,
        &fold.constant_arrays,
    );
    let flat = flat.ok_or_else(|| unknown_output(graph, name))?;
    let shape = fold.constant_tensor_shapes.get(name).cloned();
    let shape = shape.unwrap_or_else(|| alloc::vec![flat.len() as u64]);
    Ok((shape, flat))
}

fn unknown_output(graph: &GraphProto<'_>, name: &str) -> LowerError {
    LowerError::UnknownValue {
        name: graph.name.to_string(),
        op_type: "graph_output".to_string(),
        value: name.to_string(),
    }
}

/// [`lower_graph_pinned`], plus one capability it does not have on its own:
/// a caller evaluating the same graph repeatedly at only a handful of
/// distinct pinned shapes (a bucketed-sequence-length inference workload,
/// e.g. BGE-small's own real corpus, `pins["sequence_length"]` taking only
/// 3 distinct values across the whole workload) pays [`lower_graph_pinned`]'s
/// own per-initializer decode-then-clone cost (the dominant cost measured
/// directly against the real BGE-small-en-v1.5 graph this session:
/// `~26-30ms/call`, roughly 1.5x `evaluate_named`'s own per-call cost,
/// because every call re-decodes AND re-clones every weight tensor's raw
/// bytes into a fresh `Vec<f32>` — see `lower_node`'s initializer loop,
/// `fold.initializer_data.insert(name, data.clone())` immediately followed
/// by `fold.initializers.push((name, data))`) exactly ONCE per distinct
/// shape instead of once per call, keyed by a caller-supplied `cache_key`
/// (BGE's own case: the pinned `sequence_length` itself — no new key type
/// needed since the caller already knows which pin varies).
///
/// Returns `(&Lowered, hit)`, `hit` true when `cache_key` was already
/// present — the caller's own engagement proof that repeated calls at the
/// same shape are actually served from cache rather than silently
/// re-lowering every time.
pub fn lower_graph_pinned_cached<'cache>(
    cache: &'cache mut BTreeMap<u64, Lowered>,
    graph: &GraphProto<'_>,
    pins: &BTreeMap<&str, u64>,
    cache_key: u64,
) -> Result<(&'cache Lowered, bool), LowerError> {
    match cache.entry(cache_key) {
        alloc::collections::btree_map::Entry::Occupied(occupied) => Ok((occupied.into_mut(), true)),
        alloc::collections::btree_map::Entry::Vacant(vacant) => {
            let lowered = lower_graph_pinned(graph, pins)?;
            Ok((vacant.insert(lowered), false))
        }
    }
}

/// The one table of lower-time constant slots: `(op_type, input indices)`
/// each lowering reads from the fold state ([`FoldState`]) instead of as a
/// live tensor. [`takes_constant_operand`], [`slot_only_names`] (so the dead
/// leaf is dropped), [`lower_time_inputs`] (so a graph input in a slot is
/// pinned by value) and `reads_as_tensor` all read this table; an op ticket
/// that adds a lower-time read adds its row here and nowhere else. Ops with
/// no lowering yet (Tile, Pad, Split, TopK) are listed so their operands pin
/// the day their lowering lands.
///
/// [`FOLDED_SLOTS`] is the same table for slots that are lower-time only when
/// the operand is a single-element initializer ([`takes_constant_operand`]
/// decides); every reader above reads both through that one function.
const CONSTANT_SLOTS: &[(&str, &[usize])] = &[
    ("SequenceInsert", &[2]),
    ("SequenceAt", &[1]),
    ("SequenceErase", &[1]),
    ("SplitToSequence", &[1]),
    ("Reshape", &[1]),
    ("Squeeze", &[1]),
    ("Unsqueeze", &[1]),
    ("Expand", &[1]),
    ("Slice", &[1, 2, 3, 4]),
    ("ReduceSum", &[1]),
    ("ReduceMax", &[1]),
    ("ReduceMin", &[1]),
    ("ReduceProd", &[1]),
    ("ReduceMean", &[1]),
    ("ReduceL1", &[1]),
    ("ReduceL2", &[1]),
    ("ReduceLogSum", &[1]),
    ("ReduceLogSumExp", &[1]),
    ("ReduceSumSquare", &[1]),
    ("Tile", &[1]),
    ("Pad", &[1, 2, 3]),
    ("Resize", &[1, 2, 3]),
    ("Upsample", &[1]),
    ("CenterCropPad", &[1]),
    ("Split", &[1]),
    ("TopK", &[1]),
    ("Compress", &[1]),
    ("Col2Im", &[1, 2]),
    ("MaxUnpool", &[2]),
    ("Dropout", &[1, 2]),
    ("Bernoulli", &[0]),
    ("CumSum", &[1]),
    ("ConstantOfShape", &[0]),
    ("Range", &[0, 1, 2]),
    ("Loop", &[0, 1]),
    ("Unique", &[0]),
    ("NonMaxSuppression", &[0, 1, 2, 3, 4]),
    ("NonZero", &[0]),
    ("ImageDecoder", &[0]),
    ("MelWeightMatrix", &[0, 1, 2, 3, 4]),
    ("Trilu", &[1]),
    ("OneHot", &[1, 2]),
    ("CumProd", &[1]),
    ("HannWindow", &[0]),
    ("HammingWindow", &[0]),
    ("BlackmanWindow", &[0]),
    ("AffineGrid", &[1]),
    ("DFT", &[1, 2]),
    ("STFT", &[1, 3]),
    ("LSTM", &[4]),
];

const FOLDED_SLOTS: &[(&str, &[usize])] = &[("Pow", &[1])];

fn in_slots(table: &[(&str, &[usize])], node: &NodeProto<'_>, index: usize) -> bool {
    table
        .iter()
        .any(|&(op_type, slots)| op_type == node.op_type && slots.contains(&index))
}

/// Whether `node` reads its input at `index` only as a lower-time constant:
/// a [`CONSTANT_SLOTS`] slot, or a [`FOLDED_SLOTS`] slot whose operand
/// `is_scalar_constant` says folds.
fn takes_constant_operand(
    node: &NodeProto<'_>,
    index: usize,
    is_scalar_constant: &impl Fn(&str) -> bool,
) -> bool {
    in_slots(CONSTANT_SLOTS, node, index)
        || selects_structure(node, index)
        || (in_slots(FOLDED_SLOTS, node, index)
            && node
                .input
                .get(index)
                .is_some_and(|name| is_scalar_constant(name)))
}

/// Whether `node` is an `If` whose condition picks between sequences or
/// optionals: those are lower-time structure with no dataflow join, so the
/// condition is a lower-time constant. A tensor-only `If` keeps its `Select`.
fn selects_structure(node: &NodeProto<'_>, index: usize) -> bool {
    let branch_structured = |name: &str| {
        find_attr(node, name)
            .and_then(|attribute| attribute.g.as_ref())
            .is_some_and(|branch| branch.output.iter().any(is_structured_type))
    };
    node.op_type == "If"
        && index == 0
        && (branch_structured("then_branch") || branch_structured("else_branch"))
}

fn scalar_initializer(graph: &GraphProto<'_>, name: &str) -> bool {
    graph
        .initializer
        .iter()
        .any(|tensor| tensor.name == name && tensor.dims.iter().product::<i64>() == 1)
}

/// Every `(input name, reading node, input index)` that sits in a constant
/// slot of [`CONSTANT_SLOTS`] or a folding slot of [`FOLDED_SLOTS`].
fn slot_reads<'graph, 'proto>(
    graph: &'graph GraphProto<'proto>,
) -> impl Iterator<Item = (&'proto str, &'graph NodeProto<'proto>, usize)> {
    graph.node.iter().flat_map(move |node| {
        node.input
            .iter()
            .enumerate()
            .filter(move |&(index, name)| {
                !name.is_empty()
                    && takes_constant_operand(node, index, &|name| scalar_initializer(graph, name))
            })
            .map(move |(index, &name)| (name, node, index))
    })
}

/// Names read in a constant slot and nowhere else (not as data by any node,
/// not a graph output): their live `Op::Input` leaf would sit dead in the
/// program. A read through a node that folds at lower time
/// ([`folds_constants`]) counts as a constant read when every output of that
/// node is itself slot-only: the `Sub`/`Div`/`Concat` chain a function body
/// computes `Pad`'s pads with.
fn slot_only_names<'proto>(
    graph: &GraphProto<'proto>,
) -> alloc::collections::BTreeSet<&'proto str> {
    let folding = || {
        graph
            .node
            .iter()
            .filter(|node| folds_constants(node.op_type))
    };
    let chain = folding().flat_map(|node| node.input.iter().chain(&node.output));
    let direct: alloc::collections::BTreeSet<&'proto str> =
        slot_reads(graph).map(|(name, _, _)| name).collect();
    let mut names: alloc::collections::BTreeSet<&'proto str> =
        direct.iter().copied().chain(chain.copied()).collect();
    names.remove("");
    loop {
        let before = names.len();
        let escapes = |name: &str| escapes_constant_reads(graph, &names, &direct, name);
        let kept: alloc::collections::BTreeSet<&'proto str> = names
            .iter()
            .copied()
            .filter(|&name| !escapes(name))
            .collect();
        names = kept;
        if names.len() == before {
            return names;
        }
    }
}

/// Whether `name` is a graph output or is read as live data: by a node that is
/// neither a constant slot read of it nor a folding node whose output is itself
/// slot-only or read in a constant slot (`direct`).
fn escapes_constant_reads(
    graph: &GraphProto<'_>,
    names: &alloc::collections::BTreeSet<&str>,
    direct: &alloc::collections::BTreeSet<&str>,
    name: &str,
) -> bool {
    let folded_through = |node: &NodeProto<'_>| {
        folds_constants(node.op_type)
            && node
                .output
                .iter()
                .any(|output| names.contains(output) || direct.contains(output))
    };
    let reads_live = graph.node.iter().any(|node| {
        let reads = node
            .input
            .iter()
            .enumerate()
            .filter(|&(_, &input)| input == name);
        let live = reads.clone().any(|(index, _)| {
            !takes_constant_operand(node, index, &|name| scalar_initializer(graph, name))
        });
        live && !folded_through(node)
    });
    reads_live || graph.output.iter().any(|output| output.name == name)
}

/// Ops whose lowering folds at lower time when every operand is a lower-time
/// constant: [`integer_fold`]'s elementwise ops and `Concat`.
fn folds_constants(op_type: &str) -> bool {
    op_type == "Concat" || integer_fold::folds(op_type)
}

/// Graph inputs the lowering consumes only through constant slots
/// (`CONSTANT_SLOTS`) and that are not initializers: ONNX node tests feed a
/// `Reshape` shape, a `Slice` bound or a reduction's axes this way. Each must
/// be pinned by value ([`lower_graph_pinned_with_values`]); an input also
/// read as data is not listed and stays a live input.
pub fn lower_time_inputs<'proto>(
    graph: &GraphProto<'proto>,
) -> alloc::collections::BTreeSet<&'proto str> {
    let slot_only = slot_only_names(graph);
    let feeders = constant_slot_feeders(graph);
    graph
        .input
        .iter()
        .map(|input| input.name)
        .filter(|name| slot_only.contains(name) || feeders.contains(name))
        .filter(|name| !graph.initializer.iter().any(|tensor| tensor.name == *name))
        .collect()
}

fn nested_nodes<'graph, 'proto>(
    graph: &'graph GraphProto<'proto>,
) -> Vec<&'graph NodeProto<'proto>> {
    graph
        .node
        .iter()
        .flat_map(|node| {
            let branches = node
                .attribute
                .iter()
                .filter_map(|attribute| attribute.g.as_ref())
                .flat_map(nested_nodes);
            core::iter::once(node).chain(branches)
        })
        .collect()
}

/// Ops whose output values are computed from their input values at lower
/// time, so an input that reaches a constant slot through them is read by
/// value even when other nodes also read it as data.
fn carries_values(op_type: &str) -> bool {
    folds_constants(op_type)
        || matches!(
            op_type,
            "Split" | "Gather" | "Unsqueeze" | "Squeeze" | "Slice"
        )
}

/// Names whose values reach a [`CONSTANT_SLOTS`] read through
/// [`carries_values`] ops, `If` branches (an `If` output carries its branch
/// outputs' values) and nested subgraph nodes. A graph input here must be
/// pinned by value: [`lower_time_inputs`].
fn constant_slot_feeders<'proto>(
    graph: &GraphProto<'proto>,
) -> alloc::collections::BTreeSet<&'proto str> {
    let nodes = nested_nodes(graph);
    let seeds: alloc::collections::BTreeSet<&'proto str> = nodes
        .iter()
        .flat_map(|node| {
            node.input
                .iter()
                .enumerate()
                .filter_map(move |(index, &name)| {
                    let slot = takes_constant_operand(node, index, &|scalar| {
                        scalar_initializer(graph, scalar)
                    });
                    (slot && !name.is_empty()).then_some(name)
                })
        })
        .collect();
    let mut reached = seeds.clone();
    loop {
        let before = reached.len();
        for node in &nodes {
            extend_feeders(&mut reached, node);
        }
        if reached.len() == before {
            // a direct slot read keeps slot_only_names' rule: also read as data stays live
            return reached.difference(&seeds).copied().collect();
        }
    }
}

fn extend_feeders<'proto>(
    reached: &mut alloc::collections::BTreeSet<&'proto str>,
    node: &NodeProto<'proto>,
) {
    if node.op_type == "If" {
        for (index, output) in node.output.iter().enumerate() {
            if reached.contains(output) {
                let branches = node
                    .attribute
                    .iter()
                    .filter_map(|attribute| attribute.g.as_ref());
                reached.extend(
                    branches.filter_map(|branch| branch.output.get(index).map(|info| info.name)),
                );
            }
        }
    } else if carries_values(node.op_type)
        && node.output.iter().any(|output| reached.contains(output))
    {
        reached.extend(node.input.iter().copied().filter(|name| !name.is_empty()));
    }
}

// names the first node that reads the lower-time input `name` and the slot it reads it in
fn unpinned_input(graph: &GraphProto<'_>, name: &str) -> LowerError {
    let read = graph.node.iter().find_map(|node| {
        let index = node.input.iter().position(|&input| input == name)?;
        Some((node, index))
    });
    let (node_name, op_type, index) = read.map_or(("", "", 0), |(node, index)| {
        (node.name, node.op_type, index)
    });
    LowerError::UnsupportedShape {
        name: node_name.to_string(),
        op_type: op_type.to_string(),
        reason: format!(
            "graph input {name:?} feeds lower-time slot {index} of {op_type}; its value must be pinned (lower_graph_pinned_with_values)"
        ),
    }
}

/// Records the supplied value of every [`lower_time_inputs`] name as fold
/// data, exactly where a real initializer's decoded data goes. A name with no
/// supplied value is an error naming the input and the slot that reads it.
fn bind_pinned_inputs<'proto>(
    graph: &GraphProto<'proto>,
    supplied: &NamedTensors,
    fold: &mut FoldState,
) -> Result<alloc::collections::BTreeSet<&'proto str>, LowerError> {
    let pinned = lower_time_inputs(graph);
    for name in pinned.iter().copied() {
        let data = supplied
            .get(name)
            .ok_or_else(|| unpinned_input(graph, name))?;
        fold.initializer_data.insert(name.to_string(), data.clone());
        if let Some(input) = graph.input.iter().find(|input| input.name == name) {
            fold.constant_dtypes
                .insert(name.to_string(), value_info_dtype(input));
            if let Ok(shape) = value_info_shape(input, &BTreeMap::new()) {
                fold.constant_tensor_shapes.insert(name.to_string(), shape);
            }
        }
    }
    Ok(pinned)
}

/// Every op type the dispatching match below lowers, in match order; the
/// census reads this to name what cannot lower, and
/// `census::tests` fails if it drifts from the match arms.
pub const SUPPORTED_OPS: &[&str] = &[
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Relu",
    "Sigmoid",
    "Tanh",
    "Exp",
    "Log",
    "Sqrt",
    "Neg",
    "Reciprocal",
    "Identity",
    "Erf",
    "Max",
    "Min",
    "Greater",
    "Equal",
    "MatMul",
    "Gemm",
    "Softmax",
    "LogSoftmax",
    "Transpose",
    "Gather",
    "Unsqueeze",
    "Constant",
    "Where",
    "If",
    "Scan",
    "Loop",
    "ReduceSum",
    "ReduceMax",
    "ReduceMin",
    "ReduceProd",
    "ReduceMean",
    "Reshape",
    "Flatten",
    "Concat",
    "Conv",
    "ConvTranspose",
    "MaxPool",
    "MaxUnpool",
    "AveragePool",
    "BatchNormalization",
    "Cast",
    "CastLike",
    "DequantizeLinear",
    "QuantizeLinear",
    "DynamicQuantizeLinear",
    "Shape",
    "Pow",
    "Slice",
    "Dropout",
    "Bernoulli",
    "RandomUniformLike",
    "RandomUniform",
    "RandomNormalLike",
    "RandomNormal",
    "Multinomial",
    "LayerNormalization",
    "Gelu",
    "Squeeze",
    "Expand",
    "Abs",
    "Celu",
    "Elu",
    "HardSigmoid",
    "HardSwish",
    "LeakyRelu",
    "Mish",
    "Swish",
    "SwiGLU",
    "Selu",
    "Softplus",
    "Softsign",
    "Mod",
    "BitShift",
    "BitwiseNot",
    "BitwiseAnd",
    "BitwiseOr",
    "BitwiseXor",
    "BitCast",
    "Round",
    "Ceil",
    "Floor",
    "Sin",
    "Cos",
    "Tan",
    "Asin",
    "Acos",
    "Atan",
    "Sinh",
    "Cosh",
    "Asinh",
    "Acosh",
    "Atanh",
    "Attention",
    "RotaryEmbedding",
    "CausalConvWithState",
    "LinearAttention",
    "ConvInteger",
    "MatMulInteger",
    "QLinearMatMul",
    "QLinearConv",
    "RNN",
    "GRU",
    "LSTM",
    "FlexAttention",
    "TopK",
    "Compress",
    "Col2Im",
    "TfIdfVectorizer",
    "TensorScatter",
    "GridSample",
    "DeformConv",
    "RoiAlign",
    "MaxRoiPool",
    "ThresholdedRelu",
    "Shrink",
    "PRelu",
    "Clip",
    "ReduceL1",
    "ReduceL2",
    "ReduceSumSquare",
    "ReduceLogSum",
    "ReduceLogSumExp",
    "Sum",
    "Mean",
    "Hardmax",
    "ArgMax",
    "ArgMin",
    "GlobalAveragePool",
    "GlobalMaxPool",
    "GlobalLpPool",
    "LpPool",
    "LRN",
    "InstanceNormalization",
    "MeanVarianceNormalization",
    "LpNormalization",
    "GroupNormalization",
    "RMSNormalization",
    "Less",
    "LessOrEqual",
    "GreaterOrEqual",
    "And",
    "Or",
    "Xor",
    "Not",
    "IsNaN",
    "IsInf",
    "Sign",
    "Split",
    "Tile",
    "GatherElements",
    "ScatterElements",
    "Scatter",
    "ScatterND",
    "Pad",
    "Resize",
    "Upsample",
    "DepthToSpace",
    "SpaceToDepth",
    "ReverseSequence",
    "GatherND",
    "CenterCropPad",
    "CumSum",
    "ConstantOfShape",
    "Range",
    "Unique",
    "NonMaxSuppression",
    "Binarizer",
    "ArrayFeatureExtractor",
    "LinearRegressor",
    "LinearClassifier",
    "Normalizer",
    "Scaler",
    "Imputer",
    "FeatureVectorizer",
    "DictVectorizer",
    "CastMap",
    "ZipMap",
    "TreeEnsemble",
    "TreeEnsembleRegressor",
    "TreeEnsembleClassifier",
    "SVMRegressor",
    "SVMClassifier",
    "NonZero",
    "ImageDecoder",
    "StringConcat",
    "StringSplit",
    "StringNormalizer",
    "RegexFullMatch",
    "LabelEncoder",
    "CategoryMapper",
    "OneHotEncoder",
    "MelWeightMatrix",
    "Trilu",
    "EyeLike",
    "Size",
    "OneHot",
    "NegativeLogLikelihoodLoss",
    "SoftmaxCrossEntropyLoss",
    "Adagrad",
    "Momentum",
    "Adam",
    "CumProd",
    "HannWindow",
    "HammingWindow",
    "BlackmanWindow",
    "Einsum",
    "AffineGrid",
    "Det",
    "SequenceConstruct",
    "SequenceInsert",
    "SequenceLength",
    "SequenceAt",
    "SequenceErase",
    "SequenceMap",
    "ConcatFromSequence",
    "OptionalHasElement",
    "OptionalGetElement",
    "Optional",
    "SequenceEmpty",
    "SplitToSequence",
    "DFT",
    "STFT",
    "Gradient",
];

/// The movement ops that stay lower-time constants when their input exists
/// only in the fold state; every other op falls through to [`lower_node`].
fn fold_over_folded_input(
    values: &BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<bool, LowerError> {
    if node.op_type == "Split" {
        return movement::fold_split(values, fold, node);
    }
    if node.op_type == "Squeeze" {
        return extra::fold_squeeze(values, fold, node);
    }
    Ok(false)
}

fn lower_node(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    if node.op_type == "Identity"
        && let (Some(from), Some(to)) = (node.input.first(), node.output.first())
        && forward(fold, from, to)
    {
        return Ok(());
    }
    if string_tensor::fold_over_strings(program, values, fold, node)? {
        return Ok(());
    }
    if integer_fold::fold_integer_elementwise(fold, node)? {
        return Ok(());
    }
    if fold_castlike(program, values, fold, node)? {
        return Ok(());
    }
    if fold_over_folded_input(values, fold, node)? {
        return Ok(());
    }
    materialize_folded_operands(program, values, fold, node)?;
    match node.op_type {
        "Add" => lower_binary(program, values, node, ScalarOp::Add),
        "Sub" => lower_binary(program, values, node, ScalarOp::Subtract),
        "Mul" => lower_binary(program, values, node, ScalarOp::Multiply),
        "Div" => extra::lower_div(program, values, fold, node),
        "Relu" => lower_relu(program, values, node),
        "Sigmoid" => lower_sigmoid(program, values, node),
        "Tanh" => lower_unary(program, values, node, ScalarOp::Tanh),
        "Exp" => lower_unary(program, values, node, ScalarOp::Exponential),
        "Log" => lower_unary(program, values, node, ScalarOp::Logarithm),
        "Sqrt" => lower_unary(program, values, node, ScalarOp::SquareRoot),
        "Neg" => lower_unary(program, values, node, ScalarOp::Negate),
        "Reciprocal" => lower_unary(program, values, node, ScalarOp::Reciprocal),
        "Identity" => lower_unary(program, values, node, ScalarOp::Identity),
        "Erf" => lower_unary(program, values, node, ScalarOp::Erf),
        "Max" => extra::lower_variadic(program, values, node, ScalarOp::Maximum),
        "Min" => extra::lower_variadic(program, values, node, ScalarOp::Minimum),
        "Greater" => lower_binary(program, values, node, ScalarOp::Greater),
        "Equal" => lower_binary(program, values, node, ScalarOp::Equal),
        "MatMul" => lower_matmul(program, values, node),
        "Gemm" => lower_gemm(program, values, node),
        "Softmax" => lower_softmax(program, values, node),
        "LogSoftmax" => lower_logsoftmax(program, values, node),
        "Transpose" => lower_transpose(program, values, node),
        "Gather" => lower_gather(program, values, fold, node),
        "Unsqueeze" => lower_unsqueeze(program, values, fold, node),
        "Constant" => lower_constant(program, values, fold, node),
        "Where" => lower_where(program, values, node),
        "If" => lower_if(program, values, fold, node),
        "Scan" => lower_scan(program, values, fold, node),
        "Loop" => lower_loop(program, values, fold, node),
        "ReduceSum" => extra::lower_reduce_sum(program, values, fold, node),
        "ReduceMax" => extra::lower_reduce_max(program, values, fold, node),
        "ReduceMin" => extra::lower_reduce_min(program, values, fold, node),
        "ReduceProd" => extra::lower_reduce_prod(program, values, fold, node),
        "ReduceMean" => extra::lower_reduce_mean(program, values, fold, node),
        "Reshape" => lower_reshape(program, values, fold, node),
        "Flatten" => lower_flatten(program, values, node),
        "Concat" => lower_concat(program, values, fold, node),
        "Conv" => lower_conv(program, values, node),
        "ConvTranspose" => lower_convtranspose(program, values, node),
        "MaxPool" => lower_maxpool(program, values, node),
        "MaxUnpool" => unpool::lower_max_unpool(program, values, fold, node),
        "AveragePool" => lower_averagepool(program, values, node),
        "BatchNormalization" => lower_batchnorm(program, values, fold, node),
        "Cast" => lower_cast(program, values, node),
        "CastLike" => lower_castlike(program, values, fold, node),
        "DequantizeLinear" => quantize::lower_dequantize(program, values, fold, node),
        "QuantizeLinear" => quantize::lower_quantize(program, values, fold, node),
        "DynamicQuantizeLinear" => quantize::lower_dynamic_quantize(program, values, fold, node),
        "Shape" => lower_shape(values, fold, node),
        "Pow" => lower_pow(program, values, fold, node),
        "Slice" => lower_slice(program, values, fold, node),
        "Dropout" => lower_dropout(program, values, fold, node),
        "Bernoulli" => seeded::lower_bernoulli(program, values, fold, node),
        "RandomUniformLike" => {
            seeded_uniform::lower_random_uniform_like(program, values, fold, node)
        }
        "RandomUniform" => seeded_uniform::lower_random_uniform(program, values, fold, node),
        "RandomNormalLike" => seeded_normal::lower_random_normal_like(program, values, fold, node),
        "RandomNormal" => seeded_normal::lower_random_normal(program, values, fold, node),
        "Multinomial" => seeded_multinomial::lower_multinomial(program, values, fold, node),
        "LayerNormalization" => extra::lower_layer_normalization(program, values, node),
        "Gelu" => extra::lower_gelu(program, values, node),
        "Squeeze" => extra::lower_squeeze(program, values, fold, node),
        "Expand" => extra::lower_expand(program, values, fold, node),
        "Abs" => extra::lower_abs(program, values, node),
        "Celu" => extra::lower_celu(program, values, node),
        "Elu" => extra::lower_elu(program, values, node),
        "HardSigmoid" => extra::lower_hard_sigmoid(program, values, node),
        "HardSwish" => extra::lower_hard_swish(program, values, node),
        "LeakyRelu" => extra::lower_leaky_relu(program, values, node),
        "Mish" => extra::lower_mish(program, values, node),
        "Swish" => extra::lower_swish(program, values, node),
        "SwiGLU" => extra::lower_swiglu(program, values, node),
        "Selu" => extra::lower_selu(program, values, node),
        "Softplus" => extra::lower_softplus(program, values, node),
        "Softsign" => extra::lower_softsign(program, values, node),
        "Mod" => extra::lower_mod(program, values, fold, node),
        "BitShift" => bitwise::lower_exact_row(program, values, fold, node),
        "BitwiseNot" => bitwise::lower_exact_row(program, values, fold, node),
        "BitwiseAnd" => bitwise::lower_exact_row(program, values, fold, node),
        "BitwiseOr" => bitwise::lower_exact_row(program, values, fold, node),
        "BitwiseXor" => bitwise::lower_exact_row(program, values, fold, node),
        "BitCast" => bitwise::lower_exact_row(program, values, fold, node),
        "Round" => extra::lower_round(program, values, node),
        "Ceil" => extra::lower_ceil(program, values, node),
        "Floor" => extra::lower_floor(program, values, node),
        "Sin" => extra::lower_sin(program, values, node),
        "Cos" => extra::lower_cos(program, values, node),
        "Tan" => extra::lower_tan(program, values, node),
        "Asin" => extra::lower_asin(program, values, node),
        "Acos" => extra::lower_acos(program, values, node),
        "Atan" => extra::lower_atan(program, values, node),
        "Sinh" => extra::lower_sinh(program, values, node),
        "Cosh" => extra::lower_cosh(program, values, node),
        "Asinh" => extra::lower_asinh(program, values, node),
        "Acosh" => extra::lower_acosh(program, values, node),
        "Atanh" => extra::lower_atanh(program, values, node),
        "Attention" => attention::lower_attention(program, values, fold, node),
        "RotaryEmbedding" => rotary::lower_rotary_embedding(program, values, fold, node),
        "CausalConvWithState" => {
            causal_conv::lower_causal_conv_with_state(program, values, fold, node)
        }
        "LinearAttention" => linear_attention::lower_linear_attention(program, values, fold, node),
        "ConvInteger" => conv_integer::lower_conv_integer(program, values, fold, node),
        "MatMulInteger" => matmul_integer::lower_matmul_integer(program, values, fold, node),
        "QLinearMatMul" => qlinear_matmul::lower_qlinear_matmul(program, values, fold, node),
        "QLinearConv" => qlinear_conv::lower_qlinear_conv(program, values, fold, node),
        "RNN" => recurrence::lower_rnn(program, values, fold, node),
        "GRU" => recurrence::lower_gru(program, values, fold, node),
        "LSTM" => recurrence::lower_lstm(program, values, fold, node),
        "FlexAttention" => flex_attention::lower_flex_attention(program, values, fold, node),
        "TopK" => topk::lower_topk(program, values, fold, node),
        "Compress" => compress::lower_compress(program, values, fold, node),
        "Col2Im" => col2im::lower_col2im(program, values, fold, node),
        "TfIdfVectorizer" => tfidf::lower_tfidf(program, values, fold, node),
        "TensorScatter" => tensor_scatter::lower_tensor_scatter(program, values, fold, node),
        "GridSample" => grid_sample::lower_grid_sample(program, values, node),
        "DeformConv" => deform_conv::lower_deform_conv(program, values, fold, node),
        "RoiAlign" => roi_align::lower_roi_align(program, values, fold, node),
        "MaxRoiPool" => roi_pool::lower_max_roi_pool(program, values, fold, node),
        "ThresholdedRelu" => extra::lower_thresholded_relu(program, values, node),
        "Shrink" => extra::lower_shrink(program, values, node),
        "PRelu" => extra::lower_prelu(program, values, node),
        "Clip" => extra::lower_clip(program, values, node),
        "ReduceL1" => extra::lower_reduce_l1(program, values, fold, node),
        "ReduceL2" => extra::lower_reduce_l2(program, values, fold, node),
        "ReduceSumSquare" => extra::lower_reduce_sum_square(program, values, fold, node),
        "ReduceLogSum" => extra::lower_reduce_log_sum(program, values, fold, node),
        "ReduceLogSumExp" => extra::lower_reduce_log_sum_exp(program, values, fold, node),
        "Sum" => extra::lower_variadic(program, values, node, ScalarOp::Add),
        "Mean" => extra::lower_mean(program, values, node),
        "Hardmax" => extra::lower_hardmax(program, values, node),
        "ArgMax" => extra::lower_argmax(program, values, node),
        "ArgMin" => extra::lower_argmin(program, values, node),
        "GlobalAveragePool" => extra::lower_global_average_pool(program, values, node),
        "GlobalMaxPool" => extra::lower_global_max_pool(program, values, node),
        "GlobalLpPool" => extra::lower_global_lp_pool(program, values, node),
        "LpPool" => extra::lower_lp_pool(program, values, node),
        "LRN" => extra::lower_lrn(program, values, node),
        "InstanceNormalization" => extra::lower_instance_normalization(program, values, node),
        "MeanVarianceNormalization" => {
            extra::lower_mean_variance_normalization(program, values, node)
        }
        "LpNormalization" => extra::lower_lp_normalization(program, values, node),
        "GroupNormalization" => extra::lower_group_normalization(program, values, node),
        "RMSNormalization" => extra::lower_rms_normalization(program, values, node),
        "Less" => extra::lower_less(program, values, node),
        "LessOrEqual" => extra::lower_less_or_equal(program, values, node),
        "GreaterOrEqual" => extra::lower_greater_or_equal(program, values, node),
        "And" => lower_binary(program, values, node, ScalarOp::Multiply),
        "Or" => lower_binary(program, values, node, ScalarOp::Maximum),
        "Xor" => extra::lower_xor(program, values, node),
        "Not" => extra::lower_not(program, values, node),
        "IsNaN" => extra::lower_isnan(program, values, node),
        "IsInf" => extra::lower_isinf(program, values, node),
        "Sign" => extra::lower_sign(program, values, node),
        "Split" => movement::lower_split(program, values, fold, node),
        "Tile" => movement::lower_tile(program, values, fold, node),
        "GatherElements" => movement::lower_gather_elements(program, values, node),
        "ScatterElements" => scatter::lower_scatter_elements(program, values, node),
        "Scatter" => scatter::lower_scatter_elements(program, values, node),
        "ScatterND" => scatter::lower_scatter_nd(program, values, node),
        "Pad" => movement::lower_pad(program, values, fold, node),
        "Resize" => resize::lower_resize(program, values, fold, node),
        "Upsample" => resize::lower_upsample(program, values, fold, node),
        "DepthToSpace" => movement::lower_depthtospace(program, values, fold, node),
        "SpaceToDepth" => movement::lower_spacetodepth(program, values, fold, node),
        "ReverseSequence" => movement::lower_reversesequence(program, values, node),
        "GatherND" => movement::lower_gathernd(program, values, node),
        "CenterCropPad" => movement::lower_centercroppad(program, values, fold, node),
        "CumSum" => generate::lower_cumulative(
            program,
            values,
            fold,
            node,
            (ScalarOp::Add, ReduceInit::Zero),
        ),
        "ConstantOfShape" => generate::lower_constant_of_shape(program, values, fold, node),
        "Range" => generate::lower_range(program, values, fold, node),
        "Unique" => unique::lower_unique(program, values, fold, node),
        "NonMaxSuppression" => {
            non_max_suppression::lower_non_max_suppression(program, values, fold, node)
        }
        "Binarizer" => ml::lower_binarizer(program, values, fold, node),
        "ArrayFeatureExtractor" => ml::lower_feature_extractor(program, values, fold, node),
        "LinearRegressor" => ml_linear::lower_linear_regressor(program, values, fold, node),
        "LinearClassifier" => ml_classifier::lower_linear_classifier(program, values, fold, node),
        "Normalizer" => ml_normalizer::lower_normalizer(program, values, fold, node),
        "Scaler" => ml_scaler::lower_scaler(program, values, fold, node),
        "Imputer" => ml_imputer::lower_imputer(program, values, fold, node),
        "FeatureVectorizer" => ml_vectorizer::lower_feature_vectorizer(program, values, fold, node),
        "DictVectorizer" => ml_dict_vectorizer::lower_dict_vectorizer(program, values, fold, node),
        "CastMap" => ml_cast_map::lower_cast_map(program, values, fold, node),
        "ZipMap" => ml_zip_map::lower_zip_map(program, values, fold, node),
        "TreeEnsemble" => tree_ensemble::lower_tree_ensemble(program, values, fold, node),
        "TreeEnsembleRegressor" => {
            tree_ensemble_regressor::lower_tree_ensemble_regressor(program, values, fold, node)
        }
        "TreeEnsembleClassifier" => {
            tree_ensemble_classifier::lower_tree_ensemble_classifier(program, values, fold, node)
        }
        "SVMRegressor" => ml_svm::lower_svm_regressor(program, values, fold, node),
        "SVMClassifier" => ml_svm_classifier::lower_svm_classifier(program, values, fold, node),
        "NonZero" => non_zero::lower_non_zero(program, values, fold, node),
        "ImageDecoder" => image_decoder::lower_image_decoder(program, values, fold, node),
        "StringConcat" => string_tensor::refuse_unfolded(node),
        "StringSplit" => string_tensor::refuse_unfolded(node),
        "StringNormalizer" => string_tensor::refuse_unfolded(node),
        "RegexFullMatch" => string_tensor::refuse_unfolded(node),
        "LabelEncoder" => string_tensor::refuse_over_numeric(node),
        "CategoryMapper" => {
            string_tensor::lower_category_mapper_numeric(program, values, fold, node)
        }
        "OneHotEncoder" => {
            string_tensor::lower_one_hot_encoder_numeric(program, values, fold, node)
        }
        "MelWeightMatrix" => {
            mel_weight_matrix::lower_mel_weight_matrix(program, values, fold, node)
        }
        "Trilu" => generate::lower_trilu(program, values, fold, node),
        "EyeLike" => generate::lower_eye_like(program, values, fold, node),
        "Size" => generate::lower_size(values, fold, node),
        "OneHot" => generate::lower_one_hot(program, values, fold, node),
        "NegativeLogLikelihoodLoss" => loss::lower_nllloss(program, values, node),
        "SoftmaxCrossEntropyLoss" => loss::lower_sce(program, values, node),
        "Adagrad" => optimizer::lower_adagrad(program, values, node),
        "Momentum" => optimizer::lower_momentum(program, values, node),
        "Adam" => optimizer::lower_adam(program, values, node),
        "CumProd" => generate::lower_cumulative(
            program,
            values,
            fold,
            node,
            (ScalarOp::Multiply, ReduceInit::One),
        ),
        "HannWindow" => extra::lower_hann_window(program, values, fold, node),
        "HammingWindow" => extra::lower_hamming_window(program, values, fold, node),
        "BlackmanWindow" => extra::lower_blackman_window(program, values, fold, node),
        "Einsum" => einsum::lower_einsum(program, values, node),
        "AffineGrid" => affine_grid::lower_affine_grid(program, values, fold, node),
        "Det" => det::lower_det(program, values, node),
        "SequenceConstruct" => sequence::lower_construct(values, fold, node),
        "SequenceInsert" => sequence::lower_insert(values, fold, node),
        "SequenceLength" => sequence::lower_length(fold, node),
        "SequenceAt" => sequence::lower_at(values, fold, node),
        "SequenceErase" => sequence::lower_erase(fold, node),
        "SequenceMap" => sequence::lower_map(program, values, fold, node),
        "ConcatFromSequence" => sequence::lower_concat_from(program, values, fold, node),
        "OptionalHasElement" => sequence::lower_has_element(values, fold, node),
        "OptionalGetElement" => sequence::lower_get_element(values, fold, node),
        "Optional" => sequence::lower_optional(values, fold, node),
        "SequenceEmpty" => sequence::lower_empty(fold, node),
        "SplitToSequence" => sequence::lower_split_to_sequence(program, values, fold, node),
        "DFT" => dft::lower_dft(program, values, fold, node),
        "STFT" => stft::lower_stft(program, values, fold, node),
        "Gradient" => gradient::refuse_unscoped(node),
        other => Err(LowerError::UnsupportedOp {
            name: node.name.to_string(),
            op_type: other.to_string(),
        }),
    }
}

/// Binds every input of `node` that only exists in the fold state (a `Shape`
/// output, a `Constant` array, a shape-only initializer) and that the op
/// reads as a live tensor, so [`lookup`] finds it in `values`. Every arm of
/// [`lower_node`] resolves its inputs through [`lookup`], so this one pass
/// serves all of them; an input no fold entry names is left for [`lookup`]
/// to report as [`LowerError::UnknownValue`].
fn materialize_folded_operands(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    for (index, name) in node.input.iter().enumerate() {
        if name.is_empty()
            || values.contains_key(*name)
            || !reads_as_tensor(values, fold, node, index)
        {
            continue;
        }
        if let Some(data) = folded_array(fold, name) {
            materialize_folded(program, values, fold, node, name, data)?;
        }
    }
    Ok(())
}

fn folded_array(fold: &FoldState, name: &str) -> Option<Vec<ConstantLiteral>> {
    resolve_constant_array(
        name,
        &fold.initializer_data,
        &fold.constant_values,
        &fold.constant_arrays,
    )
}

/// Whether `node`'s input `index` is consumed as a live tensor. The other
/// slots are lower-time operands the arm reads from the fold state
/// (`Reshape` target shape, `Slice` bounds, reduce axes) or a folded
/// `data` the arm folds itself (`Gather`, `Concat`, `Unsqueeze`, `Slice`),
/// so binding a node for them would leave a dead leaf in the program.
fn reads_as_tensor(
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
    index: usize,
) -> bool {
    let data_folded = node
        .input
        .first()
        .is_some_and(|first| !values.contains_key(*first));
    let scalar = |name: &str| {
        fold.initializer_data
            .get(name)
            .is_some_and(|data| data.len() == 1)
    };
    if takes_constant_operand(node, index, &scalar) {
        return false;
    }
    match node.op_type {
        "Slice" | "Unsqueeze" | "If" => false,
        "Loop" => index >= 2,
        "Size" => !data_folded,
        "Gather" => index <= 1 && (!data_folded || gather_indices_live(values, fold, node)),
        "Concat" => !data_folded,
        _ => true,
    }
}

/// Indices are live when they are bound and no fold entry holds their
/// values; folded indices keep the lower-time gather (see [`gather_folded`]).
fn gather_indices_live(
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> bool {
    node.input.get(1).is_some_and(|indices| {
        values.contains_key(*indices) && folded_array(fold, indices).is_none()
    })
}

/// One shared binding for a folded value: the named leaf plus initializer
/// pair [`bind_folded_leaf`] builds, because `Op::Constant` carries one
/// literal, not per-element data. The fold-state entry stays, so the
/// lower-time readers still see it; later consumers find `values` bound and
/// reuse the node.
fn materialize_folded(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    name: &str,
    data: Vec<ConstantLiteral>,
) -> Result<(), LowerError> {
    let shape = folded_shape(fold, node, name, data.len())?;
    let id = bind_folded_leaf(program, fold, name, &shape, data);
    let value = Value {
        node: id,
        shape,
        view: None,
        flatten_source: None,
    };
    values.insert(name.to_string(), value);
    Ok(())
}

/// The declared dims of a folded value, else rank 1 of its length (a `Shape`
/// output). An empty array or a length that disagrees with the dims has no
/// tensor form and is an error naming the value.
fn folded_shape(
    fold: &FoldState,
    node: &NodeProto<'_>,
    name: &str,
    length: usize,
) -> Result<Vec<u64>, LowerError> {
    let declared = fold.constant_tensor_shapes.get(name).cloned();
    let shape = declared.unwrap_or_else(|| alloc::vec![length as u64]);
    if length > 0 && shape.iter().product::<u64>() == length as u64 {
        return Ok(shape);
    }
    Err(LowerError::UnsupportedShape {
        name: node.name.to_string(),
        op_type: node.op_type.to_string(),
        reason: format!(
            "folded value {name:?} has {length} elements for shape {shape:?}; no tensor form exists"
        ),
    })
}

fn lookup<'value>(
    values: &'value BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    index: usize,
) -> Result<&'value Value, LowerError> {
    let name = node
        .input
        .get(index)
        .ok_or_else(|| LowerError::MissingInput {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            index,
        })?;
    lookup_by_name(values, name, node.op_type, node.name)
}

/// Binds folded data as one named `Op::Input` leaf plus its `initializers`
/// entry, the pair every lower-time value uses to become a data operand. The
/// leaf stays float-tagged: `lower_gather` re-tags its own indices operand.
fn bind_folded_leaf(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    name: &str,
    shape: &[u64],
    data: Vec<ConstantLiteral>,
) -> NodeId {
    let bytes = data.iter().flat_map(|value| value.to_le_bytes()).collect();
    bind_leaf(program, fold, name, (DType::FLOAT32, shape), (data, bytes))
}

/// The one binder of a named `Op::Input` leaf and its `initializers` pair: `bytes` are `data`
/// already encoded as `dtype`, so a table built through a codec binds the same way a folded
/// literal does.
fn bind_leaf(
    program: &mut Vec<Op>,
    fold: &mut FoldState,
    name: &str,
    (dtype, shape): (DType, &[u64]),
    (data, bytes): (Vec<ConstantLiteral>, Vec<u8>),
) -> NodeId {
    let extents = shape
        .iter()
        .map(|&extent| Extent::Static(extent as u32))
        .collect();
    let taken = fold
        .initializers
        .iter()
        .filter(|(existing, _)| existing == name || existing.starts_with(&format!("{name}#")))
        .count();
    // an unrolled loop body binds the same output name each iteration; evaluation binds leaves by name
    let leaf_name = if taken == 0 {
        name.to_string()
    } else {
        format!("{name}#{taken}")
    };
    let leaf = Op::Input {
        dtype,
        shape: extents,
        name: Some(leaf_name.clone()),
    };
    fold.initializer_bytes
        .push((leaf_name.clone(), leaf.dtype(), bytes));
    fold.initializers.push((leaf_name, data));
    append(program, leaf)
}

fn lookup_by_name<'value>(
    values: &'value BTreeMap<String, Value>,
    name: &str,
    op_type: &str,
    node_name: &str,
) -> Result<&'value Value, LowerError> {
    values.get(name).ok_or_else(|| LowerError::UnknownValue {
        name: node_name.to_string(),
        op_type: op_type.to_string(),
        value: name.to_string(),
    })
}

fn bind_output(
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    index: usize,
    id: NodeId,
    shape: Vec<u64>,
) {
    if let Some(name) = node.output.get(index) {
        values.insert(
            (*name).to_string(),
            Value {
                node: id,
                shape,
                view: None,
                flatten_source: None,
            },
        );
    }
}

fn find_attr<'node>(
    node: &'node NodeProto<'_>,
    name: &str,
) -> Option<&'node AttributeProto<'node>> {
    node.attribute
        .iter()
        .find(|attribute| attribute.name == name)
}

fn attr_int(node: &NodeProto<'_>, name: &str) -> Option<i64> {
    find_attr(node, name).map(|attribute| attribute.i)
}

fn attr_float(node: &NodeProto<'_>, name: &str) -> Option<f32> {
    find_attr(node, name).map(|attribute| attribute.f)
}

fn attr_ints<'node>(node: &'node NodeProto<'_>, name: &str) -> Option<&'node [i64]> {
    find_attr(node, name).map(|attribute| attribute.ints.as_slice())
}

fn identity_pattern(rank: usize) -> IndexPattern {
    let axes: Vec<u16> = (0..rank as u16).collect();
    projection(rank as u16, &axes)
}

/// A rank-0 operand's pattern against an `out_rank`-dimensional iteration
/// space -- the spelling `proxima_tensor::spec` (its `config` feature is
/// not enabled here) calls `"->s"`/`"->sd"`: no axes, so the same scalar
/// reads at every iteration position.
fn scalar_broadcast_pattern(out_rank: usize) -> IndexPattern {
    projection(out_rank as u16, &[])
}

fn constant_scalar_of(program: &mut Vec<Op>, dtype: DType, value: ConstantLiteral) -> NodeId {
    append(
        program,
        Op::Constant {
            dtype,
            shape: Vec::new(),
            value,
        },
    )
}

fn constant_scalar(program: &mut Vec<Op>, value: f32) -> NodeId {
    append(
        program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: Vec::new(),
            value,
        },
    )
}

fn build_elementwise(
    program: &mut Vec<Op>,
    body: ScalarOp,
    operands: Vec<(NodeId, IndexMap)>,
) -> NodeId {
    let word = DType::FLOAT32;
    let dtype = wider_operand_dtype(program, &operands, word).unwrap_or(word);
    append(
        program,
        Op::Elementwise {
            dtype,
            body,
            operands,
            name: None,
        },
    )
}

/// The first operand float wider than `word`, so an elementwise reading a
/// wide node runs wide as [`build_reduce`] already does. A word-typed op
/// reading a wide node would be narrowed as a plain convert and lose its body.
fn wider_operand_dtype(
    program: &[Op],
    operands: &[(NodeId, IndexMap)],
    word: DType,
) -> Option<DType> {
    operands
        .iter()
        .filter_map(|(node, _)| dtype_of(program, *node))
        .find(|dtype| dtype.is_float() && dtype.bits() > word.bits())
}

fn build_reduce(
    program: &mut Vec<Op>,
    body: ScalarOp,
    init: ReduceInit,
    operand: NodeId,
    in_map: IndexPattern,
    out_map: IndexPattern,
    name: Option<String>,
) -> NodeId {
    let dtype = dtype_of(program, operand).unwrap_or(DType::FLOAT32);
    append(
        program,
        Op::Reduce(Reduce {
            dtype,
            body,
            init,
            operand,
            in_map: IndexMap::Affine(in_map),
            out_map: IndexMap::Affine(out_map),
            keep: Keep::Reduce,
            name,
        }),
    )
}

/// Numpy-style broadcast of two shapes, right-aligned -- the rule every
/// ONNX binary elementwise op (`Add`/`Sub`/`Mul`/`Div`) and `Gemm`'s bias
/// addition follow.
fn broadcast_shapes(
    node: &NodeProto<'_>,
    lhs: &[u64],
    rhs: &[u64],
) -> Result<Vec<u64>, LowerError> {
    let rank = lhs.len().max(rhs.len());
    let mut reversed = Vec::with_capacity(rank);
    for axis_from_right in 0..rank {
        let left = extent_from_right(lhs, axis_from_right);
        let right = extent_from_right(rhs, axis_from_right);
        let resolved = match (left, right) {
            (a, b) if a == b => a,
            (1, b) => b,
            (a, 1) => a,
            (a, b) => {
                return Err(LowerError::UnsupportedShape {
                    name: node.name.to_string(),
                    op_type: node.op_type.to_string(),
                    reason: format!(
                        "incompatible broadcast extents {a} and {b} at axis -{}",
                        axis_from_right + 1
                    ),
                });
            }
        };
        reversed.push(resolved);
    }
    reversed.reverse();
    Ok(reversed)
}

fn extent_from_right(shape: &[u64], axis_from_right: usize) -> u64 {
    if axis_from_right >= shape.len() {
        1
    } else {
        shape[shape.len() - 1 - axis_from_right]
    }
}

/// An operand's [`IndexPattern`] against a broadcast iteration space of
/// `out_shape`: right-aligned, with a degenerate (empty-terms) axis for
/// every size-1 operand dimension the output widens -- the general
/// numpy-broadcast case, not just the leading-axis-drop case `projection`
/// alone covers.
fn broadcast_pattern(operand_shape: &[u64], out_shape: &[u64]) -> IndexPattern {
    let out_rank = out_shape.len() as u16;
    let leading = out_shape.len() - operand_shape.len();
    let axes = operand_shape
        .iter()
        .enumerate()
        .map(|(index, &extent)| {
            let iter_axis = (leading + index) as u16;
            if extent == 1 && out_shape[leading + index] != 1 {
                AxisIndex::default()
            } else {
                AxisIndex {
                    terms: core::iter::once(AxisTerm::projection(iter_axis)).collect(),
                    offset: 0,
                    len: None,
                }
            }
        })
        .collect();
    IndexPattern {
        iter_rank: out_rank,
        axes,
    }
}

/// [`broadcast_pattern`] against `value`'s *logical* shape, then composed
/// with `value.view` (see [`Value`]'s own doc) so the resulting
/// [`IndexPattern`] addresses `value.node` at its real rank -- the general
/// form of the by-hand `projection(3, &[0, 2])` [`matmul2d`] already builds
/// for this exact broadcast shape.
fn operand_pattern(value: &Value, out_shape: &[u64]) -> IndexPattern {
    let out_rank = out_shape.len() as u16;
    let logical = broadcast_pattern(&value.shape, out_shape);
    let Some(view) = &value.view else {
        return logical;
    };

    let mut by_real_axis: alloc::collections::BTreeMap<u16, AxisIndex> =
        alloc::collections::BTreeMap::new();
    for (logical_axis, axis_index) in logical.axes.iter().enumerate() {
        let Some(real_axis) = view[logical_axis] else {
            continue;
        };
        by_real_axis.insert(real_axis, axis_index.clone());
    }
    let axes = by_real_axis.into_values().collect();
    IndexPattern {
        iter_rank: out_rank,
        axes,
    }
}

/// One elementwise body's read of its operands at their shared PHYSICAL
/// iteration space, the single view-aware read every pointwise arm
/// ([`lower_binary`], [`lower_unary`], [`lower_relu`], [`lower_pow`],
/// [`lower_sigmoid`], [`lower_where`]) goes through. `patterns` addresses
/// each operand's real node (never the wider logical rank its
/// [`Value::view`] or [`Value::flatten_source`] presents), `extents` is the
/// iteration space those patterns share, and `shape`/`view`/`flatten_source`
/// are the layout the output carries forward so whatever reads it downstream
/// still sees the same logical axes over freshly computed data.
struct PhysicalRead {
    patterns: Vec<IndexPattern>,
    extents: Vec<u64>,
    shape: Vec<u64>,
    view: Option<Vec<Option<u16>>>,
    flatten_source: Option<(Vec<u64>, Vec<usize>)>,
}

impl PhysicalRead {
    fn output(&self, node: NodeId) -> Value {
        Value {
            node,
            shape: self.shape.clone(),
            view: self.view.clone(),
            flatten_source: self.flatten_source.clone(),
        }
    }
}

fn is_real_axis(value: &Value, out_rank: usize, axis: usize) -> bool {
    let lead = out_rank - value.shape.len();
    axis >= lead
        && value
            .view
            .as_ref()
            .is_none_or(|view| view[axis - lead].is_some())
}

fn physical_axis(
    value: &Value,
    index: usize,
    out_shape: &[u64],
    covered: &[usize],
) -> Option<(u16, AxisIndex)> {
    let lead = out_shape.len() - value.shape.len();
    let real = match &value.view {
        Some(view) => view[index]?,
        None => index as u16,
    };
    let position = covered.iter().position(|&axis| axis == lead + index)?;
    let broadcast = value.shape[index] == 1 && out_shape[lead + index] != 1;
    let axis_index = if broadcast {
        AxisIndex::default()
    } else {
        single_term_axis(position as u16)
    };
    Some((real, axis_index))
}

fn physical_axis_pattern(value: &Value, out_shape: &[u64], covered: &[usize]) -> IndexPattern {
    let mut axes: Vec<(u16, AxisIndex)> = (0..value.shape.len())
        .filter_map(|index| physical_axis(value, index, out_shape, covered))
        .collect();
    axes.sort_by_key(|(real_axis, _)| *real_axis);
    IndexPattern {
        iter_rank: covered.len() as u16,
        axes: axes.into_iter().map(|(_, axis_index)| axis_index).collect(),
    }
}

/// A merged value's real shape and its run of real axes per logical axis.
type MergedSource<'a> = (&'a [u64], &'a [usize]);

/// A permuted merged layout: real shape, runs per logical axis, and where each
/// original real axis now sits.
type MergedLayout = (Vec<u64>, Vec<usize>, Vec<u16>);

fn merged_source(value: &Value) -> Option<MergedSource<'_>> {
    let (real_shape, groups) = value.flatten_source.as_ref()?;
    let real_shape = real_shape.as_slice();
    let groups = groups.as_slice();
    Some((real_shape, groups))
}

fn require_merged<'a>(
    node: &NodeProto<'_>,
    value: &'a Value,
    action: &str,
) -> Result<MergedSource<'a>, LowerError> {
    merged_source(value)
        .ok_or_else(|| extra::reject(node, format!("{action} of an unmerged value")))
}

fn first_flattened<'a>(shaped: &[&'a Value]) -> Option<(&'a Value, MergedSource<'a>)> {
    shaped
        .iter()
        .find_map(|value| Some((*value, merged_source(value)?)))
}

fn group_range(groups: &[usize], axis: usize) -> core::ops::Range<usize> {
    let start: usize = groups[..axis].iter().sum();
    let end = start + groups[axis];
    start..end
}

fn require_same_source(
    node: &NodeProto<'_>,
    operands: &[&Value],
    flattened: &Value,
) -> Result<(), LowerError> {
    let mismatched = operands.iter().find(|value| {
        value.flatten_source.is_some() && value.flatten_source != flattened.flatten_source
    });
    let Some(other) = mismatched else {
        return Ok(());
    };
    Err(extra::reject(
        node,
        format!(
            "flattened operands of shape {:?} and {:?} merge different real axes: no affine read covers both",
            other.shape, flattened.shape
        ),
    ))
}

fn group_axis_index(real_shape: &[u64], group: core::ops::Range<usize>) -> AxisIndex {
    let axes: Vec<u16> = group.clone().map(|axis| axis as u16).collect();
    if axes.is_empty() {
        return AxisIndex::default();
    }
    flat_axis_index(&real_shape[group], &axes)
}

fn flat_axis(
    value: &Value,
    out_shape: &[u64],
    index: usize,
    source: MergedSource<'_>,
) -> Option<(u16, AxisIndex)> {
    let real = match &value.view {
        Some(view) => view[index]?,
        None => index as u16,
    };
    let out_axis = out_shape.len() - value.shape.len() + index;
    if value.shape[index] == 1 && out_shape[out_axis] != 1 {
        return Some((real, AxisIndex::default()));
    }
    let (real_shape, groups) = source;
    let group = group_range(groups, out_axis);
    Some((real, group_axis_index(real_shape, group)))
}

fn flat_operand_pattern(
    value: &Value,
    out_shape: &[u64],
    flattened: &Value,
    source: MergedSource<'_>,
) -> IndexPattern {
    if value.shape.is_empty() {
        return scalar_broadcast_pattern(source.0.len());
    }
    if value.flatten_source == flattened.flatten_source {
        return identity_pattern(source.0.len());
    }
    flat_group_pattern(value, out_shape, source)
}

fn flat_group_pattern(value: &Value, out_shape: &[u64], source: MergedSource<'_>) -> IndexPattern {
    let mut axes: Vec<(u16, AxisIndex)> = (0..value.shape.len())
        .filter_map(|index| flat_axis(value, out_shape, index, source))
        .collect();
    axes.sort_by_key(|(real_axis, _)| *real_axis);
    IndexPattern {
        iter_rank: source.0.len() as u16,
        axes: axes.into_iter().map(|(_, axis_index)| axis_index).collect(),
    }
}

fn require_flat_shape(
    node: &NodeProto<'_>,
    out_shape: &[u64],
    flattened: &Value,
) -> Result<(), LowerError> {
    if out_shape == flattened.shape {
        return Ok(());
    }
    let reason = format!(
        "operands broadcast to {out_shape:?}, not the flattened operand's shape {:?}: the merged axes have no affine read",
        flattened.shape
    );
    Err(extra::reject(node, reason))
}

fn flat_out_shape(
    node: &NodeProto<'_>,
    operands: &[&Value],
    flattened: &Value,
) -> Result<Vec<u64>, LowerError> {
    let shaped: Vec<&Value> = operands
        .iter()
        .copied()
        .filter(|value| !value.shape.is_empty())
        .collect();
    let out_shape = joined_shape(node, &shaped)?;
    require_flat_shape(node, &out_shape, flattened)?;
    Ok(out_shape)
}

fn flattened_read(
    node: &NodeProto<'_>,
    operands: &[&Value],
    flattened: &Value,
    source: MergedSource<'_>,
) -> Result<PhysicalRead, LowerError> {
    require_same_source(node, operands, flattened)?;
    let out_shape = flat_out_shape(node, operands, flattened)?;
    let patterns = operands
        .iter()
        .map(|value| flat_operand_pattern(value, &out_shape, flattened, source))
        .collect();
    Ok(PhysicalRead {
        patterns,
        extents: source.0.to_vec(),
        shape: out_shape,
        view: None,
        flatten_source: flattened.flatten_source.clone(),
    })
}

fn layout_view(covered: &[usize], out_rank: usize) -> Option<Vec<Option<u16>>> {
    (covered.len() != out_rank).then(|| {
        (0..out_rank)
            .map(|axis| {
                covered
                    .iter()
                    .position(|&kept| kept == axis)
                    .map(|at| at as u16)
            })
            .collect()
    })
}

fn covered_axes(shaped: &[&Value], out_rank: usize) -> Vec<usize> {
    (0..out_rank)
        .filter(|&axis| {
            shaped
                .iter()
                .any(|value| is_real_axis(value, out_rank, axis))
        })
        .collect()
}

fn joined_shape(node: &NodeProto<'_>, shaped: &[&Value]) -> Result<Vec<u64>, LowerError> {
    shaped.iter().try_fold(Vec::new(), |shape, value| {
        broadcast_shapes(node, &shape, &value.shape)
    })
}

fn union_read(
    node: &NodeProto<'_>,
    operands: &[&Value],
    shaped: &[&Value],
) -> Result<PhysicalRead, LowerError> {
    let out_shape = joined_shape(node, shaped)?;
    let covered = covered_axes(shaped, out_shape.len());
    let patterns = operands
        .iter()
        .map(|value| physical_axis_pattern(value, &out_shape, &covered))
        .collect();
    Ok(PhysicalRead {
        patterns,
        extents: covered.iter().map(|&axis| out_shape[axis]).collect(),
        view: layout_view(&covered, out_shape.len()),
        shape: out_shape,
        flatten_source: None,
    })
}

/// The shared read: iterates only the logical axes at least one operand
/// holds as a REAL axis (an unviewed operand holds all of its own), so a
/// virtual size-1 axis (an `Unsqueeze`-inserted or `keepdims` unit axis) is
/// never an unconstrained iteration axis. Operands of differing views are
/// addressed at the union of their real axes; a flattened operand beside a
/// differently laid-out one is refused naming both shapes.
fn physical_read(node: &NodeProto<'_>, operands: &[&Value]) -> Result<PhysicalRead, LowerError> {
    let shaped: Vec<&Value> = operands
        .iter()
        .copied()
        .filter(|value| !value.shape.is_empty())
        .collect();
    let flattened = first_flattened(&shaped);
    match flattened {
        Some((value, source)) => flattened_read(node, operands, value, source),
        None => union_read(node, operands, &shaped),
    }
}

fn plain_value(node: NodeId, shape: Vec<u64>) -> Value {
    Value {
        node,
        shape,
        view: None,
        flatten_source: None,
    }
}

/// The one pointwise build: `body` over `nodes`, each read through its pattern
/// of `read`, the [`physical_read`] of the same operands in the same order.
fn build_pointwise(
    program: &mut Vec<Op>,
    body: ScalarOp,
    nodes: impl IntoIterator<Item = NodeId>,
    read: &PhysicalRead,
) -> NodeId {
    let operands = nodes
        .into_iter()
        .zip(&read.patterns)
        .map(|(node, pattern)| (node, IndexMap::Affine(pattern.clone())))
        .collect();
    build_elementwise(program, body, operands)
}

/// One elementwise `body` over `inputs`, read through [`physical_read`] and
/// bound with the layout it forwards.
fn lower_pointwise(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    body: ScalarOp,
    inputs: &[&Value],
) -> Result<(), LowerError> {
    let settled = settle_flattened(program, node, inputs)?;
    let inputs: Vec<&Value> = settled.iter().collect();
    let read = physical_read(node, &inputs)?;
    let id = build_pointwise(program, body, inputs.iter().map(|value| value.node), &read);
    extra::bind_value(values, node, read.output(id));
    Ok(())
}

/// The operands of one pointwise op with every flattened operand the shared
/// read cannot cover copied out through [`materialize_merged`] (146's merge
/// read): one that is narrower than the broadcast shape, or a second one
/// merging different real axes. The one flattened operand at the broadcast
/// shape stays deferred, so a lone flattened operand reads as before.
fn settle_flattened(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    inputs: &[&Value],
) -> Result<Vec<Value>, LowerError> {
    let shaped: Vec<&Value> = inputs
        .iter()
        .copied()
        .filter(|value| !value.shape.is_empty())
        .collect();
    let out_shape = joined_shape(node, &shaped)?;
    let keeper = inputs
        .iter()
        .find(|value| value.flatten_source.is_some() && value.shape == out_shape)
        .map(|value| &value.flatten_source);
    inputs
        .iter()
        .map(|value| match value.flatten_source {
            Some(_) if Some(&value.flatten_source) != keeper => {
                materialize_merged(program, node, value)
            }
            _ => Ok((*value).clone()),
        })
        .collect()
}

/// The one broadcast-materialize: `value` read through [`operand_pattern`]
/// at `out_shape`, multiplied by an all-ones constant of `out_shape`. A lone
/// broadcast or viewed operand leaves its widened axes with nothing pinning
/// their extent (`shape::infer` rejects it), and the constant supplies them;
/// `x * 1` is bit-exact and the shared bind's `eliminate_identity_multiply`
/// removes it. Both the constant and the `Multiply` take the operand's dtype.
/// [`extra::lower_expand`], [`materialize_view`] and a zero-power `Pow` call it.
fn ones_of_shape(program: &mut Vec<Op>, dtype: DType, extents: &[u64]) -> NodeId {
    let shape = extents
        .iter()
        .map(|&extent| Extent::Static(extent as u32))
        .collect();
    let constant = Op::Constant {
        dtype,
        shape,
        value: 1.0,
    };
    append(program, constant)
}

fn broadcast_materialize(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    value: &Value,
    out_shape: &[u64],
) -> Result<NodeId, LowerError> {
    let dtype = dtype_or_error(program, value.node, node)?;
    let ones = ones_of_shape(program, dtype, out_shape);
    let read = IndexMap::Affine(operand_pattern(value, out_shape));
    let pin = IndexMap::Affine(identity_pattern(out_shape.len()));
    let operands = alloc::vec![(value.node, read), (ones, pin)];
    let id = build_elementwise_dtype(program, dtype, ScalarOp::Multiply, operands);
    Ok(id)
}

fn refuse_flattened(node: &NodeProto<'_>, value: &Value) -> Result<(), LowerError> {
    let Some((real_shape, _)) = &value.flatten_source else {
        return Ok(());
    };
    Err(extra::reject(
        node,
        format!(
            "a flattened operand of shape {:?} (real shape {real_shape:?}) cannot be read at its logical rank: the merged axes have no affine read",
            value.shape
        ),
    ))
}

/// A structural arm's read of a viewed or merged operand: the value's own
/// node when it has neither, [`materialize_merged`] for a merged value, and
/// otherwise [`broadcast_materialize`] at its logical shape, so the arm sees a
/// physical node at the logical rank it patterns against.
fn materialize_view(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    value: &Value,
) -> Result<Value, LowerError> {
    if value.flatten_source.is_some() {
        return materialize_merged(program, node, value);
    }
    if value.view.is_none() {
        return Ok(value.clone());
    }
    let id = broadcast_materialize(program, node, value, &value.shape)?;
    Ok(plain_value(id, value.shape.clone()))
}

/// A contraction arm's operand: a merged value stays as it is (the arm
/// widens its own iteration space over the real axes), any other viewed value
/// is read through [`materialize_view`].
fn contract_operand(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    value: &Value,
) -> Result<Value, LowerError> {
    if value.flatten_source.is_some() {
        return Ok(value.clone());
    }
    materialize_view(program, node, value)
}

/// A merged value copied into a node at its logical shape: each run of real
/// axes scatters into one axis at its row-major flat position, the write-side
/// twin of the gather [`movement::reshape_axis_runs`] reads with. An affine read
/// cannot merge axes (no div/mod), so the merge writes instead.
fn materialize_merged(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    value: &Value,
) -> Result<Value, LowerError> {
    let (real_shape, groups) = require_merged(node, value, "materialize")?;
    let current = merge_all_runs(program, node, value.node, real_shape, groups)?;
    let merged = plain_value(current, value.shape.clone());
    if !groups.contains(&0) {
        return Ok(merged);
    }
    let view = Some(unit_axis_view(groups));
    materialize_view(program, node, &Value { view, ..merged })
}

/// The view of a merged copy whose empty runs are extent-1 axes: each
/// non-empty run is the next real axis, each empty one is virtual.
fn unit_axis_view(groups: &[usize]) -> Vec<Option<u16>> {
    let mut next = 0;
    groups
        .iter()
        .map(|&run| {
            (run > 0).then(|| {
                next += 1;
                next - 1
            })
        })
        .collect()
}

fn merge_all_runs(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    source: NodeId,
    real_shape: &[u64],
    groups: &[usize],
) -> Result<NodeId, LowerError> {
    let mut shape = real_shape.to_vec();
    let mut current = source;
    for (position, &run) in groups.iter().filter(|&&run| run > 0).enumerate() {
        if run > 1 {
            current = merge_run(program, node, current, &shape, position, run)?;
            let merged: u64 = shape[position..position + run].iter().product();
            shape.splice(position..position + run, [merged]);
        }
    }
    Ok(current)
}

/// `source` (shaped `shape`) with the `run` axes from `position` scattered
/// into one axis: iterating every cell, writing it at its flat position
/// within the run. Each destination cell is written once into a zero base.
fn merge_run(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    source: NodeId,
    shape: &[u64],
    position: usize,
    run: usize,
) -> Result<NodeId, LowerError> {
    let dtype = dtype_or_error(program, source, node)?;
    let extent: u64 = shape[position..position + run].iter().product();
    let mut merged = shape.to_vec();
    merged.splice(position..position + run, [extent]);
    let site = (node, shape, merged.as_slice());
    let out_map = merge_out_map(program, site, (position, run))?;
    let reduce = scatter_sum(dtype, source, shape.len(), out_map);
    Ok(append(program, Op::Reduce(reduce)))
}

fn scatter_sum(dtype: DType, source: NodeId, rank: usize, out_map: IndexMap) -> Reduce {
    Reduce {
        dtype,
        body: ScalarOp::Add,
        init: ReduceInit::Zero,
        operand: source,
        in_map: IndexMap::Affine(identity_pattern(rank)),
        out_map,
        keep: Keep::Reduce,
        name: None,
    }
}

fn merge_out_map(
    program: &mut Vec<Op>,
    site: ReshapeSite<'_>,
    (position, run): (usize, usize),
) -> Result<IndexMap, LowerError> {
    let shape = site.1;
    let extents = &shape[position..position + run];
    let indices = flat_index_tensor(program, site, extents)?;
    let rank = shape.len() as u16;
    let run_axes = (position..position + run).map(|axis| single_term_axis(axis as u16));
    let index_map = IndexPattern {
        iter_rank: rank,
        axes: run_axes.collect(),
    };
    let kept = merge_kept_axes(shape.len(), position, run);
    let extent = extents.iter().product::<u64>() as u32;
    Ok(IndexMap::scatter(
        indices,
        index_map,
        rank,
        &kept,
        position as u16,
        extent,
    ))
}

fn merge_kept_axes(rank: usize, position: usize, run: usize) -> Vec<(u16, AxisIndex)> {
    (0..rank + 1 - run)
        .filter(|&axis| axis != position)
        .map(|axis| {
            let iteration = if axis < position {
                axis
            } else {
                axis + run - 1
            };
            (axis as u16, single_term_axis(iteration as u16))
        })
        .collect()
}

/// A conv arm's optional bias input, read through [`materialize_view`] like its image and weight.
fn optional_bias(
    program: &mut Vec<Op>,
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<Option<Value>, LowerError> {
    let Some(bias_name) = node.input.get(2) else {
        return Ok(None);
    };
    let bias = lookup_by_name(values, bias_name, node.op_type, node.name)?;
    materialize_view(program, node, bias).map(Some)
}

fn lookup_materialized(
    program: &mut Vec<Op>,
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    index: usize,
) -> Result<Value, LowerError> {
    materialize_view(program, node, lookup(values, node, index)?)
}

fn lower_binary(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    body: ScalarOp,
) -> Result<(), LowerError> {
    let lhs = lookup(values, node, 0)?.clone();
    let rhs = lookup(values, node, 1)?.clone();
    lower_pointwise(program, values, node, body, &[&lhs, &rhs])
}

/// Every plain single-operand `ScalarOp` (`Tanh`/`Exp`/`Log`/`Sqrt`/`Neg`/
/// `Reciprocal`/`Identity`/`Erf`), read through [`physical_read`].
fn lower_unary(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    body: ScalarOp,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    lower_pointwise(program, values, node, body, &[&input])
}

/// `Relu(x) = max(x, 0)` -- one [`ScalarOp::Maximum`] against a rank-0
/// [`Op::Constant`], the decomposition the ISA's own doc names for exactly
/// this kind of clamp.
fn lower_relu(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let zero = plain_value(constant_scalar(program, 0.0), Vec::new());
    lower_pointwise(program, values, node, ScalarOp::Maximum, &[&input, &zero])
}

/// `BatchNormalization` (inference mode, `training_mode=0`; training mode is
/// [`batch_norm::lower_batch_norm_training`]): `(x - mean) / sqrt(var + epsilon) *
/// scale + bias`, six [`ScalarOp`]s the existing vocabulary already has
/// (`Subtract`/`Add`/`SquareRoot`/`Divide`/`Multiply`), never a dedicated
/// normalization primitive -- the same "composite ops desugar" convention
/// [`lower_sigmoid`]'s own doc states. `scale`/`bias`/`mean`/`var` are each
/// rank-1 `[C]`, broadcast against `x`'s channel axis (axis 1, ONNX's `NCHW`
/// convention) via `projection(rank, &[1])` -- the identical per-channel
/// broadcast pattern [`conv2d_core`]'s own bias add already builds, not
/// [`operand_pattern`]'s trailing-axis numpy broadcast (which would align
/// `[C]` against `x`'s *last* axis, wrong for `NCHW`).
fn lower_batchnorm(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    if attr_int(node, "training_mode").unwrap_or(0) != 0 {
        return batch_norm::lower_batch_norm_training(program, values, fold, node);
    }
    let name = node.name.to_string();
    let op_type = node.op_type.to_string();
    let input = lookup_materialized(program, values, node, 0)?;
    let scale = lookup_materialized(program, values, node, 1)?;
    let bias = lookup_materialized(program, values, node, 2)?;
    let mean = lookup_materialized(program, values, node, 3)?;
    let var = lookup_materialized(program, values, node, 4)?;
    let rank = input.shape.len();
    if rank < 2 {
        return Err(LowerError::UnsupportedShape {
            name,
            op_type,
            reason: "BatchNormalization lowering requires a rank >= 2 input (channel axis 1)"
                .to_string(),
        });
    }
    let channels = input.shape[1];
    for (operand_name, operand) in [
        ("scale", &scale),
        ("bias", &bias),
        ("mean", &mean),
        ("var", &var),
    ] {
        if operand.shape != alloc::vec![channels] {
            return Err(LowerError::UnsupportedShape {
                name,
                op_type,
                reason: format!(
                    "BatchNormalization {operand_name} must be a rank-1 tensor sized to the input's channel axis"
                ),
            });
        }
    }
    let epsilon = attr_float(node, "epsilon").unwrap_or(1e-5);

    let channel_pattern = projection(rank as u16, &[1]);
    let centered = build_elementwise(
        program,
        ScalarOp::Subtract,
        alloc::vec![
            (input.node, IndexMap::Affine(identity_pattern(rank))),
            (mean.node, IndexMap::Affine(channel_pattern.clone()))
        ],
    );
    let epsilon_const = constant_scalar(program, epsilon);
    let variance_eps = build_elementwise(
        program,
        ScalarOp::Add,
        alloc::vec![
            (var.node, IndexMap::Affine(identity_pattern(1))),
            (epsilon_const, IndexMap::Affine(scalar_broadcast_pattern(1)))
        ],
    );
    let std_dev = build_elementwise(
        program,
        ScalarOp::SquareRoot,
        alloc::vec![(variance_eps, IndexMap::Affine(identity_pattern(1)))],
    );
    let normalized = build_elementwise(
        program,
        ScalarOp::Divide,
        alloc::vec![
            (centered, IndexMap::Affine(identity_pattern(rank))),
            (std_dev, IndexMap::Affine(channel_pattern.clone()))
        ],
    );
    let scaled = build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![
            (normalized, IndexMap::Affine(identity_pattern(rank))),
            (scale.node, IndexMap::Affine(channel_pattern.clone()))
        ],
    );
    let result = build_elementwise(
        program,
        ScalarOp::Add,
        alloc::vec![
            (scaled, IndexMap::Affine(identity_pattern(rank))),
            (bias.node, IndexMap::Affine(channel_pattern))
        ],
    );
    bind_output(values, node, 0, result, input.shape);
    Ok(())
}

/// `Sigmoid(x) = 1 / (1 + exp(-x))` -- four elementwise ops over the
/// existing `Negate`/`Exponential`/`Add`/`Reciprocal` bodies; no dedicated
/// sigmoid primitive exists in the ISA on purpose (this crate's own doc:
/// "composite activations desugar into several expressions").
fn lower_sigmoid(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let read = physical_read(node, &[&input])?;
    let id = extra::sigmoid_of(program, input.node, &read.patterns[0]);
    extra::bind_value(values, node, read.output(id));
    Ok(())
}

/// `MatMul` for rank-2 or batched (rank >= 2) operands: the contracted
/// axis (`K`) is carried as one more non-projected axis in the shared
/// iteration space alongside `M`/`N`, and leading batch axes ride the same
/// way -- `Reduce(+)` over `Elementwise(*)` generalizes without a new `Op`
/// form because [`Reduce::in_map`]/`out_map` are already addressed against
/// an arbitrary-rank iteration space (see `proxima-tensor/src/op.rs`'s own
/// `Reduce` doc). Batch dims broadcast numpy-style via [`broadcast_shapes`]/
/// [`broadcast_pattern`] -- the same machinery [`lower_binary`] already
/// uses -- so `[B, M, K] x [K, N]` (rhs has no batch dims at all) is just the
/// degenerate case where `extent_from_right` treats the missing leading axes
/// as broadcastable.
fn lower_matmul(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let lhs_raw = lookup(values, node, 0)?.clone();
    let rhs_raw = lookup(values, node, 1)?.clone();
    let dropped = [lhs_raw.shape.len() == 1, rhs_raw.shape.len() == 1];
    let lhs = contract_side(program, node, &lhs_raw, true)?;
    let rhs = contract_side(program, node, &rhs_raw, false)?;
    let (lhs_batch, rhs_batch) = contract_batches(node, &lhs, &rhs)?;
    let out_batch = broadcast_shapes(node, lhs_batch, rhs_batch)?;
    let groups = ContractGroups::of(node, &lhs, &rhs)?;
    let (lhs_pattern, rhs_pattern) = groups.patterns((lhs_batch, rhs_batch), &out_batch);
    let iter_rank = lhs_pattern.iter_rank;
    let product = multiply_patterns(program, (lhs.node, lhs_pattern), (rhs.node, rhs_pattern));
    let out_map = groups.output_map(iter_rank, out_batch.len());
    let reduced = sum_product(program, product, iter_rank, out_map);
    let full = groups.output(reduced, &out_batch);
    bind_contraction_result(program, values, node, full, dropped)
}

fn multiply_patterns(
    program: &mut Vec<Op>,
    lhs: (NodeId, IndexPattern),
    rhs: (NodeId, IndexPattern),
) -> NodeId {
    let operands = alloc::vec![
        (lhs.0, IndexMap::Affine(lhs.1)),
        (rhs.0, IndexMap::Affine(rhs.1))
    ];
    build_elementwise(program, ScalarOp::Multiply, operands)
}

fn sum_product(
    program: &mut Vec<Op>,
    product: NodeId,
    iter_rank: u16,
    out_map: IndexPattern,
) -> NodeId {
    build_reduce(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        identity_pattern(iter_rank as usize),
        out_map,
        Some("matmul".to_string()),
    )
}

fn contract_batches<'a>(
    node: &NodeProto<'_>,
    lhs: &'a Value,
    rhs: &'a Value,
) -> Result<(&'a [u64], &'a [u64]), LowerError> {
    require_contractible(node, lhs, rhs)?;
    Ok((
        &lhs.shape[..lhs.shape.len() - 2],
        &rhs.shape[..rhs.shape.len() - 2],
    ))
}

fn require_contractible(node: &NodeProto<'_>, lhs: &Value, rhs: &Value) -> Result<(), LowerError> {
    if lhs.shape.len() < 2 || rhs.shape.len() < 2 {
        let reason = "MatMul lowering requires both operands to be at least rank 2";
        return Err(extra::reject(node, reason.to_string()));
    }
    let k = lhs.shape[lhs.shape.len() - 1];
    let k_rhs = rhs.shape[rhs.shape.len() - 2];
    if k != k_rhs {
        let reason =
            format!("contracted dim mismatch: lhs contributes {k}, rhs contributes {k_rhs}");
        return Err(extra::reject(node, reason));
    }
    Ok(())
}

/// The real-axis extents behind logical axis `axis` of `value`: its merged
/// group, or the one extent of an unmerged value.
fn group_extents(value: &Value, axis: usize) -> Vec<u64> {
    match merged_source(value) {
        Some((real_shape, groups)) => real_shape[group_range(groups, axis)].to_vec(),
        None => alloc::vec![value.shape[axis]],
    }
}

/// A `MatMul`'s iteration space: the batch axes, then one axis per real axis
/// of the lhs rows (`m`), of the contracted run (`k`) and of the rhs columns
/// (`n`). A merged operand widens its own groups, so a plain operand reads
/// the merged run through [`flat_axis_index`] and the output is again a
/// merged value whenever `m` or `n` span other than one real axis.
struct ContractGroups {
    m: Vec<u64>,
    k: Vec<u64>,
    n: Vec<u64>,
    lhs_merged: bool,
    rhs_merged: bool,
}

impl ContractGroups {
    fn of(node: &NodeProto<'_>, lhs: &Value, rhs: &Value) -> Result<Self, LowerError> {
        require_one_merged_side(node, lhs, rhs)?;
        require_unmerged_batch(node, lhs)?;
        require_unmerged_batch(node, rhs)?;
        let (lhs_rank, rhs_rank) = (lhs.shape.len(), rhs.shape.len());
        let rhs_merged = rhs.flatten_source.is_some();
        let (k_value, k_axis) = if rhs_merged {
            (rhs, rhs_rank - 2)
        } else {
            (lhs, lhs_rank - 1)
        };
        Ok(Self {
            m: group_extents(lhs, lhs_rank - 2),
            k: group_extents(k_value, k_axis),
            n: group_extents(rhs, rhs_rank - 1),
            lhs_merged: lhs.flatten_source.is_some(),
            rhs_merged,
        })
    }

    fn sub_axes(&self, batch_rank: usize) -> [Vec<u16>; 3] {
        let m_start = batch_rank as u16;
        let k_start = m_start + self.m.len() as u16;
        let n_start = k_start + self.k.len() as u16;
        let n_end = n_start + self.n.len() as u16;
        [
            (m_start..k_start).collect(),
            (k_start..n_start).collect(),
            (n_start..n_end).collect(),
        ]
    }

    fn patterns(
        &self,
        batches: (&[u64], &[u64]),
        out_batch: &[u64],
    ) -> (IndexPattern, IndexPattern) {
        let [m_axes, k_axes, n_axes] = self.sub_axes(out_batch.len());
        let rank = (out_batch.len() + m_axes.len() + k_axes.len() + n_axes.len()) as u16;
        let lhs_sides = [
            (self.lhs_merged, self.m.as_slice(), m_axes.as_slice()),
            (self.lhs_merged, self.k.as_slice(), k_axes.as_slice()),
        ];
        let rhs_sides = [
            (self.rhs_merged, self.k.as_slice(), k_axes.as_slice()),
            (self.rhs_merged, self.n.as_slice(), n_axes.as_slice()),
        ];
        (
            side_pattern(rank, batches.0, out_batch, lhs_sides),
            side_pattern(rank, batches.1, out_batch, rhs_sides),
        )
    }

    fn output_map(&self, iter_rank: u16, batch_rank: usize) -> IndexPattern {
        let [m_axes, _, n_axes] = self.sub_axes(batch_rank);
        let kept: Vec<u16> = (0..batch_rank as u16).chain(m_axes).chain(n_axes).collect();
        projection(iter_rank, &kept)
    }

    fn output(&self, node: NodeId, out_batch: &[u64]) -> Value {
        let m_total: u64 = self.m.iter().product();
        let n_total: u64 = self.n.iter().product();
        let shape: Vec<u64> = out_batch
            .iter()
            .copied()
            .chain([m_total, n_total])
            .collect();
        if self.m.len() == 1 && self.n.len() == 1 {
            return plain_value(node, shape);
        }
        Value {
            node,
            shape,
            view: None,
            flatten_source: Some(self.output_source(out_batch)),
        }
    }

    fn output_source(&self, out_batch: &[u64]) -> (Vec<u64>, Vec<usize>) {
        let real = out_batch
            .iter()
            .chain(&self.m)
            .chain(&self.n)
            .copied()
            .collect();
        let groups = alloc::vec![1; out_batch.len()]
            .into_iter()
            .chain([self.m.len(), self.n.len()])
            .collect();
        (real, groups)
    }
}

fn side_pattern(
    iter_rank: u16,
    batch: &[u64],
    out_batch: &[u64],
    sides: [(bool, &[u64], &[u16]); 2],
) -> IndexPattern {
    let mut axes = broadcast_pattern(batch, out_batch).axes;
    for (owned, extents, iter_axes) in sides {
        if owned {
            axes.extend(owned_axis_indices(iter_axes));
        } else {
            axes.push(flat_axis_index(extents, iter_axes));
        }
    }
    IndexPattern { iter_rank, axes }
}

fn require_one_merged_side(
    node: &NodeProto<'_>,
    lhs: &Value,
    rhs: &Value,
) -> Result<(), LowerError> {
    if lhs.flatten_source.is_some() && rhs.flatten_source.is_some() {
        let reason =
            "MatMul with both operands produced by a real-axis-merging Reshape is not supported";
        return Err(extra::reject(node, reason.to_string()));
    }
    Ok(())
}

fn require_unmerged_batch(node: &NodeProto<'_>, value: &Value) -> Result<(), LowerError> {
    let Some((_, groups)) = merged_source(value) else {
        return Ok(());
    };
    let batch = value.shape.len() - 2;
    if groups[..batch].iter().all(|&run| run == 1) {
        return Ok(());
    }
    let reason = format!(
        "MatMul batch axes of the merged operand of shape {:?} must each be one real axis, got runs {groups:?}",
        value.shape
    );
    Err(extra::reject(node, reason))
}

fn kept_axes(rank: usize, dropped: [bool; 2]) -> Vec<usize> {
    (0..rank)
        .filter(|&axis| !(dropped[0] && axis == rank - 2) && !(dropped[1] && axis == rank - 1))
        .collect()
}

/// numpy `matmul` promotion of a 1-D operand: a left vector `[k]` reads as
/// `[1, k]`, a right vector `[k]` as `[k, 1]`, the unit axis a virtual entry
/// of a [`Value::view`] that [`broadcast_materialize`] pins with ones. Any
/// other operand goes through [`contract_operand`].
fn contract_side(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    value: &Value,
    is_lhs: bool,
) -> Result<Value, LowerError> {
    if value.shape.len() != 1 {
        return contract_operand(program, node, value);
    }
    let vector = materialize_view(program, node, value)?;
    let (shape, view) = if is_lhs {
        (alloc::vec![1, vector.shape[0]], alloc::vec![None, Some(0)])
    } else {
        (alloc::vec![vector.shape[0], 1], alloc::vec![Some(0), None])
    };
    let promoted = Value {
        node: vector.node,
        shape: shape.clone(),
        view: Some(view),
        flatten_source: None,
    };
    let id = broadcast_materialize(program, node, &promoted, &shape)?;
    Ok(plain_value(id, shape))
}

/// Binds `lower_matmul`'s result, dropping the unit axis each promoted 1-D
/// operand added (the left's `m`, the right's `n`) through
/// [`extra::materialize_squeeze`], the read `Squeeze` of a real axis uses.
fn bind_contraction_result(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    full: Value,
    dropped: [bool; 2],
) -> Result<(), LowerError> {
    if !dropped.contains(&true) {
        extra::bind_value(values, node, full);
        return Ok(());
    }
    let kept = kept_axes(full.shape.len(), dropped);
    let shape = kept.iter().map(|&axis| full.shape[axis]).collect();
    let value = extra::materialize_squeeze(program, node, &full, &kept, shape)?;
    extra::bind_value(values, node, value);
    Ok(())
}

/// The shared matmul core [`lower_matmul`] and [`lower_gemm`] both build:
/// an iteration space `(i, j, k)` with `k` contracted, `lhs`/`rhs` each
/// addressed by their own (possibly transposed) pattern into that space.
fn matmul2d(
    program: &mut Vec<Op>,
    lhs: NodeId,
    lhs_pattern: IndexPattern,
    rhs: NodeId,
    rhs_pattern: IndexPattern,
    name: Option<String>,
) -> NodeId {
    let product = multiply_patterns(program, (lhs, lhs_pattern), (rhs, rhs_pattern));
    build_reduce(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        projection(3, &[0, 1, 2]),
        projection(3, &[0, 1]),
        name,
    )
}

/// One `Gemm` operand's real-axis [`AxisIndex`] for a logical axis the
/// shared iteration space addresses through `iter_axes`: a single projection
/// when this operand owns exactly one real axis here (every ordinary,
/// unflattened operand), or -- when [`Value::flatten_source`] widened this
/// logical axis into several real axes on the *other* operand -- the
/// row-major flat-index sum [`AxisTerm`]s already generalize for
/// convolution's own `h*stride + r*dilation` (`map.rs`'s own doc table:
/// "convolution | two terms in one axis"). `own_extents.len() == 1` is the
/// "I'm the plain side" case; `iter_axes.len() > 1` there means the flat
/// index into my one real axis is `sum(iter[axis] * stride)`, `stride`
/// being the product of every extent to this term's right in the merged
/// group -- pure multiply-add, no division, so [`IndexMap::Affine`]'s
/// no-div/mod boundary is untouched.
fn flat_axis_index(extents: &[u64], iter_axes: &[u16]) -> AxisIndex {
    if iter_axes.len() == 1 {
        return AxisIndex {
            terms: core::iter::once(AxisTerm::projection(iter_axes[0])).collect(),
            offset: 0,
            len: None,
        };
    }
    let terms = (0..extents.len())
        .map(|index| {
            let stride: u64 = extents[index + 1..].iter().product();
            AxisTerm::scaled(iter_axes[index], stride as i32)
        })
        .collect();
    AxisIndex {
        terms,
        offset: 0,
        len: None,
    }
}

/// The *owning* side of a [`Value::flatten_source`]-widened `Gemm` operand:
/// one plain single-term [`AxisIndex`] per real axis, since this operand's
/// physical tensor already has a separate real axis for each -- the mirror
/// of [`flat_axis_index`]'s "plain side" case, which instead sums several
/// iteration axes into the *other* operand's one real axis.
fn owned_axis_indices(iter_axes: &[u16]) -> Vec<AxisIndex> {
    iter_axes
        .iter()
        .map(|&axis| AxisIndex {
            terms: core::iter::once(AxisTerm::projection(axis)).collect(),
            offset: 0,
            len: None,
        })
        .collect()
}

/// The row-major flat position of every cell of a tensor shaped `tail`, as an
/// `Int32` node a gather reads or a scatter writes through.
fn flat_index_tensor(
    program: &mut Vec<Op>,
    site: ReshapeSite<'_>,
    tail: &[u64],
) -> Result<NodeId, LowerError> {
    let positions = (0..tail.len())
        .map(|sub_index| scaled_position(program, site, tail, sub_index))
        .collect::<Result<Vec<NodeId>, LowerError>>()?;
    let combined = positions[1..]
        .iter()
        .enumerate()
        .fold(positions[0], |sum, (index, &next)| {
            widen_sum(program, sum, index as u16 + 1, next)
        });
    let read = IndexMap::Affine(identity_pattern(tail.len()));
    Ok(build_elementwise_dtype(
        program,
        DType::INT32,
        ScalarOp::Identity,
        alloc::vec![(combined, read)],
    ))
}

/// Axis `sub_index` of `tail` as its own rank-1 iota times the row-major
/// stride to its right.
fn scaled_position(
    program: &mut Vec<Op>,
    site: ReshapeSite<'_>,
    tail: &[u64],
    sub_index: usize,
) -> Result<NodeId, LowerError> {
    let extent = Extent::Static(tail[sub_index] as u32);
    let position = append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent,
        },
    );
    let stride: u64 = tail[sub_index + 1..].iter().product();
    require_exact_positions(program, site, position, stride * tail[sub_index])?;
    if stride == 1 {
        return Ok(position);
    }
    let stride_const = constant_scalar(program, stride as f32);
    let operands = alloc::vec![
        (position, IndexMap::Affine(identity_pattern(1))),
        (stride_const, IndexMap::Affine(scalar_broadcast_pattern(1)))
    ];
    Ok(build_elementwise(program, ScalarOp::Multiply, operands))
}

/// The node, input shape and output shape of the reshape whose gather indices are being built.
type ReshapeSite<'a> = (&'a NodeProto<'a>, &'a [u64], &'a [u64]);

/// Refuses a run of `positions` flat cells when the element type of the iota `position` cannot
/// hold every integer that large exactly (the significand and its implicit bit): past it,
/// positions round and a gather would silently read the wrong cell.
fn require_exact_positions(
    program: &[Op],
    (node, input, output): ReshapeSite<'_>,
    position: NodeId,
    positions: u64,
) -> Result<(), LowerError> {
    let dtype = dtype_or_error(program, position, node)?;
    let Some(limit) = exact_integer_limit(dtype) else {
        return Err(extra::reject(
            node,
            format!(
                "reshape from {input:?} to {output:?} needs exact flat positions, but its index element type {dtype:?} has no exact-integer range"
            ),
        ));
    };
    if positions <= limit {
        return Ok(());
    }
    Err(extra::reject(
        node,
        format!(
            "reshape from {input:?} to {output:?} has a run of {positions} flat positions, above the {limit} its index element type holds exactly"
        ),
    ))
}

/// How many consecutive integers from zero `dtype` holds exactly: a float's significand and its
/// implicit bit, an integer layout's magnitude bits. `None` for an element type with no scalar
/// layout (block, level); a width whose count overflows `u64` saturates.
fn exact_integer_limit(dtype: DType) -> Option<u64> {
    let Some(NumericFormat::Scalar(layout)) = dtype.format() else {
        return None;
    };
    let bits = if layout.is_float() {
        u32::from(layout.mantissa_bits) + 1
    } else if layout.is_integer() {
        u32::from(layout.mantissa_bits)
    } else {
        return None;
    };
    Some(2u64.checked_pow(bits).unwrap_or(u64::MAX))
}

/// `sum` (already `rank` axes wide) plus the rank-1 `next` along a new
/// trailing axis. Each rank-1 operand joins one pairwise step at a time so
/// both operands carry a pure projection that resolves their own extent; a
/// lone rank-1 operand broadcast into a wider pattern early would leave the
/// other axes unconstrained.
fn widen_sum(program: &mut Vec<Op>, sum: NodeId, rank: u16, next: NodeId) -> NodeId {
    let widened = rank + 1;
    let sum_pattern = IndexPattern {
        iter_rank: widened,
        axes: identity_pattern(rank as usize).axes,
    };
    let next_pattern = IndexPattern {
        iter_rank: widened,
        axes: alloc::vec![single_term_axis(rank)],
    };
    let operands = alloc::vec![
        (sum, IndexMap::Affine(sum_pattern)),
        (next, IndexMap::Affine(next_pattern)),
    ];
    build_elementwise(program, ScalarOp::Add, operands)
}

/// [`lower_reshape`]'s deferred MERGE path: `real_shape`'s trailing run of
/// two or more real axes collapses into `out_shape`'s own trailing axis,
/// every leading axis unchanged -- exactly [`lower_flatten`]'s own
/// `flatten_source` shape (`(real_shape, split)`, `real_shape[..split]`
/// covering the unchanged prefix, `real_shape[split..]` the merged group),
/// generalized from `Flatten`'s fixed two-output-axis case to any
/// `out_shape` rank whose LAST axis is the merge target: one real axis per
/// leading logical axis, then the merged run. `None` when `out_shape` does
/// not fit this exact shape.
fn reshape_merge_boundary(real_shape: &[u64], out_shape: &[u64]) -> Option<(Vec<u64>, Vec<usize>)> {
    if out_shape.is_empty() || real_shape.len() <= out_shape.len() {
        return None;
    }
    let prefix = out_shape.len() - 1;
    if real_shape[..prefix] != out_shape[..prefix] {
        return None;
    }
    if real_shape[prefix..].iter().product::<u64>() != out_shape[prefix] {
        return None;
    }
    let groups = alloc::vec![1; prefix]
        .into_iter()
        .chain([real_shape.len() - prefix])
        .collect();
    Some((real_shape.to_vec(), groups))
}

fn single_term_axis(axis: u16) -> AxisIndex {
    AxisIndex {
        terms: core::iter::once(AxisTerm::projection(axis)).collect(),
        offset: 0,
        len: None,
    }
}

/// `Gemm(A, B, C) = alpha * (A' @ B') + beta * C`, `A'`/`B'` optionally
/// transposed by swapping which iteration axis each operand's pattern
/// projects (transpose is a permuted [`IndexMap`], never a copy -- see
/// `proxima-tensor/src/map.rs`'s own doc table). `alpha`/`beta` are always
/// emitted as elementwise multiplies against a rank-0 [`Op::Constant`],
/// even at their 1.0 defaults -- one fewer special case than skipping the
/// no-op multiply, and no different a numeric result.
///
/// When `A` (or `B`) is a [`lower_flatten`] output that merged real
/// (non-1) axes -- `Value::flatten_source`'s own doc names the LeNet
/// `Conv -> Flatten -> Gemm` shape this closes -- the contracted `K` axis
/// widens from one iteration axis to one per real axis the merge covers,
/// addressed at `node`'s real rank directly ([`flat_axis_index`]); every
/// other axis (and the `alpha`/`beta`/bias composition below) is untouched,
/// since the widened axes are reduced away before this function's own
/// logical `[m, n]` output shape is ever seen downstream.
fn lower_gemm(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let a = contract_operand(program, node, lookup(values, node, 0)?)?;
    let b = contract_operand(program, node, lookup(values, node, 1)?)?;
    if a.shape.len() != 2 || b.shape.len() != 2 {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason: "Gemm lowering supports rank-2 A and B only".to_string(),
        });
    }
    let trans_a = attr_int(node, "transA").unwrap_or(0) != 0;
    let trans_b = attr_int(node, "transB").unwrap_or(0) != 0;
    let alpha = attr_float(node, "alpha").unwrap_or(1.0);
    let beta = attr_float(node, "beta").unwrap_or(1.0);

    let (m, k, a_pattern_plain) = if trans_a {
        (a.shape[1], a.shape[0], projection(3, &[2, 0]))
    } else {
        (a.shape[0], a.shape[1], projection(3, &[0, 2]))
    };
    let (k2, n, b_pattern_plain) = if trans_b {
        (b.shape[1], b.shape[0], projection(3, &[1, 2]))
    } else {
        (b.shape[0], b.shape[1], projection(3, &[2, 1]))
    };
    if k != k2 {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason: format!("contracted dim mismatch: A contributes {k}, B contributes {k2}"),
        });
    }
    let out_shape = alloc::vec![m, n];

    let matmul = match (&a.flatten_source, &b.flatten_source) {
        (None, None) => matmul2d(
            program,
            a.node,
            a_pattern_plain,
            b.node,
            b_pattern_plain,
            Some("gemm_matmul".to_string()),
        ),
        (Some(_), Some(_)) => {
            return Err(LowerError::UnsupportedShape {
                name: node.name.to_string(),
                op_type: node.op_type.to_string(),
                reason: "Gemm with both A and B produced by a real-axis-merging Flatten is not supported".to_string(),
            });
        }
        (a_flatten, b_flatten) => {
            let a_owns = a_flatten.is_some();
            let (real_shape, groups) =
                a_flatten.as_ref().or(b_flatten.as_ref()).ok_or_else(|| {
                    LowerError::UnsupportedShape {
                        name: node.name.to_string(),
                        op_type: node.op_type.to_string(),
                        reason: "Gemm flatten-widening reached with neither operand flattened"
                            .to_string(),
                    }
                })?;
            if (a_owns && trans_a) || (!a_owns && trans_b) {
                return Err(LowerError::UnsupportedShape {
                    name: node.name.to_string(),
                    op_type: node.op_type.to_string(),
                    reason: "Gemm transA/transB on a Flatten-merged operand is not supported"
                        .to_string(),
                });
            }
            let (rows, columns) = (group_range(groups, 0), group_range(groups, 1));
            let (k_range, own_range) = if a_owns {
                (columns, rows)
            } else {
                (rows, columns)
            };
            let k_extents: Vec<u64> = real_shape[k_range].to_vec();
            let own_extent = &real_shape[own_range];
            if own_extent.len() != 1 {
                return Err(LowerError::UnsupportedShape {
                    name: node.name.to_string(),
                    op_type: node.op_type.to_string(),
                    reason: "Gemm's Flatten-merged operand must keep its non-contracted logical axis as a single real axis".to_string(),
                });
            }
            let k_subaxes: Vec<u16> = (2..2 + k_extents.len() as u16).collect();
            let iter_rank = k_subaxes.len() as u16 + 2;

            let a_pattern = if a_owns {
                let mut axes = alloc::vec![single_term_axis(0)];
                axes.extend(owned_axis_indices(&k_subaxes));
                IndexPattern { iter_rank, axes }
            } else if trans_a {
                IndexPattern {
                    iter_rank,
                    axes: alloc::vec![flat_axis_index(&k_extents, &k_subaxes), single_term_axis(0)],
                }
            } else {
                IndexPattern {
                    iter_rank,
                    axes: alloc::vec![single_term_axis(0), flat_axis_index(&k_extents, &k_subaxes)],
                }
            };
            let b_pattern = if !a_owns {
                let mut axes = owned_axis_indices(&k_subaxes);
                axes.push(single_term_axis(1));
                IndexPattern { iter_rank, axes }
            } else if trans_b {
                IndexPattern {
                    iter_rank,
                    axes: alloc::vec![single_term_axis(1), flat_axis_index(&k_extents, &k_subaxes)],
                }
            } else {
                IndexPattern {
                    iter_rank,
                    axes: alloc::vec![flat_axis_index(&k_extents, &k_subaxes), single_term_axis(1)],
                }
            };

            let product = build_elementwise(
                program,
                ScalarOp::Multiply,
                alloc::vec![
                    (a.node, IndexMap::Affine(a_pattern)),
                    (b.node, IndexMap::Affine(b_pattern))
                ],
            );
            build_reduce(
                program,
                ScalarOp::Add,
                ReduceInit::Zero,
                product,
                identity_pattern(iter_rank as usize),
                projection(iter_rank, &[0, 1]),
                Some("gemm_matmul".to_string()),
            )
        }
    };
    let alpha_node = constant_scalar(program, alpha);
    let scaled = build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![
            (matmul, IndexMap::Affine(identity_pattern(2))),
            (alpha_node, IndexMap::Affine(scalar_broadcast_pattern(2)))
        ],
    );

    let result = match node.input.get(2) {
        Some(c_name) => {
            let c_value = materialize_view(
                program,
                node,
                lookup_by_name(values, c_name, node.op_type, node.name)?,
            )?;
            let beta_node = constant_scalar(program, beta);
            // Scale `c` by beta at its OWN rank first (fully resolved by
            // `c`'s own pure projection), then broadcast the *result* into
            // `out_shape` in the same op that also carries `scaled`'s full
            // rank -- an isolated `c * beta` op addressed only by `c`'s
            // narrower pattern would leave the axes `c` broadcasts over
            // unconstrained (no operand in that op mentions them), the same
            // way `rmsnorm`'s `gamma` multiply in `spec.rs` always shares
            // its op with a full-rank sibling operand.
            let c_rank = c_value.shape.len();
            let c_scaled = build_elementwise(
                program,
                ScalarOp::Multiply,
                alloc::vec![
                    (c_value.node, IndexMap::Affine(identity_pattern(c_rank))),
                    (
                        beta_node,
                        IndexMap::Affine(scalar_broadcast_pattern(c_rank))
                    ),
                ],
            );
            let c_scaled_pattern = broadcast_pattern(&c_value.shape, &out_shape);
            build_elementwise(
                program,
                ScalarOp::Add,
                alloc::vec![
                    (scaled, IndexMap::Affine(identity_pattern(2))),
                    (c_scaled, IndexMap::Affine(c_scaled_pattern))
                ],
            )
        }
        None => scaled,
    };
    bind_output(values, node, 0, result, out_shape);
    Ok(())
}

/// `Softmax` along any axis: max-shift, `exp`, sum-reduce, divide -- the
/// same four-step composition `proxima-tensor/src/spec.rs`'s attention
/// blocks build inline (see this crate's own module doc pointer to
/// `spec.rs`). The reduced axis generalizes to any `axis` attribute by
/// pointing both `Reduce`s' `out_map` (and the broadcast back for the
/// subtract/divide) at `kept` -- every axis but the reduced one -- via
/// [`projection`], reused both as the reduce's `out_map` and, unchanged, as
/// the later elementwise operand pattern reading that reduced result back at
/// full rank: no transpose round-trip needed, since [`Op::Reduce`]'s own
/// `in_map`/`out_map` already address an arbitrary-rank iteration space.
fn lower_softmax(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup_materialized(program, values, node, 0)?;
    let rank = input.shape.len();
    if rank == 0 {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason: "Softmax requires input of rank >= 1".to_string(),
        });
    }
    let axis = attr_int(node, "axis").unwrap_or(-1);
    let normalized_axis = if axis < 0 { axis + rank as i64 } else { axis };
    if normalized_axis < 0 || normalized_axis as usize >= rank {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason: format!("Softmax axis {axis} is out of range for rank {rank}"),
        });
    }
    let reduced_axis = normalized_axis as u16;
    let kept: Vec<u16> = (0..rank as u16)
        .filter(|&candidate| candidate != reduced_axis)
        .collect();
    let out_map = projection(rank as u16, &kept);

    let row_max = build_reduce(
        program,
        ScalarOp::Maximum,
        ReduceInit::NegativeInfinity,
        input.node,
        identity_pattern(rank),
        out_map.clone(),
        None,
    );
    let shifted = build_elementwise(
        program,
        ScalarOp::Subtract,
        alloc::vec![
            (input.node, IndexMap::Affine(identity_pattern(rank))),
            (row_max, IndexMap::Affine(out_map.clone()))
        ],
    );
    let exponentiated = build_elementwise(
        program,
        ScalarOp::Exponential,
        alloc::vec![(shifted, IndexMap::Affine(identity_pattern(rank)))],
    );
    let row_sum = build_reduce(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        exponentiated,
        identity_pattern(rank),
        out_map.clone(),
        None,
    );
    let id = build_elementwise(
        program,
        ScalarOp::Divide,
        alloc::vec![
            (exponentiated, IndexMap::Affine(identity_pattern(rank))),
            (row_sum, IndexMap::Affine(out_map))
        ],
    );
    bind_output(values, node, 0, id, input.shape);
    Ok(())
}

/// `LogSoftmax`: [`lower_softmax`]'s own shifted-max composition carried one
/// step further -- `log(softmax(x)) = (x - row_max) - log(sum(exp(x -
/// row_max)))`, the numerically-stable identity (never `Log(Softmax(x))`,
/// which would re-exponentiate then re-log the same values and lose the
/// max-shift's cancellation of the overflow it exists to prevent). Same
/// `Reduce(Maximum)`/`Subtract`/`Exponential`/`Reduce(Add)` prefix as
/// [`lower_softmax`], substituting one `Logarithm` + `Subtract` for its
/// final `Divide`.
fn lower_logsoftmax(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup_materialized(program, values, node, 0)?;
    let axis = attr_int(node, "axis").unwrap_or(-1);
    let id = logsoftmax_along(program, node, &input, axis)?;
    bind_output(values, node, 0, id, input.shape);
    Ok(())
}

/// The shifted-max `LogSoftmax` composition over an explicit axis, returned as a
/// node id rather than bound to an output, so `loss::lower_sce` can reuse it for
/// `SoftmaxCrossEntropyLoss`'s axis-1 `log_prob` without re-writing the identity.
fn logsoftmax_along(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: &Value,
    axis: i64,
) -> Result<NodeId, LowerError> {
    let rank = input.shape.len();
    if rank == 0 {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason: "LogSoftmax requires input of rank >= 1".to_string(),
        });
    }
    let normalized_axis = if axis < 0 { axis + rank as i64 } else { axis };
    if normalized_axis < 0 || normalized_axis as usize >= rank {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason: format!("LogSoftmax axis {axis} is out of range for rank {rank}"),
        });
    }
    let reduced_axis = normalized_axis as u16;
    let kept: Vec<u16> = (0..rank as u16)
        .filter(|&candidate| candidate != reduced_axis)
        .collect();
    let out_map = projection(rank as u16, &kept);

    let row_max = build_reduce(
        program,
        ScalarOp::Maximum,
        ReduceInit::NegativeInfinity,
        input.node,
        identity_pattern(rank),
        out_map.clone(),
        None,
    );
    let shifted = build_elementwise(
        program,
        ScalarOp::Subtract,
        alloc::vec![
            (input.node, IndexMap::Affine(identity_pattern(rank))),
            (row_max, IndexMap::Affine(out_map.clone()))
        ],
    );
    let exponentiated = build_elementwise(
        program,
        ScalarOp::Exponential,
        alloc::vec![(shifted, IndexMap::Affine(identity_pattern(rank)))],
    );
    let row_sum = build_reduce(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        exponentiated,
        identity_pattern(rank),
        out_map.clone(),
        None,
    );
    let log_sum = build_elementwise(
        program,
        ScalarOp::Logarithm,
        alloc::vec![(row_sum, IndexMap::Affine(identity_pattern(kept.len())))],
    );
    Ok(build_elementwise(
        program,
        ScalarOp::Subtract,
        alloc::vec![
            (shifted, IndexMap::Affine(identity_pattern(rank))),
            (log_sum, IndexMap::Affine(out_map))
        ],
    ))
}

fn transpose_perm(node: &NodeProto<'_>, rank: usize) -> Vec<u16> {
    match find_attr(node, "perm") {
        Some(attribute) if !attribute.ints.is_empty() => {
            attribute.ints.iter().map(|&value| value as u16).collect()
        }
        _ => (0..rank as u16).rev().collect(),
    }
}

/// A merged value's real shape and groups after `perm` reorders its logical
/// axes, and for each real axis the iteration axis that holds it afterwards.
fn permuted_groups(real_shape: &[u64], groups: &[usize], perm: &[u16]) -> MergedLayout {
    let mut inverse = alloc::vec![0u16; real_shape.len()];
    let mut permuted = Vec::with_capacity(real_shape.len());
    for &axis in perm {
        for source in group_range(groups, axis as usize) {
            inverse[source] = permuted.len() as u16;
            permuted.push(real_shape[source]);
        }
    }
    let runs = perm.iter().map(|&axis| groups[axis as usize]).collect();
    (permuted, runs, inverse)
}

/// A merged value transposed permutes its real-axis groups with its logical
/// axes, so the output is again a merged value over the permuted real shape;
/// the identity perm passes the value through unchanged.
fn transpose_flattened(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    input: &Value,
    perm: &[u16],
) -> Result<(), LowerError> {
    require_perm(node, input, perm)?;
    let identity = perm
        .iter()
        .enumerate()
        .all(|(axis, &source)| axis == source as usize);
    let value = if identity {
        input.clone()
    } else {
        permute_merged(program, node, input, perm)?
    };
    extra::bind_value(values, node, value);
    Ok(())
}

fn permute_merged(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: &Value,
    perm: &[u16],
) -> Result<Value, LowerError> {
    let (real_shape, groups) = require_merged(node, input, "transpose")?;
    let (permuted, runs, inverse) = permuted_groups(real_shape, groups, perm);
    let id = copy_permuted(program, node, input.node, real_shape.len(), &inverse)?;
    Ok(Value {
        node: id,
        shape: perm
            .iter()
            .map(|&axis| input.shape[axis as usize])
            .collect(),
        view: None,
        flatten_source: Some((permuted, runs)),
    })
}

fn copy_permuted(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    source: NodeId,
    real_rank: usize,
    inverse: &[u16],
) -> Result<NodeId, LowerError> {
    let dtype = dtype_or_error(program, source, node)?;
    let read = IndexMap::Affine(projection(real_rank as u16, inverse));
    let operands = alloc::vec![(source, read)];
    Ok(build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Identity,
        operands,
    ))
}

fn require_perm(node: &NodeProto<'_>, input: &Value, perm: &[u16]) -> Result<(), LowerError> {
    let rank = input.shape.len();
    let mut seen = alloc::vec![false; rank];
    let valid = perm.len() == rank
        && perm.iter().all(|&axis| {
            seen.get_mut(axis as usize)
                .is_some_and(|slot| !core::mem::replace(slot, true))
        });
    if valid {
        return Ok(());
    }
    let reason = format!(
        "perm {perm:?} is not a permutation of the {rank} axes of the merged operand of shape {:?}",
        input.shape
    );
    Err(extra::reject(node, reason))
}

/// `Transpose(perm)`: a permuted [`IndexMap`] over an
/// [`ScalarOp::Identity`] elementwise op -- no data movement in the
/// algebra, only in whichever backend materializes the result, exactly the
/// "transpose | permute the projected iteration axes" row in
/// `proxima-tensor/src/map.rs`'s own doc table.
fn lower_transpose(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let raw = lookup(values, node, 0)?.clone();
    let rank = raw.shape.len();
    let perm = transpose_perm(node, rank);
    if raw.flatten_source.is_some() {
        return transpose_flattened(program, values, node, &raw, &perm);
    }
    let input = materialize_view(program, node, &raw)?;
    if perm.len() != rank {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason: format!("perm has {} entries, input has rank {rank}", perm.len()),
        });
    }
    let out_shape: Vec<u64> = perm
        .iter()
        .map(|&axis| input.shape[axis as usize])
        .collect();

    // operand axis k (input axis k) is read from iteration axis i where
    // perm[i] == k, i.e. the inverse permutation.
    let mut inverse = alloc::vec![0u16; rank];
    for (destination_axis, &source_axis) in perm.iter().enumerate() {
        inverse[source_axis as usize] = destination_axis as u16;
    }
    let pattern = projection(rank as u16, &inverse);
    let id = build_elementwise(
        program,
        ScalarOp::Identity,
        alloc::vec![(input.node, IndexMap::Affine(pattern))],
    );
    bind_output(values, node, 0, id, out_shape);
    Ok(())
}

/// The dtype of the op that produced `node`, read from the program itself so
/// a generated value takes its dtype from the data it meets (never a default
/// format). `None` only for a node that is not in `program`.
pub(super) fn dtype_of(program: &[Op], node: NodeId) -> Option<DType> {
    program.get(node.0 as usize).map(Op::dtype)
}

/// [`dtype_of`] for a lowering: a missing node is a lowering bug, reported
/// against `proto` rather than answered with a default format.
pub(super) fn dtype_or_error(
    program: &[Op],
    node: NodeId,
    proto: &NodeProto<'_>,
) -> Result<DType, LowerError> {
    dtype_of(program, node).ok_or_else(|| LowerError::UnsupportedShape {
        name: proto.name.to_string(),
        op_type: proto.op_type.to_string(),
        reason: format!("operand node {} has no producing op in the program", node.0),
    })
}

pub(super) fn is_index_tagged(program: &[Op], node: NodeId) -> bool {
    dtype_of(program, node) == Some(DType::INT32)
}

/// Retag `node` as an `IndexMap::Computed` index operand.
// `IndexMap::Computed`'s own doc requires an integer `indices` `DType`.
// Most producers (a graph input feeding `Gather` directly, or
// [`slice_axis_range`]'s own index construction) already tag their
// output `Int32` -- reusing `node` directly there keeps it
// exempt from `cpu::reject_non_float32`'s scan (only a node reachable
// AS a `Computed.indices` reference is exempt, `concat_pair`'s own
// doc). Wrapping it in a re-tagging identity UNCONDITIONALLY would
// strip that exemption from the ORIGINAL node (now an ordinary
// elementwise operand of the wrapper, not itself a `Computed.indices`
// reference) -- the miscompile a lift/lower round trip through an
// already-`Int32` indices producer exposed. So this only wraps a
// producer that is NOT already `Int32` -- [`lower_slice`]'s
// constant-data fallback (materialized `Float32` since its consumer is
// not knowable there, that function's own doc) is the one case that
// needs it.
pub(super) fn as_index(program: &mut Vec<Op>, node: NodeId, rank: usize) -> NodeId {
    if is_index_tagged(program, node) {
        return node;
    }
    build_elementwise_dtype(
        program,
        DType::INT32,
        ScalarOp::Identity,
        alloc::vec![(node, IndexMap::Affine(identity_pattern(rank)))],
    )
}

/// `Gather(data, indices, axis)`: [`IndexMap::Computed`] over
/// [`ScalarOp::Identity`], the same "gather (read-side)" row
/// `proxima-tensor/src/map.rs`'s doc table names and
/// `proxima-tensor/src/spec.rs`'s `embedding_lookup` builds for the
/// `axis=0`, rank-2-table case -- generalized here to any `data` rank, any
/// `indices` rank, and any gather `axis`: the iteration space orders `data`'s
/// leading (pre-axis) axes, then `indices`' own axes, then `data`'s trailing
/// (post-axis) axes -- exactly ONNX's own output shape
/// `data.shape[:axis] + indices.shape + data.shape[axis+1:]` -- so `base`'s
/// entries just shift which iteration axis each non-gathered `data` axis
/// reads from by `indices_rank` once past `axis`.
fn lower_gather(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let data_name = gather_input(node, 0)?;
    if !values.contains_key(data_name) {
        return gather_folded(fold, node, data_name);
    }
    let data = lookup_materialized(program, values, node, 0)?;
    let indices = lookup(values, node, 1)?.clone();
    refuse_flattened(node, &indices)?;
    let axis = gather_axis(node, data.shape.len())?;
    let covered = gather_covered(axis, data.shape.len(), &indices);
    let id = gather_op(program, node, &data, &indices, (axis, &covered))?;
    let output = gathered_value(id, &data, &indices, (axis, &covered));
    extra::bind_value(values, node, output);
    Ok(())
}

fn gathered_value(
    id: NodeId,
    data: &Value,
    indices: &Value,
    (axis, covered): (usize, &[usize]),
) -> Value {
    let mut shape = data.shape[..axis].to_vec();
    shape.extend_from_slice(&indices.shape);
    shape.extend_from_slice(&data.shape[axis + 1..]);
    let view = layout_view(covered, shape.len());
    Value {
        node: id,
        shape,
        view,
        flatten_source: None,
    }
}

fn gather_input<'node>(node: &NodeProto<'node>, index: usize) -> Result<&'node str, LowerError> {
    node.input
        .get(index)
        .copied()
        .ok_or_else(|| LowerError::MissingInput {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            index,
        })
}

/// A gather whose `data` is a lower-time-only array (see `lower_shape`'s
/// doc): no `IndexMap::Computed` op is needed, the gather is an index into
/// the already-known flat element list, done here at lower time.
fn gather_folded(
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    data_name: &str,
) -> Result<(), LowerError> {
    let (data, indices) = folded_gather_inputs(fold, node, data_name)?;
    let wrapped = |raw: ConstantLiteral| {
        let length = data.len() as ConstantLiteral;
        (if raw < 0.0 { raw + length } else { raw }) as usize
    };
    let gathered: Vec<ConstantLiteral> = indices.iter().map(|&raw| data[wrapped(raw)]).collect();
    if let Some(output_name) = node.output.first() {
        fold.constant_arrays
            .insert((*output_name).to_string(), gathered);
        if let Some(&dtype) = fold.constant_dtypes.get(data_name) {
            fold.constant_dtypes
                .insert((*output_name).to_string(), dtype);
        }
    }
    Ok(())
}

fn folded_gather_inputs(
    fold: &FoldState,
    node: &NodeProto<'_>,
    data_name: &str,
) -> Result<(Vec<ConstantLiteral>, Vec<ConstantLiteral>), LowerError> {
    let data = folded_array(fold, data_name).ok_or_else(|| LowerError::UnknownValue {
        name: node.name.to_string(),
        op_type: node.op_type.to_string(),
        value: data_name.to_string(),
    })?;
    let reason = "Gather over a lower-time constant array requires lower-time-constant indices too";
    let indices = folded_array(fold, gather_input(node, 1)?)
        .ok_or_else(|| extra::reject(node, reason.to_string()))?;
    Ok((data, indices))
}

fn gather_axis(node: &NodeProto<'_>, data_rank: usize) -> Result<usize, LowerError> {
    if data_rank == 0 {
        let reason = "Gather requires data of rank >= 1".to_string();
        return Err(extra::reject(node, reason));
    }
    let axis = attr_int(node, "axis").unwrap_or(0);
    let normalized = if axis < 0 {
        axis + data_rank as i64
    } else {
        axis
    };
    if normalized < 0 || normalized as usize >= data_rank {
        let reason = format!("Gather axis {axis} is out of range for data rank {data_rank}");
        return Err(extra::reject(node, reason));
    }
    Ok(normalized as usize)
}

fn real_axis_of(value: &Value, index: usize) -> Option<u16> {
    match &value.view {
        Some(view) => view[index],
        None => Some(index as u16),
    }
}

/// The output axes the gather iterates: every one except an `indices` axis
/// that is virtual in `indices`' view (an `Unsqueeze`-inserted unit axis has
/// no real axis to read, so it is dropped from the iteration space and
/// forwarded as a virtual axis of the output instead).
fn gather_covered(axis: usize, data_rank: usize, indices: &Value) -> Vec<usize> {
    let indices_rank = indices.shape.len();
    (0..data_rank - 1 + indices_rank)
        .filter(|&out_axis| match out_axis.checked_sub(axis) {
            Some(offset) if offset < indices_rank => real_axis_of(indices, offset).is_some(),
            _ => true,
        })
        .collect()
}

fn gather_index_map(axis: usize, indices: &Value, covered: &[usize]) -> IndexPattern {
    let mut real: Vec<(u16, u16)> = (0..indices.shape.len())
        .filter_map(|offset| {
            let real_axis = real_axis_of(indices, offset)?;
            Some((
                real_axis,
                covered.iter().position(|&kept| kept == axis + offset)? as u16,
            ))
        })
        .collect();
    real.sort_by_key(|(real_axis, _)| *real_axis);
    let iter_axes: Vec<u16> = real.into_iter().map(|(_, iter_axis)| iter_axis).collect();
    projection(covered.len() as u16, &iter_axes)
}

fn gather_base_axis(
    data_axis: usize,
    axis: usize,
    indices_rank: usize,
    covered: &[usize],
) -> AxisIndex {
    if data_axis == axis {
        return AxisIndex::default();
    }
    let out_axis = if data_axis < axis {
        data_axis
    } else {
        data_axis - 1 + indices_rank
    };
    let position = covered.iter().position(|&kept| kept == out_axis);
    position.map_or_else(AxisIndex::default, |at| single_term_axis(at as u16))
}

fn gather_base(
    data_rank: usize,
    indices_rank: usize,
    (axis, covered): (usize, &[usize]),
) -> IndexPattern {
    IndexPattern {
        iter_rank: covered.len() as u16,
        axes: (0..data_rank)
            .map(|data_axis| gather_base_axis(data_axis, axis, indices_rank, covered))
            .collect(),
    }
}

fn gather_index_operand(
    program: &mut Vec<Op>,
    indices: NodeId,
    indices_dtype: DType,
    (real_rank, extent): (usize, u64),
) -> NodeId {
    let is_leaf = matches!(program.get(indices.0 as usize), Some(Op::Input { .. }));
    if is_index_tagged(program, indices) && !is_leaf {
        return indices;
    }
    wrap_negative_indices(program, indices, indices_dtype, real_rank, extent)
}

fn gather_op(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    data: &Value,
    indices: &Value,
    (axis, covered): (usize, &[usize]),
) -> Result<NodeId, LowerError> {
    let indices_dtype = dtype_or_error(program, indices.node, node)?;
    let real_rank = (0..indices.shape.len())
        .filter(|&at| real_axis_of(indices, at).is_some())
        .count();
    let extent = data.shape[axis];
    let wrapped = gather_index_operand(program, indices.node, indices_dtype, (real_rank, extent));
    let gathered_map = IndexMap::Computed {
        indices: as_index(program, wrapped, real_rank),
        index_map: gather_index_map(axis, indices, covered),
        base: gather_base(data.shape.len(), indices.shape.len(), (axis, covered)),
        gathered_dim: axis as u16,
    };
    let operands = alloc::vec![(data.node, gathered_map)];
    Ok(build_elementwise(program, ScalarOp::Identity, operands))
}

/// `Unsqueeze(axes)`: inserts a size-1 dimension at each position in `axes`
/// (sorted ascending, matching this crate's own [`crate::lift`] emission).
///
/// Binds a [`Value`] view straight onto the pre-Unsqueeze `node` rather than
/// appending a new `Op` -- see [`Value`]'s own doc for why a standalone
/// single-operand reshape that introduces a genuinely new axis cannot be an
/// `Op::Elementwise` of its own (`shape::infer` requires every iteration
/// axis be pinned by some operand, and a fresh axis has none). This is the
/// inverse of [`crate::lift::lift_graph`]'s `Unsqueeze` prelude for a
/// broadcast operand.
fn lower_unsqueeze(
    _program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input_name = node
        .input
        .first()
        .copied()
        .ok_or_else(|| LowerError::MissingInput {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            index: 0,
        })?;
    if !values.contains_key(input_name) {
        // `Shape`'s output (and anything gathered/unsqueezed from it) never
        // gets a live `Op` -- see `lower_shape`'s own doc -- so an `Unsqueeze`
        // over one just carries the same lower-time array forward under the
        // new output name, unchanged: inserting a logical size-1 axis has no
        // effect on the flat element list this fold-only path tracks.
        let array = fold
            .constant_arrays
            .get(input_name)
            .cloned()
            .ok_or_else(|| LowerError::UnknownValue {
                name: node.name.to_string(),
                op_type: node.op_type.to_string(),
                value: input_name.to_string(),
            })?;
        if let Some(output_name) = node.output.first() {
            fold.constant_arrays
                .insert((*output_name).to_string(), array);
        }
        return Ok(());
    }
    let input = lookup(values, node, 0)?.clone();
    let declared = unsqueeze_axes(node, fold)?;
    let out_rank = input.shape.len() + declared.len();
    let mut axes: Vec<u16> = declared
        .iter()
        .map(|&axis| if axis < 0 { axis + out_rank as i64 } else { axis } as u16)
        .collect();
    axes.sort_unstable();
    let mut out_shape = Vec::with_capacity(out_rank);
    let mut view: Vec<Option<u16>> = Vec::with_capacity(out_rank);
    let mut input_axis = 0usize;
    for position in 0..out_rank as u16 {
        if axes.contains(&position) {
            out_shape.push(1u64);
            view.push(None);
        } else {
            out_shape.push(input.shape[input_axis]);
            let real_axis = match &input.view {
                Some(existing) => existing[input_axis],
                None => Some(input_axis as u16),
            };
            view.push(real_axis);
            input_axis += 1;
        }
    }
    let flatten_source = input
        .flatten_source
        .as_ref()
        .map(|(real_shape, groups)| (real_shape.clone(), unit_runs_inserted(groups, &axes)));
    let view = flatten_source.is_none().then_some(view);
    if let Some(output_name) = node.output.first() {
        values.insert(
            (*output_name).to_string(),
            Value {
                node: input.node,
                shape: out_shape,
                view,
                flatten_source,
            },
        );
    }
    Ok(())
}

/// A merged value's runs with a 0 run (a unit axis over no real axis) at each
/// inserted position: the zero-copy form of `Unsqueeze` on a merged value.
fn unit_runs_inserted(groups: &[usize], axes: &[u16]) -> Vec<usize> {
    let mut remaining = groups.iter().copied();
    (0..groups.len() + axes.len())
        .map(|position| match axes.contains(&(position as u16)) {
            true => 0,
            false => remaining.next().unwrap_or(0),
        })
        .collect()
}

/// `Unsqueeze`'s axes: the second input (opset 13+, a lower-time constant)
/// or the `axes` attribute (earlier opsets).
fn unsqueeze_axes(node: &NodeProto<'_>, fold: &FoldState) -> Result<Vec<i64>, LowerError> {
    if optional_input(node, 1).is_some() {
        return extra::constant_operand(node, fold, 1);
    }
    Ok(attr_ints(node, "axes")
        .map(<[i64]>::to_vec)
        .unwrap_or_default())
}

/// The attribute names `Constant` reads its data from; the spec has exactly
/// one of them per node.
const CONSTANT_VALUE_ATTRIBUTES: [&str; 8] = [
    "value",
    "value_float",
    "value_floats",
    "value_int",
    "value_ints",
    "value_string",
    "value_strings",
    "sparse_value",
];

fn constant_error(node: &NodeProto<'_>, reason: String) -> LowerError {
    LowerError::UnsupportedShape {
        name: node.name.to_string(),
        op_type: node.op_type.to_string(),
        reason,
    }
}

/// The wire `TensorProto.DataType` a `Constant` value attribute carries:
/// the tensor's own `data_type`, `Float` for `value_float(s)`, `Int64` for
/// `value_int(s)`, and the values tensor's for `sparse_value`.
fn constant_data_type(attribute: &AttributeProto<'_>) -> i32 {
    match attribute.name {
        "value" => attribute.t.as_ref().map(|tensor| tensor.data_type),
        "sparse_value" => attribute
            .sparse_tensor
            .as_ref()
            .and_then(|sparse| sparse.values.as_ref())
            .map(|tensor| tensor.data_type),
        "value_int" | "value_ints" => Some(DataType::Int64 as i32),
        _ => None,
    }
    .unwrap_or(DataType::Float as i32)
}

/// The one value attribute of a `Constant` node: `value` is the tensor as
/// stored, `value_float`/`value_int` are rank 0, `value_floats`/`value_ints`
/// rank 1, `sparse_value` is scattered dense ([`sparse_payload`]); the
/// string forms are refused by name.
fn constant_attribute<'node, 'proto>(
    node: &'node NodeProto<'proto>,
) -> Result<&'node AttributeProto<'proto>, LowerError> {
    let present: Vec<&AttributeProto<'_>> = node
        .attribute
        .iter()
        .filter(|attribute| CONSTANT_VALUE_ATTRIBUTES.contains(&attribute.name))
        .collect();
    let [attribute] = present.as_slice() else {
        let names: Vec<&str> = present.iter().map(|attribute| attribute.name).collect();
        return Err(constant_error(
            node,
            format!("Constant node must carry exactly one value attribute, found {names:?}"),
        ));
    };
    Ok(attribute)
}

fn attribute_payload(
    node: &NodeProto<'_>,
    attribute: &AttributeProto<'_>,
) -> Result<(Vec<u64>, Vec<ConstantLiteral>), LowerError> {
    match attribute.name {
        "value" => tensor_payload(node, attribute),
        "value_float" => Ok((Vec::new(), alloc::vec![attribute.f])),
        "value_floats" => Ok((vec_shape(attribute.floats.len()), attribute.floats.clone())),
        "value_int" => Ok((Vec::new(), alloc::vec![attribute.i as ConstantLiteral])),
        "value_ints" => Ok(ints_payload(&attribute.ints)),
        "sparse_value" => sparse_payload(node, attribute),
        name => Err(refused_attribute(node, name)),
    }
}

fn ints_payload(ints: &[i64]) -> (Vec<u64>, Vec<ConstantLiteral>) {
    let elements = ints.iter().map(|&element| element as ConstantLiteral);
    (vec_shape(ints.len()), elements.collect())
}

fn refused_attribute(node: &NodeProto<'_>, name: &str) -> LowerError {
    constant_error(
        node,
        format!("Constant attribute \"{name}\" is not lowered: string tensors are PROXIMAONNX-33"),
    )
}

/// `sparse_value`: the COO `SparseTensorProto` scattered into its dense
/// row-major tensor of shape `dims`, every unlisted position zero. `indices`
/// is `[NNZ]` (flat positions) or `[NNZ, rank]` (coordinate rows).
fn sparse_payload(
    node: &NodeProto<'_>,
    attribute: &AttributeProto<'_>,
) -> Result<(Vec<u64>, Vec<ConstantLiteral>), LowerError> {
    let (values, indices, dims) = sparse_message(node, attribute)?;
    let elements = sparse_numbers(node, values)?;
    let positions = sparse_numbers(node, indices)?;
    let shape = sparse_shape(node, dims)?;
    let width = sparse_row_width(node, &indices.dims, shape.len(), elements.len())?;
    if positions.len() != elements.len() * width {
        return Err(sparse_error(
            node,
            "indices hold a different count than values",
        ));
    }
    let dense = sparse_scatter(node, &shape, &elements, positions.chunks(width))?;
    Ok((shape, dense))
}

type SparseParts<'a, 'b> = (&'a TensorProto<'b>, &'a TensorProto<'b>, &'a [i64]);

fn sparse_message<'a, 'b>(
    node: &NodeProto<'_>,
    attribute: &'a AttributeProto<'b>,
) -> Result<SparseParts<'a, 'b>, LowerError> {
    let parts = attribute.sparse_tensor.as_ref().and_then(|sparse| {
        Some((
            sparse.values.as_ref()?,
            sparse.indices.as_ref()?,
            sparse.dims.as_slice(),
        ))
    });
    parts.ok_or_else(|| sparse_error(node, "needs a SparseTensorProto with values and indices"))
}

fn sparse_scatter<'a>(
    node: &NodeProto<'_>,
    shape: &[u64],
    elements: &[ConstantLiteral],
    rows: impl Iterator<Item = &'a [ConstantLiteral]>,
) -> Result<Vec<ConstantLiteral>, LowerError> {
    let mut dense = alloc::vec![0.0; shape.iter().product::<u64>() as usize];
    for (row, &element) in rows.zip(elements) {
        dense[sparse_flat_position(node, row, shape)?] = element;
    }
    Ok(dense)
}

fn sparse_numbers(
    node: &NodeProto<'_>,
    tensor: &TensorProto<'_>,
) -> Result<Vec<ConstantLiteral>, LowerError> {
    decode_numeric_tensor(tensor).map_err(|_| LowerError::UndecodableInitializer {
        name: node.name.to_string(),
        data_type: tensor.data_type,
    })
}

fn sparse_error(node: &NodeProto<'_>, reason: &str) -> LowerError {
    constant_error(
        node,
        format!("Constant attribute \"sparse_value\" {reason}"),
    )
}

/// The dense extents; a negative extent or an element count that overflows is refused.
fn sparse_shape(node: &NodeProto<'_>, dims: &[i64]) -> Result<Vec<u64>, LowerError> {
    let shape = dims
        .iter()
        .map(|&extent| u64::try_from(extent).ok())
        .collect::<Option<Vec<u64>>>();
    let count = shape.as_ref().and_then(|shape| {
        shape
            .iter()
            .try_fold(1u64, |total, &extent| total.checked_mul(extent))
    });
    match (shape, count) {
        (Some(shape), Some(_)) => Ok(shape),
        _ => Err(sparse_error(
            node,
            "has a negative or overflowing dims entry",
        )),
    }
}

/// Values per stored row: 1 for `[NNZ]` indices, `rank` for `[NNZ, rank]`.
fn sparse_row_width(
    node: &NodeProto<'_>,
    index_dims: &[i64],
    rank: usize,
    stored: usize,
) -> Result<usize, LowerError> {
    match index_dims {
        [count] if *count as usize == stored => Ok(1),
        [count, width] if *count as usize == stored && *width as usize == rank => Ok(rank),
        _ => Err(sparse_error(
            node,
            &format!("indices dims {index_dims:?} are neither [{stored}] nor [{stored}, {rank}]"),
        )),
    }
}

/// Row-major flat position of one stored row: one flat index, or a
/// coordinate per axis; out of range is an error.
fn sparse_flat_position(
    node: &NodeProto<'_>,
    row: &[ConstantLiteral],
    shape: &[u64],
) -> Result<usize, LowerError> {
    let flat_extent = [shape.iter().product::<u64>()];
    let extents = if row.len() == 1 {
        &flat_extent[..]
    } else {
        shape
    };
    let mut flat = 0u64;
    for (&coordinate, &extent) in row.iter().zip(extents) {
        flat = flat * extent + sparse_coordinate(node, coordinate, extent)?;
    }
    Ok(flat as usize)
}

fn sparse_coordinate(
    node: &NodeProto<'_>,
    coordinate: ConstantLiteral,
    extent: u64,
) -> Result<u64, LowerError> {
    if coordinate < 0.0 || coordinate as u64 >= extent {
        return Err(sparse_error(
            node,
            &format!("index {coordinate} is outside extent {extent}"),
        ));
    }
    Ok(coordinate as u64)
}

fn vec_shape(length: usize) -> Vec<u64> {
    alloc::vec![length as u64]
}

fn tensor_payload(
    node: &NodeProto<'_>,
    attribute: &AttributeProto<'_>,
) -> Result<(Vec<u64>, Vec<ConstantLiteral>), LowerError> {
    let tensor = attribute.t.as_ref().ok_or_else(|| {
        constant_error(
            node,
            "Constant node has no \"value\" tensor attribute".to_string(),
        )
    })?;
    let decoded =
        decode_numeric_tensor(tensor).map_err(|_| LowerError::UndecodableInitializer {
            name: node.name.to_string(),
            data_type: tensor.data_type,
        })?;
    Ok((tensor_shape(tensor), decoded))
}

/// `Constant`: the one value attribute ([`constant_attribute`]) is recorded in
/// the fold state whatever its shape, and bound as a live node only when it
/// is a *uniform* tensor value (every element equal), which is exactly the shape
/// [`crate::lift::lift_graph`]'s own `Op::Constant` -> `Constant` node
/// emission produces -- [`Op::Constant`] itself carries a single scalar
/// broadcast across its declared shape, never per-element data.
fn lower_constant(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let attribute = constant_attribute(node)?;
    let (shape, decoded) = attribute_payload(node, attribute)?;
    if let Some(output_name) = node.output.first() {
        fold.constant_dtypes.insert(
            (*output_name).to_string(),
            onnx_dtype_to_op_dtype(constant_data_type(attribute)),
        );
        // recorded unconditionally, whatever the shape, so a `Slice`
        // starts/ends/axes/steps operand (or a `Gather`/`Unsqueeze` chain
        // reading a `Shape` output, see `lower_shape`'s doc) sourced from a
        // per-element `Constant` node is still foldable at lower time even
        // when it is not uniform. `constant_tensor_shapes` carries the
        // ORIGINAL (pre-flattening) rank alongside it -- [`lower_slice`]'s
        // own constant-data fallback is the one reader that needs a real
        // multi-axis shape rather than treating every folded array as flat.
        fold.constant_arrays
            .insert((*output_name).to_string(), decoded.clone());
        fold.constant_tensor_shapes
            .insert((*output_name).to_string(), shape.clone());
    }
    let value = decoded.first().copied().unwrap_or(0.0);
    if decoded.iter().any(|&element| element != value) {
        // A non-uniform tensor has no [`Op::Constant`] representation (it
        // carries a single scalar broadcast, never per-element data -- this
        // function's own doc). It is still fully usable, though: it already
        // sits in `constant_arrays` above, exactly the shape a `Slice`'s
        // static index table (`onnx::Slice`-prefixed `arange`-style position
        // buffers a BERT export folds into a `Constant` node, not a graph
        // initializer) needs. No live `Op` is bound for this output, so a
        // node that actually needs it as a *live tensor* operand (not a
        // lower-time constant) surfaces a precise
        // [`LowerError::UnknownValue`] at its own use site instead of this
        // node erroring pre-emptively for every non-uniform `Constant`,
        // whether or not anything downstream needs it as one.
        return Ok(());
    }
    let id = append(
        program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: shape
                .iter()
                .map(|&extent| Extent::Static(extent as u32))
                .collect(),
            value,
        },
    );
    if let Some(output_name) = node.output.first() {
        // recorded unconditionally (uniform value, whatever the shape) so a
        // downstream `If`/`Loop` condition or trip count sourced from a
        // `Constant` node -- not only a graph initializer -- is still
        // foldable at lower time; see `constant_scalar_value`.
        fold.constant_values
            .insert((*output_name).to_string(), value);
    }
    bind_output(values, node, 0, id, shape);
    Ok(())
}

/// `Where(condition, X, Y)`: elementwise select, numpy-broadcast across all
/// three operands -- the reverse of [`crate::lift::scalar_op_type`]'s own
/// `ScalarOp::Select -> "Where"` emission. Pure dataflow, no subgraph: the
/// same [`ScalarOp::Select`] three-operand composition [`concat_pair`] and
/// [`pad_axis`] already build for their own clamp-and-select shapes.
fn lower_where(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let cond = lookup(values, node, 0)?.clone();
    let lhs = lookup(values, node, 1)?.clone();
    let rhs = lookup(values, node, 2)?.clone();
    lower_pointwise(
        program,
        values,
        node,
        ScalarOp::Select,
        &[&cond, &lhs, &rhs],
    )
}

/// An ONNX optional input: `node.input[index]` is either absent (the list
/// is shorter) or present as an empty string -- both spellings mean "not
/// provided" per the spec (`Loop`'s `M`/`cond` are the running example).
fn optional_input<'node>(node: &'node NodeProto<'_>, index: usize) -> Option<&'node str> {
    match node.input.get(index) {
        Some(&name) if !name.is_empty() => Some(name),
        _ => None,
    }
}

/// A build-time-constant scalar for `name`, if this pass can fold one --
/// either a `Constant` node's recorded uniform value ([`lower_constant`]) or
/// a decoded initializer whose every element agrees (the same "uniform
/// tensor" test [`lower_constant`] itself applies). This is the single test
/// [`lower_if`]/[`lower_loop`] use to decide whether a condition or trip
/// count is a lower-time constant (unrollable) or only known from computed
/// data (the RISC-sufficiency boundary, [`LowerError::DataDependentControlFlow`]).
fn constant_scalar_value(name: &str, fold: &FoldState) -> Option<f32> {
    if let Some(&value) = fold.constant_values.get(name) {
        return Some(value);
    }
    let data = folded_array(fold, name)?;
    let first = *data.first()?;
    data.iter()
        .all(|&element| element == first)
        .then_some(first)
}

/// The full-array generalization of [`constant_scalar_value`]: every
/// per-element (not just uniform) lower-time-known value list this pass can
/// name for `name`, checked in the same "most recently folded wins" order
/// [`lower_shape`]'s `Shape -> Gather -> Unsqueeze -> Slice` chain relies
/// on -- a `Shape`/`Gather`/`Unsqueeze` fold result in `constant_arrays`
/// first, then a `Constant` node's own decoded payload (recorded
/// unconditionally by [`lower_constant`], uniform or not), then a decoded
/// graph initializer.
fn resolve_constant_array(
    name: &str,
    initializer_data: &BTreeMap<String, Vec<f32>>,
    constant_values: &BTreeMap<String, f32>,
    constant_arrays: &BTreeMap<String, Vec<f32>>,
) -> Option<Vec<f32>> {
    if let Some(array) = constant_arrays.get(name) {
        return Some(array.clone());
    }
    if let Some(&value) = constant_values.get(name) {
        return Some(alloc::vec![value]);
    }
    initializer_data.get(name).cloned()
}

fn slice_steps(
    node: &NodeProto<'_>,
    fold: &FoldState,
    count: usize,
) -> Result<Vec<ConstantLiteral>, LowerError> {
    let Some(name) = node.input.get(4).copied().filter(|name| !name.is_empty()) else {
        return Ok(alloc::vec![1.0; count]);
    };
    let tables = (
        &fold.initializer_data,
        &fold.constant_values,
        &fold.constant_arrays,
    );
    resolve_constant_array(name, tables.0, tables.1, tables.2).ok_or_else(|| {
        extra::reject(
            node,
            "Slice steps must be a lower-time constant".to_string(),
        )
    })
}

/// [`resolve_constant_array`] for one of `node`'s own input slots, with
/// [`lower_slice`]'s own [`LowerError::UnsupportedShape`] shape on failure --
/// factored out so both [`lower_slice`]'s constant-tensor and live-tensor
/// branches name the same error for "this Slice operand is not a lower-time
/// constant".
fn resolve_index_operand(
    node: &NodeProto<'_>,
    index: usize,
    initializer_data: &BTreeMap<String, Vec<f32>>,
    constant_values: &BTreeMap<String, f32>,
    constant_arrays: &BTreeMap<String, Vec<f32>>,
    unsupported: &dyn Fn(String) -> LowerError,
) -> Result<Vec<f32>, LowerError> {
    let name = node
        .input
        .get(index)
        .copied()
        .ok_or_else(|| LowerError::MissingInput {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            index,
        })?;
    resolve_constant_array(name, initializer_data, constant_values, constant_arrays).ok_or_else(
        || {
            unsupported(format!(
                "Slice operand at input {index} must be a lower-time constant"
            ))
        },
    )
}

/// A row-major sub-block of `data` (declared shape `shape`): `ranges[axis]`
/// is `(start, length)` into that axis, so `ranges == shape.iter().map(|&e|
/// (0, e))` is the identity slice. [`lower_slice`]'s own constant-data
/// fallback calls this once, having already resolved every axis's window
/// (unmentioned axes default to the identity range) -- see that function's
/// doc for why a genuinely multi-dimensional lower-time-constant tensor
/// (a literal `Constant`-node position-id buffer, not a graph initializer)
/// needs this rather than [`slice_axis_range`], which only narrows one axis
/// of an already-live [`Value`].
fn slice_constant_tensor(
    data: &[ConstantLiteral],
    shape: &[u64],
    ranges: &[SliceWindow],
) -> Vec<ConstantLiteral> {
    let rank = shape.len();
    let mut strides = alloc::vec![1u64; rank];
    for axis in (0..rank.saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    let out_shape: Vec<u64> = ranges.iter().map(|window| window.length).collect();
    let total: u64 = out_shape.iter().product();
    let mut result = Vec::with_capacity(total as usize);
    for linear in 0..total {
        let mut remaining = linear;
        let mut flat = 0i64;
        for axis in 0..rank {
            let out_stride: u64 = out_shape[axis + 1..].iter().product();
            let coordinate = remaining.checked_div(out_stride).unwrap_or(0);
            remaining = remaining.checked_rem(out_stride).unwrap_or(0);
            let source = ranges[axis].start + coordinate as i64 * ranges[axis].step;
            flat += source * strides[axis] as i64;
        }
        result.push(data[flat as usize]);
    }
    result
}

/// One axis of a `Slice`: source position `start + step * i` for output
/// position `i` in `0..length`.
#[derive(Clone, Copy)]
struct SliceWindow {
    start: i64,
    step: i64,
    length: u64,
}

impl SliceWindow {
    fn identity(extent: u64) -> Self {
        Self {
            start: 0,
            step: 1,
            length: extent,
        }
    }

    // ONNX clamps a positive step's bounds to [0, extent] and a negative step's start to
    // [0, extent-1] and end to [-1, extent-1]; the length is ceil((end - start) / step), floored at 0
    fn resolve(
        extent: u64,
        (start, end, step): (ConstantLiteral, ConstantLiteral, ConstantLiteral),
    ) -> Result<Self, String> {
        let step = step as i64;
        if step == 0 {
            return Err("Slice step must not be 0".to_string());
        }
        if extent == 0 {
            return Ok(Self {
                start: 0,
                step,
                length: 0,
            });
        }
        let extent = extent as i64;
        let wrap = |value: ConstantLiteral| {
            let value = value as i64;
            if value < 0 { value + extent } else { value }
        };
        let (low, high) = if step > 0 {
            (0, extent)
        } else {
            (-1, extent - 1)
        };
        let begin = wrap(start).clamp(low.max(0), high);
        let finish = wrap(end).clamp(low, high);
        let span = finish - begin;
        let count = if step > 0 {
            (span + step - 1) / step
        } else {
            (span + step + 1) / step
        };
        Ok(Self {
            start: begin,
            step,
            length: count.max(0) as u64,
        })
    }
}

/// Lowers `subgraph`'s own node list directly into the caller's shared
/// `program`/`values` -- `If`'s `then_branch`/`else_branch` and `Scan`'s/
/// `Loop`'s `body` all carry an ordinary [`GraphProto`] with no outer
/// framing of its own, so recursively driving [`lower_node`] over it is the
/// whole mechanism: every subgraph node that reads an outer-scope value
/// (ONNX's own implicit-capture rule for `If`/`Loop`/`Scan` bodies) finds it
/// already bound in `values`, exactly as if it were one more node in the
/// parent graph. Subgraph-local `initializer`s are out of scope (deferred:
/// a name a subgraph declares as its own initializer, never referenced by
/// an outer node, surfaces as an ordinary [`LowerError::UnknownValue`] the
/// first subgraph node that reads it -- If/Loop/Scan bodies in practice
/// only ever capture outer names or compute fresh ones via `Constant`).
fn lower_subgraph_nodes(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    subgraph: &GraphProto<'_>,
) -> Result<(), LowerError> {
    for (position, node) in subgraph.node.iter().enumerate() {
        lower_in_scope(program, values, fold, &subgraph.node[..position], node)?;
    }
    Ok(())
}

/// [`lower_node`] for a node whose graph's earlier nodes are `scope`; only
/// `Gradient`, which names tensors of that graph, reads it.
fn lower_in_scope(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    scope: &[NodeProto<'_>],
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    if node.op_type == "Gradient" {
        return gradient::lower_gradient(program, values, fold, scope, node);
    }
    lower_node(program, values, fold, node)
}

/// The step an unrolled body takes before each iteration: forgets every name
/// the body's nodes and outputs bound last time, so a folded output is
/// materialized again for this iteration's data instead of reading the
/// previous iteration's leaf. Call it before binding the iteration's inputs.
fn begin_body_iteration(
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    body: &GraphProto<'_>,
) {
    let produced = body
        .node
        .iter()
        .flat_map(|node| node.output.iter().copied());
    let declared = body.output.iter().map(|output| output.name);
    for name in produced.chain(declared) {
        values.remove(name);
        fold.sequences.remove(name);
        fold.absent.remove(name);
    }
}

fn folded_condition(fold: &FoldState, name: &str) -> Option<ConstantLiteral> {
    let single = folded_array(fold, name).filter(|data| data.len() == 1);
    single
        .and_then(|data| data.first().copied())
        .or_else(|| constant_scalar_value(name, fold))
}

fn alias_folded(fold: &mut FoldState, source: &str, target: &str) -> bool {
    let Some(data) = folded_array(fold, source) else {
        return false;
    };
    fold.constant_arrays.insert(target.to_string(), data);
    if let Some(shape) = fold.constant_tensor_shapes.get(source).cloned() {
        fold.constant_tensor_shapes
            .insert(target.to_string(), shape);
    }
    if let Some(dtype) = fold.constant_dtypes.get(source).copied() {
        fold.constant_dtypes.insert(target.to_string(), dtype);
    }
    true
}

fn unknown_if_output(node: &NodeProto<'_>, value: &str) -> LowerError {
    LowerError::UnknownValue {
        name: node.name.to_string(),
        op_type: node.op_type.to_string(),
        value: value.to_string(),
    }
}

fn branch_value(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    name: &str,
) -> Result<Value, LowerError> {
    if !values.contains_key(name)
        && let Some(data) = folded_array(fold, name)
    {
        materialize_folded(program, values, fold, node, name, data)?;
    }
    Ok(lookup_by_name(values, name, node.op_type, node.name)?.clone())
}

fn required_graph_attr<'node>(
    node: &'node NodeProto<'_>,
    name: &str,
) -> Result<&'node GraphProto<'node>, LowerError> {
    find_attr(node, name)
        .and_then(|attribute| attribute.g.as_ref())
        .ok_or_else(|| LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason: format!("{} requires a {name:?} graph attribute", node.op_type),
        })
}

/// `If(cond, then_branch, else_branch)`.
///
/// A build-time-constant `cond` (a graph initializer or a folded
/// `Constant`) picks the branch AT LOWER TIME: only the chosen subgraph is
/// recursively lowered ([`lower_subgraph_nodes`]) and appended to `program`
/// -- the other branch contributes nothing, exactly a compile-time `if`.
///
/// A data-dependent `cond` cannot pick a branch at lower time, but *can*
/// still lower to pure dataflow (Option A from this module's doc): both
/// subgraphs are lowered unconditionally (ONNX subgraphs are pure and
/// side-effect-free, so evaluating both wastes compute, never correctness),
/// and each output position becomes one [`ScalarOp::Select`] over the two
/// branch results. This only works when each output pair is shape-
/// conformable -- if `then_branch` and `else_branch` produce a differently-
/// shaped tensor at the same output position, [`ScalarOp::Select`] has no
/// broadcast that reconciles them, and that is named as
/// [`LowerError::UnsupportedShape`] rather than silently picking one side.
fn lower_if(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let cond_name = node.input.first().ok_or_else(|| LowerError::MissingInput {
        name: node.name.to_string(),
        op_type: node.op_type.to_string(),
        index: 0,
    })?;
    let then_branch = required_graph_attr(node, "then_branch")?;
    let else_branch = required_graph_attr(node, "else_branch")?;

    if let Some(cond_value) = folded_condition(fold, cond_name) {
        let chosen = if cond_value != 0.0 {
            then_branch
        } else {
            else_branch
        };
        lower_subgraph_nodes(program, values, fold, chosen)?;
        for (index, output_name) in node.output.iter().enumerate() {
            let branch_output = chosen.output.get(index).ok_or_else(|| LowerError::UnsupportedShape {
                name: node.name.to_string(),
                op_type: node.op_type.to_string(),
                reason: format!("chosen If branch declares fewer outputs than the If node at position {index}"),
            })?;
            if let Some(elements) = fold.sequences.get(branch_output.name).cloned() {
                fold.sequences.insert((*output_name).to_string(), elements);
            } else if fold.absent.contains(branch_output.name) {
                fold.absent.insert((*output_name).to_string());
            } else if let Some(value) = values.get(branch_output.name).cloned() {
                values.insert((*output_name).to_string(), value);
            } else if !alias_folded(fold, branch_output.name, output_name) {
                return Err(unknown_if_output(node, branch_output.name));
            }
        }
        return Ok(());
    }

    let cond_value = lookup_by_name(values, cond_name, node.op_type, node.name)?.clone();
    lower_subgraph_nodes(program, values, fold, then_branch)?;
    lower_subgraph_nodes(program, values, fold, else_branch)?;
    for index in 0..node.output.len() {
        let then_output =
            then_branch
                .output
                .get(index)
                .ok_or_else(|| LowerError::UnsupportedShape {
                    name: node.name.to_string(),
                    op_type: node.op_type.to_string(),
                    reason: format!(
                        "then_branch declares fewer outputs than the If node at position {index}"
                    ),
                })?;
        let else_output =
            else_branch
                .output
                .get(index)
                .ok_or_else(|| LowerError::UnsupportedShape {
                    name: node.name.to_string(),
                    op_type: node.op_type.to_string(),
                    reason: format!(
                        "else_branch declares fewer outputs than the If node at position {index}"
                    ),
                })?;
        let then_value = branch_value(program, values, fold, node, then_output.name)?;
        let else_value = branch_value(program, values, fold, node, else_output.name)?;
        if then_value.shape != else_value.shape {
            return Err(LowerError::UnsupportedShape {
                name: node.name.to_string(),
                op_type: node.op_type.to_string(),
                reason: format!(
                    "data-dependent If cannot Select between differently-shaped branch outputs at position {index}: then={:?} else={:?}",
                    then_value.shape, else_value.shape
                ),
            });
        }
        let out_shape = then_value.shape.clone();
        let rank = out_shape.len();
        let operands = alloc::vec![
            (
                cond_value.node,
                IndexMap::Affine(operand_pattern(&cond_value, &out_shape))
            ),
            (then_value.node, IndexMap::Affine(identity_pattern(rank))),
            (else_value.node, IndexMap::Affine(identity_pattern(rank))),
        ];
        let id = build_elementwise(program, ScalarOp::Select, operands);
        bind_output(values, node, index, id, out_shape);
    }
    Ok(())
}

/// A fixed (lower-time-known) slice of `value` at `index` along `axis`: that
/// operand axis reads a plain constant `offset` (no `terms`), so it goes
/// through `bounds_check` (`proxima-tensor/src/shape.rs:411`) against
/// `value`'s own resolved extent, and every other axis is a plain
/// projection onto the one-narrower iteration space. This is
/// [`Scan`](lower_scan)'s per-iteration slice -- deliberately not
/// [`IndexMap::Computed`], since `index` is a lower-time constant.
fn slice_axis(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    value: &Value,
    axis: usize,
    index: u64,
) -> Result<Value, LowerError> {
    let dtype = dtype_or_error(program, value.node, node)?;
    let pattern = slice_pattern(value.shape.len(), axis, index);
    let operands = alloc::vec![(value.node, IndexMap::Affine(pattern))];
    let id = build_elementwise_dtype(program, dtype, ScalarOp::Identity, operands);
    let mut shape = value.shape.clone();
    shape.remove(axis);
    Ok(physical_value(id, shape))
}

fn physical_value(node: NodeId, shape: Vec<u64>) -> Value {
    Value {
        node,
        shape,
        view: None,
        flatten_source: None,
    }
}

fn slice_pattern(rank: usize, axis: usize, index: u64) -> IndexPattern {
    let mut kept = 0u16;
    let mut axes = Vec::with_capacity(rank);
    for position in 0..rank {
        let mut entry = AxisIndex::default();
        if position == axis {
            entry.offset = index as i32;
        } else {
            entry.terms = core::iter::once(AxisTerm::projection(kept)).collect();
            kept += 1;
        }
        axes.push(entry);
    }
    IndexPattern {
        iter_rank: kept,
        axes,
    }
}

/// What a `Scan` node declares, read once: the opset-9 form (`batched` is
/// false) or the opset-8 form with a leading `sequence_lens` input and a
/// batch axis on every operand, plus the per-tensor axes and directions.
struct ScanPlan {
    batched: bool,
    state_count: usize,
    input_axes: Vec<i64>,
    input_reverse: Vec<bool>,
    output_axes: Vec<i64>,
    output_reverse: Vec<bool>,
}

struct Scan<'a> {
    node: &'a NodeProto<'a>,
    body: &'a GraphProto<'a>,
    plan: ScanPlan,
}

/// States, then scan outputs, in the node's own output order.
type ScanOutcome = Vec<Value>;

fn scan_refusal(node: &NodeProto<'_>, reason: &str) -> LowerError {
    LowerError::UnsupportedShape {
        name: node.name.to_string(),
        op_type: node.op_type.to_string(),
        reason: format!("Scan {reason}"),
    }
}

fn scan_ints(node: &NodeProto<'_>, name: &str, count: usize) -> Result<Vec<i64>, LowerError> {
    match attr_ints(node, name) {
        None => Ok(alloc::vec![0; count]),
        Some(ints) if ints.len() == count => Ok(ints.to_vec()),
        Some(ints) => Err(scan_refusal(
            node,
            &format!("{name} has {} entries for {count} tensors", ints.len()),
        )),
    }
}

fn scan_directions(
    node: &NodeProto<'_>,
    name: &str,
    count: usize,
) -> Result<Vec<bool>, LowerError> {
    scan_ints(node, name, count)?
        .into_iter()
        .map(|direction| match direction {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(scan_refusal(
                node,
                &format!("{name} entry {other} is neither 0 nor 1"),
            )),
        })
        .collect()
}

fn scan_counts(
    node: &NodeProto<'_>,
    body: &GraphProto<'_>,
) -> Result<(usize, usize, usize), LowerError> {
    let inputs = attr_int(node, "num_scan_inputs").unwrap_or(0).max(0) as usize;
    let states = body.input.len().saturating_sub(inputs);
    let outputs = body.output.len().checked_sub(states);
    match (outputs, node.input.len().checked_sub(body.input.len())) {
        (Some(outputs), Some(0 | 1)) if inputs > 0 && inputs <= body.input.len() => {
            Ok((states, inputs, outputs))
        }
        _ => Err(scan_refusal(
            node,
            "needs num_scan_inputs >= 1 within the body inputs, a body output per state, and node inputs equal to the body inputs (opset 9) or one more (opset 8 sequence_lens)",
        )),
    }
}

fn scan_reject_lengths(node: &NodeProto<'_>, batched: bool) -> Result<(), LowerError> {
    if batched
        && node
            .input
            .first()
            .is_some_and(|lengths| !lengths.is_empty())
    {
        return Err(scan_refusal(
            node,
            "sequence_lens sets a per-batch length known only at run time",
        ));
    }
    Ok(())
}

fn scan_plan(node: &NodeProto<'_>, body: &GraphProto<'_>) -> Result<ScanPlan, LowerError> {
    let (state_count, input_count, output_count) = scan_counts(node, body)?;
    let batched = node.input.len() > body.input.len();
    scan_reject_lengths(node, batched)?;
    let direction = ["scan_input_directions", "directions"][usize::from(batched)];
    Ok(ScanPlan {
        batched,
        state_count,
        input_axes: scan_ints(node, "scan_input_axes", input_count)?,
        input_reverse: scan_directions(node, direction, input_count)?,
        output_axes: scan_ints(node, "scan_output_axes", output_count)?,
        output_reverse: scan_directions(node, "scan_output_directions", output_count)?,
    })
}

fn scan_axis(node: &NodeProto<'_>, axis: i64, rank: usize) -> Result<usize, LowerError> {
    let resolved = if axis < 0 { axis + rank as i64 } else { axis };
    usize::try_from(resolved)
        .ok()
        .filter(|&position| position < rank)
        .ok_or_else(|| {
            scan_refusal(
                node,
                &format!("axis {axis} is out of range for rank {rank}"),
            )
        })
}

fn scan_trip_count(
    node: &NodeProto<'_>,
    plan: &ScanPlan,
    inputs: &[Value],
) -> Result<u64, LowerError> {
    let mut extents = Vec::with_capacity(inputs.len());
    for (input, &axis) in inputs.iter().zip(&plan.input_axes) {
        extents.push(input.shape[scan_axis(node, axis, input.shape.len())?]);
    }
    match extents.first() {
        Some(&trip) if trip > 0 && extents.iter().all(|&extent| extent == trip) => Ok(trip),
        _ => Err(scan_refusal(
            node,
            &format!(
                "scan inputs must share one nonzero extent along their scan axes, got {extents:?}"
            ),
        )),
    }
}

fn scan_position(reverse: bool, iteration: u64, trip: u64) -> u64 {
    if reverse {
        trip - 1 - iteration
    } else {
        iteration
    }
}

fn oriented(mut pieces: Vec<Value>, reverse: bool) -> Vec<Value> {
    if reverse {
        pieces.reverse();
    }
    pieces
}

fn require_physical(node: &NodeProto<'_>, values: &[Value]) -> Result<(), LowerError> {
    if values
        .iter()
        .any(|value| value.view.is_some() || value.flatten_source.is_some())
    {
        return Err(scan_refusal(
            node,
            "reads a tensor held only as a view, which slicing and stacking cannot address",
        ));
    }
    Ok(())
}

fn slice_rows(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    values: &[Value],
    row: u64,
) -> Result<Vec<Value>, LowerError> {
    values
        .iter()
        .map(|value| slice_axis(program, node, value, 0, row))
        .collect()
}

/// Joins `pieces` (all one shape) into one value with a new axis at `axis`:
/// one `Select` per piece over a position mask read along that axis. The
/// mask is what pins the new axis's extent, so no size-1 axis is ever
/// inserted by itself.
fn stack_pieces(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    pieces: &[Value],
    axis: i64,
) -> Result<Value, LowerError> {
    require_physical(node, pieces)?;
    let (first, rest) = pieces
        .split_first()
        .ok_or_else(|| scan_refusal(node, "has no iteration to stack"))?;
    let stacking = Stacking::new(program, node, first, axis, pieces.len())?;
    let id = stacking.fold(program, first, rest);
    Ok(physical_value(id, stacking.shape))
}

struct Stacking {
    dtype: DType,
    iota: NodeId,
    axis: usize,
    shape: Vec<u64>,
}

impl Stacking {
    fn new(
        program: &mut Vec<Op>,
        node: &NodeProto<'_>,
        first: &Value,
        axis: i64,
        count: usize,
    ) -> Result<Self, LowerError> {
        let dtype = dtype_or_error(program, first.node, node)?;
        let axis = scan_axis(node, axis, first.shape.len() + 1)?;
        let iota = position_iota(program, dtype, count);
        let mut shape = first.shape.clone();
        shape.insert(axis, count as u64);
        Ok(Self {
            dtype,
            iota,
            axis,
            shape,
        })
    }

    fn rank(&self) -> u16 {
        self.shape.len() as u16
    }

    fn full_read(&self) -> IndexMap {
        IndexMap::Affine(identity_pattern(self.shape.len()))
    }

    fn piece_read(&self) -> IndexMap {
        let axis = self.axis as u16;
        let kept: Vec<u16> = (0..self.rank())
            .filter(|&position| position != axis)
            .collect();
        IndexMap::Affine(projection(self.rank(), &kept))
    }

    fn fold(&self, program: &mut Vec<Op>, first: &Value, rest: &[Value]) -> NodeId {
        let selector = self.selector(program, 0);
        let mut stacked = self.select(program, selector, first, None);
        for (offset, piece) in rest.iter().enumerate() {
            let selector = self.selector(program, offset + 1);
            stacked = self.select(program, selector, piece, Some(stacked));
        }
        stacked
    }

    fn selector(&self, program: &mut Vec<Op>, position: usize) -> NodeId {
        let wanted = position_constant(program, self.dtype, position);
        let operands = alloc::vec![
            (self.iota, IndexMap::Affine(identity_pattern(1))),
            (wanted, IndexMap::Affine(scalar_broadcast_pattern(1))),
        ];
        build_elementwise_dtype(program, self.dtype, ScalarOp::Equal, operands)
    }

    fn select(
        &self,
        program: &mut Vec<Op>,
        selector: NodeId,
        piece: &Value,
        previous: Option<NodeId>,
    ) -> NodeId {
        let earlier = match previous {
            Some(node) => (node, self.full_read()),
            None => (piece.node, self.piece_read()),
        };
        let mask = (
            selector,
            IndexMap::Affine(projection(self.rank(), &[self.axis as u16])),
        );
        let operands = alloc::vec![mask, (piece.node, self.piece_read()), earlier];
        build_elementwise_dtype(program, self.dtype, ScalarOp::Select, operands)
    }
}

fn position_iota(program: &mut Vec<Op>, dtype: DType, count: usize) -> NodeId {
    let extent = Extent::Static(count as u32);
    append(program, Op::Iota { dtype, extent })
}

fn position_constant(program: &mut Vec<Op>, dtype: DType, position: usize) -> NodeId {
    let value = position as ConstantLiteral;
    append(
        program,
        Op::Constant {
            dtype,
            shape: Vec::new(),
            value,
        },
    )
}

impl<'a> Scan<'a> {
    fn new(node: &'a NodeProto<'a>) -> Result<Self, LowerError> {
        let body = required_graph_attr(node, "body")?;
        Ok(Self {
            node,
            body,
            plan: scan_plan(node, body)?,
        })
    }

    fn operands(
        &self,
        values: &BTreeMap<String, Value>,
    ) -> Result<(Vec<Value>, Vec<Value>), LowerError> {
        let first = usize::from(self.plan.batched);
        let operands = (first..self.node.input.len())
            .map(|index| lookup(values, self.node, index).cloned())
            .collect::<Result<Vec<_>, _>>()?;
        let (states, inputs) = operands.split_at(self.plan.state_count);
        require_physical(self.node, inputs)?;
        Ok((states.to_vec(), inputs.to_vec()))
    }

    fn slices(
        &self,
        program: &mut Vec<Op>,
        inputs: &[Value],
        iteration: u64,
        trip: u64,
    ) -> Result<Vec<Value>, LowerError> {
        let mut slices = Vec::with_capacity(inputs.len());
        for (index, input) in inputs.iter().enumerate() {
            let axis = scan_axis(self.node, self.plan.input_axes[index], input.shape.len())?;
            let position = scan_position(self.plan.input_reverse[index], iteration, trip);
            slices.push(slice_axis(program, self.node, input, axis, position)?);
        }
        Ok(slices)
    }

    fn step(
        &self,
        program: &mut Vec<Op>,
        values: &mut BTreeMap<String, Value>,
        fold: &mut FoldState,
        states: &[Value],
        slices: Vec<Value>,
    ) -> Result<Vec<Value>, LowerError> {
        begin_body_iteration(values, fold, self.body);
        let fed = states.iter().cloned().chain(slices);
        for (input, value) in self.body.input.iter().zip(fed) {
            values.insert(input.name.to_string(), value);
        }
        lower_subgraph_nodes(program, values, fold, self.body)?;
        let read = |output: &ValueInfoProto<'_>| {
            lookup_by_name(values, output.name, "Scan", self.node.name).cloned()
        };
        self.body.output.iter().map(read).collect()
    }

    fn split_outputs(&self, columns: &mut [Vec<Value>], produced: Vec<Value>) -> Vec<Value> {
        let (states, emitted) = produced.split_at(self.plan.state_count);
        for (column, value) in columns.iter_mut().zip(emitted) {
            column.push(value.clone());
        }
        states.to_vec()
    }

    fn stack_columns(
        &self,
        program: &mut Vec<Op>,
        columns: Vec<Vec<Value>>,
    ) -> Result<Vec<Value>, LowerError> {
        columns
            .into_iter()
            .enumerate()
            .map(|(index, column)| {
                let pieces = oriented(column, self.plan.output_reverse[index]);
                stack_pieces(program, self.node, &pieces, self.plan.output_axes[index])
            })
            .collect()
    }

    fn run(
        &self,
        program: &mut Vec<Op>,
        values: &mut BTreeMap<String, Value>,
        fold: &mut FoldState,
        mut states: Vec<Value>,
        inputs: &[Value],
    ) -> Result<ScanOutcome, LowerError> {
        let trip = scan_trip_count(self.node, &self.plan, inputs)?;
        let mut columns = alloc::vec![Vec::new(); self.plan.output_axes.len()];
        for iteration in 0..trip {
            let slices = self.slices(program, inputs, iteration, trip)?;
            let produced = self.step(program, values, fold, &states, slices)?;
            states = self.split_outputs(&mut columns, produced);
        }
        states.extend(self.stack_columns(program, columns)?);
        Ok(states)
    }

    fn run_batched(
        &self,
        program: &mut Vec<Op>,
        values: &mut BTreeMap<String, Value>,
        fold: &mut FoldState,
        (states, inputs): (Vec<Value>, Vec<Value>),
    ) -> Result<ScanOutcome, LowerError> {
        let batch = scan_batch(self.node, &[states.clone(), inputs.clone()].concat())?;
        let mut rows = Vec::new();
        for row in 0..batch {
            let row_states = slice_rows(program, self.node, &states, row)?;
            let row_inputs = slice_rows(program, self.node, &inputs, row)?;
            rows.push(self.run(program, values, fold, row_states, &row_inputs)?);
        }
        stack_rows(program, self.node, &rows)
    }
}

fn stack_rows(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    rows: &[ScanOutcome],
) -> Result<ScanOutcome, LowerError> {
    (0..rows[0].len())
        .map(|column| {
            let pieces: Vec<Value> = rows.iter().map(|row| row[column].clone()).collect();
            stack_pieces(program, node, &pieces, 0)
        })
        .collect()
}

fn scan_batch(node: &NodeProto<'_>, operands: &[Value]) -> Result<u64, LowerError> {
    let leading: Vec<Option<u64>> = operands
        .iter()
        .map(|value| value.shape.first().copied())
        .collect();
    match leading.first() {
        Some(&Some(batch)) if batch > 0 && leading.iter().all(|&extent| extent == Some(batch)) => {
            Ok(batch)
        }
        _ => Err(scan_refusal(
            node,
            "opset 8 operands must share one nonzero leading batch axis",
        )),
    }
}

/// `Scan(initial_state..., scan_input...)` with N state variables, M scan
/// inputs and K scan outputs: `Scan`'s trip count is the extent of its scan
/// inputs along their scan axes ([`Extent::Static`] everywhere in this
/// pass), so it is always unrollable -- `body` is appended once per
/// iteration, each scan input read through [`slice_axis`] (reversed when its
/// direction says so) and each state rebound to the previous iteration's
/// body output. Each scan output is the per-iteration results stacked along
/// its `scan_output_axes` entry ([`stack_pieces`]), reversed when its
/// direction says so. The opset-8 form (leading `sequence_lens`, a batch
/// axis on every operand, `directions`) unrolls the same way once per batch
/// row and stacks the rows along a new leading axis.
///
/// Refused by name: a non-empty `sequence_lens` (a per-row length known only
/// at run time), scan inputs that disagree on their trip count, and an
/// operand held only as a view.
fn lower_scan(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let scan = Scan::new(node)?;
    let operands = scan.operands(values)?;
    let results = if scan.plan.batched {
        scan.run_batched(program, values, fold, operands)?
    } else {
        scan.run(program, values, fold, operands.0, &operands.1)?
    };
    for (name, value) in node.output.iter().zip(results) {
        values.insert((*name).to_string(), value);
    }
    Ok(())
}

/// `Loop(M, cond, v_initial...)`: unrolls exactly `M` iterations when `M` is
/// a lower-time constant ([`constant_scalar_value`]) -- the static-trip-count
/// case, appending `body` once per iteration exactly like [`lower_scan`],
/// each loop-carried dependency rebound to the previous iteration's body
/// output. `body`'s own `cond_out` (its first declared output) is read but
/// never gated on: this lowering's documented, narrow assumption is that a
/// caller supplying a constant `M` intends exactly `M` iterations (ONNX's
/// own spec allows discarding every `cond_out` reference once `max_trip_count`
/// alone determines the loop, the case this lowering restricts to by
/// additionally requiring `cond` be absent or a lower-time-constant `true`).
///
/// # The RISC-sufficiency boundary
///
/// When `M` is absent, or present but not a lower-time constant, or `cond`
/// is present and not a lower-time-constant `true`, the number of iterations
/// depends on values only known once the program *runs* -- there is no
/// unroll-at-lower-time answer, honest or otherwise. A pure-dataflow
/// `Vec<Op>` with backwards-only references (`proxima-tensor/src/op.rs:9-11`)
/// has no runtime branch and no back-edge to fall back to either: every
/// `NodeId` a node reads must already be fully computed earlier in the same
/// fixed-length program, so "run this subprogram again, conditioned on data
/// this subprogram itself produced" has no expression in the algebra. This
/// is named [`LowerError::DataDependentControlFlow`], never a fabricated
/// primitive and never a silently-truncated unroll.
fn lower_loop(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let name = node.name.to_string();
    let op_type = node.op_type.to_string();
    let boundary = |reason: &str| LowerError::DataDependentControlFlow {
        name: name.clone(),
        op_type: op_type.clone(),
        reason: reason.to_string(),
    };

    let trip_count = match optional_input(node, 0) {
        Some(trip_name) => match constant_scalar_value(trip_name, fold) {
            Some(value) => value as u64,
            None => {
                return Err(boundary(
                    "trip count M is only known from computed data, not a lower-time constant",
                ));
            }
        },
        None => {
            return Err(boundary(
                "no trip count M was given, so iteration count depends only on a runtime cond",
            ));
        }
    };
    let cond_name = optional_input(node, 1);
    let mut condition = match cond_name {
        Some(cond_name) => {
            constant_scalar_value(cond_name, fold).ok_or_else(|| boundary(COMPUTED_CONDITION))?
        }
        None => 1.0,
    };
    let trip_count = if condition == 0.0 { 0 } else { trip_count };

    let body = required_graph_attr(node, "body")?;
    let num_state = node.input.len().saturating_sub(2);
    if body.input.len() != num_state + 2 || body.output.len() < num_state + 1 {
        return Err(LowerError::UnsupportedShape {
            name,
            op_type,
            reason: "Loop lowering requires body inputs [iter_num, cond, state...] and outputs [cond_out, state..., scan outputs...] with matching state counts".to_string(),
        });
    }
    let scan_start = num_state + 1;
    let mut scans: Vec<Vec<Value>> = alloc::vec![Vec::new(); body.output.len() - scan_start];

    let mut state: Vec<Carried> = (0..num_state)
        .map(|index| Carried::from_input(values, fold, node, index + 2))
        .collect::<Result<_, _>>()?;

    let counter_dtype = optional_input(node, 0).and_then(|name| fold.constant_dtypes.get(name));
    let counter_dtype = counter_dtype.copied();
    for iteration in 0..trip_count {
        begin_body_iteration(values, fold, body);
        let iteration_value = iteration as f32;
        record_iteration(fold, body.input[0].name, counter_dtype, iteration_value);
        if reads_as_data(body, body.input[0].name) {
            let iter_node = constant_scalar(program, iteration_value);
            values.insert(
                body.input[0].name.to_string(),
                Value {
                    node: iter_node,
                    shape: Vec::new(),
                    view: None,
                    flatten_source: None,
                },
            );
        }
        let cond_dtype = cond_name.and_then(|cond| fold.constant_dtypes.get(cond).copied());
        record_iteration(fold, body.input[1].name, cond_dtype, condition);
        if reads_as_data(body, body.input[1].name) {
            let cond_node = constant_scalar(program, condition);
            values.insert(
                body.input[1].name.to_string(),
                Value {
                    node: cond_node,
                    shape: Vec::new(),
                    view: None,
                    flatten_source: None,
                },
            );
        }
        for (state_index, state_value) in state.iter().enumerate() {
            state_value.bind(values, fold, body.input[state_index + 2].name);
        }
        lower_subgraph_nodes(program, values, fold, body)?;
        state = (0..num_state)
            .map(|index| Carried::from_body_output(values, fold, node, body.output[index + 1].name))
            .collect::<Result<_, _>>()?;
        for (index, pieces) in scans.iter_mut().enumerate() {
            let output = body.output[scan_start + index].name;
            pieces.push(lookup_by_name(values, output, "Loop", node.name)?.clone());
        }
        condition = folded_condition(fold, body.output[0].name)
            .ok_or_else(|| boundary(COMPUTED_CONDITION))?;
        if condition == 0.0 {
            break;
        }
    }
    if scans.iter().any(Vec::is_empty) {
        return Err(boundary(
            "zero iterations leave a scan output with no element to stack",
        ));
    }

    for (index, state_value) in state.iter().enumerate() {
        state_value.publish(values, fold, node, index);
    }
    for (index, pieces) in scans.iter().enumerate() {
        let stacked = stack_pieces(program, node, pieces, 0)?;
        bind_output(values, node, num_state + index, stacked.node, stacked.shape);
    }
    Ok(())
}

/// A `Loop` carried value: a tensor, or a sequence held in the fold state
/// (its elements are the lower-time structure, so the per-iteration rebind
/// moves the element list, not a node).
enum Carried {
    Tensor(Value),
    Sequence(Vec<Value>),
    Absent,
}

impl Carried {
    fn from_input(
        values: &BTreeMap<String, Value>,
        fold: &FoldState,
        node: &NodeProto<'_>,
        index: usize,
    ) -> Result<Self, LowerError> {
        let name = node.input.get(index).copied().unwrap_or_default();
        if fold.absent.contains(name) {
            return Ok(Self::Absent);
        }
        match fold.sequences.get(name) {
            Some(elements) => Ok(Self::Sequence(elements.clone())),
            None => lookup(values, node, index).cloned().map(Self::Tensor),
        }
    }

    fn from_body_output(
        values: &BTreeMap<String, Value>,
        fold: &FoldState,
        node: &NodeProto<'_>,
        name: &str,
    ) -> Result<Self, LowerError> {
        if fold.absent.contains(name) {
            return Ok(Self::Absent);
        }
        match fold.sequences.get(name) {
            Some(elements) => Ok(Self::Sequence(elements.clone())),
            None => lookup_by_name(values, name, "Loop", node.name)
                .cloned()
                .map(Self::Tensor),
        }
    }

    fn bind(&self, values: &mut BTreeMap<String, Value>, fold: &mut FoldState, name: &str) {
        match self {
            Self::Tensor(value) => {
                values.insert(name.to_string(), value.clone());
            }
            Self::Sequence(elements) => {
                fold.sequences.insert(name.to_string(), elements.clone());
            }
            Self::Absent => {
                fold.absent.insert(name.to_string());
            }
        }
    }

    fn publish(
        &self,
        values: &mut BTreeMap<String, Value>,
        fold: &mut FoldState,
        node: &NodeProto<'_>,
        index: usize,
    ) {
        match self {
            Self::Tensor(value) => {
                bind_output(values, node, index, value.node, value.shape.clone());
            }
            Self::Sequence(elements) => {
                if let Some(name) = node.output.get(index) {
                    fold.sequences.insert((*name).to_string(), elements.clone());
                }
            }
            Self::Absent => {
                if let Some(name) = node.output.get(index) {
                    fold.absent.insert((*name).to_string());
                }
            }
        }
    }
}

const COMPUTED_CONDITION: &str = "the Loop's condition is only known from computed data, so iterations may terminate early at runtime";

// a counter only read through value-carrying ops stays a fold, so a Slice bound built from it is lower-time
fn reads_as_data(body: &GraphProto<'_>, name: &str) -> bool {
    body.node
        .iter()
        .any(|node| node.input.contains(&name) && !carries_values(node.op_type))
        || body.output.iter().any(|output| output.name == name)
}

// the body's iteration counter is a lower-time constant of the trip count's own element type
fn record_iteration(
    fold: &mut FoldState,
    name: &str,
    dtype: Option<DType>,
    value: ConstantLiteral,
) {
    fold.constant_arrays
        .insert(name.to_string(), alloc::vec![value]);
    fold.constant_tensor_shapes
        .insert(name.to_string(), Vec::new());
    match dtype {
        Some(dtype) => fold.constant_dtypes.insert(name.to_string(), dtype),
        None => fold.constant_dtypes.remove(name),
    };
}

/// `Pow(base, exponent)` with a lower-time-constant `exponent`: a
/// non-negative integer exponent desugars to repeated [`ScalarOp::Multiply`]
/// (`x^2 = x * x`, the `LayerNorm` variance shape this lowering exists
/// for); `0.5` is [`ScalarOp::SquareRoot`] directly (more accurate than the
/// general path below, and the common case ONNX exporters emit for a
/// standard-deviation `Sqrt`-of-`Pow(x, 0.5)` fusion); every other constant
/// `c` (negative or fractional) is `exp(c * ln(x))`, valid only for a
/// strictly positive `base` -- a domain caveat this lowering documents but
/// cannot check at lower time, since `base` is data, not a constant.
/// A runtime exponent takes [`pow::lower_runtime_exponent`] instead.
fn lower_pow(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let base = lookup(values, node, 0)?.clone();
    let Some(exponent) = pow_exponent(fold, node)? else {
        return pow::lower_runtime_exponent(program, values, fold, node);
    };
    let read = physical_read(node, &[&base])?;
    let id = pow_node(program, node, &read, base.node, exponent)?;
    extra::bind_value(values, node, read.output(id));
    Ok(())
}

// `as i64` round-trips every literal in `0..=64` exactly; `fract` is
// std-only and this tier is `no_std + alloc`
fn pow_node(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    read: &PhysicalRead,
    base: NodeId,
    exponent: ConstantLiteral,
) -> Result<NodeId, LowerError> {
    if exponent == 0.5 {
        let operands = alloc::vec![(base, IndexMap::Affine(read.patterns[0].clone()))];
        Ok(build_elementwise(program, ScalarOp::SquareRoot, operands))
    } else if exponent == (exponent as i64) as ConstantLiteral && (0.0..=64.0).contains(&exponent) {
        pow_by_count(program, node, read, base, exponent as u32)
    } else {
        Ok(pow_by_logarithm(program, read, base, exponent))
    }
}

fn pow_exponent(
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<Option<ConstantLiteral>, LowerError> {
    let name = node
        .input
        .get(1)
        .copied()
        .ok_or_else(|| LowerError::MissingInput {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            index: 1,
        })?;
    Ok(constant_scalar_value(name, fold))
}

/// `base^count`; a zero count is [`ones_of_shape`] over the physical extents
/// in the base's dtype, any other count is [`extra::integer_power`].
fn pow_by_count(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    read: &PhysicalRead,
    base: NodeId,
    count: u32,
) -> Result<NodeId, LowerError> {
    if count == 0 {
        let dtype = dtype_or_error(program, base, node)?;
        return Ok(ones_of_shape(program, dtype, &read.extents));
    }
    Ok(extra::integer_power(
        program,
        base,
        count,
        read.extents.len(),
    ))
}

/// `exp(exponent * ln(base))`, valid for a strictly positive `base` only.
fn pow_by_logarithm(
    program: &mut Vec<Op>,
    read: &PhysicalRead,
    base: NodeId,
    exponent: ConstantLiteral,
) -> NodeId {
    let rank = read.extents.len();
    let logarithm = extra::pointwise(program, ScalarOp::Logarithm, base, rank);
    let scaled = extra::pointwise_constant(program, ScalarOp::Multiply, logarithm, exponent, rank);
    extra::pointwise(program, ScalarOp::Exponential, scaled, rank)
}

/// `Cast(to)`: the target [`DType`] is `to` read through [`element_format`], and
/// the node is [`ScalarOp::Identity`] tagged with it, the conversion node the
/// evaluator's element-row store runs (round a float row, require an integral
/// in-range word for an integer row). A float input cast to an integer first
/// takes [`ScalarOp::Trunc`], per the ONNX Cast spec. A target with no element
/// row is refused by name at evaluate.
fn lower_cast(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let to = attr_int(node, "to")
        .ok_or_else(|| extra::reject(node, "Cast node has no \"to\" attribute".to_string()))?;
    let id = i32::try_from(to)
        .map_err(|_| extra::reject(node, format!("Cast to {to} is not an element type id")))?;
    let dtype = element_format(id)?
        .to_dtype()
        .ok_or(LowerError::UnknownElementType { data_type: id })?;
    let input = narrowed_for_cast(program, node, input, dtype)?;
    retag_input(program, values, node, (&input, dtype))
}

/// The steps ahead of the retag that `Cast` and a float-target `QuantizeLinear`
/// share: the `saturate` policy applied to `input` for `dtype`, in order the
/// power-of-two rounding, [`saturate_float8`], [`overflow_to_nan`] and
/// [`nan_to_sign_code`].
fn narrowed_for_cast(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: Value,
    dtype: DType,
) -> Result<Value, LowerError> {
    refuse_unsaturated(node, dtype)?;
    let input = power_of_two_cast(program, node, input, dtype)?;
    let input = saturate_float8(program, node, input, dtype)?;
    let input = overflow_to_nan(program, node, input, dtype)?;
    nan_to_sign_code(program, node, input, dtype)
}

/// A float layout whose every step is a power of two
/// ([`float_layout_codec::steps_by_powers_of_two`], `E8M0`): ONNX picks the
/// power by the node's `round_mode` (`up` when absent) where the store would
/// take the nearer one. The magnitude, with infinity and NaN on NaN
/// ([`extra::finite_magnitude`]), is narrowed by the layout's own store to a
/// power of two, and [`extra::power_of_two_rounded`] moves it one power by the
/// mode. A result past the layout's largest finite power saturates onto it, or
/// with `saturate=0` becomes NaN, the bound read from the layout's own codec.
/// A binary32 subnormal under `up` lands on the layout's lowest code, where
/// ONNX's reference takes the one above; no node test carries one. Any other
/// target passes through.
fn power_of_two_cast(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: Value,
    dtype: DType,
) -> Result<Value, LowerError> {
    let DType::Layout(layout) = dtype else {
        return Ok(input);
    };
    let float_input = dtype_or_error(program, input.node, node)?.is_float();
    if !float_layout_codec::steps_by_powers_of_two(layout) || !float_input {
        return Ok(input);
    }
    let mode = extra::PowerRounding::parse(node, attr_str(node, "round_mode"))?;
    let read = physical_read(node, &[&input])?;
    let rank = read.extents.len();
    let operand = (input.node, read.patterns[0].clone());
    let magnitude = extra::finite_magnitude(program, operand);
    let stored = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Identity,
        alloc::vec![(magnitude, IndexMap::Affine(identity_pattern(rank)))],
    );
    let rounded = extra::power_of_two_rounded(program, (magnitude, stored), (rank, mode));
    let largest = float_layout_codec::encode(layout.max_normal(), layout);
    let cap = float_layout_codec::decode(largest, layout);
    let result = (rounded, identity_pattern(rank));
    let bounded = if attr_int(node, "saturate") == Some(0) {
        extra::nan_beyond(program, result, cap)
    } else {
        extra::clip_to_bounds(program, result, (0.0, cap))
    };
    Ok(read.output(bounded))
}

/// `saturate=1` (the default) to a signed one-byte float layout whose store
/// does not clamp: `Clip(input, -max_normal, max_normal)` of the target's own
/// layout, so an overflow lands on the bound, `-inf` on `-max_normal`, and NaN
/// stays NaN through [`extra::clip_to_bounds`]. Any other target passes
/// through.
fn saturate_float8(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: Value,
    dtype: DType,
) -> Result<Value, LowerError> {
    let DType::Layout(layout) = dtype else {
        return Ok(input);
    };
    let narrowing = dtype.is_float()
        && dtype.size_bytes() == 1
        && layout.sign == SignEncoding::Magnitude
        && layout.specials != Specials::SaturateOnOverflow
        && attr_int(node, "saturate") != Some(0);
    if !narrowing || !dtype_or_error(program, input.node, node)?.is_float() {
        return Ok(input);
    }
    let read = physical_read(node, &[&input])?;
    let bound = layout.max_normal();
    let operand = (input.node, read.patterns[0].clone());
    let id = extra::clip_to_bounds(program, operand, (-bound, bound));
    Ok(read.output(id))
}

/// `saturate=0` to a float layout with no infinity (`NanOnly`,
/// `FiniteNegZeroNan`): ONNX turns a magnitude the layout cannot round to
/// `max_normal` into NaN, where the store would clamp. The bound is
/// `max_normal` plus half the gap to the next code below it, the largest value
/// that still rounds to `max_normal` under ties-to-even, read from the
/// layout's own codec. Any other target passes through.
fn overflow_to_nan(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: Value,
    dtype: DType,
) -> Result<Value, LowerError> {
    let DType::Layout(layout) = dtype else {
        return Ok(input);
    };
    let no_infinity = matches!(
        layout.specials,
        Specials::NanOnly | Specials::FiniteNegZeroNan
    );
    let unsaturated = attr_int(node, "saturate") == Some(0);
    if !(no_infinity && unsaturated && dtype.is_float())
        || !dtype_or_error(program, input.node, node)?.is_float()
    {
        return Ok(input);
    }
    let read = physical_read(node, &[&input])?;
    let largest = layout.max_normal();
    let code = float_layout_codec::encode(largest, layout);
    let below = float_layout_codec::decode(code.saturating_sub(1), layout);
    let bound = largest + (largest - below) / 2.0;
    let operand = (input.node, read.patterns[0].clone());
    Ok(read.output(extra::nan_beyond(program, operand, bound)))
}

/// A float layout with no NaN encoding (`Specials::None`: E2M1, E3M2): ONNX's
/// reference stores NaN as the sign-only code, the sign bit set over a zero
/// magnitude, which decodes to `-0`. `Cast` there is numpy `astype` into
/// `ml_dtypes.float4_e2m1fn` (onnx 1.23.2 `onnx/reference/ops/op_cast.py:18`
/// and `:34`; `onnx/_mapping.py:104`), where NaN lands on that code, while the
/// codec would saturate it to `max_normal`. The code is the layout's sign bit
/// alone, decoded through [`float_layout_codec::decode`]; any other target
/// passes through.
fn nan_to_sign_code(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: Value,
    dtype: DType,
) -> Result<Value, LowerError> {
    let DType::Layout(layout) = dtype else {
        return Ok(input);
    };
    if !(layout.specials == Specials::None && dtype.is_float())
        || !dtype_or_error(program, input.node, node)?.is_float()
    {
        return Ok(input);
    }
    let read = physical_read(node, &[&input])?;
    let sign_only = 1u32 << (layout.width() - 1);
    let replacement = float_layout_codec::decode(sign_only, layout);
    let operand = (input.node, read.patterns[0].clone());
    Ok(read.output(extra::nan_replaced(program, operand, replacement)))
}

// the store of a saturating layout always clamps, and no node carries an overflow policy yet
fn refuse_unsaturated(node: &NodeProto<'_>, dtype: DType) -> Result<(), LowerError> {
    let saturating = matches!(
        dtype,
        DType::Layout(layout) if layout.specials == Specials::SaturateOnOverflow
    );
    if saturating && attr_int(node, "saturate") == Some(0) {
        let reason = format!("saturate=0 to {dtype:?} needs a per-node overflow policy");
        return Err(extra::reject(node, reason));
    }
    Ok(())
}

// zero-copy: the read covers only real axes (a virtual unit axis would be
// unconstrained) and forwards view and flatten_source over the new dtype.
fn retag_input(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    (input, dtype): (&Value, DType),
) -> Result<(), LowerError> {
    let retagged = retag_with(program, node, (input, dtype), true)?;
    extra::bind_value(values, node, retagged);
    Ok(())
}

// the unbound form of `retag_input`, for an op that composes the retag with more nodes
fn retag_value(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    (input, dtype): (&Value, DType),
) -> Result<Value, LowerError> {
    retag_with(program, node, (input, dtype), false)
}

/// A float cast to an integer layout truncates, then, when `wrap` is set and the
/// layout's range is exact in the source, wraps into that range as ONNX's
/// two's-complement store does (`-9` to int4 is `7`). A range the source cannot
/// hold exactly (a 32-bit integer target) is left to the store.
fn wrapped_truncation(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    (source, dtype): (DType, DType),
    (truncated, rank): (NodeId, usize),
) -> Result<NodeId, LowerError> {
    let Ok((low, high)) = quantize::integer_range(node, dtype, source) else {
        return Ok(truncated);
    };
    let span = high - low + 1.0;
    let pattern = identity_pattern(rank);
    Ok(extra::wrap_into(program, (truncated, pattern), (low, span)))
}

fn retag_with(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    (input, dtype): (&Value, DType),
    wrap: bool,
) -> Result<Value, LowerError> {
    let read = physical_read(node, &[input])?;
    let pattern = IndexMap::Affine(read.patterns[0].clone());
    let source = dtype_or_error(program, input.node, node)?;
    let (operand, pattern) = if source.is_float() && dtype.is_integer() {
        let truncated = build_elementwise_dtype(
            program,
            source,
            ScalarOp::Trunc,
            alloc::vec![(input.node, pattern)],
        );
        let rank = read.extents.len();
        let settled = if wrap {
            wrapped_truncation(program, node, (source, dtype), (truncated, rank))?
        } else {
            truncated
        };
        let identity = IndexMap::Affine(identity_pattern(rank));
        (settled, identity)
    } else {
        (input.node, pattern)
    };
    let id = build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Identity,
        alloc::vec![(operand, pattern)],
    );
    Ok(read.output(id))
}

// the dtype behind input 1 of a `CastLike`
fn like_dtype(
    program: &[Op],
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<DType, LowerError> {
    let name = optional_input(node, 1)
        .ok_or_else(|| extra::reject(node, "CastLike has no like input".to_string()))?;
    declared_dtype(program, values, fold, (node, name))
}

// the dtype of the tensor `name`: its declared wire id through `element_format`, else the
// lowered node's own, else a folded constant's
fn declared_dtype(
    program: &[Op],
    values: &BTreeMap<String, Value>,
    fold: &FoldState,
    (node, name): (&NodeProto<'_>, &str),
) -> Result<DType, LowerError> {
    if let Some(&id) = fold.element_types.get(name) {
        return element_format(id)?
            .to_dtype()
            .ok_or(LowerError::UnknownElementType { data_type: id });
    }
    if let Some(value) = values.get(name) {
        return dtype_or_error(program, value.node, node);
    }
    fold.constant_dtypes.get(name).copied().ok_or_else(|| {
        let reason = format!("{} cannot read the element type of {name:?}: it is neither declared, lowered nor a folded constant", node.op_type);
        extra::reject(node, reason)
    })
}

/// `CastLike` of a lower-time constant: the fold [`integer_fold::fold_cast_to`]
/// does for `Cast`, toward the element `like` declares. A `Pad`'s
/// `constant_value` (`-inf` cast like the mask) is read from the fold state.
fn fold_castlike(
    program: &[Op],
    values: &BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<bool, LowerError> {
    let folded_source = node
        .input
        .first()
        .is_some_and(|source| fold.constant_dtypes.contains_key(*source));
    if node.op_type != "CastLike" || !folded_source {
        return Ok(false);
    }
    let dtype = like_dtype(program, values, fold, node)?;
    integer_fold::fold_cast_to(fold, node, dtype)
}

/// `CastLike(input, like)`: [`lower_cast`]'s retag with the target read from
/// `like`'s declared element type ([`FoldState::element_types`] through
/// [`element_format`]); no dtype is spelled here.
fn lower_castlike(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let dtype = like_dtype(program, values, fold, node)?;
    refuse_unsaturated(node, dtype)?;
    let input = lookup(values, node, 0)?.clone();
    let input = power_of_two_cast(program, node, input, dtype)?;
    let input = saturate_float8(program, node, input, dtype)?;
    let input = overflow_to_nan(program, node, input, dtype)?;
    let input = nan_to_sign_code(program, node, input, dtype)?;
    retag_input(program, values, node, (&input, dtype))
}

/// `Shape(start, end)`: emits `data`'s own already-concrete
/// (post-[`lower_graph_pinned`]-pinning) shape as a lower-time-known value
/// list -- never a live [`Op`], since every extent this pass tracks is
/// already [`Extent::Static`] (this module's own doc on [`Value`]) and so
/// the whole node is a constant fold, not a computation. Recorded into
/// `constant_arrays` rather than bound in `values`: [`lower_gather`]/
/// [`lower_unsqueeze`]/[`lower_slice`] all check that side table first
/// (their own docs), the mechanism a `Shape -> Gather -> Unsqueeze -> Slice`
/// chain -- the exact shape a `Slice`d BERT position-embedding table export
/// produces -- rides through this pass without ever materializing an
/// `Op::Input` leaf for a value only ever consumed as lower-time-constant
/// integers.
fn lower_shape(
    values: &BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let data = lookup(values, node, 0)?;
    let rank = data.shape.len() as i64;
    let start = attr_int(node, "start").unwrap_or(0);
    let end = attr_int(node, "end").unwrap_or(rank);
    let normalize = |value: i64| -> i64 {
        if value < 0 {
            (value + rank).max(0)
        } else {
            value.min(rank)
        }
    };
    let (start, end) = (normalize(start) as usize, normalize(end) as usize);
    let window = data.shape.get(start..end).unwrap_or_default();
    let shape_values: Vec<f32> = window.iter().map(|&extent| extent as f32).collect();
    if let Some(output_name) = node.output.first() {
        fold.constant_arrays
            .insert((*output_name).to_string(), shape_values);
        fold.constant_dtypes
            .insert((*output_name).to_string(), onnx_dtype_to_op_dtype(7));
    }
    Ok(())
}

/// `Slice(data, starts, ends, axes=None, steps=None)` with every index
/// operand a lower-time constant ([`resolve_constant_array`]) -- repeated
/// [`slice_axis_strided`] (the stepped form of [`slice_axis_range`], this
/// module's own per-axis static-window primitive, already used by every
/// grouped convolution's channel split) narrows `data` one axis at a time.
/// `starts`/`ends` are normalized and clamped exactly per the ONNX spec
/// ([`SliceWindow::resolve`], including negative steps): negative
/// indices count from the end, and an out-of-range `ends` entry (ONNX's own
/// "pass `INT64_MAX` for open-ended" convention -- the `Shape -> Gather ->
/// Unsqueeze` chain [`lower_shape`]'s own doc names typically supplies a
/// concrete `sequence_length` here instead, but the clamp covers both)
/// clamps to the axis's own extent rather than erroring. A zero step, or a
/// non-constant `starts`/`ends`/`axes`/`steps`,
/// is a named [`LowerError::UnsupportedShape`] -- see [`lower_pow`]'s own
/// doc for why this pass restricts to the lower-time-constant case rather
/// than inventing a data-dependent slice primitive.
fn lower_slice(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let unsupported = |reason: String| LowerError::UnsupportedShape {
        name: node.name.to_string(),
        op_type: node.op_type.to_string(),
        reason,
    };
    let data_name = node
        .input
        .first()
        .copied()
        .ok_or_else(|| LowerError::MissingInput {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            index: 0,
        })?;

    if !values.contains_key(data_name) {
        // `data` is a per-element `Constant` node's own payload (never
        // materialized as a live `Op` -- see `lower_constant`'s doc), the
        // shape a `Slice` over an `arange`-style position-id buffer a BERT
        // export folds into a `Constant` rather than a graph initializer.
        // The slice is done here, on the flat array, then materialized as an
        // ordinary named `Op::Input` leaf (exactly the shape every graph
        // initializer already takes at the top of `lower_graph_pinned`) so
        // downstream ops that need this as a LIVE operand (a `Gather`'s
        // `indices`, the one consumer this pass has seen) get a real
        // `NodeId`, its data riding in `Lowered.initializers` for
        // `evaluate_named` to bind exactly like any other constant weight.
        let flat = resolve_constant_array(
            data_name,
            &fold.initializer_data,
            &fold.constant_values,
            &fold.constant_arrays,
        )
        .ok_or_else(|| LowerError::UnknownValue {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            value: data_name.to_string(),
        })?;
        let shape = fold
            .constant_tensor_shapes
            .get(data_name)
            .cloned()
            .unwrap_or_else(|| alloc::vec![flat.len() as u64]);
        let starts = resolve_index_operand(
            node,
            1,
            &fold.initializer_data,
            &fold.constant_values,
            &fold.constant_arrays,
            &unsupported,
        )?;
        let ends = resolve_index_operand(
            node,
            2,
            &fold.initializer_data,
            &fold.constant_values,
            &fold.constant_arrays,
            &unsupported,
        )?;
        let axes: Vec<i64> = match node.input.get(3).copied().filter(|name| !name.is_empty()) {
            Some(name) => resolve_constant_array(
                name,
                &fold.initializer_data,
                &fold.constant_values,
                &fold.constant_arrays,
            )
            .ok_or_else(|| unsupported("Slice axes must be a lower-time constant".to_string()))?
            .iter()
            .map(|&value| value as i64)
            .collect(),
            None => (0..starts.len() as i64).collect(),
        };
        let steps = slice_steps(node, fold, starts.len())?;
        if starts.len() != ends.len() || starts.len() != axes.len() {
            return Err(unsupported(
                "Slice starts/ends/axes must all have the same length".to_string(),
            ));
        }
        let mut ranges: Vec<SliceWindow> = shape
            .iter()
            .map(|&extent| SliceWindow::identity(extent))
            .collect();
        for index in 0..starts.len() {
            let raw_axis = axes[index];
            let axis = if raw_axis < 0 {
                (raw_axis + shape.len() as i64) as usize
            } else {
                raw_axis as usize
            };
            let bounds = (starts[index], ends[index], steps[index]);
            ranges[axis] = SliceWindow::resolve(shape[axis], bounds).map_err(&unsupported)?;
        }
        let sliced = slice_constant_tensor(&flat, &shape, &ranges);
        let out_shape: Vec<u64> = ranges.iter().map(|window| window.length).collect();
        let output_name = node
            .output
            .first()
            .ok_or_else(|| unsupported("Slice node declares no output".to_string()))?;
        fold.constant_arrays
            .insert((*output_name).to_string(), sliced.clone());
        if let Some(&dtype) = fold.constant_dtypes.get(data_name) {
            fold.constant_dtypes
                .insert((*output_name).to_string(), dtype);
        }
        let id = bind_folded_leaf(program, fold, output_name, &out_shape, sliced);
        values.insert(
            (*output_name).to_string(),
            Value {
                node: id,
                shape: out_shape,
                view: None,
                flatten_source: None,
            },
        );
        return Ok(());
    }

    let data = lookup_materialized(program, values, node, 0)?;
    let rank = data.shape.len();

    let resolve = |index: usize, what: &str| -> Result<Vec<f32>, LowerError> {
        let name = node
            .input
            .get(index)
            .copied()
            .ok_or_else(|| LowerError::MissingInput {
                name: node.name.to_string(),
                op_type: node.op_type.to_string(),
                index,
            })?;
        resolve_constant_array(
            name,
            &fold.initializer_data,
            &fold.constant_values,
            &fold.constant_arrays,
        )
        .ok_or_else(|| unsupported(format!("Slice {what} must be a lower-time constant")))
    };
    let starts = resolve(1, "starts")?;
    let ends = resolve(2, "ends")?;
    let axes: Vec<i64> = match node.input.get(3).copied().filter(|name| !name.is_empty()) {
        Some(name) => resolve_constant_array(
            name,
            &fold.initializer_data,
            &fold.constant_values,
            &fold.constant_arrays,
        )
        .ok_or_else(|| unsupported("Slice axes must be a lower-time constant".to_string()))?
        .iter()
        .map(|&value| value as i64)
        .collect(),
        None => (0..starts.len() as i64).collect(),
    };
    let steps = slice_steps(node, fold, starts.len())?;
    if starts.len() != ends.len() || starts.len() != axes.len() || starts.len() != steps.len() {
        return Err(unsupported(
            "Slice starts/ends/axes/steps must all have the same length".to_string(),
        ));
    }

    let mut current = data;
    for index in 0..starts.len() {
        let raw_axis = axes[index];
        let axis = if raw_axis < 0 {
            (raw_axis + rank as i64) as usize
        } else {
            raw_axis as usize
        };
        if axis >= current.shape.len() {
            return Err(unsupported(format!(
                "Slice axis {raw_axis} is out of range for rank {rank}"
            )));
        }
        let bounds = (starts[index], ends[index], steps[index]);
        let window = SliceWindow::resolve(current.shape[axis], bounds).map_err(&unsupported)?;
        current = slice_axis_strided(program, &current, axis, window);
    }
    if let Some(output_name) = node.output.first() {
        values.insert((*output_name).to_string(), current);
    }
    Ok(())
}

/// `Dropout` at inference: identity on `data`, with the optional `mask`
/// output bound as an all-true bool of `data`'s shape. `training_mode` (an optional
/// third *input*, opset 12+ -- ONNX's own inference/training discriminator)
/// absent, or present and a lower-time-constant `0`, is accepted; so is a
/// training `Dropout` whose `ratio` is a lower-time-constant exactly `0`
/// (deterministic: output is `data`). A training `Dropout` with a nonzero ratio draws its mask at
/// lower time from its `seed` attribute ([`seeded::lower_training_dropout`]); one with no seed,
/// or a `training_mode` or `ratio` known only at run time, is a named
/// [`LowerError::UnsupportedShape`] rather than a silently different draw.
fn lower_dropout(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let training_mode_active = match optional_input(node, 2) {
        None => false,
        Some(name) => constant_scalar_value(name, fold)
            .map(|value| value != 0.0)
            .unwrap_or(true),
    };
    let zero_ratio = optional_input(node, 1)
        .and_then(|name| constant_scalar_value(name, fold))
        .is_some_and(|ratio| ratio == 0.0);
    if training_mode_active && !zero_ratio {
        return seeded::lower_training_dropout(program, values, fold, node);
    }
    let data = lookup(values, node, 0)?.clone();
    lower_unary(program, values, node, ScalarOp::Identity)?;
    if node.output.get(1).is_none_or(|name| name.is_empty()) {
        return Ok(());
    }
    let carried = dtype_or_error(program, data.node, node)?;
    let ones = ones_of_shape(program, carried, &data.shape);
    let pattern = IndexMap::Affine(identity_pattern(data.shape.len()));
    let mask_dtype = element_dtype(MASK_ELEMENT_TYPE)?;
    let mask = build_elementwise_dtype(
        program,
        mask_dtype,
        ScalarOp::Identity,
        alloc::vec![(ones, pattern)],
    );
    bind_output(values, node, 1, mask, data.shape);
    Ok(())
}

/// `Reshape(data, shape)`: a contiguous reshape -- merge or split of axes --
/// is pure layout, never compute (same element order, reinterpreted
/// extents), so this binds a [`Value`] view straight onto `data`'s node,
/// exactly [`lower_unsqueeze`]'s alias pattern (see [`Value`]'s own doc),
/// rather than an `Op` that would need floor-div/mod to express the
/// merge direction affinely. `shape` must be a decoded initializer (ONNX's
/// own convention for a constant-folded target shape); `0` copies the
/// source extent (unless `allowzero`) and at most one `-1` is inferred from
/// the total element count, both per the ONNX `Reshape` spec.
fn reshape_shape_input(
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<Vec<ConstantLiteral>, LowerError> {
    let name = node.input.get(1).ok_or_else(|| LowerError::MissingInput {
        name: node.name.to_string(),
        op_type: node.op_type.to_string(),
        index: 1,
    })?;
    let tables = (
        &fold.initializer_data,
        &fold.constant_values,
        &fold.constant_arrays,
    );
    resolve_constant_array(name, tables.0, tables.1, tables.2).ok_or_else(|| {
        let reason = "Reshape lowering requires the shape input to be a lower-time constant";
        extra::reject(node, reason.to_string())
    })
}

fn copy_zero_entries(
    node: &NodeProto<'_>,
    input: &Value,
    target: &mut [i64],
) -> Result<(), LowerError> {
    for (axis, value) in target.iter_mut().enumerate().filter(|(_, v)| **v == 0) {
        let copied = input.shape.get(axis).ok_or_else(|| {
            extra::reject(
                node,
                format!("shape entry 0 at axis {axis} has no matching source axis to copy"),
            )
        })?;
        *value = *copied as i64;
    }
    Ok(())
}

fn infer_negative_entry(
    node: &NodeProto<'_>,
    target: &mut [i64],
    total: i64,
) -> Result<(), LowerError> {
    let slots = target.iter().filter(|&&value| value == -1).count();
    if slots > 1 {
        let reason = "Reshape shape has more than one -1 entry";
        return Err(extra::reject(node, reason.to_string()));
    }
    let known: i64 = target.iter().filter(|&&value| value != -1).product();
    let inferred = if known == 0 { 0 } else { total / known };
    target
        .iter_mut()
        .filter(|value| **value == -1)
        .for_each(|value| *value = inferred);
    Ok(())
}

fn reshape_target(
    node: &NodeProto<'_>,
    fold: &FoldState,
    input: &Value,
) -> Result<Vec<u64>, LowerError> {
    let allowzero = attr_int(node, "allowzero").unwrap_or(0) != 0;
    let shape_data = reshape_shape_input(fold, node)?;
    let mut target: Vec<i64> = shape_data.iter().map(|&value| value as i64).collect();
    if !allowzero {
        copy_zero_entries(node, input, &mut target)?;
    }
    let total: i64 = input.shape.iter().product::<u64>() as i64;
    infer_negative_entry(node, &mut target, total)?;
    let out_shape: Vec<u64> = target.iter().map(|&value| value as u64).collect();
    require_element_count(node, &out_shape, total)?;
    Ok(out_shape)
}

fn require_element_count(
    node: &NodeProto<'_>,
    out_shape: &[u64],
    total: i64,
) -> Result<(), LowerError> {
    if out_shape.iter().product::<u64>() as i64 == total {
        return Ok(());
    }
    let reason = format!("Reshape target element count does not match source ({total} elements)");
    Err(extra::reject(node, reason))
}

/// A real-axis merge has no affine read to materialize with, so it is
/// deferred as a `flatten_source` for the consumer that widens over the real axes.
fn reshape_value(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: Value,
    out_shape: Vec<u64>,
    composed: Option<Vec<Option<u16>>>,
) -> Result<Value, LowerError> {
    if input.shape.contains(&0) {
        return Ok(plain_value(input.node, out_shape));
    }
    if input.view.is_some() {
        return Ok(viewed_value(&input, out_shape, composed));
    }
    if input.shape == out_shape {
        return Ok(plain_value(input.node, out_shape));
    }
    reshape_split_or_merged(program, node, &input, out_shape)
}

fn viewed_value(input: &Value, out_shape: Vec<u64>, composed: Option<Vec<Option<u16>>>) -> Value {
    Value {
        node: input.node,
        shape: out_shape,
        view: composed,
        flatten_source: None,
    }
}

fn reshape_split_or_merged(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: &Value,
    out_shape: Vec<u64>,
) -> Result<Value, LowerError> {
    let Some(flatten_source) = reshape_merge_boundary(&input.shape, &out_shape) else {
        return movement::reshape_axis_runs(program, node, input, &out_shape);
    };
    Ok(Value {
        node: input.node,
        shape: out_shape,
        view: None,
        flatten_source: Some(flatten_source),
    })
}

fn lower_reshape(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let out_shape = reshape_target(node, fold, &input)?;
    let (input, composed) = reshape_source(program, node, input, &out_shape)?;
    let value = reshape_value(program, node, input, out_shape, composed)?;
    extra::bind_value(values, node, value);
    Ok(())
}

fn real_extents(value: &Value, view: &[Option<u16>]) -> Vec<(u64, u16)> {
    let pairs = value.shape.iter().zip(view);
    pairs
        .filter_map(|(&extent, axis)| Some((extent, (*axis)?)))
        .collect()
}

/// Recomposes `value.view` (see [`Value`]'s own doc) across a reshape to
/// `out_shape`, so a `Reshape`/`Flatten` chained after an `Unsqueeze` keeps
/// addressing the real producing node correctly instead of silently
/// treating the post-Unsqueeze logical shape as if it were the node's real
/// physical shape (the miscompile this closes).
///
/// `view` is `None`-per-axis for every *virtual*, Unsqueeze-inserted size-1
/// axis; `Some(real_axis)` axes are 1:1 with `value.node`'s own real shape,
/// in the same order (Unsqueeze only ever inserts, never reorders). Because
/// a virtual axis has extent 1, dropping it from -- or inserting it into --
/// the logical shape can never change row-major element order, so the
/// output's view can be rebuilt with a two-pointer walk over `value`'s real
/// (view-stripped) shape and `out_shape`: matching extents advance both
/// pointers and copy the real axis across, an output extent of `1` is a
/// fresh virtual axis, and a real axis that no output axis matches (a dropped, merged
/// or split real axis, unit or not) cannot be named by this single-axis view
/// representation, so it is `None` and [`reshape_source`] materializes.
fn compose_reshape_view(value: &Value, out_shape: &[u64]) -> Option<Option<Vec<Option<u16>>>> {
    let Some(view) = &value.view else {
        return Some(None);
    };
    let mut pending = real_extents(value, view).into_iter().peekable();
    let new_view = out_shape
        .iter()
        .map(
            |&extent| match pending.next_if(|(real_extent, _)| *real_extent == extent) {
                Some((_, axis)) => Some(Some(axis)),
                None if extent == 1 => Some(None),
                None => None,
            },
        )
        .collect::<Option<Vec<Option<u16>>>>()?;
    pending.next().is_none().then_some(Some(new_view))
}

/// Per real axis of a viewed value, the output axis it keeps; `None` for a real
/// unit axis `out_shape` drops. `None` overall when a non-unit real axis is
/// merged or split, which no read of the real node can express.
fn unit_drop_plan(real: &[(u64, u16)], out_shape: &[u64]) -> Option<Vec<Option<usize>>> {
    let mut next = 0;
    let mut plan = Vec::new();
    for &(extent, _) in real {
        let unit_gap = out_shape[next..].iter().take_while(|&&out| out == 1);
        next += unit_gap.count() * usize::from(extent != 1);
        if out_shape.get(next) == Some(&extent) {
            plan.push(Some(next));
            next += 1;
        } else if extent == 1 {
            plan.push(None);
        } else {
            return None;
        }
    }
    out_shape[next..]
        .iter()
        .all(|&extent| extent == 1)
        .then_some(plan)
}

fn unit_drop_pattern(plan: &[Option<usize>], kept: &[usize]) -> IndexPattern {
    let axis_of = |slot: &Option<usize>| {
        let position = slot.and_then(|out| kept.iter().position(|&axis| axis == out));
        position.map_or_else(AxisIndex::default, |at| single_term_axis(at as u16))
    };
    IndexPattern {
        iter_rank: kept.len() as u16,
        axes: plan.iter().map(axis_of).collect(),
    }
}

/// Copies `input`'s real axes into a new node that omits the real unit axes
/// `out_shape` drops, the way `extra::lower_squeeze` materializes a dropped
/// real axis; the output axes no real axis feeds stay virtual.
fn drop_real_unit_axes(program: &mut Vec<Op>, input: &Value, out_shape: &[u64]) -> Option<Value> {
    let real = real_extents(input, input.view.as_ref()?);
    let plan = unit_drop_plan(&real, out_shape)?;
    let kept: Vec<usize> = plan.iter().flatten().copied().collect();
    let pattern = unit_drop_pattern(&plan, &kept);
    let operands = alloc::vec![(input.node, IndexMap::Affine(pattern))];
    let node = build_elementwise(program, ScalarOp::Identity, operands);
    let view = layout_view(&kept, out_shape.len());
    Some(Value {
        node,
        shape: out_shape.to_vec(),
        view,
        flatten_source: None,
    })
}

/// The view a reshape leaves on its output: `None` when every axis is real.
type ReshapedView = Option<Vec<Option<u16>>>;

/// A reshape's source and the view it composes: `input` itself when its view
/// carries across the new shape, the [`drop_real_unit_axes`] copy when only
/// real unit axes go, and the [`materialize_view`] copy when a non-unit real
/// axis would merge or split -- a view never drops a real axis. An already
/// merged input is copied first, since its logical shape is not its real one.
fn reshape_source(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: Value,
    out_shape: &[u64],
) -> Result<(Value, ReshapedView), LowerError> {
    let input = if input.flatten_source.is_some() {
        materialize_merged(program, node, &input)?
    } else {
        input
    };
    if let Some(view) = compose_reshape_view(&input, out_shape) {
        return Ok((input, view));
    }
    copy_for_reshape(program, node, &input, out_shape)
}

fn copy_for_reshape(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    input: &Value,
    out_shape: &[u64],
) -> Result<(Value, ReshapedView), LowerError> {
    let copy = match drop_real_unit_axes(program, input, out_shape) {
        Some(copy) => copy,
        None => materialize_view(program, node, input)?,
    };
    let view = copy.view.clone();
    Ok((copy, view))
}

/// `Flatten(axis)`: the two-axis special case of a contiguous reshape --
/// `[prod(dims[:axis]), prod(dims[axis:])]` -- computed straight from the
/// already-known source shape, no `shape` input to decode. Same view-alias
/// treatment as [`lower_reshape`]: layout, not compute.
fn flatten_split(node: &NodeProto<'_>, axis: i64, rank: usize) -> Result<usize, LowerError> {
    let normalized = if axis < 0 { axis + rank as i64 } else { axis };
    if normalized < 0 || normalized as usize > rank {
        let reason = format!("Flatten axis {axis} is out of range for rank {rank}");
        return Err(extra::reject(node, reason));
    }
    Ok(normalized as usize)
}

fn lower_flatten(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    let axis = attr_int(node, "axis").unwrap_or(1);
    let split = flatten_split(node, axis, input.shape.len())?;
    let leading: u64 = input.shape[..split].iter().product();
    let trailing: u64 = input.shape[split..].iter().product();
    let out_shape = alloc::vec![leading, trailing];
    let (input, view) = reshape_source(program, node, input, &out_shape)?;
    let value = flatten_value(input, out_shape, view, split);
    extra::bind_value(values, node, value);
    Ok(())
}

fn flatten_value(
    input: Value,
    out_shape: Vec<u64>,
    view: Option<Vec<Option<u16>>>,
    split: usize,
) -> Value {
    // merging real non-1 axes has no view: the consumer reads them at the real rank
    let merged = input.view.is_none() && input.shape != out_shape;
    let groups = alloc::vec![split, input.shape.len() - split];
    let flatten_source = merged.then(|| (input.shape.clone(), groups));
    Value {
        node: input.node,
        shape: out_shape,
        view,
        flatten_source,
    }
}

/// Whether `node`'s `axis` names axis 0 of its folded operands: a negative
/// axis counts from the first operand's folded rank (rank 1 when no shape is
/// declared, the form a `Split` or `Shape` result takes).
fn folds_along_axis_zero(fold: &FoldState, node: &NodeProto<'_>) -> bool {
    let rank = node
        .input
        .first()
        .and_then(|name| fold.constant_tensor_shapes.get(*name))
        .map_or(0, Vec::len)
        .max(1) as i64;
    attr_int(node, "axis").is_some_and(|axis| axis == 0 || axis == -rank)
}

/// `Concat(inputs..., axis)`: folded pairwise (`concat(a, b, c) =
/// concat(concat(a, b), c)`), each pairwise step a "clamped select" -- the
/// deferred doc's own sketch. Neither operand can be addressed by a plain
/// affine pattern along the concat axis (`lhs`'s valid range ends before
/// `rhs`'s begins), so each side reads through [`IndexMap::Computed`] with a
/// *clamped* index (`Minimum`/`Maximum` composing the position [`Op::Iota`]
/// down into that operand's own valid range -- never out of bounds), and
/// [`ScalarOp::Select`] picks the correct side by comparing the raw
/// (unclamped) position against `lhs`'s extent. This is the same `Computed`
/// mechanism [`lower_gather`] uses, generalized from an externally supplied
/// index to a locally computed one.
fn lower_concat(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    if node.input.len() < 2 {
        return Err(LowerError::MissingInput {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            index: 1,
        });
    }
    // Every operand a lower-time-constant array (the `Unsqueeze`d
    // `Shape`/`Gather` results a BERT reshape's target-dims `Concat`
    // assembles, [`lower_shape`]'s own doc names the chain) -- flatten
    // them in operand order, never a live `Op`, exactly [`lower_shape`]/
    // [`lower_gather`]'s own fold-only path. The gate is "every operand
    // resolves", not "the first is fold-only": a reshape's target dims can
    // open on a uniform `Constant` node, which also has a live leaf.
    // a flat append equals Concat only along axis 0; a missing axis never folds
    let resolved: Option<Vec<Vec<_>>> = folds_along_axis_zero(fold, node)
        .then(|| {
            node.input
                .iter()
                .map(|name| {
                    resolve_constant_array(
                        name,
                        &fold.initializer_data,
                        &fold.constant_values,
                        &fold.constant_arrays,
                    )
                })
                .collect()
        })
        .flatten();
    if let Some(parts) = resolved {
        let flat: Vec<_> = parts.into_iter().flatten().collect();
        if let Some(output_name) = node.output.first() {
            fold.constant_arrays
                .insert((*output_name).to_string(), flat);
        }
        let fold_only = node.input.iter().any(|name| !values.contains_key(*name));
        if fold_only {
            return Ok(());
        }
    }
    let first = lookup_materialized(program, values, node, 0)?;
    let rank = first.shape.len();
    let axis = attr_int(node, "axis").ok_or_else(|| LowerError::UnsupportedShape {
        name: node.name.to_string(),
        op_type: node.op_type.to_string(),
        reason: "Concat requires an axis attribute".to_string(),
    })?;
    let normalized_axis = if axis < 0 { axis + rank as i64 } else { axis };
    if normalized_axis < 0 || normalized_axis as usize >= rank {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason: format!("Concat axis {axis} is out of range for rank {rank}"),
        });
    }
    let axis = normalized_axis as usize;

    let mut accumulator = first;
    for index in 1..node.input.len() {
        let next = lookup_materialized(program, values, node, index)?;
        accumulator = concat_pair(program, node, &accumulator, &next, axis)?;
    }
    bind_output(values, node, 0, accumulator.node, accumulator.shape);
    Ok(())
}

fn build_elementwise_dtype(
    program: &mut Vec<Op>,
    dtype: DType,
    body: ScalarOp,
    operands: Vec<(NodeId, IndexMap)>,
) -> NodeId {
    append(
        program,
        Op::Elementwise {
            dtype,
            body,
            operands,
            name: None,
        },
    )
}

/// ONNX `Gather` indices lie in `[-extent, extent - 1]`, negatives counted
/// from the end: `Select(0 > idx, idx + extent, idx)` in the index's own
/// dtype, which [`as_index`] then tags for [`IndexMap::Computed`]. An index
/// still out of range after wrapping stays the evaluator's error.
fn wrap_negative_indices(
    program: &mut Vec<Op>,
    indices: NodeId,
    indices_dtype: DType,
    indices_rank: usize,
    extent: u64,
) -> NodeId {
    let negative = indices_below_zero(program, indices, indices_rank);
    let shifted = indices_plus_extent(program, indices, indices_rank, extent);
    let read = || IndexMap::Affine(identity_pattern(indices_rank));
    build_elementwise_dtype(
        program,
        indices_dtype,
        ScalarOp::Select,
        alloc::vec![(negative, read()), (shifted, read()), (indices, read())],
    )
}

fn indices_below_zero(program: &mut Vec<Op>, indices: NodeId, indices_rank: usize) -> NodeId {
    let zero = constant_scalar(program, 0.0);
    build_elementwise(
        program,
        ScalarOp::Greater,
        alloc::vec![
            (
                zero,
                IndexMap::Affine(scalar_broadcast_pattern(indices_rank))
            ),
            (indices, IndexMap::Affine(identity_pattern(indices_rank))),
        ],
    )
}

fn indices_plus_extent(
    program: &mut Vec<Op>,
    indices: NodeId,
    indices_rank: usize,
    extent: u64,
) -> NodeId {
    let extent_const = constant_scalar(program, extent as _);
    build_elementwise(
        program,
        ScalarOp::Add,
        alloc::vec![
            (indices, IndexMap::Affine(identity_pattern(indices_rank))),
            (
                extent_const,
                IndexMap::Affine(scalar_broadcast_pattern(indices_rank))
            ),
        ],
    )
}

fn concat_pair(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    lhs: &Value,
    rhs: &Value,
    axis: usize,
) -> Result<Value, LowerError> {
    let rank = lhs.shape.len();
    if rhs.shape.len() != rank {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason: "Concat inputs must share rank".to_string(),
        });
    }
    let axis_u16 = axis as u16;
    let out_rank = rank as u16;
    let lhs_extent = lhs.shape[axis];
    let rhs_extent = rhs.shape[axis];
    // an empty operand contributes no lanes, and its clamped gather index (-1) has nothing to read
    if rhs_extent == 0 {
        return Ok(lhs.clone());
    }
    if lhs_extent == 0 {
        return Ok(rhs.clone());
    }
    let out_extent = lhs_extent + rhs_extent;
    let mut out_shape = lhs.shape.clone();
    out_shape[axis] = out_extent;

    // Only the two nodes bound directly as a `Computed::indices` reference
    // below (`lhs_index`/`rhs_index`) need an integer `DType` tag --
    // `cpu::reject_non_float32` only exempts nodes reachable that way, so
    // every node feeding *into* them (still exact-integer-valued f32
    // arithmetic under the hood, per this crate's own "every buffer is f32"
    // convention) stays tagged `Float32`.
    let position = append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(out_extent as u32),
        },
    );
    let lhs_extent_const = constant_scalar(program, lhs_extent as f32);
    let zero_const = constant_scalar(program, 0.0);
    let lhs_extent_minus1_const = constant_scalar(program, lhs_extent as f32 - 1.0);
    let rhs_extent_minus1_const = constant_scalar(program, rhs_extent as f32 - 1.0);

    let lhs_index = build_elementwise_dtype(
        program,
        DType::INT32,
        ScalarOp::Minimum,
        alloc::vec![
            (position, IndexMap::Affine(identity_pattern(1))),
            (
                lhs_extent_minus1_const,
                IndexMap::Affine(scalar_broadcast_pattern(1))
            )
        ],
    );
    let position_minus_lhs = build_elementwise(
        program,
        ScalarOp::Subtract,
        alloc::vec![
            (position, IndexMap::Affine(identity_pattern(1))),
            (
                lhs_extent_const,
                IndexMap::Affine(scalar_broadcast_pattern(1))
            )
        ],
    );
    let position_minus_lhs_floored = build_elementwise(
        program,
        ScalarOp::Maximum,
        alloc::vec![
            (position_minus_lhs, IndexMap::Affine(identity_pattern(1))),
            (zero_const, IndexMap::Affine(scalar_broadcast_pattern(1)))
        ],
    );
    let rhs_index = build_elementwise_dtype(
        program,
        DType::INT32,
        ScalarOp::Minimum,
        alloc::vec![
            (
                position_minus_lhs_floored,
                IndexMap::Affine(identity_pattern(1))
            ),
            (
                rhs_extent_minus1_const,
                IndexMap::Affine(scalar_broadcast_pattern(1))
            )
        ],
    );
    let cond = build_elementwise(
        program,
        ScalarOp::Greater,
        alloc::vec![
            (
                lhs_extent_const,
                IndexMap::Affine(scalar_broadcast_pattern(1))
            ),
            (position, IndexMap::Affine(identity_pattern(1)))
        ],
    );

    let index_map_pattern = projection(out_rank, &[axis_u16]);
    let base = concat_base_pattern(out_rank, rank, axis);

    let lhs_gathered_map = IndexMap::Computed {
        indices: lhs_index,
        index_map: index_map_pattern.clone(),
        base: base.clone(),
        gathered_dim: axis_u16,
    };
    let lhs_gathered = append(
        program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Identity,
            operands: alloc::vec![(lhs.node, lhs_gathered_map)],
            name: None,
        },
    );

    let rhs_gathered_map = IndexMap::Computed {
        indices: rhs_index,
        index_map: index_map_pattern,
        base,
        gathered_dim: axis_u16,
    };
    let rhs_gathered = append(
        program,
        Op::Elementwise {
            dtype: DType::FLOAT32,
            body: ScalarOp::Identity,
            operands: alloc::vec![(rhs.node, rhs_gathered_map)],
            name: None,
        },
    );

    let id = build_elementwise(
        program,
        ScalarOp::Select,
        alloc::vec![
            (cond, IndexMap::Affine(projection(out_rank, &[axis_u16]))),
            (lhs_gathered, IndexMap::Affine(identity_pattern(rank))),
            (rhs_gathered, IndexMap::Affine(identity_pattern(rank))),
        ],
    );
    Ok(Value {
        node: id,
        shape: out_shape,
        view: None,
        flatten_source: None,
    })
}

/// A `Computed` gather's `base` pattern for a concat operand: every axis but
/// `axis` reads its own iteration axis directly (the two concat operands
/// share every non-concat extent), `axis` itself is unused (the fetched,
/// clamped index supplies it instead) -- the same shape [`lower_gather`]'s
/// own `base_axes` construction builds.
fn concat_base_pattern(iter_rank: u16, rank: usize, skip_axis: usize) -> IndexPattern {
    let axes = (0..rank)
        .map(|data_axis| {
            if data_axis == skip_axis {
                AxisIndex::default()
            } else {
                AxisIndex {
                    terms: core::iter::once(AxisTerm::projection(data_axis as u16)).collect(),
                    offset: 0,
                    len: None,
                }
            }
        })
        .collect();
    IndexPattern { iter_rank, axes }
}

fn attr_str<'node>(node: &'node NodeProto<'_>, name: &str) -> Option<&'node [u8]> {
    find_attr(node, name).map(|attribute| attribute.s)
}

fn attr_ints_or(node: &NodeProto<'_>, name: &str, default: &[i64]) -> Vec<i64> {
    attr_ints(node, name)
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| default.to_vec())
}

/// Zero- (or `fill`-) pads one axis of `value` by `(before, after)` --
/// `Conv`/`MaxPool`/`AveragePool`'s `pads` attribute. This is
/// [`concat_pair`]'s clamp-and-select shape with one real operand instead of
/// two: an [`Op::Iota`] position, shifted and clamped into the source's
/// valid range for an [`IndexMap::Computed`] gather, and a `Greater`-built
/// validity mask that [`ScalarOp::Select`] routes between the gathered value
/// and `fill`.
///
/// A negative-offset [`AxisIndex`] cannot spell this directly:
/// `shape::infer`'s `unify_iteration_space` rejects an out-of-bounds read at
/// the iteration space's own zero origin (`specs/conv2d.toml`'s header
/// documents this empirically), so the padded region must be a real,
/// zero-origined operand before any window reads it.
fn pad_axis(
    program: &mut Vec<Op>,
    value: &Value,
    axis: usize,
    before: u64,
    after: u64,
    fill: f32,
) -> Value {
    if before == 0 && after == 0 {
        return value.clone();
    }
    let rank = value.shape.len();
    let rank_u16 = rank as u16;
    let extent = value.shape[axis];
    let out_extent = extent + before + after;
    let mut out_shape = value.shape.clone();
    out_shape[axis] = out_extent;

    let position = append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(out_extent as u32),
        },
    );
    let before_const = constant_scalar(program, before as f32);
    let zero_const = constant_scalar(program, 0.0);
    let minus_one_const = constant_scalar(program, -1.0);
    let extent_const = constant_scalar(program, extent as f32);
    let extent_minus1_const = constant_scalar(program, extent as f32 - 1.0);

    let shifted = build_elementwise(
        program,
        ScalarOp::Subtract,
        alloc::vec![
            (position, IndexMap::Affine(identity_pattern(1))),
            (before_const, IndexMap::Affine(scalar_broadcast_pattern(1)))
        ],
    );
    let clamped_low = build_elementwise(
        program,
        ScalarOp::Maximum,
        alloc::vec![
            (shifted, IndexMap::Affine(identity_pattern(1))),
            (zero_const, IndexMap::Affine(scalar_broadcast_pattern(1)))
        ],
    );
    let clamped_index = build_elementwise_dtype(
        program,
        DType::INT32,
        ScalarOp::Minimum,
        alloc::vec![
            (clamped_low, IndexMap::Affine(identity_pattern(1))),
            (
                extent_minus1_const,
                IndexMap::Affine(scalar_broadcast_pattern(1))
            )
        ],
    );
    let valid_low = build_elementwise(
        program,
        ScalarOp::Greater,
        alloc::vec![
            (shifted, IndexMap::Affine(identity_pattern(1))),
            (
                minus_one_const,
                IndexMap::Affine(scalar_broadcast_pattern(1))
            )
        ],
    );
    let valid_high = build_elementwise(
        program,
        ScalarOp::Greater,
        alloc::vec![
            (extent_const, IndexMap::Affine(scalar_broadcast_pattern(1))),
            (shifted, IndexMap::Affine(identity_pattern(1)))
        ],
    );
    let mask = build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![
            (valid_low, IndexMap::Affine(identity_pattern(1))),
            (valid_high, IndexMap::Affine(identity_pattern(1)))
        ],
    );

    let index_map_pattern = projection(rank_u16, &[axis as u16]);
    let base = concat_base_pattern(rank_u16, rank, axis);
    let gathered_map = IndexMap::Computed {
        indices: clamped_index,
        index_map: index_map_pattern,
        base,
        gathered_dim: axis as u16,
    };
    let gathered = build_elementwise(
        program,
        ScalarOp::Identity,
        alloc::vec![(value.node, gathered_map)],
    );

    let fill_const = constant_scalar(program, fill);
    let output = build_elementwise(
        program,
        ScalarOp::Select,
        alloc::vec![
            (mask, IndexMap::Affine(projection(rank_u16, &[axis as u16]))),
            (gathered, IndexMap::Affine(identity_pattern(rank))),
            (fill_const, IndexMap::Affine(scalar_broadcast_pattern(rank))),
        ],
    );
    Value {
        node: output,
        shape: out_shape,
        view: None,
        flatten_source: None,
    }
}

/// A static, in-bounds contiguous slice of `value` along `axis`:
/// `[start, start + length)`, every other axis read straight through -- the
/// static-extent, no-div/no-mod half of grouped convolution's channel split
/// ([`lower_conv`]'s `group` handling), and general enough for any other
/// static-range slice this module later needs.
///
/// [`IndexMap::Computed`] over an `Iota + start` index, the same "gather
/// (read-side)" shape [`lower_gather`] and [`pad_axis`] both build (see
/// [`pad_axis`]'s own doc for why an offset [`AxisIndex`] cannot spell this
/// directly: `shape::infer`'s `unify_iteration_space` would try to pin the
/// sliced axis's extent from `value`'s own (larger) axis whenever `start`
/// happens to be `0`, exactly the axis-0 group case, so only a `Computed`
/// gather -- whose `base` operand is *skipped* by `unify_iteration_space`,
/// its extent instead supplied by the `indices` node's own `length`-sized
/// shape -- pins the output extent correctly for every `start`, `0`
/// included). No mask or clamp needed here, unlike [`pad_axis`]: every index
/// this builds is already in `value`'s bounds by construction (`start +
/// length <= value.shape[axis]`, [`lower_conv`]'s own group-size check).
fn slice_axis_range(
    program: &mut Vec<Op>,
    value: &Value,
    axis: usize,
    start: u64,
    length: u64,
) -> Value {
    let window = SliceWindow {
        start: start as i64,
        step: 1,
        length,
    };
    slice_axis_strided(program, value, axis, window)
}

// source position start + step * i; a step of 1 adds no multiply, so unit windows keep their graph
fn slice_axis_strided(
    program: &mut Vec<Op>,
    value: &Value,
    axis: usize,
    window: SliceWindow,
) -> Value {
    let SliceWindow {
        start,
        step,
        length,
    } = window;
    let mut position = append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(length as u32),
        },
    );
    if step != 1 {
        let step_const = constant_scalar(program, step as ConstantLiteral);
        position = build_elementwise(
            program,
            ScalarOp::Multiply,
            alloc::vec![
                (position, IndexMap::Affine(identity_pattern(1))),
                (step_const, IndexMap::Affine(scalar_broadcast_pattern(1)))
            ],
        );
    }
    let start_const = constant_scalar(program, start as ConstantLiteral);
    let shifted = build_elementwise(
        program,
        ScalarOp::Add,
        alloc::vec![
            (position, IndexMap::Affine(identity_pattern(1))),
            (start_const, IndexMap::Affine(scalar_broadcast_pattern(1)))
        ],
    );
    let index = build_elementwise_dtype(
        program,
        DType::INT32,
        ScalarOp::Identity,
        alloc::vec![(shifted, IndexMap::Affine(identity_pattern(1)))],
    );
    gather_along(program, value, axis, index, length)
}

/// Reads `value` along `axis` at the positions the INT32 vector `index` names
/// (`length` of them, one per output position): an [`IndexMap::Computed`]
/// gather, the tail [`slice_axis_range`] and the movement ops share. Not
/// [`gather_axis`], which resolves a `Gather` node's own `axis` attribute.
fn gather_along(
    program: &mut Vec<Op>,
    value: &Value,
    axis: usize,
    index: NodeId,
    length: u64,
) -> Value {
    let (rank, axes) = (value.shape.len(), [axis as u16]);
    let id = computed_read(program, value.node, (rank, axis), index, (&axes, 1));
    let mut shape = value.shape.clone();
    shape[axis] = length;
    Value {
        node: id,
        shape,
        view: None,
        flatten_source: None,
    }
}

/// One [`IndexMap::Computed`] read of `source` (rank, axis): the INT32 tensor
/// `index` is read at the iteration axes `index_axes` and names the source
/// position along `axis`; `width` output axes replace `axis` (1 keeps the
/// rank, 0 drops the axis, the index rank widens it) and every other axis
/// reads in place ([`read_base`]).
fn computed_read(
    program: &mut Vec<Op>,
    source: NodeId,
    (rank, axis): (usize, usize),
    index: NodeId,
    (index_axes, width): (&[u16], usize),
) -> NodeId {
    let base = read_base(rank, axis, width);
    let read = IndexMap::Computed {
        indices: index,
        index_map: projection(base.iter_rank, index_axes),
        base,
        gathered_dim: axis as u16,
    };
    let dtype = program[source.0 as usize].dtype();
    build_elementwise_dtype(
        program,
        dtype,
        ScalarOp::Identity,
        alloc::vec![(source, read)],
    )
}

fn read_base(rank: usize, axis: usize, width: usize) -> IndexPattern {
    let axes = (0..rank).map(|source_axis| match source_axis.cmp(&axis) {
        core::cmp::Ordering::Less => single_term_axis(source_axis as u16),
        core::cmp::Ordering::Equal => AxisIndex::default(),
        core::cmp::Ordering::Greater => single_term_axis((source_axis - 1 + width) as u16),
    });
    IndexPattern {
        iter_rank: (rank - 1 + width) as u16,
        axes: axes.collect(),
    }
}

/// A `Value`-level permutation, the same composition [`lower_transpose`]
/// builds against `values`/`node` directly -- factored out so
/// [`lower_convtranspose`] can permute a weight tensor's channel axes
/// without a synthetic [`NodeProto`] to drive it through.
fn permute_value(program: &mut Vec<Op>, value: &Value, perm: &[u16]) -> Value {
    let rank = value.shape.len();
    let out_shape: Vec<u64> = perm
        .iter()
        .map(|&axis| value.shape[axis as usize])
        .collect();
    let mut inverse = alloc::vec![0u16; rank];
    for (destination_axis, &source_axis) in perm.iter().enumerate() {
        inverse[source_axis as usize] = destination_axis as u16;
    }
    let pattern = projection(rank as u16, &inverse);
    let id = build_elementwise(
        program,
        ScalarOp::Identity,
        alloc::vec![(value.node, IndexMap::Affine(pattern))],
    );
    Value {
        node: id,
        shape: out_shape,
        view: None,
        flatten_source: None,
    }
}

/// Reverses `value` along `axis`: index `i` reads source index `extent - 1 -
/// i` -- the same [`IndexMap::Computed`] shape [`slice_axis_range`] builds
/// (see that function's own doc), with `index = (extent - 1) - Iota`
/// instead of `index = start + Iota`. [`lower_convtranspose`]'s stride-1
/// equivalence to an ordinary [`conv2d_core`] needs the kernel spatially
/// flipped; this is that flip, one spatial axis at a time.
fn reverse_axis(program: &mut Vec<Op>, value: &Value, axis: usize) -> Value {
    let rank = value.shape.len();
    let rank_u16 = rank as u16;
    let extent = value.shape[axis];
    let out_shape = value.shape.clone();

    let position = append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(extent as u32),
        },
    );
    let extent_minus1_const = constant_scalar(program, extent as f32 - 1.0);
    let reversed = build_elementwise(
        program,
        ScalarOp::Subtract,
        alloc::vec![
            (
                extent_minus1_const,
                IndexMap::Affine(scalar_broadcast_pattern(1))
            ),
            (position, IndexMap::Affine(identity_pattern(1)))
        ],
    );
    let index = build_elementwise_dtype(
        program,
        DType::INT32,
        ScalarOp::Identity,
        alloc::vec![(reversed, IndexMap::Affine(identity_pattern(1)))],
    );

    let index_map_pattern = projection(rank_u16, &[axis as u16]);
    let base = concat_base_pattern(rank_u16, rank, axis);
    let gathered_map = IndexMap::Computed {
        indices: index,
        index_map: index_map_pattern,
        base,
        gathered_dim: axis as u16,
    };
    let id = build_elementwise(
        program,
        ScalarOp::Identity,
        alloc::vec![(value.node, gathered_map)],
    );
    Value {
        node: id,
        shape: out_shape,
        view: None,
        flatten_source: None,
    }
}

/// `ConvTranspose` over any number of spatial axes (1D, 2D, 3D, ...), any
/// `group`, `strides`, `dilations`, `pads`, `auto_pad`, `output_padding` and
/// `output_shape`.
///
/// # Geometry
///
/// [`resolve_convtranspose_axes`] turns every attribute combination into one
/// `(begin, end, out)` triple per spatial axis, following the ONNX
/// reference (`op_conv_transpose.py`): the scatter relation is `out_pos =
/// in_pos*stride + k_pos*dilation - begin`, so `begin` and the output
/// extent `out` fully place every contribution; a position that lands
/// outside `0..out` is cropped and an output cell nothing reaches stays
/// zero (that is how `output_padding` and a larger `output_shape` extend
/// the tail).
///
/// # Two compositions, one rule
///
/// [`Op::Reduce`]'s `out_map` must be a pure projection
/// (`proxima-tensor/src/shape.rs:449-455`), so the two-term scatter
/// combination cannot be `out_map` directly. When every axis has `stride =
/// 1, dilation = 1` and every `kernel - 1 - pad` is non-negative, the
/// scatter is an ordinary convolution over the channel-swapped, spatially
/// flipped weight with those pads, on whichever conv lowering matches the
/// spatial rank ([`conv1d_core`], [`conv2d_core`], [`conv3d_core`]). Every
/// other case goes through [`convtranspose_scatter`], one masked-reduce over
/// any axis count ([`scatter_mask_axis`] per axis).
fn lower_convtranspose(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let image = materialize_view(program, node, lookup(values, node, 0)?)?;
    let weight = materialize_view(program, node, lookup(values, node, 1)?)?;
    let axes = resolve_convtranspose_axes(node, (&image, &weight))?;
    let group = convtranspose_group(node, (&image, &weight))?;
    let bias = convtranspose_bias(program, values, node, weight.shape[1] * group)?;
    let operands = ConvTransposeOperands {
        image: &image,
        weight: &weight,
        bias: bias.as_ref(),
    };
    let result = convtranspose_grouped(program, node, operands, (group, &axes))?;
    bind_output(values, node, 0, result.node, result.shape);
    Ok(())
}

#[derive(Clone, Copy)]
struct ConvTransposeOperands<'value> {
    image: &'value Value,
    weight: &'value Value,
    bias: Option<&'value Value>,
}

fn convtranspose_refusal(node: &NodeProto<'_>, reason: String) -> LowerError {
    LowerError::UnsupportedShape {
        name: node.name.to_string(),
        op_type: node.op_type.to_string(),
        reason,
    }
}

fn convtranspose_length_error(
    node: &NodeProto<'_>,
    name: &str,
    (got, expected): (usize, usize),
) -> LowerError {
    let reason = format!(
        "ConvTranspose {name} has {got} entries, expected {expected} for this spatial rank"
    );
    convtranspose_refusal(node, reason)
}

/// `group`, checked against the channel counts: the weight's axis 0 is the
/// full input-channel count `C` and its axis 1 the per-group output count
/// `M/group` (ONNX `[C, M/group, k...]` layout).
fn convtranspose_group(
    node: &NodeProto<'_>,
    (image, weight): (&Value, &Value),
) -> Result<u64, LowerError> {
    let group = attr_int(node, "group").unwrap_or(1);
    if group < 1 {
        let reason = "ConvTranspose group attribute must be >= 1".to_string();
        return Err(convtranspose_refusal(node, reason));
    }
    convtranspose_check_channels(node, (image.shape[1], weight.shape[0]), group as u64)?;
    Ok(group as u64)
}

fn convtranspose_check_channels(
    node: &NodeProto<'_>,
    (in_channels, weight_channels): (u64, u64),
    group: u64,
) -> Result<(), LowerError> {
    if weight_channels != in_channels {
        let reason = format!(
            "ConvTranspose weight in-channels {weight_channels} does not match image channels {in_channels}"
        );
        return Err(convtranspose_refusal(node, reason));
    }
    if in_channels % group != 0 {
        let reason = format!(
            "ConvTranspose image channels {in_channels} must be evenly divisible by group {group}"
        );
        return Err(convtranspose_refusal(node, reason));
    }
    Ok(())
}

fn convtranspose_bias(
    program: &mut Vec<Op>,
    values: &BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    total_out_channels: u64,
) -> Result<Option<Value>, LowerError> {
    let Some(bias) = optional_bias(program, values, node)? else {
        return Ok(None);
    };
    if bias.shape != alloc::vec![total_out_channels] {
        let reason = "ConvTranspose bias must be a rank-1 tensor sized to the total (grouped) output channels".to_string();
        return Err(convtranspose_refusal(node, reason));
    }
    Ok(Some(bias))
}

/// One spatial axis of a resolved `ConvTranspose`: `begin`/`end` are the
/// (possibly negative) pads, `out` the output extent, `end` always derived
/// as `plain() - begin - out` so every attribute combination agrees.
struct ConvTransposeAxis {
    input: i64,
    kernel: u64,
    stride: i64,
    dilation: i64,
    output_padding: i64,
    begin: i64,
    end: i64,
    out: u64,
}

impl ConvTransposeAxis {
    fn new(input: u64, kernel: u64, (stride, dilation, output_padding): (i64, i64, i64)) -> Self {
        Self {
            input: input as i64,
            kernel,
            stride,
            dilation,
            output_padding,
            begin: 0,
            end: 0,
            out: 0,
        }
    }

    fn span(&self) -> i64 {
        (self.kernel as i64 - 1) * self.dilation + 1
    }

    fn plain(&self) -> i64 {
        self.stride * (self.input - 1) + self.span()
    }

    fn natural(&self) -> i64 {
        self.plain() + self.output_padding
    }

    fn place(&mut self, begin: i64, out: i64) -> bool {
        self.begin = begin;
        self.end = self.plain() - begin - out;
        self.out = out.max(0) as u64;
        out > 0
    }
}

#[derive(Clone, Copy, PartialEq)]
enum ConvTransposeAutoPad {
    Explicit,
    Valid,
    SameUpper,
    SameLower,
}

struct ConvTransposeRequest<'node> {
    auto_pad: ConvTransposeAutoPad,
    pads: Option<&'node [i64]>,
    output_shape: Option<&'node [i64]>,
}

fn convtranspose_auto_pad(node: &NodeProto<'_>) -> Result<ConvTransposeAutoPad, LowerError> {
    match attr_str(node, "auto_pad").unwrap_or(b"NOTSET") {
        b"NOTSET" | b"" => Ok(ConvTransposeAutoPad::Explicit),
        b"VALID" => Ok(ConvTransposeAutoPad::Valid),
        b"SAME_UPPER" => Ok(ConvTransposeAutoPad::SameUpper),
        b"SAME_LOWER" => Ok(ConvTransposeAutoPad::SameLower),
        other => Err(convtranspose_unknown_auto_pad(node, other)),
    }
}

fn convtranspose_unknown_auto_pad(node: &NodeProto<'_>, other: &[u8]) -> LowerError {
    let reason = format!(
        "ConvTranspose lowering supports auto_pad NOTSET/VALID/SAME_UPPER/SAME_LOWER only, got {}",
        String::from_utf8_lossy(other)
    );
    convtranspose_refusal(node, reason)
}

fn convtranspose_list<'node>(
    node: &'node NodeProto<'_>,
    name: &str,
    expected: usize,
) -> Result<Option<&'node [i64]>, LowerError> {
    match attr_ints(node, name) {
        Some(list) if list.len() != expected => Err(convtranspose_length_error(
            node,
            name,
            (list.len(), expected),
        )),
        other => Ok(other),
    }
}

fn convtranspose_kernel_shape_check(
    node: &NodeProto<'_>,
    weight: &Value,
) -> Result<(), LowerError> {
    let spatial: Vec<i64> = weight.shape[2..]
        .iter()
        .map(|&extent| extent as i64)
        .collect();
    match attr_ints(node, "kernel_shape") {
        Some(declared) if declared != spatial.as_slice() => {
            let reason = format!(
                "ConvTranspose kernel_shape {declared:?} disagrees with the weight's spatial extents {spatial:?}"
            );
            Err(convtranspose_refusal(node, reason))
        }
        _ => Ok(()),
    }
}

fn convtranspose_request<'node>(
    node: &'node NodeProto<'_>,
    count: usize,
) -> Result<ConvTransposeRequest<'node>, LowerError> {
    Ok(ConvTransposeRequest {
        auto_pad: convtranspose_auto_pad(node)?,
        pads: convtranspose_list(node, "pads", 2 * count)?,
        output_shape: convtranspose_list(node, "output_shape", count)?,
    })
}

fn convtranspose_axis_values(
    node: &NodeProto<'_>,
    name: &str,
    (count, default): (usize, i64),
) -> Result<Vec<i64>, LowerError> {
    let values = attr_ints_or(node, name, &alloc::vec![default; count]);
    if values.len() != count {
        return Err(convtranspose_length_error(
            node,
            name,
            (values.len(), count),
        ));
    }
    Ok(values)
}

/// The spatial axis count; the image and weight must share a rank of 3 or more.
fn convtranspose_spatial_count(
    node: &NodeProto<'_>,
    (image, weight): (&Value, &Value),
) -> Result<usize, LowerError> {
    let rank = image.shape.len();
    if rank < 3 || weight.shape.len() != rank {
        let reason = "ConvTranspose needs an image of rank >= 3 and a weight of the same rank";
        return Err(convtranspose_refusal(node, reason.to_string()));
    }
    Ok(rank - 2)
}

/// Every attribute combination to `(begin, end, out)` per spatial axis.
/// `SAME_UPPER`/`SAME_LOWER` follow the spec's `total_padding` rule with the
/// reference's floor split; `NOTSET` takes `pads` as given, or with an
/// `output_shape` and no `pads` the reference's zero pads and the given
/// extent. The combinations still refused are named in the errors: `SAME_*`
/// with `pads`, `pads` with `output_shape`, an `output_shape` below the
/// unpadded extent, and an unknown `auto_pad`.
fn resolve_convtranspose_axes(
    node: &NodeProto<'_>,
    (image, weight): (&Value, &Value),
) -> Result<Vec<ConvTransposeAxis>, LowerError> {
    let count = convtranspose_spatial_count(node, (image, weight))?;
    convtranspose_kernel_shape_check(node, weight)?;
    let request = convtranspose_request(node, count)?;
    let strides = convtranspose_axis_values(node, "strides", (count, 1))?;
    let dilations = convtranspose_axis_values(node, "dilations", (count, 1))?;
    let paddings = convtranspose_axis_values(node, "output_padding", (count, 0))?;
    (0..count)
        .map(|index| -> Result<ConvTransposeAxis, LowerError> {
            let sizes = (strides[index], dilations[index], paddings[index]);
            let (input, kernel) = (image.shape[2 + index], weight.shape[2 + index]);
            let mut axis = ConvTransposeAxis::new(input, kernel, sizes);
            convtranspose_place(node, &mut axis, index, &request)?;
            Ok(axis)
        })
        .collect()
}

fn convtranspose_place(
    node: &NodeProto<'_>,
    axis: &mut ConvTransposeAxis,
    index: usize,
    request: &ConvTransposeRequest<'_>,
) -> Result<(), LowerError> {
    let (begin, out) = match request.auto_pad {
        ConvTransposeAutoPad::SameUpper | ConvTransposeAutoPad::SameLower => {
            same_placement(node, axis, index, request)?
        }
        _ => explicit_placement(node, axis, index, request)?,
    };
    if axis.place(begin, out) {
        return Ok(());
    }
    let reason = format!(
        "ConvTranspose resolves a non-positive output extent {out} on spatial axis {index}"
    );
    Err(convtranspose_refusal(node, reason))
}

fn same_begin(total: i64, upper: bool) -> i64 {
    let half = total.div_euclid(2);
    if upper { half } else { total - half }
}

fn same_placement(
    node: &NodeProto<'_>,
    axis: &ConvTransposeAxis,
    index: usize,
    request: &ConvTransposeRequest<'_>,
) -> Result<(i64, i64), LowerError> {
    if request.pads.is_some() {
        let reason =
            "ConvTranspose auto_pad SAME_UPPER/SAME_LOWER together with explicit pads is refused";
        return Err(convtranspose_refusal(node, reason.to_string()));
    }
    let out = request
        .output_shape
        .map_or(axis.input * axis.stride, |shape| shape[index]);
    let upper = request.auto_pad == ConvTransposeAutoPad::SameUpper;
    Ok((same_begin(axis.natural() - out, upper), out))
}

fn explicit_placement(
    node: &NodeProto<'_>,
    axis: &ConvTransposeAxis,
    index: usize,
    request: &ConvTransposeRequest<'_>,
) -> Result<(i64, i64), LowerError> {
    let pads = request
        .pads
        .filter(|_| request.auto_pad == ConvTransposeAutoPad::Explicit);
    match (pads, request.output_shape) {
        (Some(_), Some(_)) => {
            let reason = "ConvTranspose with both pads and output_shape is refused";
            Err(convtranspose_refusal(node, reason.to_string()))
        }
        (Some(pads), None) => Ok(padded_placement(axis, index, pads)),
        (None, Some(shape)) => shaped_placement(node, axis, index, shape),
        (None, None) => Ok((0, axis.natural())),
    }
}

fn padded_placement(axis: &ConvTransposeAxis, index: usize, pads: &[i64]) -> (i64, i64) {
    let (begin, end) = (pads[index], pads[index + pads.len() / 2]);
    (begin, axis.natural() - begin - end)
}

fn shaped_placement(
    node: &NodeProto<'_>,
    axis: &ConvTransposeAxis,
    index: usize,
    shape: &[i64],
) -> Result<(i64, i64), LowerError> {
    if shape[index] >= axis.plain() {
        return Ok((0, shape[index]));
    }
    let reason = format!(
        "ConvTranspose output_shape {} on spatial axis {index} is below the unpadded extent {}",
        shape[index],
        axis.plain()
    );
    Err(convtranspose_refusal(node, reason))
}

fn convtranspose_join(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    previous: Option<Value>,
    part: Value,
) -> Result<Value, LowerError> {
    match previous {
        None => Ok(part),
        Some(previous) => concat_pair(program, node, &previous, &part, 1),
    }
}

fn convtranspose_grouped(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    operands: ConvTransposeOperands<'_>,
    (group, axes): (u64, &[ConvTransposeAxis]),
) -> Result<Value, LowerError> {
    if group == 1 {
        return convtranspose_single_group(program, node, operands, axes);
    }
    let mut accumulator = None;
    for index in 0..group {
        let part = convtranspose_group_part(program, node, operands, (index, group, axes))?;
        accumulator = Some(convtranspose_join(program, node, accumulator, part)?);
    }
    accumulator
        .ok_or_else(|| convtranspose_refusal(node, "ConvTranspose group must be >= 1".to_string()))
}

fn convtranspose_group_part(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    operands: ConvTransposeOperands<'_>,
    (index, group, axes): (u64, u64, &[ConvTransposeAxis]),
) -> Result<Value, LowerError> {
    let (image, weight, bias) = convtranspose_group_slices(program, operands, (index, group));
    let sliced = ConvTransposeOperands {
        image: &image,
        weight: &weight,
        bias: bias.as_ref(),
    };
    convtranspose_single_group(program, node, sliced, axes)
}

fn convtranspose_group_slices(
    program: &mut Vec<Op>,
    operands: ConvTransposeOperands<'_>,
    (index, group): (u64, u64),
) -> (Value, Value, Option<Value>) {
    let in_per_group = operands.image.shape[1] / group;
    let out_per_group = operands.weight.shape[1];
    let image = slice_channels(program, operands.image, 1, (index, in_per_group));
    let weight = slice_channels(program, operands.weight, 0, (index, in_per_group));
    let bias = operands
        .bias
        .map(|bias| slice_channels(program, bias, 0, (index, out_per_group)));
    (image, weight, bias)
}

fn slice_channels(
    program: &mut Vec<Op>,
    value: &Value,
    axis: usize,
    (index, per_group): (u64, u64),
) -> Value {
    slice_axis_range(program, value, axis, index * per_group, per_group)
}

/// Per-axis `(kernel - 1 - begin, kernel - 1 - end)` pads of the equivalent
/// ordinary convolution, or `None` unless every axis has `stride = 1`,
/// `dilation = 1`, a conv lowering exists for the spatial rank (1 to 3) and
/// no pad is negative.
fn convtranspose_conv_pads(axes: &[ConvTransposeAxis]) -> Option<Vec<(i64, i64)>> {
    if !(1..=3).contains(&axes.len()) {
        return None;
    }
    if axes
        .iter()
        .any(|axis| axis.stride != 1 || axis.dilation != 1)
    {
        return None;
    }
    let flip = |axis: &ConvTransposeAxis| {
        let top = axis.kernel as i64 - 1;
        (top - axis.begin, top - axis.end)
    };
    let pads: Vec<(i64, i64)> = axes.iter().map(flip).collect();
    pads.iter()
        .all(|&(first, last)| first >= 0 && last >= 0)
        .then_some(pads)
}

/// The weight with its channel axes swapped and every spatial axis reversed.
fn convtranspose_flipped_weight(program: &mut Vec<Op>, weight: &Value) -> Value {
    let rank = weight.shape.len();
    let mut perm: Vec<u16> = (0..rank as u16).collect();
    perm.swap(0, 1);
    let transposed = permute_value(program, weight, &perm);
    (2..rank).fold(transposed, |current, axis| {
        reverse_axis(program, &current, axis)
    })
}

fn convtranspose_single_group(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    operands: ConvTransposeOperands<'_>,
    axes: &[ConvTransposeAxis],
) -> Result<Value, LowerError> {
    let Some(pads) = convtranspose_conv_pads(axes) else {
        let (image, weight, bias) = (operands.image, operands.weight, operands.bias);
        return Ok(convtranspose_scatter(program, (image, weight, bias), axes));
    };
    let flipped = convtranspose_flipped_weight(program, operands.weight);
    let flipped_operands = ConvTransposeOperands {
        weight: &flipped,
        ..operands
    };
    convtranspose_conv_form(program, node, flipped_operands, &pads)
}

/// The conv lowering matching the spatial rank, fed the transposed
/// relation's stride-1 attributes.
fn convtranspose_conv_form(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    operands: ConvTransposeOperands<'_>,
    pads: &[(i64, i64)],
) -> Result<Value, LowerError> {
    match *pads {
        [width] => conv_form_1d(program, node, operands, width),
        [height, width] => conv_form_2d(program, node, operands, (height, width)),
        [depth, height, width] => conv_form_3d(program, node, operands, [depth, height, width]),
        _ => Err(convtranspose_refusal(node, CONV_FORM_RANKS.to_string())),
    }
}

const CONV_FORM_RANKS: &str = "ConvTranspose conv form needs 1 to 3 spatial axes";

fn conv_form_1d(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    operands: ConvTransposeOperands<'_>,
    width: (i64, i64),
) -> Result<Value, LowerError> {
    let attrs = conv_unit_attrs((0, 0), width);
    conv1d_core(
        program,
        node,
        operands.image,
        operands.weight,
        operands.bias,
        attrs,
    )
}

fn conv_form_2d(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    operands: ConvTransposeOperands<'_>,
    (height, width): ((i64, i64), (i64, i64)),
) -> Result<Value, LowerError> {
    let attrs = conv_unit_attrs(height, width);
    let (image, weight, bias) = (operands.image, operands.weight, operands.bias);
    conv2d_core(
        program,
        node,
        image,
        weight,
        bias,
        attrs,
        Some("convtranspose2d".to_string()),
    )
}

fn conv_form_3d(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    operands: ConvTransposeOperands<'_>,
    pads: [(i64, i64); 3],
) -> Result<Value, LowerError> {
    let attrs = conv3d_unit_attrs(pads);
    conv3d_core(
        program,
        node,
        operands.image,
        operands.weight,
        operands.bias,
        attrs,
    )
}

fn conv_unit_attrs(height: (i64, i64), width: (i64, i64)) -> Conv2dAttrs {
    Conv2dAttrs {
        stride_h: 1,
        stride_w: 1,
        dilation_h: 1,
        dilation_w: 1,
        pad_top: height.0,
        pad_left: width.0,
        pad_bottom: height.1,
        pad_right: width.1,
    }
}

fn conv3d_unit_attrs([depth, height, width]: [(i64, i64); 3]) -> Conv3dAttrs {
    Conv3dAttrs {
        stride_d: 1,
        stride_h: 1,
        stride_w: 1,
        dilation_d: 1,
        dilation_h: 1,
        dilation_w: 1,
        pad_d0: depth.0,
        pad_h0: height.0,
        pad_w0: width.0,
        pad_d1: depth.1,
        pad_h1: height.1,
        pad_w1: width.1,
    }
}

/// One position axis of the general `ConvTranspose` scatter relation
/// `oy == iy*stride + ky*dilation - pad`, materialized as a rank-3
/// `[out_extent, in_extent, kernel_extent]` `0.0`/`1.0` mask -- the affine
/// combination [`window_axis`] builds for ordinary `Conv` (reading *from* an
/// operand at a computed position), read instead as a *destination* equality
/// test, exactly the `Iota` + `Equal` scatter idiom
/// `proxima-tensor/src/cpu.rs:16801` (`scatter_add_into_a_known_destination_via_mask_composition`)
/// proves generalizes past a single Iota: two scaled `Iota`s summed and
/// shifted give the many-body affine combination that idiom's single
/// `indices` operand does not need. No div/mod, no new `Op`/`ScalarOp`/
/// `IndexMap`.
fn scatter_mask_axis(
    program: &mut Vec<Op>,
    out_extent: u64,
    in_extent: u64,
    kernel_extent: u64,
    stride: i64,
    dilation: i64,
    pad: i64,
) -> NodeId {
    let out_pos = append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(out_extent as u32),
        },
    );
    let in_pos = append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(in_extent as u32),
        },
    );
    let kernel_pos = append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(kernel_extent as u32),
        },
    );

    let stride_c = constant_scalar(program, stride as f32);
    let dilation_c = constant_scalar(program, dilation as f32);
    let pad_c = constant_scalar(program, pad as f32);

    let scaled_in = build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![
            (in_pos, IndexMap::Affine(identity_pattern(1))),
            (stride_c, IndexMap::Affine(scalar_broadcast_pattern(1)))
        ],
    );
    let scaled_kernel = build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![
            (kernel_pos, IndexMap::Affine(identity_pattern(1))),
            (dilation_c, IndexMap::Affine(scalar_broadcast_pattern(1)))
        ],
    );
    let summed = build_elementwise(
        program,
        ScalarOp::Add,
        alloc::vec![
            (scaled_in, IndexMap::Affine(projection(2, &[0]))),
            (scaled_kernel, IndexMap::Affine(projection(2, &[1])))
        ],
    );
    let source_pos = build_elementwise(
        program,
        ScalarOp::Subtract,
        alloc::vec![
            (summed, IndexMap::Affine(identity_pattern(2))),
            (pad_c, IndexMap::Affine(scalar_broadcast_pattern(2)))
        ],
    );

    build_elementwise(
        program,
        ScalarOp::Equal,
        alloc::vec![
            (out_pos, IndexMap::Affine(projection(3, &[0]))),
            (source_pos, IndexMap::Affine(projection(3, &[1, 2])))
        ],
    )
}

/// The general `ConvTranspose`, `group = 1`, over any spatial axis count: a
/// masked-reduce scatter that widens its iteration space one axis at a time
/// -- `shape::infer` resolves an axis's extent from a single node's
/// operands, never across a chain, so each output axis folds in through its
/// own [`scatter_mask_axis`] product. Axis layout: `0 = n`, `1 = co`, `2 =
/// ci`, then one input axis, one kernel axis and one output axis per spatial
/// axis (each block `count` long, in that order). `n`/`co`/outputs stay free
/// (pure projections) into the final [`build_reduce`]; everything else
/// reduces away. Cost is the product of the output, input and kernel extents.
fn convtranspose_scatter(
    program: &mut Vec<Op>,
    (image, weight, bias): (&Value, &Value, Option<&Value>),
    axes: &[ConvTransposeAxis],
) -> Value {
    let count = axes.len();
    let mut current = scatter_image_times_weight(program, (image, weight), count);
    for (index, axis) in axes.iter().enumerate() {
        current = scatter_mask_step(program, current, axis, (index, count));
    }
    let reduced = scatter_reduce(program, current, count);
    let mut out_shape = alloc::vec![image.shape[0], weight.shape[1]];
    out_shape.extend(axes.iter().map(|axis| axis.out));
    scatter_with_bias(program, reduced, bias, out_shape)
}

fn scatter_reduce(program: &mut Vec<Op>, current: NodeId, count: usize) -> NodeId {
    let rank = 3 + 3 * count;
    let kept = scatter_axes(&[0, 1], 3 + 2 * count, count);
    build_reduce(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        current,
        identity_pattern(rank),
        projection(rank as u16, &kept),
        Some("convtranspose_scatter".to_string()),
    )
}

/// `lead` followed by `count` consecutive axes starting at `first`.
fn scatter_axes(lead: &[u16], first: usize, count: usize) -> Vec<u16> {
    let mut axes = lead.to_vec();
    axes.extend((0..count).map(|offset| (first + offset) as u16));
    axes
}

fn scatter_image_times_weight(
    program: &mut Vec<Op>,
    (image, weight): (&Value, &Value),
    count: usize,
) -> NodeId {
    let rank = (3 + 2 * count) as u16;
    let image_axes = scatter_axes(&[0, 2], 3, count);
    let weight_axes = scatter_axes(&[2, 1], 3 + count, count);
    build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![
            (image.node, IndexMap::Affine(projection(rank, &image_axes))),
            (
                weight.node,
                IndexMap::Affine(projection(rank, &weight_axes))
            )
        ],
    )
}

fn scatter_axis_mask(program: &mut Vec<Op>, axis: &ConvTransposeAxis) -> NodeId {
    let extents = (axis.out, axis.input as u64, axis.kernel);
    scatter_mask_axis(
        program,
        extents.0,
        extents.1,
        extents.2,
        axis.stride,
        axis.dilation,
        axis.begin,
    )
}

fn scatter_mask_step(
    program: &mut Vec<Op>,
    current: NodeId,
    axis: &ConvTransposeAxis,
    (index, count): (usize, usize),
) -> NodeId {
    let mask = scatter_axis_mask(program, axis);
    let rank = (3 + 2 * count + index + 1) as u16;
    let carried: Vec<u16> = (0..rank - 1).collect();
    let mask_axes = [rank - 1, (3 + index) as u16, (3 + count + index) as u16];
    build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![
            (current, IndexMap::Affine(projection(rank, &carried))),
            (mask, IndexMap::Affine(projection(rank, &mask_axes)))
        ],
    )
}

fn scatter_with_bias(
    program: &mut Vec<Op>,
    reduced: NodeId,
    bias: Option<&Value>,
    out_shape: Vec<u64>,
) -> Value {
    let node = match bias {
        Some(bias) => scatter_bias_add(program, reduced, bias, out_shape.len()),
        None => reduced,
    };
    Value {
        node,
        shape: out_shape,
        view: None,
        flatten_source: None,
    }
}

fn scatter_bias_add(program: &mut Vec<Op>, reduced: NodeId, bias: &Value, rank: usize) -> NodeId {
    build_elementwise(
        program,
        ScalarOp::Add,
        alloc::vec![
            (reduced, IndexMap::Affine(identity_pattern(rank))),
            (bias.node, IndexMap::Affine(projection(rank as u16, &[1])))
        ],
    )
}

/// One `stride*out + dilation*kernel` window term -- `map.rs`'s
/// `a_convolution_axis_is_two_terms` unit test is the whole reason
/// [`AxisIndex`] sums terms instead of holding one.
fn window_axis(out_axis: u16, kernel_axis: u16, stride: i64, dilation: i64) -> AxisIndex {
    AxisIndex {
        terms: alloc::vec![
            AxisTerm::scaled(out_axis, stride as i32),
            AxisTerm::scaled(kernel_axis, dilation as i32)
        ]
        .into_iter()
        .collect(),
        offset: 0,
        len: None,
    }
}

/// `Conv`'s output spatial extent for one axis, ONNX's own formula:
/// `floor((padded - dilation*(kernel-1) - 1) / stride) + 1`. `None` when the
/// kernel's dilated span does not fit the padded axis at all.
fn conv_output_extent(
    padded_extent: u64,
    kernel_extent: u64,
    stride: i64,
    dilation: i64,
) -> Option<u64> {
    let span = (dilation as u64)
        .checked_mul(kernel_extent.checked_sub(1)?)?
        .checked_add(1)?;
    if span > padded_extent {
        return None;
    }
    Some((padded_extent - span) / stride as u64 + 1)
}

/// [`conv_output_extent`]'s `ceil_mode=1` sibling for `MaxPool`/`AveragePool`
/// (ONNX's pooling ops are the only ones this attribute exists on -- `Conv`
/// has no `ceil_mode`). ONNX's rule: `out = ceil((in + pad_before +
/// pad_after - span) / stride) + 1`, EXCEPT a last window whose start
/// position falls entirely inside the *right*-padding-only region (at or
/// past `in + pad_before`, i.e. it reads no real input at all) is dropped --
/// "sliding windows that would start in the right padded region are
/// ignored" is the spec's own wording. Returns both the output extent and
/// how much *extra* trailing padding (beyond `pad_after`) the last window
/// needs so it stays a fully in-bounds [`Op::Elementwise`] read: ceil
/// rounds up, so the final window can overhang the already-padded extent,
/// and [`plan_pool`]'s only knob for that is widening the same
/// [`pad_axis`] call it already makes (the `-inf`/`0.0` fill value that
/// call already carries is exactly the right value to overhang into, for
/// `MaxPool`/`AveragePool` respectively) -- never a new `Op`/`IndexMap`.
fn conv_output_extent_ceil(
    input_extent: u64,
    pad_before: u64,
    pad_after: u64,
    kernel_extent: u64,
    stride: i64,
    dilation: i64,
) -> Option<(u64, u64)> {
    let span = (dilation as u64)
        .checked_mul(kernel_extent.checked_sub(1)?)?
        .checked_add(1)?;
    let padded_extent = input_extent + pad_before + pad_after;
    if span > padded_extent {
        return None;
    }
    let stride_u = stride as u64;
    let mut out = (padded_extent - span).div_ceil(stride_u) + 1;

    let right_pad_start = input_extent + pad_before;
    if (out - 1) * stride_u >= right_pad_start {
        out -= 1;
    }
    if out == 0 {
        return None;
    }

    let required_padded_extent = (out - 1) * stride_u + span;
    let extra_pad_after = required_padded_extent.saturating_sub(padded_extent);
    Some((out, pad_after + extra_pad_after))
}

/// The per-spatial-axis stride/dilation/output-extent parameters
/// [`window_materialize`] and [`conv_output_extent`] share -- one field group
/// traveling together (`Reduce`'s own doc names this idiom). Every vector has
/// one entry per spatial axis, so the same spec describes a 1-, 2- or 3-D
/// window.
#[derive(Debug, Clone)]
struct WindowSpec {
    out: Vec<u64>,
    kernel: Vec<u64>,
    stride: Vec<i64>,
    dilation: Vec<i64>,
}

impl WindowSpec {
    fn spatial(&self) -> usize {
        self.out.len()
    }

    fn iter_rank(&self) -> usize {
        2 + 2 * self.spatial()
    }

    fn kept_axes(&self) -> Vec<u16> {
        (0..(2 + self.spatial()) as u16).collect()
    }
}

/// Materializes `image`'s (already-padded, `[n, c, spatial...]`) sliding
/// window as a concrete `[n, c, out..., kernel...]` tensor, one window axis
/// per spatial axis: each two-term window axis multiplied against an
/// all-ones [`Op::Constant`] stamp shaped `[out..., kernel...]`.
///
/// The stamp is not decoration -- [`shape::infer`](proxima_tensor::shape)'s
/// `unify_iteration_space` (`proxima-tensor/src/shape.rs:195-213`) resolves
/// an iteration axis's extent only from a *pure* single-term, zero-offset
/// projection, never from a windowed axis, and [`Op::Reduce`] unifies over
/// its one operand alone. Nothing else in this op purely projects
/// `oy`/`ox`/`ky`/`kx`, so without the stamp those four axes stay
/// unconstrained and inference fails. This is `specs/conv2d.toml`'s own
/// kernel-replication trick (its header explains the same requirement),
/// spelled with a cheap all-ones marker instead of duplicated real weight
/// data -- both pay im2col's inherent `O(out_h*out_w*kh*kw)` materialization
/// cost; neither is a new ISA primitive.
fn window_materialize(program: &mut Vec<Op>, image: &Value, spec: &WindowSpec) -> Value {
    let spatial = spec.spatial();
    let leading = |axis: u16| AxisIndex {
        terms: core::iter::once(AxisTerm::projection(axis)).collect(),
        offset: 0,
        len: None,
    };
    let mut axes = alloc::vec![leading(0), leading(1)];
    axes.extend((0..spatial).map(|index| {
        let out_axis = 2 + index as u16;
        let kernel_axis = (2 + spatial + index) as u16;
        window_axis(
            out_axis,
            kernel_axis,
            spec.stride[index],
            spec.dilation[index],
        )
    }));
    let image_pattern = IndexPattern {
        iter_rank: spec.iter_rank() as u16,
        axes,
    };
    let stamp_shape: Vec<u64> = spec.out.iter().chain(&spec.kernel).copied().collect();
    let stamp = append(
        program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: stamp_shape
                .iter()
                .map(|&extent| Extent::Static(extent as u32))
                .collect(),
            value: 1.0,
        },
    );
    let window_axes: Vec<u16> = (2..spec.iter_rank() as u16).collect();
    let stamp_pattern = projection(spec.iter_rank() as u16, &window_axes);
    let windowed = build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![
            (image.node, IndexMap::Affine(image_pattern)),
            (stamp, IndexMap::Affine(stamp_pattern))
        ],
    );
    let mut shape = image.shape[..2].to_vec();
    shape.extend(stamp_shape);
    Value {
        node: windowed,
        shape,
        view: None,
        flatten_source: None,
    }
}

/// `Reduce(body)` over a [`window_materialize`]d tensor's trailing kernel
/// axes, keeping `[n, c, out...]`: the one reduction every pool shares at any
/// spatial rank.
fn reduce_windows(
    program: &mut Vec<Op>,
    body: ScalarOp,
    init: ReduceInit,
    windowed: NodeId,
    spec: &WindowSpec,
    name: &str,
) -> NodeId {
    build_reduce(
        program,
        body,
        init,
        windowed,
        identity_pattern(spec.iter_rank()),
        projection(spec.iter_rank() as u16, &spec.kept_axes()),
        Some(format!("{name}{}d", spec.spatial())),
    )
}

/// `Conv`, rank-3 `[n, ci, w]` image and rank-3 `[co, ci, kw]` weight
/// (`group=1` only -- see [`lower_conv`]'s own doc for why the 2D path
/// supports `group`; the same static channel-slice + [`concat_pair`]
/// decomposition applies here unchanged and is deferred only for lack of
/// time, not a boundary). Otherwise the exact rank-3 mirror of
/// [`conv2d_core`]: [`pad_axis`] on the one spatial axis,
/// [`window_materialize1d`], `Elementwise(Multiply)` against the weight,
/// `Reduce(Add)` over `(ci, kw)`.
fn conv1d_core(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    image: &Value,
    weight: &Value,
    bias: Option<&Value>,
    attrs: Conv2dAttrs,
) -> Result<Value, LowerError> {
    let name = node.name.to_string();
    let op_type = node.op_type.to_string();
    let batch = image.shape[0];
    let out_channels = weight.shape[0];
    let kernel_w = weight.shape[2];

    let padded = pad_axis(
        program,
        image,
        2,
        attrs.pad_left as u64,
        attrs.pad_right as u64,
        0.0,
    );
    let out_w = conv_output_extent(padded.shape[2], kernel_w, attrs.stride_w, attrs.dilation_w)
        .ok_or_else(|| LowerError::UnsupportedShape {
            name: name.clone(),
            op_type: op_type.clone(),
            reason: "Conv1d kernel does not fit the padded input width".to_string(),
        })?;

    let spec = WindowSpec {
        out: alloc::vec![out_w],
        kernel: alloc::vec![kernel_w],
        stride: alloc::vec![attrs.stride_w],
        dilation: alloc::vec![attrs.dilation_w],
    };
    let windowed = window_materialize(program, &padded, &spec);

    // shared iteration space: 0=n 1=co 2=ow 3=ci 4=kw
    let windowed_pattern = projection(5, &[0, 3, 2, 4]);
    let weight_pattern = projection(5, &[1, 3, 4]);
    let product = build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![
            (windowed.node, IndexMap::Affine(windowed_pattern)),
            (weight.node, IndexMap::Affine(weight_pattern))
        ],
    );

    let out_shape = alloc::vec![batch, out_channels, out_w];
    let reduced = build_reduce(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        identity_pattern(5),
        projection(5, &[0, 1, 2]),
        Some("conv1d".to_string()),
    );

    let result = match bias {
        Some(bias) => {
            if bias.shape != alloc::vec![out_channels] {
                return Err(LowerError::UnsupportedShape {
                    name,
                    op_type,
                    reason: "Conv bias must be a rank-1 tensor sized to out_channels".to_string(),
                });
            }
            build_elementwise(
                program,
                ScalarOp::Add,
                alloc::vec![
                    (reduced, IndexMap::Affine(identity_pattern(3))),
                    (bias.node, IndexMap::Affine(projection(3, &[1])))
                ],
            )
        }
        None => reduced,
    };
    Ok(Value {
        node: result,
        shape: out_shape,
        view: None,
        flatten_source: None,
    })
}

/// The `strides`/`dilations`/`pads` 2D `Conv` attribute triple, parsed once
/// and shared by [`conv2d_core`] and every group slice [`lower_conv`] builds.
#[derive(Debug, Clone, Copy)]
struct Conv2dAttrs {
    stride_h: i64,
    stride_w: i64,
    dilation_h: i64,
    dilation_w: i64,
    pad_top: i64,
    pad_left: i64,
    pad_bottom: i64,
    pad_right: i64,
}

/// The `SAME_UPPER`/`SAME_LOWER` pad split for one spatial axis, ONNX's own
/// formula: enough total padding that `out = ceil(in / stride)`, split so
/// the larger half lands after the axis for `SAME_UPPER` and before it for
/// `SAME_LOWER`. Feeds straight into the same `pad_axis`/`conv_output_extent`
/// pair the explicit `pads` attribute already drives -- no new padding
/// machinery, only where the two numbers come from.
fn same_pad_axis(
    input_extent: u64,
    kernel_extent: u64,
    stride: i64,
    dilation: i64,
    lower: bool,
) -> (i64, i64) {
    let stride = stride as u64;
    let output_extent = input_extent.div_ceil(stride).max(1);
    let span = (dilation as u64) * kernel_extent.saturating_sub(1) + 1;
    let needed = ((output_extent - 1) * stride + span).saturating_sub(input_extent);
    let small = needed / 2;
    let large = needed - small;
    if lower {
        (large as i64, small as i64)
    } else {
        (small as i64, large as i64)
    }
}

/// Resolves `strides`/`dilations`/`pads` for a 2D `Conv`/`ConvTranspose`
/// window, honoring `auto_pad` (`NOTSET` reads the explicit `pads`
/// attribute unchanged; `VALID` means zero padding; `SAME_UPPER`/
/// `SAME_LOWER` compute it via [`same_pad_axis`] from the image and kernel
/// spatial extents) -- the one place every 2D window op resolves padding, so
/// `auto_pad` support lands once for `Conv`, `MaxPool`, and `AveragePool`.
fn parse_conv2d_attrs(
    node: &NodeProto<'_>,
    image_h: u64,
    image_w: u64,
    kernel_h: u64,
    kernel_w: u64,
) -> Result<Conv2dAttrs, LowerError> {
    let name = node.name.to_string();
    let op_type = node.op_type.to_string();
    let strides = attr_ints_or(node, "strides", &[1, 1]);
    let dilations = attr_ints_or(node, "dilations", &[1, 1]);
    if strides.len() != 2 || dilations.len() != 2 {
        return Err(LowerError::UnsupportedShape {
            name,
            op_type,
            reason: "Conv lowering supports 2D strides/dilations only".to_string(),
        });
    }
    let (stride_h, stride_w) = (strides[0], strides[1]);
    let (dilation_h, dilation_w) = (dilations[0], dilations[1]);

    let auto_pad = attr_str(node, "auto_pad").unwrap_or(b"NOTSET");
    let (pad_top, pad_bottom, pad_left, pad_right) = match auto_pad {
        b"NOTSET" => {
            let pads = attr_ints_or(node, "pads", &[0, 0, 0, 0]);
            if pads.len() != 4 {
                return Err(LowerError::UnsupportedShape {
                    name,
                    op_type,
                    reason: "Conv lowering supports 2D pads only".to_string(),
                });
            }
            (pads[0], pads[2], pads[1], pads[3])
        }
        b"VALID" => (0, 0, 0, 0),
        b"SAME_UPPER" | b"SAME_LOWER" => {
            let lower = auto_pad == b"SAME_LOWER";
            let (top, bottom) = same_pad_axis(image_h, kernel_h, stride_h, dilation_h, lower);
            let (left, right) = same_pad_axis(image_w, kernel_w, stride_w, dilation_w, lower);
            (top, bottom, left, right)
        }
        _ => {
            return Err(LowerError::UnsupportedShape {
                name,
                op_type,
                reason: "Conv lowering supports auto_pad NOTSET/VALID/SAME_UPPER/SAME_LOWER only"
                    .to_string(),
            });
        }
    };
    Ok(Conv2dAttrs {
        stride_h,
        stride_w,
        dilation_h,
        dilation_w,
        pad_top,
        pad_left,
        pad_bottom,
        pad_right,
    })
}

/// [`Conv1dAttrs::stride_w`]/etc. parsed from a `Conv1d` node's
/// `strides`/`dilations`/`pads`, reusing [`Conv2dAttrs`]'s field names so
/// [`conv1d_core`] shares its parameter shape with [`conv2d_core`] -- the
/// unused `_h` fields are never read on the rank-3 path.
fn parse_conv1d_attrs(
    node: &NodeProto<'_>,
    image_w: u64,
    kernel_w: u64,
) -> Result<Conv2dAttrs, LowerError> {
    let name = node.name.to_string();
    let op_type = node.op_type.to_string();
    let strides = attr_ints_or(node, "strides", &[1]);
    let dilations = attr_ints_or(node, "dilations", &[1]);
    if strides.len() != 1 || dilations.len() != 1 {
        return Err(LowerError::UnsupportedShape {
            name,
            op_type,
            reason: "Conv1d lowering supports 1D strides/dilations only".to_string(),
        });
    }
    let (stride_w, dilation_w) = (strides[0], dilations[0]);

    let auto_pad = attr_str(node, "auto_pad").unwrap_or(b"NOTSET");
    let (pad_left, pad_right) = match auto_pad {
        b"NOTSET" => {
            let pads = attr_ints_or(node, "pads", &[0, 0]);
            if pads.len() != 2 {
                return Err(LowerError::UnsupportedShape {
                    name,
                    op_type,
                    reason: "Conv1d lowering supports 1D pads only".to_string(),
                });
            }
            (pads[0], pads[1])
        }
        b"VALID" => (0, 0),
        b"SAME_UPPER" | b"SAME_LOWER" => same_pad_axis(
            image_w,
            kernel_w,
            stride_w,
            dilation_w,
            auto_pad == b"SAME_LOWER",
        ),
        _ => {
            return Err(LowerError::UnsupportedShape {
                name,
                op_type,
                reason: "Conv1d lowering supports auto_pad NOTSET/VALID/SAME_UPPER/SAME_LOWER only"
                    .to_string(),
            });
        }
    };
    Ok(Conv2dAttrs {
        stride_h: 1,
        stride_w,
        dilation_h: 1,
        dilation_w,
        pad_top: 0,
        pad_left,
        pad_bottom: 0,
        pad_right,
    })
}

/// `Conv`, rank-3 (`group >= 1`): parses attrs, validates channels, and
/// calls [`conv1d_core`] directly for `group=1`, or once per group over a
/// static channel slice ([`slice_axis_range`]) for `group > 1`, concatenating
/// the per-group outputs back along the output-channel axis
/// ([`concat_pair`]) -- the exact rank-3 mirror of [`lower_conv`]'s
/// `group != 1` decomposition (see that function's own doc for why this is
/// the RISC-correct resolution rather than a fused `IndexMap`).
fn lower_conv1d(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    image: Value,
    weight: Value,
) -> Result<(), LowerError> {
    let name = node.name.to_string();
    let op_type = node.op_type.to_string();

    let group = attr_int(node, "group").unwrap_or(1);
    if group < 1 {
        return Err(LowerError::UnsupportedShape {
            name,
            op_type,
            reason: "Conv1d group attribute must be >= 1".to_string(),
        });
    }
    let group = group as u64;

    let attrs = parse_conv1d_attrs(node, image.shape[2], weight.shape[2])?;
    let bias = optional_bias(program, values, node)?;

    if group == 1 {
        let in_channels = image.shape[1];
        if weight.shape[1] != in_channels {
            return Err(LowerError::UnsupportedShape {
                name: node.name.to_string(),
                op_type: node.op_type.to_string(),
                reason: format!(
                    "Conv1d weight in-channels {} does not match image channels {in_channels}",
                    weight.shape[1]
                ),
            });
        }
        let result = conv1d_core(program, node, &image, &weight, bias.as_ref(), attrs)?;
        bind_output(values, node, 0, result.node, result.shape);
        return Ok(());
    }

    let in_channels = image.shape[1];
    let total_out_channels = weight.shape[0];
    let weight_in_channels = weight.shape[1];
    if !in_channels.is_multiple_of(group) || !total_out_channels.is_multiple_of(group) {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason: format!(
                "Conv1d image channels {in_channels} and weight output channels {total_out_channels} must both be evenly divisible by group {group}"
            ),
        });
    }
    let in_channels_per_group = in_channels / group;
    let out_channels_per_group = total_out_channels / group;
    if weight_in_channels != in_channels_per_group {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason: format!(
                "Conv1d weight in-channels {weight_in_channels} does not match image channels {in_channels} / group {group}"
            ),
        });
    }
    if let Some(bias) = &bias
        && bias.shape != alloc::vec![total_out_channels]
    {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason:
                "Conv1d bias must be a rank-1 tensor sized to the total (grouped) output channels"
                    .to_string(),
        });
    }

    let mut accumulator: Option<Value> = None;
    for group_index in 0..group {
        let image_slice = slice_axis_range(
            program,
            &image,
            1,
            group_index * in_channels_per_group,
            in_channels_per_group,
        );
        let weight_slice = slice_axis_range(
            program,
            &weight,
            0,
            group_index * out_channels_per_group,
            out_channels_per_group,
        );
        let bias_slice = bias.as_ref().map(|bias| {
            slice_axis_range(
                program,
                bias,
                0,
                group_index * out_channels_per_group,
                out_channels_per_group,
            )
        });
        let group_result = conv1d_core(
            program,
            node,
            &image_slice,
            &weight_slice,
            bias_slice.as_ref(),
            attrs,
        )?;
        accumulator = Some(match accumulator {
            None => group_result,
            Some(previous) => concat_pair(program, node, &previous, &group_result, 1)?,
        });
    }
    let Some(result) = accumulator else {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason: "Conv1d group must be >= 1".to_string(),
        });
    };
    bind_output(values, node, 0, result.node, result.shape);
    Ok(())
}

/// The `group=1` `Conv` core: `Reduce(Add)` over `Elementwise(Multiply)` of
/// the materialized window against the kernel weights -- `specs/conv2d.toml`'s
/// composition (see that file's own doc), with the weight tensor left at its
/// natural ONNX `[co, ci, kh, kw]` shape (a pure per-axis projection, no
/// broadcast-to-every-output-position replication) since [`window_materialize`]
/// already supplies the pure `oy`/`ox` projections `shape::infer` needs.
/// [`lower_conv`] calls this once directly for `group=1`, or once per group
/// (each group's slice already matching this shape) for `group != 1`.
fn conv2d_core(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    image: &Value,
    weight: &Value,
    bias: Option<&Value>,
    attrs: Conv2dAttrs,
    op_name: Option<String>,
) -> Result<Value, LowerError> {
    let name = node.name.to_string();
    let op_type = node.op_type.to_string();
    let batch = image.shape[0];
    let out_channels = weight.shape[0];
    let kernel_h = weight.shape[2];
    let kernel_w = weight.shape[3];

    let padded_w = pad_axis(
        program,
        image,
        3,
        attrs.pad_left as u64,
        attrs.pad_right as u64,
        0.0,
    );
    let padded = pad_axis(
        program,
        &padded_w,
        2,
        attrs.pad_top as u64,
        attrs.pad_bottom as u64,
        0.0,
    );

    let out_h = conv_output_extent(padded.shape[2], kernel_h, attrs.stride_h, attrs.dilation_h)
        .ok_or_else(|| LowerError::UnsupportedShape {
            name: name.clone(),
            op_type: op_type.clone(),
            reason: "Conv kernel does not fit the padded image height".to_string(),
        })?;
    let out_w = conv_output_extent(padded.shape[3], kernel_w, attrs.stride_w, attrs.dilation_w)
        .ok_or_else(|| LowerError::UnsupportedShape {
            name: name.clone(),
            op_type: op_type.clone(),
            reason: "Conv kernel does not fit the padded image width".to_string(),
        })?;

    let windowed = window_materialize(
        program,
        &padded,
        &WindowSpec {
            out: alloc::vec![out_h, out_w],
            kernel: alloc::vec![kernel_h, kernel_w],
            stride: alloc::vec![attrs.stride_h, attrs.stride_w],
            dilation: alloc::vec![attrs.dilation_h, attrs.dilation_w],
        },
    );

    // shared iteration space: 0=n 1=co 2=oy 3=ox 4=ci 5=ky 6=kx
    let windowed_pattern = projection(7, &[0, 4, 2, 3, 5, 6]);
    let weight_pattern = projection(7, &[1, 4, 5, 6]);
    let product = build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![
            (windowed.node, IndexMap::Affine(windowed_pattern)),
            (weight.node, IndexMap::Affine(weight_pattern))
        ],
    );

    let out_shape = alloc::vec![batch, out_channels, out_h, out_w];
    let reduced = build_reduce(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        identity_pattern(7),
        projection(7, &[0, 1, 2, 3]),
        op_name,
    );

    let result = match bias {
        Some(bias) => {
            if bias.shape != alloc::vec![out_channels] {
                return Err(LowerError::UnsupportedShape {
                    name,
                    op_type,
                    reason: "Conv bias must be a rank-1 tensor sized to out_channels".to_string(),
                });
            }
            build_elementwise(
                program,
                ScalarOp::Add,
                alloc::vec![
                    (reduced, IndexMap::Affine(identity_pattern(4))),
                    (bias.node, IndexMap::Affine(projection(4, &[1])))
                ],
            )
        }
        None => reduced,
    };
    Ok(Value {
        node: result,
        shape: out_shape,
        view: None,
        flatten_source: None,
    })
}

/// The `strides`/`dilations`/`pads` 3D `Conv`/pooling attribute sextuple --
/// [`Conv2dAttrs`]'s three-spatial-axis mirror.
#[derive(Debug, Clone, Copy)]
struct Conv3dAttrs {
    stride_d: i64,
    stride_h: i64,
    stride_w: i64,
    dilation_d: i64,
    dilation_h: i64,
    dilation_w: i64,
    pad_d0: i64,
    pad_h0: i64,
    pad_w0: i64,
    pad_d1: i64,
    pad_h1: i64,
    pad_w1: i64,
}

/// [`parse_conv2d_attrs`]'s rank-5 mirror: same `auto_pad`
/// (`NOTSET`/`VALID`/`SAME_UPPER`/`SAME_LOWER`) resolution via
/// [`same_pad_axis`], three spatial axes instead of two. ONNX's `pads`
/// attribute for a 3D op is `[d0, h0, w0, d1, h1, w1]` (all "begin" axes,
/// then all "end" axes).
fn parse_conv3d_attrs(
    node: &NodeProto<'_>,
    image_d: u64,
    image_h: u64,
    image_w: u64,
    kernel_d: u64,
    kernel_h: u64,
    kernel_w: u64,
) -> Result<Conv3dAttrs, LowerError> {
    let name = node.name.to_string();
    let op_type = node.op_type.to_string();
    let strides = attr_ints_or(node, "strides", &[1, 1, 1]);
    let dilations = attr_ints_or(node, "dilations", &[1, 1, 1]);
    if strides.len() != 3 || dilations.len() != 3 {
        return Err(LowerError::UnsupportedShape {
            name,
            op_type,
            reason: "Conv lowering supports 3D strides/dilations only".to_string(),
        });
    }
    let (stride_d, stride_h, stride_w) = (strides[0], strides[1], strides[2]);
    let (dilation_d, dilation_h, dilation_w) = (dilations[0], dilations[1], dilations[2]);

    let auto_pad = attr_str(node, "auto_pad").unwrap_or(b"NOTSET");
    let (pad_d0, pad_d1, pad_h0, pad_h1, pad_w0, pad_w1) = match auto_pad {
        b"NOTSET" => {
            let pads = attr_ints_or(node, "pads", &[0, 0, 0, 0, 0, 0]);
            if pads.len() != 6 {
                return Err(LowerError::UnsupportedShape {
                    name,
                    op_type,
                    reason: "Conv lowering supports 3D pads only".to_string(),
                });
            }
            (pads[0], pads[3], pads[1], pads[4], pads[2], pads[5])
        }
        b"VALID" => (0, 0, 0, 0, 0, 0),
        b"SAME_UPPER" | b"SAME_LOWER" => {
            let lower = auto_pad == b"SAME_LOWER";
            let (d0, d1) = same_pad_axis(image_d, kernel_d, stride_d, dilation_d, lower);
            let (h0, h1) = same_pad_axis(image_h, kernel_h, stride_h, dilation_h, lower);
            let (w0, w1) = same_pad_axis(image_w, kernel_w, stride_w, dilation_w, lower);
            (d0, d1, h0, h1, w0, w1)
        }
        _ => {
            return Err(LowerError::UnsupportedShape {
                name,
                op_type,
                reason: "Conv lowering supports auto_pad NOTSET/VALID/SAME_UPPER/SAME_LOWER only"
                    .to_string(),
            });
        }
    };
    Ok(Conv3dAttrs {
        stride_d,
        stride_h,
        stride_w,
        dilation_d,
        dilation_h,
        dilation_w,
        pad_d0,
        pad_h0,
        pad_w0,
        pad_d1,
        pad_h1,
        pad_w1,
    })
}

/// `Conv`, rank-5 `[n, ci, d, h, w]` image and rank-5 `[co, ci, kd, kh, kw]`
/// weight (`group=1` only -- the same static channel-slice + [`concat_pair`]
/// decomposition [`lower_conv`] uses for 2D applies here unchanged and is
/// deferred only for lack of time, not a boundary). The exact rank-5 mirror
/// of [`conv2d_core`]: [`pad_axis`] on each of the three spatial axes,
/// [`window_materialize3d`], `Elementwise(Multiply)` against the weight,
/// `Reduce(Add)` over `(ci, kd, kh, kw)`.
fn conv3d_core(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    image: &Value,
    weight: &Value,
    bias: Option<&Value>,
    attrs: Conv3dAttrs,
) -> Result<Value, LowerError> {
    let name = node.name.to_string();
    let op_type = node.op_type.to_string();
    let batch = image.shape[0];
    let out_channels = weight.shape[0];
    let (kernel_d, kernel_h, kernel_w) = (weight.shape[2], weight.shape[3], weight.shape[4]);

    let padded_w = pad_axis(
        program,
        image,
        4,
        attrs.pad_w0 as u64,
        attrs.pad_w1 as u64,
        0.0,
    );
    let padded_h = pad_axis(
        program,
        &padded_w,
        3,
        attrs.pad_h0 as u64,
        attrs.pad_h1 as u64,
        0.0,
    );
    let padded = pad_axis(
        program,
        &padded_h,
        2,
        attrs.pad_d0 as u64,
        attrs.pad_d1 as u64,
        0.0,
    );

    let out_d = conv_output_extent(padded.shape[2], kernel_d, attrs.stride_d, attrs.dilation_d)
        .ok_or_else(|| LowerError::UnsupportedShape {
            name: name.clone(),
            op_type: op_type.clone(),
            reason: "Conv kernel does not fit the padded image depth".to_string(),
        })?;
    let out_h = conv_output_extent(padded.shape[3], kernel_h, attrs.stride_h, attrs.dilation_h)
        .ok_or_else(|| LowerError::UnsupportedShape {
            name: name.clone(),
            op_type: op_type.clone(),
            reason: "Conv kernel does not fit the padded image height".to_string(),
        })?;
    let out_w = conv_output_extent(padded.shape[4], kernel_w, attrs.stride_w, attrs.dilation_w)
        .ok_or_else(|| LowerError::UnsupportedShape {
            name: name.clone(),
            op_type: op_type.clone(),
            reason: "Conv kernel does not fit the padded image width".to_string(),
        })?;

    let spec = WindowSpec {
        out: alloc::vec![out_d, out_h, out_w],
        kernel: alloc::vec![kernel_d, kernel_h, kernel_w],
        stride: alloc::vec![attrs.stride_d, attrs.stride_h, attrs.stride_w],
        dilation: alloc::vec![attrs.dilation_d, attrs.dilation_h, attrs.dilation_w],
    };
    let windowed = window_materialize(program, &padded, &spec);

    // shared iteration space: 0=n 1=co 2=od 3=oh 4=ow 5=ci 6=kd 7=kh 8=kw
    let windowed_pattern = projection(9, &[0, 5, 2, 3, 4, 6, 7, 8]);
    let weight_pattern = projection(9, &[1, 5, 6, 7, 8]);
    let product = build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![
            (windowed.node, IndexMap::Affine(windowed_pattern)),
            (weight.node, IndexMap::Affine(weight_pattern))
        ],
    );

    let out_shape = alloc::vec![batch, out_channels, out_d, out_h, out_w];
    let reduced = build_reduce(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        identity_pattern(9),
        projection(9, &[0, 1, 2, 3, 4]),
        Some("conv3d".to_string()),
    );

    let result = match bias {
        Some(bias) => {
            if bias.shape != alloc::vec![out_channels] {
                return Err(LowerError::UnsupportedShape {
                    name,
                    op_type,
                    reason: "Conv bias must be a rank-1 tensor sized to out_channels".to_string(),
                });
            }
            build_elementwise(
                program,
                ScalarOp::Add,
                alloc::vec![
                    (reduced, IndexMap::Affine(identity_pattern(5))),
                    (bias.node, IndexMap::Affine(projection(5, &[1])))
                ],
            )
        }
        None => reduced,
    };
    Ok(Value {
        node: result,
        shape: out_shape,
        view: None,
        flatten_source: None,
    })
}

/// `Conv`, rank-5, `group >= 1`: `group=1` calls [`conv3d_core`] directly;
/// `group > 1` decomposes exactly [`lower_conv`]'s rank-4 grouped path does
/// -- `group` static channel slices ([`slice_axis_range`]) of the image
/// (input channels), weight, and bias (output channels), each run through
/// [`conv3d_core`] independently and [`concat_pair`]'d back along the
/// output-channel axis. Weight layout is `[co, ci, kd, kh, kw]`, the same
/// channel-axis positions ([`lower_conv`]'s own doc explains why this loop,
/// not a fused `IndexMap`, is the RISC-correct resolution).
fn lower_conv3d(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
    image: Value,
    weight: Value,
) -> Result<(), LowerError> {
    let name = node.name.to_string();
    let op_type = node.op_type.to_string();

    let group = attr_int(node, "group").unwrap_or(1);
    if group < 1 {
        return Err(LowerError::UnsupportedShape {
            name,
            op_type,
            reason: "Conv3d group attribute must be >= 1".to_string(),
        });
    }
    let group = group as u64;

    let in_channels = image.shape[1];
    let total_out_channels = weight.shape[0];
    let weight_in_channels = weight.shape[1];
    let attrs = parse_conv3d_attrs(
        node,
        image.shape[2],
        image.shape[3],
        image.shape[4],
        weight.shape[2],
        weight.shape[3],
        weight.shape[4],
    )?;
    let bias = optional_bias(program, values, node)?;

    if group == 1 {
        if weight_in_channels != in_channels {
            return Err(LowerError::UnsupportedShape {
                name: node.name.to_string(),
                op_type: node.op_type.to_string(),
                reason: format!(
                    "Conv3d weight in-channels {weight_in_channels} does not match image channels {in_channels}"
                ),
            });
        }
        let result = conv3d_core(program, node, &image, &weight, bias.as_ref(), attrs)?;
        bind_output(values, node, 0, result.node, result.shape);
        return Ok(());
    }

    if !in_channels.is_multiple_of(group) || !total_out_channels.is_multiple_of(group) {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason: format!(
                "Conv3d image channels {in_channels} and weight output channels {total_out_channels} must both be evenly divisible by group {group}"
            ),
        });
    }
    let in_channels_per_group = in_channels / group;
    let out_channels_per_group = total_out_channels / group;
    if weight_in_channels != in_channels_per_group {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason: format!(
                "Conv3d weight in-channels {weight_in_channels} does not match image channels {in_channels} / group {group}"
            ),
        });
    }
    if let Some(bias) = &bias
        && bias.shape != alloc::vec![total_out_channels]
    {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason:
                "Conv3d bias must be a rank-1 tensor sized to the total (grouped) output channels"
                    .to_string(),
        });
    }

    let mut accumulator: Option<Value> = None;
    for group_index in 0..group {
        let image_slice = slice_axis_range(
            program,
            &image,
            1,
            group_index * in_channels_per_group,
            in_channels_per_group,
        );
        let weight_slice = slice_axis_range(
            program,
            &weight,
            0,
            group_index * out_channels_per_group,
            out_channels_per_group,
        );
        let bias_slice = bias.as_ref().map(|bias| {
            slice_axis_range(
                program,
                bias,
                0,
                group_index * out_channels_per_group,
                out_channels_per_group,
            )
        });
        let group_result = conv3d_core(
            program,
            node,
            &image_slice,
            &weight_slice,
            bias_slice.as_ref(),
            attrs,
        )?;
        accumulator = Some(match accumulator {
            None => group_result,
            Some(previous) => concat_pair(program, node, &previous, &group_result, 1)?,
        });
    }
    let Some(result) = accumulator else {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason: "Conv3d group must be >= 1".to_string(),
        });
    };
    bind_output(values, node, 0, result.node, result.shape);
    Ok(())
}

/// `Conv`, `group >= 1`: `group=1` calls [`conv2d_core`] directly; `group > 1`
/// decomposes into `group` independent [`conv2d_core`] calls, each over a
/// static, in-bounds channel *slice* ([`slice_axis_range`]) of the image
/// (input channels `[g*(Ci/G), (g+1)*(Ci/G))`) and the weight/bias (output
/// channels `[g*(Co/G), (g+1)*(Co/G))`), then [`concat_pair`]s the `group`
/// per-group outputs back along the output-channel axis.
///
/// This is the RISC-correct resolution, not a workaround: a single fused
/// `IndexMap` for grouped conv would need `co / (Co/G)` to pick each output
/// channel's input-channel range, and floor-division has no [`AxisTerm`]
/// (affine sums coefficients, never divides) -- the same limit that keeps
/// reshape-merge a layout op rather than an `IndexMap`. `group` is a
/// *static* extent, so the loop below is a lower-time unroll (`group` more
/// `Op`s in `program`), never a runtime branch -- no div/mod anywhere, no new
/// `Op`/`ScalarOp`/`IndexMap` variant.
fn lower_conv(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let image = materialize_view(program, node, lookup(values, node, 0)?)?;
    let weight = materialize_view(program, node, lookup(values, node, 1)?)?;
    let name = node.name.to_string();
    let op_type = node.op_type.to_string();

    if image.shape.len() == 3 && weight.shape.len() == 3 {
        return lower_conv1d(program, values, node, image, weight);
    }
    if image.shape.len() == 5 && weight.shape.len() == 5 {
        return lower_conv3d(program, values, node, image, weight);
    }

    if image.shape.len() != 4 || weight.shape.len() != 4 {
        return Err(LowerError::UnsupportedShape {
            name,
            op_type,
            reason: "Conv lowering supports 1D convolution (rank-3 NCW image/CoCiKw weight), 2D convolution (rank-4 NCHW image, rank-4 CoCiKhKw weight), or 3D convolution (rank-5 NCDHW image, rank-5 CoCiKdKhKw weight) only".to_string(),
        });
    }
    let group = attr_int(node, "group").unwrap_or(1);
    if group < 1 {
        return Err(LowerError::UnsupportedShape {
            name,
            op_type,
            reason: "Conv group attribute must be >= 1".to_string(),
        });
    }
    let group = group as u64;

    let attrs = parse_conv2d_attrs(
        node,
        image.shape[2],
        image.shape[3],
        weight.shape[2],
        weight.shape[3],
    )?;
    let batch = image.shape[0];
    let in_channels = image.shape[1];
    let total_out_channels = weight.shape[0];
    let weight_in_channels = weight.shape[1];

    let bias = optional_bias(program, values, node)?;

    if group == 1 {
        if weight_in_channels != in_channels {
            return Err(LowerError::UnsupportedShape {
                name: node.name.to_string(),
                op_type: node.op_type.to_string(),
                reason: format!(
                    "Conv weight in-channels {weight_in_channels} does not match image channels {in_channels}"
                ),
            });
        }
        let result = conv2d_core(
            program,
            node,
            &image,
            &weight,
            bias.as_ref(),
            attrs,
            Some("conv2d".to_string()),
        )?;
        bind_output(values, node, 0, result.node, result.shape);
        return Ok(());
    }

    if in_channels % group != 0 || total_out_channels % group != 0 || batch == 0 {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason: format!(
                "Conv image channels {in_channels} and weight output channels {total_out_channels} must both be evenly divisible by group {group}"
            ),
        });
    }
    let in_channels_per_group = in_channels / group;
    let out_channels_per_group = total_out_channels / group;
    if weight_in_channels != in_channels_per_group {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason: format!(
                "Conv weight in-channels {weight_in_channels} does not match image channels {in_channels} / group {group}"
            ),
        });
    }
    if let Some(bias) = &bias
        && bias.shape != alloc::vec![total_out_channels]
    {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason:
                "Conv bias must be a rank-1 tensor sized to the total (grouped) output channels"
                    .to_string(),
        });
    }

    let mut accumulator: Option<Value> = None;
    for group_index in 0..group {
        let image_slice = slice_axis_range(
            program,
            &image,
            1,
            group_index * in_channels_per_group,
            in_channels_per_group,
        );
        let weight_slice = slice_axis_range(
            program,
            &weight,
            0,
            group_index * out_channels_per_group,
            out_channels_per_group,
        );
        let bias_slice = bias.as_ref().map(|bias| {
            slice_axis_range(
                program,
                bias,
                0,
                group_index * out_channels_per_group,
                out_channels_per_group,
            )
        });
        let group_result = conv2d_core(
            program,
            node,
            &image_slice,
            &weight_slice,
            bias_slice.as_ref(),
            attrs,
            None,
        )?;
        accumulator = Some(match accumulator {
            None => group_result,
            Some(previous) => concat_pair(program, node, &previous, &group_result, 1)?,
        });
    }
    let Some(result) = accumulator else {
        return Err(LowerError::UnsupportedShape {
            name: node.name.to_string(),
            op_type: node.op_type.to_string(),
            reason: "Conv group must be >= 1".to_string(),
        });
    };
    bind_output(values, node, 0, result.node, result.shape);
    Ok(())
}

/// The `Conv`/`MaxPool`/`AveragePool`-shared plan: parse `kernel_shape`/
/// `strides`/`dilations`/`pads`, pad the input, and derive the pooled output
/// shape -- the same [`pad_axis`]/[`conv_output_extent`] steps [`lower_conv`]
/// runs, minus the weight operand pooling has none of.
struct PoolPlan {
    padded: Value,
    spec: WindowSpec,
    out_shape: Vec<u64>,
    /// Per spatial axis, the padding this plan applied before the axis and
    /// after it -- post `auto_pad`/`ceil_mode` resolution, so a caller
    /// needing a *parallel* pad (e.g. [`lower_averagepool`]'s valid-count
    /// divisor, padded with `0.0` the same way the data was) reproduces the
    /// exact same padding without re-deriving `auto_pad`/`ceil_mode` itself.
    begins: Vec<u64>,
    ends: Vec<u64>,
    /// Per spatial axis, the trailing padding `ceil_mode` added past the
    /// declared pads: counted by no average divisor, unlike a declared pad.
    overhang: Vec<u64>,
}

/// The input's spatial rank (`rank - 2`), refused by name and value outside
/// `1..=3`.
fn pool_spatial_rank(node: &NodeProto<'_>, image: &Value) -> Result<usize, LowerError> {
    let spatial = image.shape.len().saturating_sub(2);
    if (1..=3).contains(&spatial) {
        return Ok(spatial);
    }
    Err(extra::reject(
        node,
        format!(
            "{} lowering supports spatial rank 1 to 3, got spatial rank {spatial} (input rank {})",
            node.op_type,
            image.shape.len()
        ),
    ))
}

/// `name` as `count` entries, defaulting to `fill` repeated; a wrong length
/// refuses with the op, the attribute and both lengths.
fn pool_vector(
    node: &NodeProto<'_>,
    name: &str,
    fill: i64,
    count: usize,
) -> Result<Vec<i64>, LowerError> {
    let values = attr_ints_or(node, name, &alloc::vec![fill; count]);
    if values.len() == count {
        return Ok(values);
    }
    Err(extra::reject(
        node,
        format!(
            "{} {name} must have {count} entries, got {}",
            node.op_type,
            values.len()
        ),
    ))
}

/// `(begins, ends)` per spatial axis for `auto_pad`: `NOTSET` reads `pads`
/// (ONNX lays them out as all begins, then all ends), `VALID` is zero, and
/// `SAME_UPPER`/`SAME_LOWER` come from [`same_pad_axis`].
fn pool_pads(
    node: &NodeProto<'_>,
    image: &Value,
    spec: &WindowSpec,
) -> Result<(Vec<i64>, Vec<i64>), LowerError> {
    let spatial = spec.kernel.len();
    match attr_str(node, "auto_pad").unwrap_or(b"NOTSET") {
        b"NOTSET" => {
            let pads = pool_vector(node, "pads", 0, 2 * spatial)?;
            Ok((pads[..spatial].to_vec(), pads[spatial..].to_vec()))
        }
        b"VALID" => Ok((alloc::vec![0; spatial], alloc::vec![0; spatial])),
        side @ (b"SAME_UPPER" | b"SAME_LOWER") => Ok((0..spatial)
            .map(|axis| {
                let lower = side == b"SAME_LOWER";
                let (extent, kernel) = (image.shape[2 + axis], spec.kernel[axis]);
                same_pad_axis(
                    extent,
                    kernel,
                    spec.stride[axis],
                    spec.dilation[axis],
                    lower,
                )
            })
            .unzip()),
        _ => Err(extra::reject(
            node,
            format!(
                "{} lowering supports auto_pad NOTSET/VALID/SAME_UPPER/SAME_LOWER only",
                node.op_type
            ),
        )),
    }
}

/// One axis's `(out extent, trailing pad)`: `ceil_mode` grows the trailing
/// pad to fit the last window, otherwise the declared pads stand.
fn pool_axis(
    ceil_mode: bool,
    extent: u64,
    pads: (u64, u64),
    kernel: u64,
    stride: i64,
    dilation: i64,
) -> Option<(u64, u64)> {
    let (begin, end) = pads;
    if ceil_mode {
        return conv_output_extent_ceil(extent, begin, end, kernel, stride, dilation);
    }
    conv_output_extent(extent + begin + end, kernel, stride, dilation).map(|out| (out, end))
}

/// The window spec with its kernel, strides and dilations resolved and no
/// output extents yet (those come from [`pool_axis`]).
fn pool_spec(node: &NodeProto<'_>, spatial: usize) -> Result<WindowSpec, LowerError> {
    let kernel = attr_ints(node, "kernel_shape").ok_or_else(|| {
        extra::reject(
            node,
            format!("{} requires a kernel_shape attribute", node.op_type),
        )
    })?;
    if kernel.len() != spatial {
        let reason = format!(
            "{} kernel_shape must have {spatial} entries, got {}",
            node.op_type,
            kernel.len()
        );
        return Err(extra::reject(node, reason));
    }
    Ok(WindowSpec {
        out: Vec::new(),
        kernel: kernel.iter().map(|&extent| extent as u64).collect(),
        stride: pool_vector(node, "strides", 1, spatial)?,
        dilation: pool_vector(node, "dilations", 1, spatial)?,
    })
}

/// The `MaxPool`/`AveragePool`/`LpPool` plan over 1, 2 or 3 spatial axes:
/// parse `kernel_shape`/`strides`/`dilations`/`pads`, pad the input with
/// `fill`, and derive the pooled output shape.
fn plan_pool(
    program: &mut Vec<Op>,
    node: &NodeProto<'_>,
    image: &Value,
    fill: f32,
) -> Result<PoolPlan, LowerError> {
    let spatial = pool_spatial_rank(node, image)?;
    let mut spec = pool_spec(node, spatial)?;
    let (begins, declared_ends) = pool_pads(node, image, &spec)?;
    let ceil_mode = attr_int(node, "ceil_mode").unwrap_or(0) != 0;
    let (mut begin_pads, mut end_pads, mut overhang) = (Vec::new(), Vec::new(), Vec::new());
    for axis in 0..spatial {
        let (begin, declared) = (begins[axis] as u64, declared_ends[axis] as u64);
        let extent = image.shape[2 + axis];
        let (kernel, stride, dilation) =
            (spec.kernel[axis], spec.stride[axis], spec.dilation[axis]);
        let (out, end) = pool_axis(
            ceil_mode,
            extent,
            (begin, declared),
            kernel,
            stride,
            dilation,
        )
        .ok_or_else(|| {
            let reason = format!(
                "{} kernel does not fit the padded spatial axis {axis}",
                node.op_type
            );
            extra::reject(node, reason)
        })?;
        spec.out.push(out);
        begin_pads.push(begin);
        end_pads.push(end);
        overhang.push(end - declared);
    }
    let padded = (0..spatial).fold(image.clone(), |value, axis| {
        pad_axis(
            program,
            &value,
            2 + axis,
            begin_pads[axis],
            end_pads[axis],
            fill,
        )
    });
    let out_shape = image.shape[..2].iter().chain(&spec.out).copied().collect();
    Ok(PoolPlan {
        padded,
        spec,
        out_shape,
        begins: begin_pads,
        ends: end_pads,
        overhang,
    })
}

/// A `[n, c, h, w]`-shaped, spatial-axis-broadcast coordinate field: every
/// position `(n, c, h, w)` holds `h` (`axis == 2`) or `w` (`axis == 3`) as a
/// plain `f32` value -- an [`Op::Iota`] over just that one spatial extent,
/// multiplied against a full-rank all-`1.0` [`Op::Constant`] so every other
/// axis is also pinned ([`window_materialize`]'s own doc explains why a
/// partial-rank operand alone leaves `shape::infer` unable to resolve the
/// other axes). [`window_materialize`]d with the same [`WindowSpec`] a
/// `MaxPool` data pass used, this becomes "the real padded-space row (or
/// column) of every window cell" -- [`lower_maxpool`]'s `Indices` machinery
/// reads it straight off, no new `Op`/`ScalarOp`/`IndexMap`.
fn coordinate_image(program: &mut Vec<Op>, shape: &[u64], axis: u16) -> Value {
    let extent = shape[axis as usize];
    let ones = append(
        program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: shape
                .iter()
                .map(|&value| Extent::Static(value as u32))
                .collect(),
            value: 1.0,
        },
    );
    let iota = append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(extent as u32),
        },
    );
    let id = build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![
            (iota, IndexMap::Affine(projection(4, &[axis]))),
            (ones, IndexMap::Affine(identity_pattern(4)))
        ],
    );
    Value {
        node: id,
        shape: shape.to_vec(),
        view: None,
        flatten_source: None,
    }
}

/// `MaxPool`'s optional second (`Indices`) output: the position, in the
/// *flattened original* (unpadded) input, of the window's winning cell --
/// ONNX's own contract, `storage_order=0` row-major
/// (`idx = ((n*C + c)*H + h)*W + w`) or `=1` column-major
/// (`idx = ((n*C + c)*W + w)*H + h`).
///
/// No new gather/argmax primitive: [`coordinate_image`] + [`window_materialize`]
/// give every window cell's real `(h, w)`; `n`/`c` come the same way, off
/// [`Op::Iota`]s pinned against the same full-rank stamp; the flat index is
/// plain elementwise arithmetic (multiply-add, matching ONNX's own
/// row-major/column-major formula). Which cell WON the max is
/// `ScalarOp::Equal` against the already-computed max, broadcast back into
/// the window; ties are broken toward the smallest flat index --
/// [`ScalarOp::Select`] routes every non-winning cell to a sentinel larger
/// than any real index, and `Reduce(Minimum)` over the window then picks it,
/// which is exactly "first" in whichever order `storage_order` names, since
/// that order is what the flat-index formula itself encodes.
// mirrors `window_materialize3d`'s own precedent: one field group per
// caller (padding/plan/spec), not a bespoke struct for a single call site.
#[allow(clippy::too_many_arguments)]
fn maxpool_indices(
    program: &mut Vec<Op>,
    windowed: &Value,
    row_max: NodeId,
    padded_shape: &[u64],
    original: (u64, u64),
    pads: (u64, u64),
    spec: &WindowSpec,
    storage_order: i64,
) -> NodeId {
    let ((original_h, original_w), (pad_top, pad_left)) = (original, pads);
    let (n, channels) = (padded_shape[0], padded_shape[1]);

    let row_image = coordinate_image(program, padded_shape, 2);
    let col_image = coordinate_image(program, padded_shape, 3);
    let row_windowed = window_materialize(program, &row_image, spec);
    let col_windowed = window_materialize(program, &col_image, spec);
    let pad_top_c = constant_scalar(program, pad_top as f32);
    let pad_left_c = constant_scalar(program, pad_left as f32);
    let row_original = build_elementwise(
        program,
        ScalarOp::Subtract,
        alloc::vec![
            (row_windowed.node, IndexMap::Affine(identity_pattern(6))),
            (pad_top_c, IndexMap::Affine(scalar_broadcast_pattern(6)))
        ],
    );
    let col_original = build_elementwise(
        program,
        ScalarOp::Subtract,
        alloc::vec![
            (col_windowed.node, IndexMap::Affine(identity_pattern(6))),
            (pad_left_c, IndexMap::Affine(scalar_broadcast_pattern(6)))
        ],
    );

    let full_stamp = append(
        program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: alloc::vec![
                n,
                channels,
                spec.out[0],
                spec.out[1],
                spec.kernel[0],
                spec.kernel[1]
            ]
            .iter()
            .map(|&value| Extent::Static(value as u32))
            .collect(),
            value: 1.0,
        },
    );
    let n_iota = append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(n as u32),
        },
    );
    let n_value = build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![
            (n_iota, IndexMap::Affine(projection(6, &[0]))),
            (full_stamp, IndexMap::Affine(identity_pattern(6)))
        ],
    );
    let c_iota = append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(channels as u32),
        },
    );
    let c_value = build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![
            (c_iota, IndexMap::Affine(projection(6, &[1]))),
            (full_stamp, IndexMap::Affine(identity_pattern(6)))
        ],
    );
    let channels_c = constant_scalar(program, channels as f32);
    let n_scaled = build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![
            (n_value, IndexMap::Affine(identity_pattern(6))),
            (channels_c, IndexMap::Affine(scalar_broadcast_pattern(6)))
        ],
    );
    let nc = build_elementwise(
        program,
        ScalarOp::Add,
        alloc::vec![
            (n_scaled, IndexMap::Affine(identity_pattern(6))),
            (c_value, IndexMap::Affine(identity_pattern(6)))
        ],
    );

    let (major_extent, major_term, minor_term) = if storage_order == 0 {
        (original_h, row_original, col_original)
    } else {
        (original_w, col_original, row_original)
    };
    let major_extent_c = constant_scalar(program, major_extent as f32);
    let step1 = build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![
            (nc, IndexMap::Affine(identity_pattern(6))),
            (
                major_extent_c,
                IndexMap::Affine(scalar_broadcast_pattern(6))
            )
        ],
    );
    let step2 = build_elementwise(
        program,
        ScalarOp::Add,
        alloc::vec![
            (step1, IndexMap::Affine(identity_pattern(6))),
            (major_term, IndexMap::Affine(identity_pattern(6)))
        ],
    );
    let minor_extent = if storage_order == 0 {
        original_w
    } else {
        original_h
    };
    let minor_extent_c = constant_scalar(program, minor_extent as f32);
    let step3 = build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![
            (step2, IndexMap::Affine(identity_pattern(6))),
            (
                minor_extent_c,
                IndexMap::Affine(scalar_broadcast_pattern(6))
            )
        ],
    );
    let flat_index = build_elementwise(
        program,
        ScalarOp::Add,
        alloc::vec![
            (step3, IndexMap::Affine(identity_pattern(6))),
            (minor_term, IndexMap::Affine(identity_pattern(6)))
        ],
    );

    let is_winner = build_elementwise(
        program,
        ScalarOp::Equal,
        alloc::vec![
            (windowed.node, IndexMap::Affine(identity_pattern(6))),
            (row_max, IndexMap::Affine(projection(6, &[0, 1, 2, 3])))
        ],
    );
    let sentinel = constant_scalar(program, f32::MAX);
    let candidate = build_elementwise(
        program,
        ScalarOp::Select,
        alloc::vec![
            (is_winner, IndexMap::Affine(identity_pattern(6))),
            (flat_index, IndexMap::Affine(identity_pattern(6))),
            (sentinel, IndexMap::Affine(scalar_broadcast_pattern(6)))
        ],
    );
    build_reduce(
        program,
        ScalarOp::Minimum,
        ReduceInit::PositiveInfinity,
        candidate,
        identity_pattern(6),
        projection(6, &[0, 1, 2, 3]),
        Some("maxpool2d_indices".to_string()),
    )
}

/// `MaxPool`: [`window_materialize`] (padded with `-inf` so a padded cell
/// never wins the max), then `Reduce(Maximum)` over the window's trailing
/// kernel axes -- the same sliding-window shape as [`lower_conv`], with no
/// weight operand and no channel reduction (`ScalarOp::Maximum` is not
/// `ScalarOp::Add`, so `-inf * 1.0` from the stamp multiply staying `-inf`,
/// never `NaN`, is what makes the padding value safe to carry through
/// [`window_materialize`]'s multiply). One plan serves 1, 2 and 3 spatial
/// axes ([`plan_pool`]). The optional second (`Indices`) output, when the
/// node names one, is [`maxpool_indices`] and is lowered for two spatial
/// axes only.
fn lower_maxpool(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let image = materialize_view(program, node, lookup(values, node, 0)?)?;
    let plan = plan_pool(program, node, &image, f32::NEG_INFINITY)?;
    let windowed = window_materialize(program, &plan.padded, &plan.spec);
    let result = reduce_windows(
        program,
        ScalarOp::Maximum,
        ReduceInit::NegativeInfinity,
        windowed.node,
        &plan.spec,
        "maxpool",
    );
    if node.output.get(1).is_some() && plan.spec.spatial() == 2 {
        let storage_order = attr_int(node, "storage_order").unwrap_or(0);
        let indices = maxpool_indices(
            program,
            &windowed,
            result,
            &plan.padded.shape,
            (image.shape[2], image.shape[3]),
            (plan.begins[0], plan.begins[1]),
            &plan.spec,
            storage_order,
        );
        bind_output(values, node, 1, indices, plan.out_shape.clone());
    }
    bind_output(values, node, 0, result, plan.out_shape);
    Ok(())
}

/// A same-shape all-`1.0` [`Value`], zero-padded by the identical
/// per-axis `(begins, ends)` a data pool already applied
/// ([`plan_pool`]'s own `begins`/`ends` fields), windowed, and `Reduce(Add)`'d:
/// the count of *actually-present* input cells at every output position,
/// never the fixed kernel volume a `count_include_pad=0` average must exclude
/// padding from. [`lower_averagepool`]'s own doc explains why the divisor must
/// switch on `count_include_pad`; this is the composed "denominator" half
/// -- an `Op::Constant` ones tensor, [`pad_axis`], [`window_materialize`],
/// `Reduce(Add)`, all four already used by the numerator path, no new `Op`/
/// `ScalarOp`/`IndexMap`.
fn valid_window_count(
    program: &mut Vec<Op>,
    dtype: DType,
    image_shape: &[u64],
    pads: (&[u64], &[u64]),
    spec: &WindowSpec,
) -> NodeId {
    let (begins, ends) = pads;
    let ones = append(
        program,
        Op::Constant {
            dtype,
            shape: image_shape
                .iter()
                .map(|&extent| Extent::Static(extent as u32))
                .collect(),
            value: 1.0,
        },
    );
    let ones_value = Value {
        node: ones,
        shape: image_shape.to_vec(),
        view: None,
        flatten_source: None,
    };
    let padded = (0..begins.len()).fold(ones_value, |value, axis| {
        pad_axis(program, &value, 2 + axis, begins[axis], ends[axis], 0.0)
    });
    let windowed = window_materialize(program, &padded, spec);
    reduce_windows(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        windowed.node,
        spec,
        "averagepool_count",
    )
}

/// The tensor and padding [`valid_window_count`] counts taps over: with
/// `include_pad` the declared pads are counted and only the `ceil_mode`
/// overhang is not; without it only the input itself is counted. Returns
/// `(shape, begins, ends)`.
fn counted_extent(
    plan: &PoolPlan,
    image_shape: &[u64],
    include_pad: bool,
) -> (Vec<u64>, Vec<u64>, Vec<u64>) {
    if !include_pad {
        return (image_shape.to_vec(), plan.begins.clone(), plan.ends.clone());
    }
    let mut shape = plan.padded.shape.clone();
    for (extent, over) in shape[2..].iter_mut().zip(&plan.overhang) {
        *extent -= over;
    }
    (
        shape,
        alloc::vec![0; plan.begins.len()],
        plan.overhang.clone(),
    )
}

/// Divides the window `summed` by its divisor: the fixed constant
/// `1/kernel volume` when no counted pad exists (where every divisor
/// agrees), otherwise [`valid_window_count`]'s per-position tap count over
/// [`counted_extent`].
fn divide_by_window(
    program: &mut Vec<Op>,
    plan: &PoolPlan,
    image_shape: &[u64],
    include_pad: bool,
    summed: NodeId,
    dtype: DType,
) -> NodeId {
    let rank = plan.out_shape.len();
    let (shape, begins, ends) = counted_extent(plan, image_shape, include_pad);
    if begins.iter().chain(&ends).any(|&pad| pad != 0) {
        let count = valid_window_count(program, dtype, &shape, (&begins, &ends), &plan.spec);
        return build_elementwise(
            program,
            ScalarOp::Divide,
            alloc::vec![
                (summed, IndexMap::Affine(identity_pattern(rank))),
                (count, IndexMap::Affine(identity_pattern(rank)))
            ],
        );
    }
    let window_size = plan.spec.kernel.iter().product::<u64>() as ConstantLiteral;
    let inverse = constant_scalar_of(program, dtype, 1.0 / window_size);
    build_elementwise(
        program,
        ScalarOp::Multiply,
        alloc::vec![
            (summed, IndexMap::Affine(identity_pattern(rank))),
            (inverse, IndexMap::Affine(scalar_broadcast_pattern(rank)))
        ],
    )
}

/// `AveragePool`: [`window_materialize`] (zero-padded), `Reduce(Add)` over
/// the kernel axes, then divided by the correct per-`count_include_pad`
/// divisor ([`divide_by_window`]): with `count_include_pad=1` the declared
/// pads are counted but not [`plan_pool`]'s `ceil_mode` overhang; with
/// `count_include_pad=0` (ONNX's default) only real input cells are counted,
/// so a padded window never dilutes its average with the padding value. One
/// plan serves 1, 2 and 3 spatial axes.
fn lower_averagepool(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let image = materialize_view(program, node, lookup(values, node, 0)?)?;
    let include_pad = attr_int(node, "count_include_pad").unwrap_or(0) != 0;
    let plan = plan_pool(program, node, &image, 0.0)?;
    let windowed = window_materialize(program, &plan.padded, &plan.spec);
    let summed = reduce_windows(
        program,
        ScalarOp::Add,
        ReduceInit::Zero,
        windowed.node,
        &plan.spec,
        "averagepool",
    );
    let dtype = dtype_or_error(program, summed, node)?;
    let result = divide_by_window(program, &plan, &image.shape, include_pad, summed, dtype);
    bind_output(values, node, 0, result, plan.out_shape);
    Ok(())
}

fn tensor_shape(tensor: &TensorProto<'_>) -> Vec<u64> {
    tensor.dims.iter().map(|&value| value as u64).collect()
}

/// This crate's `Op::Input::dtype` for a wire `TensorProto.DataType`/
/// `TypeProto.Tensor.elem_type` value -- `Int32`/`Int64` become
/// [`DType::INT32`] (the dtype [`crate::map::IndexMap::Computed`]'s own doc
/// requires for a gather's `indices` operand), every other id takes the dtype
/// of the format [`element_format`] names for it. The evaluator carries every
/// buffer as one float width regardless (see [`decode_numeric_tensor`]), so
/// `dtype` here is a shape-inference-time tag, never a storage format choice;
/// a graph input and a `Constant` node keep the float tag until the typed
/// evaluation lands (they feed arithmetic the word pipeline refuses off it).
fn onnx_dtype_to_op_dtype(data_type: i32) -> DType {
    match data_type {
        6 | 7 => DType::INT32,
        _ => element_format(data_type)
            .ok()
            .and_then(|format| format.to_dtype())
            .unwrap_or(DType::FLOAT32),
    }
}

/// The [`DType`] an element-type attribute `id` names (`stash_type`,
/// `softmax_precision`), through [`element_format`] like
/// [`onnx_dtype_to_op_dtype`]; an id that names no numeric element type
/// refuses with the op, the attribute and the id.
fn attribute_dtype(node: &NodeProto<'_>, attribute: &str, id: i64) -> Result<DType, LowerError> {
    let unmapped = || {
        extra::reject(
            node,
            format!(
                "{} {attribute} {id} names no numeric element type",
                node.op_type
            ),
        )
    };
    let data_type = i32::try_from(id).map_err(|_| unmapped())?;
    element_format(data_type)
        .ok()
        .and_then(|format| format.to_dtype())
        .ok_or_else(unmapped)
}

/// Decode a [`TensorProto`]'s payload to its numeric values: `raw_data` or the
/// typed field the tensor carries, read as elements of the format
/// [`element_format`] names for [`TensorProto::data_type`]. Every element
/// decodes to its numeric value, never a bit-pattern reinterpretation: the
/// evaluator carries every buffer as one float width regardless of logical
/// dtype (see `onnx_dtype_to_op_dtype`'s doc), so an integer initializer's
/// *value* is what a gather's `indices` operand needs to read back.
///
/// # Errors
///
/// [`LowerError::UnknownElementType`] naming the id when no numeric format
/// claims it; [`LowerError::UndecodableInitializer`] when the payload is
/// absent, not whole elements, or shorter than the declared dims.
pub fn decode_numeric_tensor(tensor: &TensorProto<'_>) -> Result<Vec<f32>, LowerError> {
    let count = tensor.dims.iter().product::<i64>();
    if count == 0 {
        return Ok(Vec::new());
    }
    let format = element_format(tensor.data_type)?;
    let wanted = usize::try_from(count).map_err(|_| undecodable(tensor))?;
    let payload = tensor_payload_bytes(&format, tensor);
    let mut decoded = decode_element_bytes(&format, &payload).ok_or_else(|| undecodable(tensor))?;
    if decoded.len() < wanted {
        return Err(undecodable(tensor));
    }
    decoded.truncate(wanted);
    Ok(decoded)
}

/// A tensor's declared element dtype and the little-endian bytes of exactly its declared
/// elements, undecoded: the form an exact feed reads through the element row of the dtype, where
/// [`decode_numeric_tensor`] narrows every element to a word.
///
/// # Errors
/// [`LowerError::UnknownElementType`] naming the id when no numeric format claims it;
/// [`LowerError::UndecodableInitializer`] when the format has no dtype.
pub fn decode_element_payload(tensor: &TensorProto<'_>) -> Result<(DType, Vec<u8>), LowerError> {
    let format = element_format(tensor.data_type)?;
    let dtype = format.to_dtype().ok_or_else(|| undecodable(tensor))?;
    Ok((dtype, initializer_payload(tensor, &format)))
}

/// A tensor's payload as little-endian element bytes: `raw_data`, else its
/// typed field laid out by [`typed_field_bytes`]. The one byte form both the
/// word decode and [`Lowered::initializer_bytes`] read.
fn tensor_payload_bytes(format: &NumericFormat, tensor: &TensorProto<'_>) -> Vec<u8> {
    tensor
        .raw_data
        .map(<[u8]>::to_vec)
        .unwrap_or_else(|| typed_field_bytes(format, tensor))
}

/// The payload bytes of exactly the declared elements, a trailing four-bit
/// pad or oversized payload cut. Empty for a tensor that declares no elements.
fn initializer_payload(tensor: &TensorProto<'_>, format: &NumericFormat) -> Vec<u8> {
    let count = tensor.dims.iter().product::<i64>();
    let Ok(wanted) = usize::try_from(count) else {
        return Vec::new();
    };
    let unit = usize::from(format.packed_elements().max(1));
    let blocks = wanted.div_ceil(unit);
    let mut bytes = tensor_payload_bytes(format, tensor);
    bytes.truncate(blocks * usize::from(format.packed_bytes()));
    bytes
}

/// `bytes` as little-endian elements of `format`: the numeric codec for every
/// format it carries (up to 32 bits wide, four-bit packed included), a plain
/// read by class for the 64-bit elements its scalar path does not. `None`
/// when the byte count is not whole elements.
fn decode_element_bytes(format: &NumericFormat, bytes: &[u8]) -> Option<Vec<f32>> {
    if format.size_bytes() == 8 && format.packed_elements() == 1 {
        let (chunks, rest) = bytes.as_chunks::<8>();
        let read = |chunk: &[u8; 8]| match (format.is_float(), format.is_signed_integer()) {
            (true, _) => f64::from_le_bytes(*chunk) as _,
            (false, true) => i64::from_le_bytes(*chunk) as _,
            (false, false) => u64::from_le_bytes(*chunk) as _,
        };
        return rest.is_empty().then(|| chunks.iter().map(read).collect());
    }
    let mut out = alloc::vec![Default::default(); format.element_count(bytes.len())?];
    decode_blocks(format, bytes, &mut out).ok()?;
    Some(out)
}

/// The typed repeated field a tensor carries instead of `raw_data`, laid out
/// as the little-endian bytes of its elements so one codec path serves both
/// forms: each `int32_data` entry holds one element (or one packed byte of a
/// four-bit type) in its low bytes; `int64_data`, `double_data` and
/// `uint64_data` hold 64-bit elements (`uint64_data` also the 32-bit
/// unsigned); `float_data` holds binary32.
fn typed_field_bytes(format: &NumericFormat, tensor: &TensorProto<'_>) -> Vec<u8> {
    let width = usize::from(format.bytes_per_block());
    let low = |bytes: &[u8]| bytes.get(..width).map(<[u8]>::to_vec).unwrap_or_default();
    match (
        width,
        !tensor.float_data.is_empty() && format.is_float(),
        !tensor.double_data.is_empty(),
        !tensor.int64_data.is_empty(),
        !tensor.uint64_data.is_empty(),
    ) {
        (4, true, ..) => tensor
            .float_data
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
        (8, _, true, ..) => tensor
            .double_data
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
        (8, _, _, true, _) => tensor
            .int64_data
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
        (4 | 8, _, _, _, true) => tensor
            .uint64_data
            .iter()
            .flat_map(|value| low(&value.to_le_bytes()))
            .collect(),
        (1..=4, ..) => tensor
            .int32_data
            .iter()
            .flat_map(|value| low(&value.to_le_bytes()))
            .collect(),
        _ => Vec::new(),
    }
}

/// The numeric format an ONNX `TensorProto.data_type` id denotes: the id is
/// looked up in the build-baked [`ONNX_ELEMENT_NAMES`] (from
/// `onnx-element-types.toml`) and the name resolves through
/// [`NumericFormat::from_name`] -- no match arm per type.
///
/// # Errors
///
/// [`LowerError::UnknownElementType`] when the id is absent from the map
/// (string, complex, or outside 1-26) or its name no format claims.
pub fn element_format(data_type: i32) -> Result<NumericFormat, LowerError> {
    ONNX_ELEMENT_NAMES
        .iter()
        .find(|(id, _)| *id == data_type)
        .and_then(|(_, name)| NumericFormat::from_name(name))
        .ok_or(LowerError::UnknownElementType { data_type })
}

/// A graph input's declared dtype, via [`onnx_dtype_to_op_dtype`] --
/// defaults to [`DType::FLOAT32`] if the type is missing or not a plain
/// tensor, matching [`value_info_shape`]'s own error path shape (a caller
/// that needs the strict form gets [`LowerError::UnsupportedShape`] from
/// that function regardless).
fn value_info_dtype(value_info: &ValueInfoProto<'_>) -> DType {
    let Some(type_proto) = value_info.r#type.as_ref() else {
        return DType::FLOAT32;
    };
    let Some(TypeValue::Tensor(tensor_type)) = type_proto.value.as_ref() else {
        return DType::FLOAT32;
    };
    onnx_dtype_to_op_dtype(tensor_type.elem_type)
}

/// Whether `name` is ever read as a `Gather` node's `indices` operand
/// (input position 1) anywhere in `graph` -- the one usage
/// [`value_info_dtype`]'s `Int32` tag is actually for, per this module's own
/// doc on [`onnx_dtype_to_op_dtype`]. See the graph-input dtype-selection
/// call site's own doc for why this, not the ONNX-declared dtype alone,
/// decides.
fn graph_input_feeds_gather_indices(graph: &GraphProto<'_>, name: &str) -> bool {
    graph
        .node
        .iter()
        .any(|node| node.op_type == "Gather" && node.input.get(1) == Some(&name))
}

/// A graph input's declared shape -- this pass lowers to concrete
/// [`Extent::Static`] leaves only, so a symbolic (named, not valued)
/// dimension is only accepted when [`lower_graph_pinned`]'s own `pins` map
/// names a concrete extent for it; otherwise it is rejected exactly as
/// [`lower_graph`] (an empty `pins`) always has.
fn value_info_shape(
    value_info: &ValueInfoProto<'_>,
    pins: &BTreeMap<&str, u64>,
) -> Result<Vec<u64>, LowerError> {
    let unsupported = |reason: &str| LowerError::UnsupportedShape {
        name: value_info.name.to_string(),
        op_type: "graph_input".to_string(),
        reason: reason.to_string(),
    };
    let type_proto = value_info
        .r#type
        .as_ref()
        .ok_or_else(|| unsupported("missing type"))?;
    let Some(TypeValue::Tensor(tensor_type)) = type_proto.value.as_ref() else {
        return Err(unsupported("only Tensor-typed graph inputs are supported"));
    };
    let shape = tensor_type
        .shape
        .as_ref()
        .ok_or_else(|| unsupported("missing shape"))?;
    shape
        .dim
        .iter()
        .map(|dimension| match &dimension.value {
            Some(DimensionValue::Value(value)) => Ok(*value as u64),
            Some(DimensionValue::Param(name)) => pins.get(name).copied().ok_or_else(|| {
                unsupported(&format!("symbolic dimension {name:?} has no pinned extent"))
            }),
            None => Err(unsupported(
                "symbolic dimensions are not supported by this lowering",
            )),
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use alloc::vec;

    use proxima_numeric::FloatLayout;
    use proxima_tensor::cpu::{TypedBuffer, evaluate_named};

    use super::*;
    use crate::messages::{Dimension, TensorShapeProto, TypeProto, TypeProtoTensor};

    #[test]
    fn element_format_maps_or_names_the_id_for_all_26_ids() {
        let mut mapped = 0usize;
        let mut refused = 0usize;
        for data_type in 1..=26 {
            match element_format(data_type) {
                Ok(_) => mapped += 1,
                Err(LowerError::UnknownElementType { data_type: named }) => {
                    assert_eq!(named, data_type);
                    refused += 1;
                }
                Err(other) => panic!("id {data_type}: unexpected {other}"),
            }
        }
        assert_eq!(mapped + refused, 26);
        assert_eq!(refused, 3, "string (8), complex64 (14), complex128 (15)");
        for data_type in [8, 14, 15, 0, 27] {
            assert!(element_format(data_type).is_err(), "id {data_type}");
        }
    }

    #[test]
    fn every_emitted_element_name_resolves_through_from_name() {
        assert_eq!(ONNX_ELEMENT_NAMES.len(), 23);
        for (id, name) in ONNX_ELEMENT_NAMES {
            let resolved = NumericFormat::from_name(name).expect("emitted name must resolve");
            assert_eq!(element_format(id).ok(), Some(resolved), "id {id}: {name}");
        }
    }

    fn input_value_info(name: &'static str, dims: &[i64]) -> ValueInfoProto<'static> {
        let shape = TensorShapeProto {
            dim: dims
                .iter()
                .map(|&value| Dimension {
                    value: Some(DimensionValue::Value(value)),
                    denotation: "",
                })
                .collect(),
        };
        ValueInfoProto {
            name,
            r#type: Some(TypeProto {
                value: Some(TypeValue::Tensor(TypeProtoTensor {
                    elem_type: 1,
                    shape: Some(shape),
                })),
                denotation: "",
            }),
            doc_string: "",
        }
    }

    fn f32_initializer(name: &'static str, dims: &[i64], data: &[f32]) -> TensorProto<'static> {
        TensorProto {
            dims: dims.to_vec(),
            data_type: 1,
            float_data: data.to_vec(),
            name,
            ..TensorProto::default()
        }
    }

    /// `Add`'s broadcast path: a `[3]` bias vector added into a `[2, 3]`
    /// matrix, the same "broadcast bias add" shape `proxima-tensor/src/shape.rs`'s
    /// own unit test (`a_broadcast_bias_add_resolves_the_wider_shape`)
    /// exercises for the underlying `Op::Elementwise`.
    #[test]
    fn add_broadcasts_a_bias_vector_into_a_matrix() {
        let x_initializer = f32_initializer("x", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let bias_initializer = f32_initializer("bias", &[3], &[10.0, 20.0, 30.0]);
        let node = NodeProto {
            input: vec!["x", "bias"],
            output: vec!["y"],
            op_type: "Add",
            name: "add",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "add_graph",
            initializer: vec![x_initializer, bias_initializer],
            input: Vec::new(),
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Add");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate Add");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[2, 3]);
        assert_eq!(data, &[11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);
    }

    /// `Transpose(perm = [1, 0])` on a `[2, 3]` matrix: a permuted
    /// [`IndexMap`], never a copy in the algebra.
    #[test]
    fn transpose_permutes_a_matrix() {
        let x_initializer = f32_initializer("x", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let perm_attribute = AttributeProto {
            name: "perm",
            ints: vec![1, 0],
            ..AttributeProto::default()
        };
        let node = NodeProto {
            input: vec!["x"],
            output: vec!["y"],
            op_type: "Transpose",
            name: "transpose",
            attribute: vec![perm_attribute],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "transpose_graph",
            initializer: vec![x_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Transpose");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate Transpose");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[3, 2]);
        assert_eq!(data, &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    /// `Gather(data, indices, axis=0)` on a `[3, 2]` embedding-style table
    /// with `indices = [2, 0]`: `IndexMap::Computed`, the same composition
    /// `proxima-tensor/src/spec.rs`'s `embedding_lookup` builds, generalized
    /// through this module's [`lower_gather`].
    #[test]
    fn gather_selects_rows_by_index() {
        let table_initializer = f32_initializer("table", &[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let indices_initializer = TensorProto {
            dims: vec![2],
            data_type: 7,
            int64_data: vec![2, 0],
            name: "ids",
            ..TensorProto::default()
        };
        let node = NodeProto {
            input: vec!["table", "ids"],
            output: vec!["y"],
            op_type: "Gather",
            name: "gather",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "gather_graph",
            initializer: vec![table_initializer, indices_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Gather");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate Gather");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[2, 2]);
        assert_eq!(data, &[5.0, 6.0, 1.0, 2.0]);
    }

    /// An `op_type` this module never composes -- [`LowerError::UnsupportedOp`]
    /// carries the name so the RISC-sufficiency gaps list has something to
    /// point at, never a silent fallback.
    #[test]
    fn unsupported_op_type_is_a_typed_error_not_a_panic() {
        let x_initializer = f32_initializer("x", &[2], &[1.0, 2.0]);
        let node = NodeProto {
            input: vec!["x"],
            output: vec!["y"],
            op_type: "InventedOpAlpha",
            name: "deform",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "unsupported_graph",
            initializer: vec![x_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let error = lower_graph(&graph).expect_err("InventedOpAlpha has no lowering");
        assert!(
            matches!(error, LowerError::UnsupportedOp { .. }),
            "expected UnsupportedOp, got {error:?}"
        );
    }

    /// `Reshape` merging `[2, 3, 4]`'s TRAILING two axes into `[2, 12]`:
    /// pure layout, no `Op` appended -- the program is exactly as long
    /// after lowering as before the `Reshape` node, [`Value::flatten_source`]
    /// (not a [`Value::view`] alias, [`reshape_merge_boundary`]'s own doc)
    /// carrying the deferred merge for whatever real consumer needs it.
    /// Merging a LEADING run (`[2,3,4] -> [6,4]`) is a real
    /// [`LowerError::UnsupportedShape`] gap this pass does not close: see
    /// [`reshape_merge_boundary`]'s own doc for the "prefix unchanged, one
    /// TRAILING merged axis" restriction.
    #[test]
    fn reshape_merges_a_trailing_axis_run_without_appending_an_op() {
        let x_initializer = f32_initializer(
            "x",
            &[2, 3, 4],
            &(0..24).map(|value| value as f32).collect::<Vec<_>>(),
        );
        let shape_initializer = TensorProto {
            dims: vec![2],
            data_type: 7,
            int64_data: vec![2, 12],
            name: "shape",
            ..TensorProto::default()
        };
        let node = NodeProto {
            input: vec!["x", "shape"],
            output: vec!["y"],
            op_type: "Reshape",
            name: "reshape",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "reshape_merge_graph",
            initializer: vec![x_initializer, shape_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Reshape merge");
        assert_eq!(
            lowered.program.len(),
            1,
            "a deferred (flatten_source) merge appends no new Op (the shape tensor is value-only, never a live leaf)"
        );

        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate Reshape merge");
        let (data, _) = evaluated.get(output).expect("y present");
        let expected: Vec<f32> = (0..24).map(|value| value as f32).collect();
        assert_eq!(
            data,
            expected.as_slice(),
            "merge preserves element order (flattened)"
        );
    }

    /// `Reshape` merging all the way down to a flat `[24]` -- the same
    /// view-alias mechanism, one more axis collapsed.
    #[test]
    fn reshape_flattens_to_rank_one_without_appending_an_op() {
        let x_initializer = f32_initializer(
            "x",
            &[2, 3, 4],
            &(0..24).map(|value| value as f32).collect::<Vec<_>>(),
        );
        let shape_initializer = TensorProto {
            dims: vec![1],
            data_type: 7,
            int64_data: vec![24],
            name: "shape",
            ..TensorProto::default()
        };
        let node = NodeProto {
            input: vec!["x", "shape"],
            output: vec!["y"],
            op_type: "Reshape",
            name: "reshape",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "reshape_flatten_graph",
            initializer: vec![x_initializer, shape_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Reshape flatten");
        assert_eq!(
            lowered.program.len(),
            1,
            "a contiguous reshape appends no new Op (the shape tensor is value-only, never a live leaf)"
        );

        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate Reshape flatten");
        let (data, _) = evaluated.get(output).expect("y present");
        let expected: Vec<f32> = (0..24).map(|value| value as f32).collect();
        assert_eq!(data, expected.as_slice());
    }

    /// `Reshape` splitting `[24]` into `[2, 3, 4]`: the reverse direction of
    /// [`reshape_merges_a_trailing_axis_run_without_appending_an_op`].
    /// Unlike a merge, a split DOES append real `Op`s
    /// ([`movement::reshape_axis_runs`]'s own doc: `unify_iteration_space`
    /// cannot resolve two brand-new axes' extents from one narrower real
    /// operand without them, so this is a real
    /// [`IndexMap::Computed`] gather, not a bare alias) -- the assertion
    /// here is on the *evaluated* values, which a materializing gather
    /// reproduces exactly, not on program length.
    #[test]
    fn reshape_splits_a_flat_axis_via_a_materializing_gather() {
        let x_initializer = f32_initializer(
            "x",
            &[24],
            &(0..24).map(|value| value as f32).collect::<Vec<_>>(),
        );
        let shape_initializer = TensorProto {
            dims: vec![3],
            data_type: 7,
            int64_data: vec![2, 3, 4],
            name: "shape",
            ..TensorProto::default()
        };
        let node = NodeProto {
            input: vec!["x", "shape"],
            output: vec!["y"],
            op_type: "Reshape",
            name: "reshape",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "reshape_split_graph",
            initializer: vec![x_initializer, shape_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Reshape split");

        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate Reshape split");
        let (data, shape) = evaluated.get(output).expect("y present");
        assert_eq!(
            shape,
            &[2, 3, 4],
            "split reports the real, materialized [2, 3, 4] shape"
        );
        let expected: Vec<f32> = (0..24).map(|value| value as f32).collect();
        assert_eq!(
            data,
            expected.as_slice(),
            "split preserves element order (still flattened)"
        );
    }

    /// `Unsqueeze(axes=[1])` on `[2, 3]` (giving `x` a [`Value::view`]
    /// aliased onto its own real node, per [`lower_unsqueeze`]'s own doc)
    /// immediately followed by `Reshape` back down to `[2, 3]` (squeezing
    /// the inserted axis away again), then `Add`ed against a `[2, 3]` bias.
    /// Regression for the miscompile [`compose_reshape_view`] closes:
    /// before that fix, `lower_reshape` discarded `input.view` and rebound
    /// straight onto `x`'s real node with `view: None`, so the *consuming*
    /// `Add` addressed `x`'s real axes as if `Reshape`'s `out_shape` were
    /// already `x`'s physical shape -- correct only by coincidence here
    /// (rank happens to match); the assertion is on the actual elementwise
    /// values, not merely on shape, so a wrong axis mapping would show up as
    /// wrong sums even where it would not show up as a wrong shape.
    #[test]
    fn reshape_after_unsqueeze_composes_the_view_instead_of_discarding_it() {
        let x_initializer = f32_initializer("x", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let bias_initializer =
            f32_initializer("bias", &[2, 3], &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
        let unsqueeze_axes = AttributeProto {
            name: "axes",
            ints: vec![1],
            ..AttributeProto::default()
        };
        let unsqueeze = NodeProto {
            input: vec!["x"],
            output: vec!["u"],
            op_type: "Unsqueeze",
            name: "unsqueeze",
            attribute: vec![unsqueeze_axes],
            ..NodeProto::default()
        };
        let shape_initializer = TensorProto {
            dims: vec![2],
            data_type: 7,
            int64_data: vec![2, 3],
            name: "shape",
            ..TensorProto::default()
        };
        let reshape = NodeProto {
            input: vec!["u", "shape"],
            output: vec!["r"],
            op_type: "Reshape",
            name: "reshape",
            ..NodeProto::default()
        };
        let add = NodeProto {
            input: vec!["r", "bias"],
            output: vec!["y"],
            op_type: "Add",
            name: "add",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![unsqueeze, reshape, add],
            name: "unsqueeze_reshape_graph",
            initializer: vec![x_initializer, bias_initializer, shape_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Unsqueeze -> Reshape -> Add");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate Unsqueeze -> Reshape -> Add");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[2, 3]);
        assert_eq!(
            data,
            &[11.0, 22.0, 33.0, 44.0, 55.0, 66.0],
            "reshape must recover x's real axes, not treat the squeezed shape as x's physical layout"
        );
    }

    fn unsqueeze_then_flatten_graph() -> GraphProto<'static> {
        let x_initializer = TensorProto {
            dims: vec![2, 3],
            data_type: 1,
            float_data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            name: "x",
            ..TensorProto::default()
        };
        let nodes = vec![unsqueeze_axis_one_node(), reshape_to_six_node()];
        unsqueeze_reshape_graph(nodes, vec![x_initializer, flat_six_shape()])
    }

    fn unsqueeze_axis_one_node() -> NodeProto<'static> {
        let axes = AttributeProto {
            name: "axes",
            ints: vec![1],
            ..AttributeProto::default()
        };
        NodeProto {
            input: vec!["x"],
            output: vec!["u"],
            op_type: "Unsqueeze",
            name: "unsqueeze",
            attribute: vec![axes],
            ..NodeProto::default()
        }
    }

    fn reshape_to_six_node() -> NodeProto<'static> {
        NodeProto {
            input: vec!["u", "shape"],
            output: vec!["y"],
            op_type: "Reshape",
            name: "reshape",
            ..NodeProto::default()
        }
    }

    fn flat_six_shape() -> TensorProto<'static> {
        TensorProto {
            dims: vec![1],
            data_type: 7,
            int64_data: vec![6],
            name: "shape",
            ..TensorProto::default()
        }
    }

    fn unsqueeze_reshape_graph(
        node: Vec<NodeProto<'static>>,
        initializer: Vec<TensorProto<'static>>,
    ) -> GraphProto<'static> {
        GraphProto {
            node,
            name: "unsqueeze_reshape_merge_graph",
            initializer,
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        }
    }

    /// A `Reshape` chained after `Unsqueeze` that genuinely merges a real,
    /// non-1 axis (`[2, 1, 3]` down to a flat `[6]`) cannot be represented by
    /// the single-axis [`Value::view`] this module carries -- it reads the
    /// viewed value through a physical copy first, so x's six cells survive
    /// in row-major order.
    #[test]
    fn reshape_after_unsqueeze_that_merges_a_real_axis_materializes_the_view() {
        let graph = unsqueeze_then_flatten_graph();

        let lowered = lower_graph(&graph).expect("a merge across a view materializes the view");
        let named: Vec<_> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate Unsqueeze -> Reshape merge");
        let (data, _) = evaluated.get(output).expect("y present");
        assert_eq!(data, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    /// `BatchNormalization` (inference), `NCHW` input `[1, 2, 1, 2]`:
    /// [`lower_batchnorm`]'s composed `(x-mean)/sqrt(var+eps)*scale+bias`,
    /// hand-computed per channel (`eps` negligible at these magnitudes).
    #[test]
    fn batchnorm_normalizes_each_channel_independently() {
        let x_initializer = f32_initializer("x", &[1, 2, 1, 2], &[1.0, 3.0, 2.0, 4.0]);
        let scale_initializer = f32_initializer("scale", &[2], &[2.0, 1.0]);
        let bias_initializer = f32_initializer("bias", &[2], &[0.0, 1.0]);
        let mean_initializer = f32_initializer("mean", &[2], &[2.0, 3.0]);
        let var_initializer = f32_initializer("var", &[2], &[1.0, 4.0]);
        let node = NodeProto {
            input: vec!["x", "scale", "bias", "mean", "var"],
            output: vec!["y"],
            op_type: "BatchNormalization",
            name: "batchnorm",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "batchnorm_graph",
            initializer: vec![
                x_initializer,
                scale_initializer,
                bias_initializer,
                mean_initializer,
                var_initializer,
            ],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower BatchNormalization");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate BatchNormalization");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[1, 2, 1, 2]);
        let expected = [-2.0, 2.0, 0.5, 1.5];
        for (actual, expected) in data.iter().zip(expected.iter()) {
            assert!(
                (actual - expected).abs() < 1e-3,
                "batchnorm output {actual} does not match hand-computed {expected}"
            );
        }
    }

    /// `LogSoftmax`: `exp(LogSoftmax(x))` must reproduce a genuine
    /// probability distribution (sums to `1.0`, matches
    /// [`softmax_reduces_the_leading_axis`]'s own ordering guarantee) --
    /// the numerically-stable identity [`lower_logsoftmax`]'s own doc
    /// states, checked against its defining property rather than a
    /// re-derivation through the code under test.
    #[test]
    fn logsoftmax_exponentiates_back_to_a_probability_distribution() {
        let x_initializer = f32_initializer("x", &[3], &[0.0, 1.0, 2.0]);
        let node = NodeProto {
            input: vec!["x"],
            output: vec!["y"],
            op_type: "LogSoftmax",
            name: "logsoftmax",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "logsoftmax_graph",
            initializer: vec![x_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower LogSoftmax");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate LogSoftmax");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[3]);
        let total: f32 = data.iter().map(|&value| value.exp()).sum();
        assert!(
            (total - 1.0).abs() < 1e-5,
            "exp(LogSoftmax(x)) must sum to 1.0, got {total}"
        );
        assert!(
            data[2] > data[1] && data[1] > data[0],
            "LogSoftmax preserves x's ordering"
        );
    }

    /// `Concat` along `axis=0` of two `[2, 2]` matrices.
    #[test]
    fn concat_joins_two_matrices_along_axis_zero() {
        let a_initializer = f32_initializer("a", &[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let b_initializer = f32_initializer("b", &[2, 2], &[5.0, 6.0, 7.0, 8.0]);
        let axis_attribute = AttributeProto {
            name: "axis",
            i: 0,
            ..AttributeProto::default()
        };
        let node = NodeProto {
            input: vec!["a", "b"],
            output: vec!["y"],
            op_type: "Concat",
            name: "concat",
            attribute: vec![axis_attribute],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "concat_axis0_graph",
            initializer: vec![a_initializer, b_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Concat axis=0");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate Concat axis=0");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[4, 2]);
        assert_eq!(data, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    }

    /// `Concat` along a general (`axis=1`) axis, three inputs folded
    /// pairwise.
    #[test]
    fn concat_joins_three_matrices_along_a_general_axis() {
        let a_initializer = f32_initializer("a", &[2, 1], &[1.0, 4.0]);
        let b_initializer = f32_initializer("b", &[2, 2], &[2.0, 3.0, 5.0, 6.0]);
        let c_initializer = f32_initializer("c", &[2, 1], &[7.0, 8.0]);
        let axis_attribute = AttributeProto {
            name: "axis",
            i: 1,
            ..AttributeProto::default()
        };
        let node = NodeProto {
            input: vec!["a", "b", "c"],
            output: vec!["y"],
            op_type: "Concat",
            name: "concat",
            attribute: vec![axis_attribute],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "concat_axis1_graph",
            initializer: vec![a_initializer, b_initializer, c_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Concat axis=1");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate Concat axis=1");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[2, 4]);
        assert_eq!(data, &[1.0, 2.0, 3.0, 7.0, 4.0, 5.0, 6.0, 8.0]);
    }

    fn concat_of_matrices_with_axis(axis: Option<i64>) -> (Vec<u64>, FoldState) {
        let (mut program, mut values) = (Vec::new(), BTreeMap::new());
        let mut fold = FoldState::default();
        let operands = [("a", [1.0, 2.0, 3.0, 4.0]), ("b", [5.0, 6.0, 7.0, 8.0])];
        for (name, data) in operands {
            fold.initializer_data
                .insert(name.to_string(), data.to_vec());
            let dtype = onnx_dtype_to_op_dtype(1);
            bind_input_leaf(&mut program, &mut values, name, dtype, vec![2, 2]);
        }
        let attribute = axis
            .map(|value| AttributeProto {
                name: "axis",
                i: value,
                ..AttributeProto::default()
            })
            .into_iter()
            .collect();
        let node = NodeProto {
            input: vec!["a", "b"],
            output: vec!["y"],
            op_type: "Concat",
            name: "concat",
            attribute,
            ..NodeProto::default()
        };

        lower_concat(&mut program, &mut values, &mut fold, &node).expect("lower live Concat");

        let shape = values.get("y").expect("live y bound").shape.clone();
        (shape, fold)
    }

    /// A `Concat` whose operands are live and also lower-time constants
    /// binds a live value that keeps its `[4, 2]` shape and still records
    /// the folded array for downstream constant readers.
    #[test]
    fn concat_of_live_constant_operands_binds_a_shaped_value_and_a_fold_entry() {
        let (shape, fold) = concat_of_matrices_with_axis(Some(0));

        assert_eq!(shape, &[4, 2]);
        assert_eq!(
            fold.constant_arrays.get("y").expect("fold y recorded"),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        );
    }

    #[test]
    #[should_panic(expected = "assertion")]
    fn concat_of_live_constant_operands_control_rejects_a_wrong_shape() {
        let (shape, _) = concat_of_matrices_with_axis(Some(0));

        assert_eq!(shape, &[8]);
    }

    /// A flat append is only Concat along axis 0, so axis 1 records no fold
    /// entry while the live value keeps its `[2, 4]` shape.
    #[test]
    fn concat_along_a_non_leading_axis_records_no_fold_entry() {
        let (shape, fold) = concat_of_matrices_with_axis(Some(1));

        assert_eq!(shape, &[2, 4]);
        assert!(!fold.constant_arrays.contains_key("y"));
        let (_, leading) = concat_of_matrices_with_axis(Some(0));
        assert!(
            leading.constant_arrays.contains_key("y"),
            "control: axis 0 does record one"
        );
    }

    #[test]
    fn concat_without_an_axis_attribute_records_no_fold_entry() {
        let (mut program, mut values) = (Vec::new(), BTreeMap::new());
        let mut fold = FoldState::default();
        for name in ["a", "b"] {
            fold.initializer_data
                .insert(name.to_string(), vec![1.0, 2.0, 3.0, 4.0]);
            let dtype = onnx_dtype_to_op_dtype(1);
            bind_input_leaf(&mut program, &mut values, name, dtype, vec![2, 2]);
        }
        let node = NodeProto {
            input: vec!["a", "b"],
            output: vec!["y"],
            op_type: "Concat",
            name: "concat",
            ..NodeProto::default()
        };

        let refused = lower_concat(&mut program, &mut values, &mut fold, &node);

        assert!(refused.is_err(), "a Concat without an axis is refused");
        assert!(!fold.constant_arrays.contains_key("y"));
    }

    /// Batched `MatMul`: `[2, 2, 3] x [2, 3, 2]`, independently computed per
    /// batch.
    #[test]
    fn matmul_contracts_a_batch_of_matrices() {
        let a_initializer = f32_initializer(
            "a",
            &[2, 2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        );
        let b_initializer = f32_initializer(
            "b",
            &[2, 3, 2],
            &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 0.0, 0.0, 2.0, 1.0, 1.0],
        );
        let node = NodeProto {
            input: vec!["a", "b"],
            output: vec!["y"],
            op_type: "MatMul",
            name: "matmul",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "batched_matmul_graph",
            initializer: vec![a_initializer, b_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower batched MatMul");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate batched MatMul");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[2, 2, 2]);
        // batch 0: [[1,2,3],[4,5,6]] @ [[1,0],[0,1],[1,1]] = [[4,5],[10,11]]
        // batch 1: [[1,0,0],[0,1,0]] @ [[2,0],[0,2],[1,1]] = [[2,0],[0,2]]
        assert_eq!(data, &[4.0, 5.0, 10.0, 11.0, 2.0, 0.0, 0.0, 2.0]);
    }

    /// Batched `MatMul` where the right-hand operand carries no batch
    /// dimension at all -- `[2, 2, 3] x [3, 2]` -- and broadcasts across the
    /// batch the way [`broadcast_shapes`] already treats a missing leading
    /// axis as extent 1.
    #[test]
    fn matmul_broadcasts_a_shared_right_hand_matrix_across_the_batch() {
        let a_initializer = f32_initializer(
            "a",
            &[2, 2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        );
        let b_initializer = f32_initializer("b", &[3, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        let node = NodeProto {
            input: vec!["a", "b"],
            output: vec!["y"],
            op_type: "MatMul",
            name: "matmul",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "broadcast_matmul_graph",
            initializer: vec![a_initializer, b_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower broadcast MatMul");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate broadcast MatMul");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[2, 2, 2]);
        // batch 0: [[1,2,3],[4,5,6]] @ [[1,0],[0,1],[1,1]] = [[4,5],[10,11]]
        // batch 1: [[1,0,0],[0,1,0]] @ same b = [[1,0],[0,1]]
        assert_eq!(data, &[4.0, 5.0, 10.0, 11.0, 1.0, 0.0, 0.0, 1.0]);
    }

    /// `Flatten(axis=1)` feeding `Gemm` as the contraction LHS -- the
    /// LeNet-style `Conv -> Flatten -> Gemm` shape `real_mnist_checkpoint.rs`
    /// exercises against a real checkpoint. `x`'s real physical shape is
    /// `[1, 2, 2, 2]`; `Flatten` merges the trailing `(C, H, W)` axes into
    /// one logical `K = 8` axis `Value::flatten_source` records but never
    /// materializes, so [`lower_gemm`] must widen its own matmul iteration
    /// space to read `x` at its real rank-4 shape directly. `b`'s columns
    /// are one-hot-ish probes (`sum(x)`, `x`'s `(c=0,h=0,w=0)` element,
    /// `x`'s `(c=1,h=1,w=1)` element) chosen so a wrong axis order inside
    /// the widened `K` decomposition -- reading `(h, c, w)` instead of `(c,
    /// h, w)`, say -- would select the wrong flat position and fail the
    /// assertion, not just produce a differently-scaled right answer.
    #[test]
    fn gemm_contracts_a_flattened_real_rank_four_operand() {
        let x_initializer = f32_initializer(
            "x",
            &[1, 2, 2, 2],
            &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
        );
        let flatten_node = NodeProto {
            input: vec!["x"],
            output: vec!["x_flat"],
            op_type: "Flatten",
            name: "flatten",
            attribute: vec![AttributeProto {
                name: "axis",
                i: 1,
                ..AttributeProto::default()
            }],
            ..NodeProto::default()
        };
        #[rustfmt::skip]
        let b_initializer = f32_initializer(
            "b",
            &[8, 3],
            &[
                1.0, 1.0, 0.0,
                1.0, 0.0, 0.0,
                1.0, 0.0, 0.0,
                1.0, 0.0, 0.0,
                1.0, 0.0, 0.0,
                1.0, 0.0, 0.0,
                1.0, 0.0, 0.0,
                1.0, 0.0, 1.0,
            ],
        );
        let gemm_node = NodeProto {
            input: vec!["x_flat", "b"],
            output: vec!["y"],
            op_type: "Gemm",
            name: "gemm",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![flatten_node, gemm_node],
            name: "flatten_gemm_graph",
            initializer: vec![x_initializer, b_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Flatten -> Gemm");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate Flatten -> Gemm");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[1, 3]);
        // column 0 sums every element (360), column 1 picks (c=0,h=0,w=0)=10,
        // column 2 picks (c=1,h=1,w=1)=80.
        assert_eq!(data, &[360.0, 10.0, 80.0]);
    }

    /// `Softmax(axis=0)` on a `[3, 2]` input -- the reduced axis is the
    /// leading one, not the last, proving [`lower_softmax`]'s generalization
    /// beyond the previous "last axis only" restriction.
    #[test]
    fn softmax_reduces_the_leading_axis() {
        let x_initializer = f32_initializer("x", &[3, 2], &[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
        let axis_attribute = AttributeProto {
            name: "axis",
            i: 0,
            ..AttributeProto::default()
        };
        let node = NodeProto {
            input: vec!["x"],
            output: vec!["y"],
            op_type: "Softmax",
            name: "softmax",
            attribute: vec![axis_attribute],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "softmax_axis0_graph",
            initializer: vec![x_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Softmax axis=0");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate Softmax axis=0");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[3, 2]);
        // every column is identical ([0,0,0] or [1,1,1]), so softmax over the
        // 3-element column is uniform: 1/3 each.
        for &value in data {
            assert!(
                (value - 1.0 / 3.0).abs() < 1e-6,
                "expected uniform 1/3, got {value}"
            );
        }
    }

    /// `Softmax(axis=1)` on a rank-3 `[2, 3, 2]` input -- a middle axis,
    /// neither leading nor trailing.
    #[test]
    fn softmax_reduces_a_middle_axis_of_a_rank_three_input() {
        let x_initializer = f32_initializer(
            "x",
            &[2, 3, 2],
            &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let axis_attribute = AttributeProto {
            name: "axis",
            i: 1,
            ..AttributeProto::default()
        };
        let node = NodeProto {
            input: vec!["x"],
            output: vec!["y"],
            op_type: "Softmax",
            name: "softmax",
            attribute: vec![axis_attribute],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "softmax_axis1_graph",
            initializer: vec![x_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Softmax axis=1");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate Softmax axis=1");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[2, 3, 2]);
        // batch 0 is all zero along the reduced axis -> uniform 1/3.
        for &value in &data[0..6] {
            assert!(
                (value - 1.0 / 3.0).abs() < 1e-6,
                "expected uniform 1/3, got {value}"
            );
        }
        // batch 1, each column sums to 1.
        let column0_sum = data[6] + data[8] + data[10];
        let column1_sum = data[7] + data[9] + data[11];
        assert!((column0_sum - 1.0).abs() < 1e-5);
        assert!((column1_sum - 1.0).abs() < 1e-5);
        assert!(
            data[10] > data[8] && data[8] > data[6],
            "softmax preserves ordering within the reduced axis"
        );
    }

    /// `Gather(data, indices, axis=1)` on a `[2, 3]` table with
    /// `indices = [2, 0]`, proving [`lower_gather`]'s generalization beyond
    /// `axis=0`.
    #[test]
    fn gather_selects_columns_by_index_at_a_general_axis() {
        let table_initializer = f32_initializer("table", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let indices_initializer = TensorProto {
            dims: vec![2],
            data_type: 7,
            int64_data: vec![2, 0],
            name: "ids",
            ..TensorProto::default()
        };
        let axis_attribute = AttributeProto {
            name: "axis",
            i: 1,
            ..AttributeProto::default()
        };
        let node = NodeProto {
            input: vec!["table", "ids"],
            output: vec!["y"],
            op_type: "Gather",
            name: "gather",
            attribute: vec![axis_attribute],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "gather_axis1_graph",
            initializer: vec![table_initializer, indices_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Gather axis=1");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate Gather axis=1");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[2, 2]);
        // row 0: [1,2,3] -> columns [2,0] -> [3,1]; row 1: [4,5,6] -> [6,4]
        assert_eq!(data, &[3.0, 1.0, 6.0, 4.0]);
    }

    /// Sanity check on [`input_value_info`]'s own helper, exercised
    /// indirectly by every graph-input-driven test elsewhere in this crate
    /// (`tests.rs`'s MLP fixture) -- kept here so a change to
    /// [`value_info_shape`]'s symbolic-dimension rejection has a direct
    /// unit test next to the function it covers.
    #[test]
    fn symbolic_graph_input_dimension_is_rejected() {
        let mut value_info = input_value_info("x", &[2]);
        if let Some(TypeProto {
            value: Some(TypeValue::Tensor(tensor)),
            ..
        }) = value_info.r#type.as_mut()
        {
            tensor.shape = Some(TensorShapeProto {
                dim: vec![Dimension {
                    value: Some(DimensionValue::Param("batch")),
                    denotation: "",
                }],
            });
        }
        let error =
            value_info_shape(&value_info, &BTreeMap::new()).expect_err("symbolic dim rejected");
        assert!(matches!(error, LowerError::UnsupportedShape { .. }));
    }

    /// A symbolic dimension pinned via [`lower_graph_pinned`]'s `pins`
    /// resolves to the pinned extent instead of erroring -- the counterpart
    /// to [`symbolic_graph_input_dimension_is_rejected`] above.
    #[test]
    fn symbolic_graph_input_dimension_resolves_when_pinned() {
        let mut value_info = input_value_info("x", &[2]);
        if let Some(TypeProto {
            value: Some(TypeValue::Tensor(tensor)),
            ..
        }) = value_info.r#type.as_mut()
        {
            tensor.shape = Some(TensorShapeProto {
                dim: vec![Dimension {
                    value: Some(DimensionValue::Param("batch")),
                    denotation: "",
                }],
            });
        }
        let mut pins: BTreeMap<&str, u64> = BTreeMap::new();
        pins.insert("batch", 4);
        let shape = value_info_shape(&value_info, &pins).expect("pinned symbolic dim resolves");
        assert_eq!(shape, alloc::vec![4]);
    }

    fn ints_attribute(name: &'static str, ints: Vec<i64>) -> AttributeProto<'static> {
        AttributeProto {
            name,
            ints,
            ..AttributeProto::default()
        }
    }

    fn int_attribute(name: &'static str, value: i64) -> AttributeProto<'static> {
        AttributeProto {
            name,
            i: value,
            ..AttributeProto::default()
        }
    }

    /// `Conv`, stride 1, no padding: a 3x3 all-ones kernel over a `4x4`
    /// image is a 3x3 sliding-window sum -- `Reduce(Add)` over
    /// `Elementwise(Multiply)` against the [`window_materialize`]d input,
    /// [`lower_conv`]'s whole composition, hand-verified against an
    /// independently summed reference.
    #[test]
    fn conv_stride1_no_pad_sums_each_3x3_window() {
        let image = f32_initializer(
            "image",
            &[1, 1, 4, 4],
            &(1..=16).map(|value| value as f32).collect::<Vec<_>>(),
        );
        let weight = f32_initializer("weight", &[1, 1, 3, 3], &[1.0; 9]);
        let node = NodeProto {
            input: vec!["image", "weight"],
            output: vec!["y"],
            op_type: "Conv",
            name: "conv",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "conv_stride1_graph",
            initializer: vec![image, weight],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Conv");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate Conv");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[1, 1, 2, 2]);
        assert_eq!(
            data,
            &[54.0, 63.0, 90.0, 99.0],
            "hand-summed 3x3 windows over the 4x4 image"
        );
    }

    /// `Conv`, stride 2 and `pads = [1, 1, 1, 1]`: exercises [`pad_axis`]'s
    /// clamp-and-select zero padding together with the two-term
    /// `stride*out + dilation*kernel` window axis in the same op, hand-
    /// verified against a manually zero-padded 6x6 reference.
    #[test]
    fn conv_stride2_with_padding_sums_each_padded_window() {
        let image = f32_initializer(
            "image",
            &[1, 1, 4, 4],
            &(1..=16).map(|value| value as f32).collect::<Vec<_>>(),
        );
        let weight = f32_initializer("weight", &[1, 1, 3, 3], &[1.0; 9]);
        let node = NodeProto {
            input: vec!["image", "weight"],
            output: vec!["y"],
            op_type: "Conv",
            name: "conv",
            attribute: vec![
                ints_attribute("strides", vec![2, 2]),
                ints_attribute("pads", vec![1, 1, 1, 1]),
            ],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "conv_stride2_pad1_graph",
            initializer: vec![image, weight],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Conv stride2 pad1");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate Conv stride2 pad1");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[1, 1, 2, 2]);
        assert_eq!(
            data,
            &[14.0, 30.0, 57.0, 99.0],
            "hand-summed windows over the zero-padded 6x6 image"
        );
    }

    /// `Conv` with a bias operand: the trailing broadcast `Add` [`lower_conv`]
    /// appends over the `co` axis, on top of the stride-1 no-pad case above.
    #[test]
    fn conv_adds_a_per_output_channel_bias() {
        let image = f32_initializer(
            "image",
            &[1, 1, 4, 4],
            &(1..=16).map(|value| value as f32).collect::<Vec<_>>(),
        );
        let weight = f32_initializer("weight", &[1, 1, 3, 3], &[1.0; 9]);
        let bias = f32_initializer("bias", &[1], &[100.0]);
        let node = NodeProto {
            input: vec!["image", "weight", "bias"],
            output: vec!["y"],
            op_type: "Conv",
            name: "conv",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "conv_bias_graph",
            initializer: vec![image, weight, bias],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Conv with bias");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate Conv with bias");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[1, 1, 2, 2]);
        assert_eq!(
            data,
            &[154.0, 163.0, 190.0, 199.0],
            "bias 100 added to every windowed sum"
        );
    }

    /// `Conv` with `group=2` on an all-zero image lowers cleanly to an
    /// all-zero output -- [`grouped_conv_depthwise_slices_channels_independently`]
    /// below is the sharper, non-degenerate check on the same path; this one
    /// keeps a direct regression on the shape [`lower_conv`]'s grouped
    /// decomposition ([`slice_axis_range`] + [`conv2d_core`] + [`concat_pair`])
    /// produces, no longer a deferred [`LowerError::UnsupportedShape`] gap.
    #[test]
    fn conv_grouped_convolution_lowers_to_the_expected_output_shape() {
        let image = f32_initializer("image", &[1, 2, 4, 4], &[0.0; 32]);
        let weight = f32_initializer("weight", &[2, 1, 3, 3], &[1.0; 18]);
        let node = NodeProto {
            input: vec!["image", "weight"],
            output: vec!["y"],
            op_type: "Conv",
            name: "conv",
            attribute: vec![AttributeProto {
                name: "group",
                i: 2,
                ..AttributeProto::default()
            }],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "conv_grouped_graph",
            initializer: vec![image, weight],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower grouped Conv");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate grouped Conv");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[1, 2, 2, 2]);
        assert!(
            data.iter().all(|&value| value == 0.0),
            "an all-zero image convolves to an all-zero output"
        );
    }

    /// `MaxPool`, 2x2 kernel and stride: [`window_materialize`] padded with
    /// `-inf` (never contending for the max), `Reduce(Maximum)` over the
    /// window -- hand-verified against the per-block max of a 4x4 image.
    #[test]
    fn maxpool_2x2_takes_the_max_of_each_block() {
        let image = f32_initializer(
            "image",
            &[1, 1, 4, 4],
            &(1..=16).map(|value| value as f32).collect::<Vec<_>>(),
        );
        let node = NodeProto {
            input: vec!["image"],
            output: vec!["y"],
            op_type: "MaxPool",
            name: "maxpool",
            attribute: vec![
                ints_attribute("kernel_shape", vec![2, 2]),
                ints_attribute("strides", vec![2, 2]),
            ],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "maxpool_graph",
            initializer: vec![image],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower MaxPool");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate MaxPool");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[1, 1, 2, 2]);
        assert_eq!(
            data,
            &[6.0, 8.0, 14.0, 16.0],
            "max of each 2x2 block of the 4x4 image"
        );
    }

    /// `MaxPool`'s optional `Indices` output, `storage_order=0` (row-major,
    /// ONNX's default): a hand-derived `4x4` grid, 2x2 kernel and stride,
    /// with a genuine three-way tie in the top-left window (`(0,1)`,
    /// `(1,0)`, `(1,1)` all read `5`) -- [`maxpool_indices`]'s
    /// `Reduce(Minimum)`-over-flat-index tie-break must land on `(0,1)`
    /// (flat index `1`), the first cell in raster (row-major) scan order,
    /// not merely *a* tied cell.
    #[test]
    fn maxpool_indices_row_major_breaks_ties_toward_the_first_raster_cell() {
        #[rustfmt::skip]
        let image = f32_initializer(
            "image",
            &[1, 1, 4, 4],
            &[
                1.0, 5.0, 2.0, 6.0,
                5.0, 5.0, 8.0, 3.0,
                0.0, 0.0, 0.0, 0.0,
                9.0, 0.0, 0.0, 4.0,
            ],
        );
        let node = NodeProto {
            input: vec!["image"],
            output: vec!["y", "indices"],
            op_type: "MaxPool",
            name: "maxpool",
            attribute: vec![
                ints_attribute("kernel_shape", vec![2, 2]),
                ints_attribute("strides", vec![2, 2]),
            ],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "maxpool_indices_graph",
            initializer: vec![image],
            output: vec![
                ValueInfoProto {
                    name: "y",
                    ..ValueInfoProto::default()
                },
                ValueInfoProto {
                    name: "indices",
                    ..ValueInfoProto::default()
                },
            ],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower MaxPool with Indices");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let y_output = lowered.graph_outputs[0].1;
        let indices_output = lowered.graph_outputs[1].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[y_output, indices_output])
            .expect("evaluate MaxPool with Indices");
        let (y_data, y_shape) = evaluated.get(y_output).expect("y present");
        let (indices_data, indices_shape) = evaluated.get(indices_output).expect("indices present");

        assert_eq!(y_shape, &[1, 1, 2, 2]);
        assert_eq!(
            y_data,
            &[5.0, 8.0, 9.0, 4.0],
            "the four per-window maxima, including the tied window's shared value"
        );
        assert_eq!(indices_shape, &[1, 1, 2, 2]);
        assert_eq!(
            indices_data,
            &[1.0, 6.0, 12.0, 15.0],
            "flat row-major indices into the original 4x4 input; window 0's tie breaks toward (0,1) = index 1, not (1,0) or (1,1)"
        );
    }

    /// The same grid, `storage_order=1` (column-major): the flat-index
    /// formula swaps which spatial axis is major, so window 0's three-way
    /// tie breaks toward `(1,0)` (flat index `1` under column-major
    /// numbering) instead of row-major's `(0,1)` -- proving the tie-break is
    /// reading `storage_order`, not hardcoding row-major order.
    #[test]
    fn maxpool_indices_column_major_breaks_ties_toward_the_first_column_scan_cell() {
        #[rustfmt::skip]
        let image = f32_initializer(
            "image",
            &[1, 1, 4, 4],
            &[
                1.0, 5.0, 2.0, 6.0,
                5.0, 5.0, 8.0, 3.0,
                0.0, 0.0, 0.0, 0.0,
                9.0, 0.0, 0.0, 4.0,
            ],
        );
        let node = NodeProto {
            input: vec!["image"],
            output: vec!["y", "indices"],
            op_type: "MaxPool",
            name: "maxpool",
            attribute: vec![
                ints_attribute("kernel_shape", vec![2, 2]),
                ints_attribute("strides", vec![2, 2]),
                AttributeProto {
                    name: "storage_order",
                    i: 1,
                    ..AttributeProto::default()
                },
            ],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "maxpool_indices_column_major_graph",
            initializer: vec![image],
            output: vec![
                ValueInfoProto {
                    name: "y",
                    ..ValueInfoProto::default()
                },
                ValueInfoProto {
                    name: "indices",
                    ..ValueInfoProto::default()
                },
            ],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower MaxPool with column-major Indices");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let indices_output = lowered.graph_outputs[1].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[indices_output])
            .expect("evaluate MaxPool with column-major Indices");
        let (indices_data, _) = evaluated.get(indices_output).expect("indices present");

        assert_eq!(
            indices_data,
            &[1.0, 9.0, 3.0, 15.0],
            "column-major flat indices; window 0's tie now breaks toward (1,0) = index 1 under column-major numbering"
        );
    }

    /// `AveragePool`, 2x2 kernel and stride: [`window_materialize`] padded
    /// with zero (unused here, no padding attribute), `Reduce(Add)` then a
    /// `1/4` scale -- hand-verified against the per-block mean.
    #[test]
    fn averagepool_2x2_takes_the_mean_of_each_block() {
        let image = f32_initializer(
            "image",
            &[1, 1, 4, 4],
            &(1..=16).map(|value| value as f32).collect::<Vec<_>>(),
        );
        let node = NodeProto {
            input: vec!["image"],
            output: vec!["y"],
            op_type: "AveragePool",
            name: "averagepool",
            attribute: vec![
                ints_attribute("kernel_shape", vec![2, 2]),
                ints_attribute("strides", vec![2, 2]),
            ],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "averagepool_graph",
            initializer: vec![image],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower AveragePool");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate AveragePool");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[1, 1, 2, 2]);
        assert_eq!(
            data,
            &[3.5, 5.5, 11.5, 13.5],
            "mean of each 2x2 block of the 4x4 image"
        );
    }

    /// `AveragePool` with nonzero `pads` and ONNX's default
    /// `count_include_pad=0`: [`valid_window_count`] divides by the
    /// per-position count of *real* (non-padding) cells instead of the
    /// fixed `kh*kw`, so a boundary window's average is never diluted by the
    /// zero padding value -- hand-derived per output cell directly from the
    /// zero-padded `6x6` grid (`pads=[1,1,1,1]` on a `4x4` image), not a
    /// re-derivation through the code under test.
    #[test]
    fn averagepool_padded_count_include_pad_zero_excludes_padding_from_the_divisor() {
        let image = f32_initializer(
            "image",
            &[1, 1, 4, 4],
            &(1..=16).map(|value| value as f32).collect::<Vec<_>>(),
        );
        let node = NodeProto {
            input: vec!["image"],
            output: vec!["y"],
            op_type: "AveragePool",
            name: "averagepool",
            attribute: vec![
                ints_attribute("kernel_shape", vec![2, 2]),
                ints_attribute("pads", vec![1, 1, 1, 1]),
            ],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "averagepool_padded_graph",
            initializer: vec![image],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered =
            lower_graph(&graph).expect("lower padded AveragePool with count_include_pad=0");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate padded AveragePool");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[1, 1, 5, 5]);
        #[rustfmt::skip]
        let expected = [
            1.0, 1.5, 2.5, 3.5, 4.0,
            3.0, 3.5, 4.5, 5.5, 6.0,
            7.0, 7.5, 8.5, 9.5, 10.0,
            11.0, 11.5, 12.5, 13.5, 14.0,
            13.0, 13.5, 14.5, 15.5, 16.0,
        ];
        assert_eq!(
            data,
            expected.as_slice(),
            "hand-derived valid-cell-count averages over the zero-padded 6x6 grid"
        );
    }

    /// `AveragePool` with nonzero `pads` and `count_include_pad=1`: the
    /// fixed `1/(kh*kw)` divisor this composition uses whenever padding is
    /// requested *in* the count -- the zero-padding value literally
    /// contributes `0.0` to the sum, and every window divides by the full
    /// `kernel_h*kernel_w` regardless of how many cells were real.
    #[test]
    fn averagepool_padded_count_include_pad_one_uses_the_fixed_divisor() {
        let image = f32_initializer(
            "image",
            &[1, 1, 4, 4],
            &(1..=16).map(|value| value as f32).collect::<Vec<_>>(),
        );
        let node = NodeProto {
            input: vec!["image"],
            output: vec!["y"],
            op_type: "AveragePool",
            name: "averagepool",
            attribute: vec![
                ints_attribute("kernel_shape", vec![2, 2]),
                ints_attribute("pads", vec![1, 1, 1, 1]),
                int_attribute("count_include_pad", 1),
            ],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "averagepool_padded_include_graph",
            initializer: vec![image],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered =
            lower_graph(&graph).expect("lower padded AveragePool with count_include_pad=1");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate padded AveragePool count_include_pad=1");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[1, 1, 5, 5]);
        // top-left window sums only the single real cell (1.0) but still divides by kh*kw=4.
        assert!(
            (data[0] - 0.25).abs() < 1e-6,
            "top-left window is 1.0 / 4 with padding counted, got {}",
            data[0]
        );
        // the fully-interior window (oy=1, ox=1) has no padding, so both divisors already agree.
        assert!(
            (data[6] - 3.5).abs() < 1e-6,
            "interior window unaffected by count_include_pad, got {}",
            data[6]
        );
    }

    /// `MaxPool` with `ceil_mode=1`: [`conv_output_extent_ceil`]'s rounding
    /// widens the output by one and overhangs the padded input by one cell,
    /// which [`plan_pool`] fills with the SAME `-inf` [`pad_axis`] identity
    /// the rest of the padding already uses -- so the final window's max
    /// still ignores the overhang entirely, hand-verified per window.
    #[test]
    fn maxpool_ceil_mode_widens_the_output_and_pads_the_overhang_with_negative_infinity() {
        let image = f32_initializer("image", &[1, 1, 1, 5], &[1.0, 3.0, 2.0, 5.0, 4.0]);
        let node = NodeProto {
            input: vec!["image"],
            output: vec!["y"],
            op_type: "MaxPool",
            name: "maxpool_ceil",
            attribute: vec![
                ints_attribute("kernel_shape", vec![1, 2]),
                ints_attribute("strides", vec![1, 2]),
                int_attribute("ceil_mode", 1),
            ],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "maxpool_ceil_graph",
            initializer: vec![image],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower MaxPool ceil_mode=1");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate MaxPool ceil_mode=1");
        let (data, shape) = evaluated.get(output).expect("y present");

        // floor((5-2)/2)+1 = 2 windows without ceil_mode; ceil_mode=1 widens to 3.
        assert_eq!(shape, &[1, 1, 1, 3]);
        assert_eq!(
            data,
            &[3.0, 5.0, 4.0],
            "windows [1,3]=3, [2,5]=5, [4,-inf]=4 -- the overhang never wins the max"
        );
    }

    fn graph_attribute(
        name: &'static str,
        subgraph: GraphProto<'static>,
    ) -> AttributeProto<'static> {
        AttributeProto {
            name,
            g: Some(subgraph),
            ..AttributeProto::default()
        }
    }

    /// `Where(cond, x, y)`: pure dataflow, [`ScalarOp::Select`] over the
    /// three operands, no subgraph -- the reverse of `Select -> "Where"`
    /// lift emission.
    #[test]
    fn where_selects_elementwise_between_two_tensors() {
        let cond_initializer = f32_initializer("cond", &[2], &[1.0, 0.0]);
        let x_initializer = f32_initializer("x", &[2], &[10.0, 20.0]);
        let y_initializer = f32_initializer("y", &[2], &[30.0, 40.0]);
        let node = NodeProto {
            input: vec!["cond", "x", "y"],
            output: vec!["z"],
            op_type: "Where",
            name: "where",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "where_graph",
            initializer: vec![cond_initializer, x_initializer, y_initializer],
            output: vec![ValueInfoProto {
                name: "z",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Where");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate Where");
        let (data, shape) = evaluated.get(output).expect("z present");

        assert_eq!(shape, &[2]);
        assert_eq!(
            data,
            &[10.0, 40.0],
            "cond[0]=1 picks x[0]=10, cond[1]=0 picks y[1]=40"
        );
    }

    /// `If` whose `cond` is a graph initializer (a lower-time constant):
    /// only `then_branch` is lowered and inlined, `else_branch` contributes
    /// nothing to the program.
    #[test]
    fn if_with_constant_true_condition_inlines_only_then_branch() {
        let x_initializer = f32_initializer("x", &[1], &[5.0]);
        let cond_initializer = f32_initializer("cond", &[], &[1.0]);
        let then_branch = GraphProto {
            node: vec![NodeProto {
                input: vec!["x"],
                output: vec!["then_out"],
                op_type: "Identity",
                name: "then_identity",
                ..NodeProto::default()
            }],
            name: "then",
            output: vec![ValueInfoProto {
                name: "then_out",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };
        let else_branch = GraphProto {
            node: vec![NodeProto {
                input: vec!["x"],
                output: vec!["else_out"],
                op_type: "Neg",
                name: "else_neg",
                ..NodeProto::default()
            }],
            name: "else",
            output: vec![ValueInfoProto {
                name: "else_out",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };
        let node = NodeProto {
            input: vec!["cond"],
            output: vec!["y"],
            op_type: "If",
            name: "if",
            attribute: vec![
                graph_attribute("then_branch", then_branch),
                graph_attribute("else_branch", else_branch),
            ],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "if_const_graph",
            initializer: vec![x_initializer, cond_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower If with constant true cond");
        assert_eq!(
            lowered.program.len(),
            3,
            "x's and cond's Input leaves plus then_branch's Identity are appended -- else_branch is never lowered"
        );

        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate If constant true");
        let (data, _) = evaluated.get(output).expect("y present");
        assert_eq!(
            data,
            &[5.0],
            "constant-true cond picks then_branch (Identity(x))"
        );
    }

    /// `If` whose `cond` is only known from computed data (`Greater`, not an
    /// initializer or folded `Constant`): both branches are lowered
    /// unconditionally and the output is a per-position `Select` (Option A
    /// from this module's own doc), valid here because both branches
    /// produce the same `[1]` shape.
    #[test]
    fn if_with_data_dependent_condition_selects_between_both_lowered_branches() {
        let x_initializer = f32_initializer("x", &[1], &[3.0]);
        let zero_initializer = f32_initializer("zero", &[1], &[0.0]);
        let cond_node = NodeProto {
            input: vec!["x", "zero"],
            output: vec!["cond"],
            op_type: "Greater",
            name: "greater",
            ..NodeProto::default()
        };
        let then_branch = GraphProto {
            node: vec![NodeProto {
                input: vec!["x"],
                output: vec!["then_out"],
                op_type: "Identity",
                name: "then_identity",
                ..NodeProto::default()
            }],
            name: "then",
            output: vec![ValueInfoProto {
                name: "then_out",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };
        let else_branch = GraphProto {
            node: vec![NodeProto {
                input: vec!["x"],
                output: vec!["else_out"],
                op_type: "Neg",
                name: "else_neg",
                ..NodeProto::default()
            }],
            name: "else",
            output: vec![ValueInfoProto {
                name: "else_out",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };
        let if_node = NodeProto {
            input: vec!["cond"],
            output: vec!["y"],
            op_type: "If",
            name: "if",
            attribute: vec![
                graph_attribute("then_branch", then_branch),
                graph_attribute("else_branch", else_branch),
            ],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![cond_node, if_node],
            name: "if_data_dependent_graph",
            initializer: vec![x_initializer, zero_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower If with data-dependent cond");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate If data-dependent");
        let (data, _) = evaluated.get(output).expect("y present");
        assert_eq!(
            data,
            &[3.0],
            "x=3 > 0, cond true, Select picks then_branch's Identity(x)=3"
        );
    }

    /// The boundary Option A itself names: a data-dependent `If` whose two
    /// branches produce differently-shaped outputs has no `Select` that
    /// reconciles them -- [`LowerError::UnsupportedShape`], never a silent
    /// pick of one side.
    #[test]
    fn if_data_dependent_with_shape_mismatched_branches_is_a_named_unsupported_shape() {
        let x_initializer = f32_initializer("x", &[1], &[3.0]);
        let zero_initializer = f32_initializer("zero", &[1], &[0.0]);
        let cond_node = NodeProto {
            input: vec!["x", "zero"],
            output: vec!["cond"],
            op_type: "Greater",
            name: "greater",
            ..NodeProto::default()
        };
        let then_branch = GraphProto {
            node: vec![NodeProto {
                input: vec!["x"],
                output: vec!["then_out"],
                op_type: "Identity",
                name: "then_identity",
                ..NodeProto::default()
            }],
            name: "then",
            output: vec![ValueInfoProto {
                name: "then_out",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };
        let else_branch = GraphProto {
            node: vec![NodeProto {
                input: vec!["x", "x"],
                output: vec!["else_out"],
                op_type: "Concat",
                name: "else_concat",
                attribute: vec![AttributeProto {
                    name: "axis",
                    i: 0,
                    ..AttributeProto::default()
                }],
                ..NodeProto::default()
            }],
            name: "else",
            output: vec![ValueInfoProto {
                name: "else_out",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };
        let if_node = NodeProto {
            input: vec!["cond"],
            output: vec!["y"],
            op_type: "If",
            name: "if",
            attribute: vec![
                graph_attribute("then_branch", then_branch),
                graph_attribute("else_branch", else_branch),
            ],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![cond_node, if_node],
            name: "if_shape_mismatch_graph",
            initializer: vec![x_initializer, zero_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let error = lower_graph(&graph).expect_err("differently-shaped branches cannot Select");
        assert!(
            matches!(error, LowerError::UnsupportedShape { .. }),
            "expected UnsupportedShape, got {error:?}"
        );
    }

    /// `Scan` with one state variable and one `scan_input`: unrolled `trip
    /// count = scan_input.shape[0]` times, each iteration reading its slice
    /// via [`slice_axis`] and folding into the running state -- a plain sum
    /// over `[1, 2, 3, 4]`.
    #[test]
    fn scan_sums_a_sequence_by_unrolling_the_body() {
        let state_initializer = f32_initializer("state0", &[], &[0.0]);
        let sequence_initializer = f32_initializer("seq", &[4], &[1.0, 2.0, 3.0, 4.0]);
        let body = GraphProto {
            node: vec![NodeProto {
                input: vec!["state_in", "slice"],
                output: vec!["state_out"],
                op_type: "Add",
                name: "body_add",
                ..NodeProto::default()
            }],
            name: "scan_body",
            input: vec![
                ValueInfoProto {
                    name: "state_in",
                    ..ValueInfoProto::default()
                },
                ValueInfoProto {
                    name: "slice",
                    ..ValueInfoProto::default()
                },
            ],
            output: vec![ValueInfoProto {
                name: "state_out",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };
        let node = NodeProto {
            input: vec!["state0", "seq"],
            output: vec!["y"],
            op_type: "Scan",
            name: "scan",
            attribute: vec![
                AttributeProto {
                    name: "num_scan_inputs",
                    i: 1,
                    ..AttributeProto::default()
                },
                graph_attribute("body", body),
            ],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "scan_sum_graph",
            initializer: vec![state_initializer, sequence_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Scan");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate Scan");
        let (data, _) = evaluated.get(output).expect("y present");
        assert_eq!(
            data,
            &[10.0],
            "1 + 2 + 3 + 4 unrolled across four appended body copies"
        );
    }

    /// `Loop` with a lower-time-constant `M` (no `cond` input): unrolled
    /// exactly `M` times, each iteration's `state_out` feeding the next
    /// iteration's `state_in` -- three `+1` steps starting from `0`.
    #[test]
    fn loop_with_static_trip_count_unrolls_the_body_exactly_m_times() {
        let trip_initializer = f32_initializer("trip", &[], &[3.0]);
        let state_initializer = f32_initializer("state0", &[], &[0.0]);
        let one_initializer = f32_initializer("one", &[], &[1.0]);
        let body = GraphProto {
            node: vec![
                NodeProto {
                    input: vec!["state_in", "one"],
                    output: vec!["state_out"],
                    op_type: "Add",
                    name: "body_add",
                    ..NodeProto::default()
                },
                NodeProto {
                    input: vec!["cond_in"],
                    output: vec!["cond_out_unused"],
                    op_type: "Identity",
                    name: "body_cond",
                    ..NodeProto::default()
                },
            ],
            name: "loop_body",
            input: vec![
                ValueInfoProto {
                    name: "iter_num",
                    ..ValueInfoProto::default()
                },
                ValueInfoProto {
                    name: "cond_in",
                    ..ValueInfoProto::default()
                },
                ValueInfoProto {
                    name: "state_in",
                    ..ValueInfoProto::default()
                },
            ],
            output: vec![
                ValueInfoProto {
                    name: "cond_out_unused",
                    ..ValueInfoProto::default()
                },
                ValueInfoProto {
                    name: "state_out",
                    ..ValueInfoProto::default()
                },
            ],
            ..GraphProto::default()
        };
        let node = NodeProto {
            input: vec!["trip", "", "state0"],
            output: vec!["y"],
            op_type: "Loop",
            name: "loop",
            attribute: vec![graph_attribute("body", body)],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "loop_static_graph",
            initializer: vec![trip_initializer, state_initializer, one_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Loop with static trip count");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate Loop static");
        let (data, _) = evaluated.get(output).expect("y present");
        assert_eq!(
            data,
            &[3.0],
            "0 + 1 + 1 + 1 across three unrolled body copies"
        );
    }

    /// The RISC-sufficiency boundary this crate's control-flow lowering
    /// does not cross: `Loop`'s trip count `M` is a graph input whose value
    /// is not pinned, so there is no lower-time answer to "how many times
    /// does the body append" -- the error names the Loop slot that needs a
    /// pinned value, never a fabricated primitive and never a silently
    /// truncated unroll.
    #[test]
    fn loop_with_unpinned_trip_count_names_the_slot_that_needs_a_pinned_value() {
        let state_initializer = f32_initializer("state0", &[], &[0.0]);
        let one_initializer = f32_initializer("one", &[], &[1.0]);
        let body = GraphProto {
            node: vec![NodeProto {
                input: vec!["state_in", "one"],
                output: vec!["state_out"],
                op_type: "Add",
                name: "body_add",
                ..NodeProto::default()
            }],
            name: "loop_body",
            input: vec![
                ValueInfoProto {
                    name: "iter_num",
                    ..ValueInfoProto::default()
                },
                ValueInfoProto {
                    name: "cond_in",
                    ..ValueInfoProto::default()
                },
                ValueInfoProto {
                    name: "state_in",
                    ..ValueInfoProto::default()
                },
            ],
            output: vec![
                ValueInfoProto {
                    name: "cond_out_unused",
                    ..ValueInfoProto::default()
                },
                ValueInfoProto {
                    name: "state_out",
                    ..ValueInfoProto::default()
                },
            ],
            ..GraphProto::default()
        };
        let node = NodeProto {
            input: vec!["trip", "", "state0"],
            output: vec!["y"],
            op_type: "Loop",
            name: "loop",
            attribute: vec![graph_attribute("body", body)],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "loop_runtime_trip_graph",
            input: vec![input_value_info("trip", &[])],
            initializer: vec![state_initializer, one_initializer],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let error = lower_graph(&graph)
            .expect_err("an unpinned graph-input trip count has no lower-time value");
        assert!(
            matches!(&error, LowerError::UnsupportedShape { reason, .. } if reason.contains("must be pinned")),
            "expected the unpinned Loop slot to be named, got {error:?}"
        );
    }

    /// Depthwise `Conv`, `group = in_channels = 2`: [`lower_conv`]'s grouped
    /// path (`group != 1`) slices each of the 2 input channels via
    /// [`slice_axis_range`], runs [`conv2d_core`] once per group with that
    /// group's own `[1, 1, kh, kw]` weight slice, and [`concat_pair`]s the two
    /// single-channel results back along the output-channel axis -- static
    /// group-slicing plus `Concat`, no div/mod, no new `Op`/`IndexMap`.
    /// Each channel's 3x3 all-ones kernel over its own 4x4 plane sums to the
    /// same values [`conv_stride1_no_pad_sums_each_3x3_window`] already
    /// hand-verifies for a single channel; channel 1 is doubled so the two
    /// groups are independently distinguishable in the output.
    #[test]
    fn grouped_conv_depthwise_slices_channels_independently() {
        let channel0: Vec<f32> = (1..=16).map(|value| value as f32).collect();
        let channel1: Vec<f32> = channel0.iter().map(|&value| value * 2.0).collect();
        let mut image_data = channel0.clone();
        image_data.extend(channel1.iter().copied());
        let image = f32_initializer("image", &[1, 2, 4, 4], &image_data);
        let weight = f32_initializer("weight", &[2, 1, 3, 3], &[1.0; 18]);
        let group_attribute = AttributeProto {
            name: "group",
            i: 2,
            ..AttributeProto::default()
        };
        let node = NodeProto {
            input: vec!["image", "weight"],
            output: vec!["y"],
            op_type: "Conv",
            name: "conv",
            attribute: vec![group_attribute],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "grouped_conv_depthwise_graph",
            initializer: vec![image, weight],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower grouped Conv");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate grouped Conv");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[1, 2, 2, 2]);
        // channel 0 group: same 3x3 window sums as the single-channel case.
        assert_eq!(
            &data[0..4],
            &[54.0, 63.0, 90.0, 99.0],
            "group 0 matches the un-grouped single-channel sums"
        );
        // channel 1 group: every input value doubled -> every window sum doubled.
        assert_eq!(
            &data[4..8],
            &[108.0, 126.0, 180.0, 198.0],
            "group 1 sees only its own (doubled) channel"
        );
    }

    /// `group` not dividing the image's channel count is a named
    /// [`LowerError::UnsupportedShape`], never a silent truncation.
    #[test]
    fn grouped_conv_rejects_a_group_that_does_not_divide_channels() {
        let image = f32_initializer("image", &[1, 3, 4, 4], &[1.0; 48]);
        let weight = f32_initializer("weight", &[2, 1, 3, 3], &[1.0; 18]);
        let group_attribute = AttributeProto {
            name: "group",
            i: 2,
            ..AttributeProto::default()
        };
        let node = NodeProto {
            input: vec!["image", "weight"],
            output: vec!["y"],
            op_type: "Conv",
            name: "conv",
            attribute: vec![group_attribute],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "grouped_conv_bad_group_graph",
            initializer: vec![image, weight],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let error =
            lower_graph(&graph).expect_err("group=2 does not evenly divide 3 image channels");
        assert!(matches!(error, LowerError::UnsupportedShape { .. }));
    }

    /// `Conv1d`, stride 1, no padding: [`lower_conv1d`]'s rank-3 mirror of
    /// [`conv2d_core`] -- a length-3 all-ones kernel over a length-5 signal
    /// is a 3-wide sliding-window sum, hand-verified.
    #[test]
    fn conv1d_stride1_no_pad_sums_each_3_wide_window() {
        let image = f32_initializer("image", &[1, 1, 5], &[1.0, 2.0, 3.0, 4.0, 5.0]);
        let weight = f32_initializer("weight", &[1, 1, 3], &[1.0; 3]);
        let node = NodeProto {
            input: vec!["image", "weight"],
            output: vec!["y"],
            op_type: "Conv",
            name: "conv1d",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "conv1d_stride1_graph",
            initializer: vec![image, weight],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Conv1d");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate Conv1d");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[1, 1, 3]);
        assert_eq!(
            data,
            &[6.0, 9.0, 12.0],
            "hand-summed 3-wide windows over [1,2,3,4,5]"
        );
    }

    /// `Conv1d`, stride 2 and `pads = [1, 1]`: exercises [`pad_axis`]'s
    /// zero padding together with the two-term window axis on the one
    /// spatial dimension, hand-verified against a manually zero-padded
    /// length-7 reference.
    #[test]
    fn conv1d_stride2_with_padding_sums_each_padded_window() {
        let image = f32_initializer("image", &[1, 1, 5], &[1.0, 2.0, 3.0, 4.0, 5.0]);
        let weight = f32_initializer("weight", &[1, 1, 3], &[1.0; 3]);
        let node = NodeProto {
            input: vec!["image", "weight"],
            output: vec!["y"],
            op_type: "Conv",
            name: "conv1d",
            attribute: vec![
                ints_attribute("strides", vec![2]),
                ints_attribute("pads", vec![1, 1]),
            ],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "conv1d_stride2_pad1_graph",
            initializer: vec![image, weight],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Conv1d stride2 pad1");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate Conv1d stride2 pad1");
        let (data, shape) = evaluated.get(output).expect("y present");

        // padded: [0, 1, 2, 3, 4, 5, 0] -- windows at offsets 0,2,4: [0,1,2]=3, [2,3,4]=9, [4,5,0]=9
        assert_eq!(shape, &[1, 1, 3]);
        assert_eq!(
            data,
            &[3.0, 9.0, 9.0],
            "hand-summed windows over the zero-padded length-7 signal"
        );
    }

    /// `ConvTranspose`, stride 1, no padding, single channel: a `2x2` image
    /// against a `2x2` kernel produces a `3x3` "full" output --
    /// [`lower_convtranspose`]'s stride-1 equivalence to
    /// `Conv(pad(x, k-1), flip(w))`, hand-verified against the direct
    /// `out[oy,ox] = sum_{iy+ky=oy, ix+kx=ox} x[iy,ix]*w[ky,kx]` definition.
    #[test]
    fn convtranspose_stride1_no_pad_produces_the_full_output() {
        let image = f32_initializer("image", &[1, 1, 2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let weight = f32_initializer("weight", &[1, 1, 2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let node = NodeProto {
            input: vec!["image", "weight"],
            output: vec!["y"],
            op_type: "ConvTranspose",
            name: "convtranspose",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "convtranspose_stride1_graph",
            initializer: vec![image, weight],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower ConvTranspose");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate ConvTranspose");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[1, 1, 3, 3]);
        assert_eq!(
            data,
            &[1.0, 4.0, 4.0, 6.0, 20.0, 16.0, 9.0, 24.0, 16.0],
            "hand-derived full-output overlap-add"
        );
    }

    /// Grouped `ConvTranspose`, `group = in_channels = 2`: [`lower_convtranspose`]'s
    /// grouped path slices the image's channel axis and the weight's `C`
    /// axis (the *full* input-channel axis, per the ONNX `[C, M/group, kH,
    /// kW]` weight layout -- see that function's own doc for why this is
    /// axis 0, not axis 1) by the same `in_channels_per_group`, running
    /// [`convtranspose_single_group`] once per group and [`concat_pair`]ing
    /// the results along the output-channel axis. Channel 0 reproduces
    /// [`convtranspose_stride1_no_pad_produces_the_full_output`]'s hand-derived
    /// `3x3`; channel 1 is the same image doubled through the same weight,
    /// so ConvTranspose's linearity makes its output exactly double
    /// channel 0's -- an independent numeric check that group 1 does not
    /// leak into group 0's compute.
    #[test]
    fn grouped_convtranspose_slices_channels_independently() {
        let image = f32_initializer(
            "image",
            &[1, 2, 2, 2],
            &[1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0],
        );
        let weight = f32_initializer(
            "weight",
            &[2, 1, 2, 2],
            &[1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
        );
        let group_attribute = AttributeProto {
            name: "group",
            i: 2,
            ..AttributeProto::default()
        };
        let node = NodeProto {
            input: vec!["image", "weight"],
            output: vec!["y"],
            op_type: "ConvTranspose",
            name: "convtranspose",
            attribute: vec![group_attribute],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "grouped_convtranspose_graph",
            initializer: vec![image, weight],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower grouped ConvTranspose");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate grouped ConvTranspose");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[1, 2, 3, 3]);
        let group0 = &[1.0, 4.0, 4.0, 6.0, 20.0, 16.0, 9.0, 24.0, 16.0];
        let group1: Vec<f32> = group0.iter().map(|&value| value * 2.0).collect();
        assert_eq!(
            &data[0..9],
            group0,
            "group 0 matches the un-grouped single-channel ConvTranspose"
        );
        assert_eq!(
            &data[9..18],
            group1.as_slice(),
            "group 1 sees only its own (doubled) channel"
        );
    }

    /// `ConvTranspose` with `auto_pad = SAME_UPPER`, `strides = [2, 2]`,
    /// a `3x3` kernel: [`resolve_convtranspose_axes`]'s `total_padding =
    /// span - stride = ((3-1)*1+1) - 2 = 1` splits to `pad_top = 0,
    /// pad_bottom = 1` (the smaller half first, ONNX's `SAME_UPPER`
    /// convention), sizing the output to exactly `in * stride = 4` per the
    /// ONNX `auto_pad` rule -- [`resolve_convtranspose_axes`]'s own doc.
    /// All-ones weights make each output cell a plain count-weighted sum of
    /// the `iy in row_set(oy)`, `ix in col_set(ox)` input cells, hand-derived
    /// from the `oy = iy*stride + ky - pad_top` relation directly (not a
    /// re-derivation through the code under test).
    #[test]
    fn convtranspose_same_upper_derives_pads_from_the_output_shape_rule() {
        let image = f32_initializer("image", &[1, 1, 2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let weight = f32_initializer("weight", &[1, 1, 3, 3], &[1.0; 9]);
        let node = NodeProto {
            input: vec!["image", "weight"],
            output: vec!["y"],
            op_type: "ConvTranspose",
            name: "convtranspose_same",
            attribute: vec![
                ints_attribute("strides", vec![2, 2]),
                AttributeProto {
                    name: "auto_pad",
                    s: b"SAME_UPPER",
                    ..AttributeProto::default()
                },
            ],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "convtranspose_same_upper_graph",
            initializer: vec![image, weight],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower ConvTranspose SAME_UPPER");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate ConvTranspose SAME_UPPER");
        let (data, shape) = evaluated.get(output).expect("y present");

        // in * stride = 2 * 2 = 4, per ONNX's auto_pad output-shape rule.
        assert_eq!(shape, &[1, 1, 4, 4]);
        #[rustfmt::skip]
        let expected = [
            1.0, 1.0, 3.0, 2.0,
            1.0, 1.0, 3.0, 2.0,
            4.0, 4.0, 10.0, 6.0,
            3.0, 3.0, 7.0, 4.0,
        ];
        assert_eq!(
            data,
            expected.as_slice(),
            "hand-derived row/col overlap counts through the SAME-resolved pads"
        );
    }

    /// `ConvTranspose` with `strides = [2, 2]`: the general masked-reduce
    /// scatter [`convtranspose_scatter`] composes -- a `2x2` image against
    /// a `2x2` kernel produces the "spread apart, overlap-add" `4x4` output
    /// the direct `out[iy*stride+ky, ix*stride+kx] += x[iy,ix]*w[ky,kx]`
    /// scatter definition gives, hand-verified per output cell.
    #[test]
    fn convtranspose_stride_two_scatters_each_input_into_a_spread_output() {
        let image = f32_initializer("image", &[1, 1, 2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let weight = f32_initializer("weight", &[1, 1, 2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let node = NodeProto {
            input: vec!["image", "weight"],
            output: vec!["y"],
            op_type: "ConvTranspose",
            name: "convtranspose",
            attribute: vec![ints_attribute("strides", vec![2, 2])],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "convtranspose_stride2_graph",
            initializer: vec![image, weight],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower ConvTranspose stride=2");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate ConvTranspose stride=2");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[1, 1, 4, 4]);
        assert_eq!(
            data,
            &[
                1.0, 2.0, 2.0, 4.0, 3.0, 4.0, 6.0, 8.0, 3.0, 6.0, 4.0, 8.0, 9.0, 12.0, 12.0, 16.0
            ],
            "each input cell scattered into its own non-overlapping 2x2 kernel block"
        );
    }

    /// `Conv` with `auto_pad = SAME_UPPER`: [`same_pad_axis`]'s formula
    /// computes `pads = [1, 1]` for a length-4 signal, 3-wide kernel,
    /// stride 1 (`needed = 2`, split evenly `1/1`) -- the output stays
    /// length-4, hand-verified against the zero-padded length-6 reference.
    #[test]
    fn conv1d_auto_pad_same_upper_keeps_the_input_length() {
        let image = f32_initializer("image", &[1, 1, 4], &[1.0, 2.0, 3.0, 4.0]);
        let weight = f32_initializer("weight", &[1, 1, 3], &[1.0; 3]);
        let node = NodeProto {
            input: vec!["image", "weight"],
            output: vec!["y"],
            op_type: "Conv",
            name: "conv1d_same",
            attribute: vec![AttributeProto {
                name: "auto_pad",
                s: b"SAME_UPPER",
                ..AttributeProto::default()
            }],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "conv1d_same_upper_graph",
            initializer: vec![image, weight],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Conv1d SAME_UPPER");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate Conv1d SAME_UPPER");
        let (data, shape) = evaluated.get(output).expect("y present");

        // padded (pad=[1,1]): [0,1,2,3,4,0] -- windows: [0,1,2]=3 [1,2,3]=6 [2,3,4]=9 [3,4,0]=7
        assert_eq!(shape, &[1, 1, 4]);
        assert_eq!(
            data,
            &[3.0, 6.0, 9.0, 7.0],
            "SAME_UPPER's even split pads both edges by one"
        );
    }

    /// `Conv1d`, `group = 2` (depthwise): each of 2 input channels convolves
    /// against its own single-channel kernel, output channels concatenated
    /// -- the rank-3 mirror of the grouped `Conv2d` test above, hand-verified
    /// per channel.
    #[test]
    fn conv1d_grouped_convolves_each_channel_independently() {
        let image = f32_initializer(
            "image",
            &[1, 2, 4],
            &[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0],
        );
        let weight = f32_initializer("weight", &[2, 1, 2], &[1.0, 1.0, 2.0, 2.0]);
        let node = NodeProto {
            input: vec!["image", "weight"],
            output: vec!["y"],
            op_type: "Conv",
            name: "conv1d_grouped",
            attribute: vec![AttributeProto {
                name: "group",
                i: 2,
                ..AttributeProto::default()
            }],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "conv1d_grouped_graph",
            initializer: vec![image, weight],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower grouped Conv1d");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate grouped Conv1d");
        let (data, shape) = evaluated.get(output).expect("y present");

        // channel 0: [1,2,3,4] * kernel [1,1] -> [3,5,7]; channel 1: [10,20,30,40] * kernel [2,2] -> [60,100,140]
        assert_eq!(shape, &[1, 2, 3]);
        assert_eq!(
            data,
            &[3.0, 5.0, 7.0, 60.0, 100.0, 140.0],
            "each group convolves its own channel with its own kernel"
        );
    }

    /// `Conv`, rank-5 (3D), stride 1, no padding: [`lower_conv3d`]'s rank-5
    /// mirror of [`conv2d_core`] -- a `2`-deep all-ones kernel sliding over a
    /// `3`-deep, otherwise unit, signal is a 2-wide sliding-window sum along
    /// the depth axis, hand-verified.
    #[test]
    fn conv3d_stride1_no_pad_sums_each_2_deep_window() {
        let image = f32_initializer("image", &[1, 1, 3, 1, 1], &[1.0, 2.0, 3.0]);
        let weight = f32_initializer("weight", &[1, 1, 2, 1, 1], &[1.0, 1.0]);
        let node = NodeProto {
            input: vec!["image", "weight"],
            output: vec!["y"],
            op_type: "Conv",
            name: "conv3d",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "conv3d_stride1_graph",
            initializer: vec![image, weight],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Conv3d");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate Conv3d");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[1, 1, 2, 1, 1]);
        assert_eq!(
            data,
            &[3.0, 5.0],
            "hand-summed 2-deep windows over the depth axis [1,2,3]"
        );
    }

    /// Grouped `Conv3d`, `group = in_channels = 2`: [`lower_conv3d`]'s
    /// grouped path -- the rank-5 mirror of [`grouped_conv_depthwise_slices_channels_independently`],
    /// same static channel-slice-plus-[`concat_pair`] shape, one more
    /// spatial axis. Channel 0 reproduces
    /// [`conv3d_stride1_no_pad_sums_each_2_deep_window`]'s hand-summed
    /// depth windows; channel 1 is the same signal doubled, so its windows
    /// double too.
    #[test]
    fn grouped_conv3d_slices_channels_independently() {
        let image = f32_initializer("image", &[1, 2, 3, 1, 1], &[1.0, 2.0, 3.0, 2.0, 4.0, 6.0]);
        let weight = f32_initializer("weight", &[2, 1, 2, 1, 1], &[1.0, 1.0, 1.0, 1.0]);
        let group_attribute = AttributeProto {
            name: "group",
            i: 2,
            ..AttributeProto::default()
        };
        let node = NodeProto {
            input: vec!["image", "weight"],
            output: vec!["y"],
            op_type: "Conv",
            name: "conv3d",
            attribute: vec![group_attribute],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "grouped_conv3d_graph",
            initializer: vec![image, weight],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower grouped Conv3d");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate grouped Conv3d");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[1, 2, 2, 1, 1]);
        assert_eq!(
            &data[0..2],
            &[3.0, 5.0],
            "group 0 matches the un-grouped single-channel depth-window sums"
        );
        assert_eq!(
            &data[2..4],
            &[6.0, 10.0],
            "group 1 sees only its own (doubled) channel"
        );
    }

    /// `MaxPool`, rank-5 (3D): [`lower_maxpool3d`]'s rank-5 mirror of
    /// [`lower_maxpool`] -- a 2-deep window sliding over a 3-deep signal
    /// takes the max of each adjacent pair, hand-verified.
    #[test]
    fn maxpool3d_takes_the_max_of_each_2_deep_window() {
        let image = f32_initializer("image", &[1, 1, 3, 1, 1], &[1.0, 3.0, 2.0]);
        let node = NodeProto {
            input: vec!["image"],
            output: vec!["y"],
            op_type: "MaxPool",
            name: "maxpool3d",
            attribute: vec![ints_attribute("kernel_shape", vec![2, 1, 1])],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "maxpool3d_graph",
            initializer: vec![image],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower MaxPool3d");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate MaxPool3d");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[1, 1, 2, 1, 1]);
        assert_eq!(
            data,
            &[3.0, 3.0],
            "max of each 2-deep window over [1,3,2]: max(1,3)=3, max(3,2)=3"
        );
    }

    /// `AveragePool`, rank-5 (3D): [`lower_averagepool3d`]'s rank-5 mirror
    /// of [`lower_averagepool`] -- a 2-deep window sliding over a 3-deep
    /// signal takes the mean of each adjacent pair, hand-verified.
    #[test]
    fn averagepool3d_takes_the_mean_of_each_2_deep_window() {
        let image = f32_initializer("image", &[1, 1, 3, 1, 1], &[1.0, 3.0, 5.0]);
        let node = NodeProto {
            input: vec!["image"],
            output: vec!["y"],
            op_type: "AveragePool",
            name: "averagepool3d",
            attribute: vec![ints_attribute("kernel_shape", vec![2, 1, 1])],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "averagepool3d_graph",
            initializer: vec![image],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower AveragePool3d");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate AveragePool3d");
        let (data, shape) = evaluated.get(output).expect("y present");

        assert_eq!(shape, &[1, 1, 2, 1, 1]);
        assert_eq!(
            data,
            &[2.0, 4.0],
            "mean of each 2-deep window over [1,3,5]: (1+3)/2=2, (3+5)/2=4"
        );
    }

    fn constant_tensor_node(
        output: &'static str,
        name: &'static str,
        dims: Vec<i64>,
        data: Vec<f32>,
    ) -> NodeProto<'static> {
        let tensor = TensorProto {
            dims,
            data_type: 1,
            float_data: data,
            name: "value",
            ..TensorProto::default()
        };
        NodeProto {
            input: Vec::new(),
            output: alloc::vec![output],
            op_type: "Constant",
            name,
            attribute: alloc::vec![AttributeProto {
                name: "value",
                t: Some(tensor),
                ..AttributeProto::default()
            }],
            ..NodeProto::default()
        }
    }

    /// `Cast(to=Float32)`: this pass's own f32-storage convention (every
    /// buffer is f32 regardless of logical dtype) makes it a pure identity
    /// on the values -- `[1.0, 2.0, 3.0]` in, `[1.0, 2.0, 3.0]` out.
    #[test]
    fn cast_to_float32_is_identity_on_the_values() {
        let x = f32_initializer("x", &[3], &[1.0, 2.0, 3.0]);
        let node = NodeProto {
            input: alloc::vec!["x"],
            output: alloc::vec!["y"],
            op_type: "Cast",
            name: "cast",
            attribute: alloc::vec![int_attribute("to", 1)],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: alloc::vec![node],
            name: "cast_graph",
            initializer: alloc::vec![x],
            output: alloc::vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Cast");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate Cast");
        let (data, shape) = evaluated.get(output).expect("y present");
        assert_eq!(shape, &[3]);
        assert_eq!(data, &[1.0, 2.0, 3.0]);
    }

    /// `Cast` on an `Unsqueeze`d (virtual-axis) operand -- the extended
    /// attention-mask shape [`lower_cast`]'s own doc names: `[2]` unsqueezed
    /// twice to `[1, 1, 2]`, then cast. Regression for the miscompile that
    /// doc closes (`identity_pattern` against the full logical rank reading
    /// past the real rank-1 node).
    #[test]
    fn cast_on_a_double_unsqueezed_operand_preserves_the_virtual_axes() {
        let x = f32_initializer("x", &[2], &[5.0, 6.0]);
        let unsqueeze0 = NodeProto {
            input: alloc::vec!["x"],
            output: alloc::vec!["u0"],
            op_type: "Unsqueeze",
            name: "unsqueeze0",
            attribute: alloc::vec![ints_attribute("axes", alloc::vec![0])],
            ..NodeProto::default()
        };
        let unsqueeze1 = NodeProto {
            input: alloc::vec!["u0"],
            output: alloc::vec!["u1"],
            op_type: "Unsqueeze",
            name: "unsqueeze1",
            attribute: alloc::vec![ints_attribute("axes", alloc::vec![0])],
            ..NodeProto::default()
        };
        let cast = NodeProto {
            input: alloc::vec!["u1"],
            output: alloc::vec!["y"],
            op_type: "Cast",
            name: "cast",
            attribute: alloc::vec![int_attribute("to", 1)],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: alloc::vec![unsqueeze0, unsqueeze1, cast],
            name: "cast_view_graph",
            initializer: alloc::vec![x],
            output: alloc::vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Cast over a double-unsqueezed operand");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate Cast over a view");
        let (data, shape) = evaluated.get(output).expect("y present");
        // `shape::infer` reports the REAL (rank-1) physical shape here --
        // the two virtual axes only exist in this pass's own `Value`
        // bookkeeping (`Value::view`'s own doc), invisible outside a
        // consumer that composes through it (e.g. a broadcast `Add`, the
        // shape [`physical_read`] covers).
        // The regression this test is for is the VALUES, not the reported
        // shape: `identity_pattern` against the full logical rank used to
        // read past this node's real rank entirely.
        assert_eq!(shape, &[2]);
        assert_eq!(data, &[5.0, 6.0]);
    }

    /// `Shape` on a `[2, 3]` input: the fully lower-time-known extents
    /// `[2, 3]`, folded (never a live `Op`) into a `Gather` that picks out
    /// axis 1 alone -- exactly the `Shape -> Gather` prefix
    /// [`lower_shape`]'s own doc names for a BERT `sequence_length` read.
    #[test]
    fn shape_folds_into_a_gather_picking_one_axis() {
        let x = f32_initializer("x", &[2, 3], &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let shape_node = NodeProto {
            input: alloc::vec!["x"],
            output: alloc::vec!["shape"],
            op_type: "Shape",
            name: "shape",
            ..NodeProto::default()
        };
        let index = constant_tensor_node("index", "index_const", alloc::vec![], alloc::vec![1.0]);
        let gather = NodeProto {
            input: alloc::vec!["shape", "index"],
            output: alloc::vec!["y"],
            op_type: "Gather",
            name: "gather",
            attribute: alloc::vec![int_attribute("axis", 0)],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: alloc::vec![shape_node, index, gather],
            name: "shape_gather_graph",
            initializer: alloc::vec![x],
            output: alloc::vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        // `Shape` and the constant-index `Gather` themselves fold entirely
        // at lower time, appending no `Op` of their own (this module's own
        // doc); the graph OUTPUT being one of those folds is the one case
        // that still needs a live leaf -- `lower_graph_pinned`'s own
        // graph-output fallback materializes it.
        let lowered = lower_graph(&graph).expect("lower Shape -> Gather");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate Shape -> Gather");
        let (data, _) = evaluated.get(output).expect("y present");
        assert_eq!(data, &[3.0], "axis 1 of [2, 3] is 3");
    }

    /// `Pow(x, 2)`: repeated multiply -- `[2, 3, 4] -> [4, 9, 16]`.
    #[test]
    fn pow_with_integer_exponent_is_repeated_multiply() {
        let x = f32_initializer("x", &[3], &[2.0, 3.0, 4.0]);
        let exponent = constant_tensor_node(
            "exponent",
            "exponent_const",
            alloc::vec![],
            alloc::vec![2.0],
        );
        let node = NodeProto {
            input: alloc::vec!["x", "exponent"],
            output: alloc::vec!["y"],
            op_type: "Pow",
            name: "pow",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: alloc::vec![exponent, node],
            name: "pow_graph",
            initializer: alloc::vec![x],
            output: alloc::vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Pow(x, 2)");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate Pow(x, 2)");
        let (data, _) = evaluated.get(output).expect("y present");
        assert_eq!(data, &[4.0, 9.0, 16.0]);
    }

    /// `Pow(x, 0.5)`: [`ScalarOp::SquareRoot`] directly -- `[4, 9, 16] ->
    /// [2, 3, 4]`.
    #[test]
    fn pow_with_one_half_exponent_is_square_root() {
        let x = f32_initializer("x", &[3], &[4.0, 9.0, 16.0]);
        let exponent = constant_tensor_node(
            "exponent",
            "exponent_const",
            alloc::vec![],
            alloc::vec![0.5],
        );
        let node = NodeProto {
            input: alloc::vec!["x", "exponent"],
            output: alloc::vec!["y"],
            op_type: "Pow",
            name: "pow",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: alloc::vec![exponent, node],
            name: "pow_sqrt_graph",
            initializer: alloc::vec![x],
            output: alloc::vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Pow(x, 0.5)");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate Pow(x, 0.5)");
        let (data, _) = evaluated.get(output).expect("y present");
        for (actual, expected) in data.iter().zip([2.0f32, 3.0, 4.0]) {
            assert!(
                (actual - expected).abs() < 1e-5,
                "got {actual}, expected {expected}"
            );
        }
    }

    /// `Pow(x, 3)` via the general `exp(c * ln x)` path is reached only for
    /// non-half, non-small-integer exponents -- `Pow(x, -1)` (never an
    /// integer `Multiply` chain since it is negative) checked against the
    /// closed form `1/x`.
    #[test]
    fn pow_with_negative_exponent_uses_the_log_domain_path() {
        let x = f32_initializer("x", &[2], &[2.0, 4.0]);
        let exponent = constant_tensor_node(
            "exponent",
            "exponent_const",
            alloc::vec![],
            alloc::vec![-1.0],
        );
        let node = NodeProto {
            input: alloc::vec!["x", "exponent"],
            output: alloc::vec!["y"],
            op_type: "Pow",
            name: "pow",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: alloc::vec![exponent, node],
            name: "pow_neg_graph",
            initializer: alloc::vec![x],
            output: alloc::vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Pow(x, -1)");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate Pow(x, -1)");
        let (data, _) = evaluated.get(output).expect("y present");
        for (actual, expected) in data.iter().zip([0.5f32, 0.25]) {
            assert!(
                (actual - expected).abs() < 1e-4,
                "got {actual}, expected {expected}"
            );
        }
    }

    /// `ReduceMean(axes=[-1], keepdims=1)`: BERT `LayerNorm`'s own shape --
    /// `[[1, 2, 3], [4, 5, 6]]` (`[2, 3]`) reduces to `[[2], [5]]` (`[2,
    /// 1]`), broadcasting back against the original rows via
    /// [`Value::view`] in a following `Sub`.
    #[test]
    fn reduce_mean_keepdims_broadcasts_back_against_the_input() {
        let x = f32_initializer("x", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let mean = NodeProto {
            input: alloc::vec!["x"],
            output: alloc::vec!["mean"],
            op_type: "ReduceMean",
            name: "reduce_mean",
            attribute: alloc::vec![ints_attribute("axes", alloc::vec![-1])],
            ..NodeProto::default()
        };
        let centered = NodeProto {
            input: alloc::vec!["x", "mean"],
            output: alloc::vec!["y"],
            op_type: "Sub",
            name: "sub",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: alloc::vec![mean, centered],
            name: "reduce_mean_graph",
            initializer: alloc::vec![x],
            output: alloc::vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower ReduceMean(keepdims=1) -> Sub");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate ReduceMean -> Sub");
        let (data, shape) = evaluated.get(output).expect("y present");
        assert_eq!(shape, &[2, 3]);
        assert_eq!(
            data,
            &[-1.0, 0.0, 1.0, -1.0, 0.0, 1.0],
            "row means are 2 and 5; each row centers around its own mean"
        );
    }

    /// `ReduceMean(axes=[-1], keepdims=0)`: the plain (non-keepdims) shape
    /// `ReduceSum` and the other plain reductions cover --
    /// `[[1, 2, 3], [4, 5, 6]]` reduces to `[2, 5]`.
    #[test]
    fn reduce_mean_without_keepdims_drops_the_reduced_axis() {
        let x = f32_initializer("x", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let node = NodeProto {
            input: alloc::vec!["x"],
            output: alloc::vec!["y"],
            op_type: "ReduceMean",
            name: "reduce_mean",
            attribute: alloc::vec![
                ints_attribute("axes", alloc::vec![-1]),
                int_attribute("keepdims", 0)
            ],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: alloc::vec![node],
            name: "reduce_mean_no_keepdims_graph",
            initializer: alloc::vec![x],
            output: alloc::vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower ReduceMean(keepdims=0)");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate ReduceMean(keepdims=0)");
        let (data, shape) = evaluated.get(output).expect("y present");
        assert_eq!(shape, &[2]);
        assert_eq!(data, &[2.0, 5.0]);
    }

    /// `Slice(data, starts=[1], ends=[3], axes=[0])` on `[10, 20, 30, 40]`:
    /// the static-index case [`slice_axis_range`] already builds for every
    /// grouped convolution's channel split, reused here for the ONNX op
    /// directly -- picks out `[20, 30]`.
    #[test]
    fn slice_picks_a_static_range_of_one_axis() {
        let x = f32_initializer("x", &[4], &[10.0, 20.0, 30.0, 40.0]);
        let starts =
            constant_tensor_node("starts", "starts_const", alloc::vec![1], alloc::vec![1.0]);
        let ends = constant_tensor_node("ends", "ends_const", alloc::vec![1], alloc::vec![3.0]);
        let axes = constant_tensor_node("axes", "axes_const", alloc::vec![1], alloc::vec![0.0]);
        let node = NodeProto {
            input: alloc::vec!["x", "starts", "ends", "axes"],
            output: alloc::vec!["y"],
            op_type: "Slice",
            name: "slice",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: alloc::vec![starts, ends, axes, node],
            name: "slice_graph",
            initializer: alloc::vec![x],
            output: alloc::vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Slice");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate Slice");
        let (data, shape) = evaluated.get(output).expect("y present");
        assert_eq!(shape, &[2]);
        assert_eq!(data, &[20.0, 30.0]);
    }

    /// `Slice` over a per-element `Constant` node's own payload (never a
    /// live `Op`, see [`lower_constant`]'s doc) -- the exact
    /// `arange`-folded-into-`Constant` `position_ids` buffer shape a BERT
    /// export takes, sliced `[0:2]` out of a declared `[1, 4]` table, then
    /// read back directly (not through a further `Gather`) to check the
    /// materialized values.
    #[test]
    fn slice_over_a_constant_node_payload_materializes_a_live_leaf() {
        let table = constant_tensor_node(
            "table",
            "table_const",
            alloc::vec![1, 4],
            alloc::vec![10.0, 11.0, 12.0, 13.0],
        );
        let starts =
            constant_tensor_node("starts", "starts_const", alloc::vec![1], alloc::vec![0.0]);
        let ends = constant_tensor_node("ends", "ends_const", alloc::vec![1], alloc::vec![2.0]);
        let axes = constant_tensor_node("axes", "axes_const", alloc::vec![1], alloc::vec![1.0]);
        let node = NodeProto {
            input: alloc::vec!["table", "starts", "ends", "axes"],
            output: alloc::vec!["y"],
            op_type: "Slice",
            name: "slice",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: alloc::vec![table, starts, ends, axes, node],
            name: "slice_constant_graph",
            output: alloc::vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Slice over a Constant node payload");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate Slice over a Constant node payload");
        let (data, shape) = evaluated.get(output).expect("y present");
        assert_eq!(shape, &[1, 2]);
        assert_eq!(data, &[10.0, 11.0]);
    }

    /// `Dropout` at inference (`training_mode` absent): identity.
    #[test]
    fn dropout_without_training_mode_is_identity() {
        let x = f32_initializer("x", &[3], &[1.0, 2.0, 3.0]);
        let node = NodeProto {
            input: alloc::vec!["x"],
            output: alloc::vec!["y"],
            op_type: "Dropout",
            name: "dropout",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: alloc::vec![node],
            name: "dropout_graph",
            initializer: alloc::vec![x],
            output: alloc::vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Dropout");
        let named: Vec<(&str, &[f32])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate Dropout");
        let (data, _) = evaluated.get(output).expect("y present");
        assert_eq!(data, &[1.0, 2.0, 3.0]);
    }

    fn training_dropout_graph(ratio: NodeProto<'static>) -> GraphProto<'static> {
        let training_mode = constant_tensor_node(
            "training_mode",
            "training_mode_const",
            alloc::vec![],
            alloc::vec![1.0],
        );
        let node = NodeProto {
            input: alloc::vec!["x", "ratio", "training_mode"],
            output: alloc::vec!["y", "z"],
            op_type: "Dropout",
            name: "dropout",
            ..NodeProto::default()
        };
        GraphProto {
            node: alloc::vec![training_mode, ratio, node],
            name: "dropout_training_ratio_graph",
            input: alloc::vec![input_value_info("x", &[3, 2])],
            output: alloc::vec![typed_output("y", 1), typed_output("z", 9)],
            ..GraphProto::default()
        }
    }

    /// test_training_dropout_zero_ratio_mask: training with a zero ratio is
    /// deterministic, output = data and mask all true.
    #[test]
    fn dropout_with_a_zero_ratio_in_training_is_the_identity() {
        let feed = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let ratio = constant_tensor_node("ratio", "ratio_const", alloc::vec![], alloc::vec![0.0]);
        let lowered =
            lower_graph(&training_dropout_graph(ratio)).expect("a zero ratio in training lowers");
        let named = [("x", feed.as_slice())];
        let nodes = [lowered.graph_outputs[0].1, lowered.graph_outputs[1].1];
        let evaluated = evaluate_named(&lowered.program, &[], &named, &nodes)
            .expect("evaluate training Dropout");

        let (data, _) = evaluated.get(nodes[0]).expect("y present");
        let mask = evaluated
            .get_typed(nodes[1])
            .and_then(|(typed, _)| typed.to_words());
        assert_eq!(data, &feed);
        assert_eq!(mask, Some(alloc::vec![1.0; 6]));
        assert_ne!(data, &[1.0, 2.0, 3.0, 4.0, 5.0, 7.0]);
    }

    /// A nonzero ratio in training with no `seed` attribute is an unseeded draw, which no
    /// lowering reproduces, so it is the named refusal.
    #[test]
    fn dropout_with_a_nonzero_ratio_and_no_seed_is_refused_naming_the_seed() {
        let ratio = constant_tensor_node("ratio", "ratio_const", alloc::vec![], alloc::vec![0.75]);
        let error = lower_graph(&training_dropout_graph(ratio))
            .expect_err("a nonzero ratio in training with no seed is unsupported");
        assert!(
            matches!(&error, LowerError::UnsupportedShape { reason, .. } if reason.contains("seed")),
            "expected UnsupportedShape naming the seed, got {error:?}"
        );
    }

    /// test_training_dropout_mask: seed 0, ratio 0.75, shape [3, 4, 5]. The expected mask is the
    /// node test's own `output_1.pb`; the output is `x * mask * 4`.
    #[test]
    fn a_seeded_training_dropout_draws_the_node_tests_mask() {
        const MASK: [ConstantLiteral; 60] = [
            0., 0., 0., 0., 0., 0., 0., 1., 1., 0., 1., 0., 0., 1., 0., 0., 0., 1., 1., 1., 1., 1.,
            0., 1., 0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0.,
            0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0.,
        ];
        let feed: Vec<ConstantLiteral> = (1..=60).map(|step| step as ConstantLiteral).collect();
        let ratio = constant_tensor_node("ratio", "ratio_const", alloc::vec![], alloc::vec![0.75]);
        let training = constant_tensor_node(
            "training_mode",
            "mode_const",
            alloc::vec![],
            alloc::vec![1.0],
        );
        let node = NodeProto {
            input: alloc::vec!["x", "ratio", "training_mode"],
            output: alloc::vec!["y", "z"],
            op_type: "Dropout",
            name: "dropout",
            attribute: alloc::vec![int_attribute("seed", 0)],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: alloc::vec![training, ratio, node],
            name: "seeded_dropout_graph",
            input: alloc::vec![input_value_info("x", &[3, 4, 5])],
            output: alloc::vec![typed_output("y", 1), typed_output("z", 9)],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("a seeded training Dropout lowers");
        let named: Vec<(&str, &[ConstantLiteral])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .chain([("x", feed.as_slice())])
            .collect();
        let nodes = [lowered.graph_outputs[0].1, lowered.graph_outputs[1].1];
        let evaluated = evaluate_named(&lowered.program, &[], &named, &nodes)
            .expect("evaluate the seeded training Dropout");

        let (data, _) = evaluated.get(nodes[0]).expect("y present");
        let mask = evaluated
            .get_typed(nodes[1])
            .and_then(|(typed, _)| typed.to_words());
        let expected: Vec<ConstantLiteral> = feed
            .iter()
            .zip(MASK)
            .map(|(value, keep)| value * keep * 4.0)
            .collect();
        assert_eq!(data, &expected);
        assert_eq!(mask, Some(MASK.to_vec()));
        let mut altered = MASK.to_vec();
        altered[7] = 0.0;
        assert_ne!(
            mask,
            Some(altered),
            "an altered expected mask must not match"
        );
    }

    fn seeded_node(op_type: &'static str, seed: Option<ConstantLiteral>) -> NodeProto<'static> {
        let seed = seed.map(|seed| AttributeProto {
            name: "seed",
            f: seed,
            ..AttributeProto::default()
        });
        NodeProto {
            input: alloc::vec!["x"],
            output: alloc::vec!["y"],
            op_type,
            name: "seeded",
            attribute: seed.into_iter().collect(),
            ..NodeProto::default()
        }
    }

    fn seeded_graph(node: NodeProto<'static>, count: i64) -> GraphProto<'static> {
        GraphProto {
            node: alloc::vec![node],
            name: "seeded_graph",
            input: alloc::vec![input_value_info("x", &[count])],
            output: alloc::vec![typed_output("y", 1)],
            ..GraphProto::default()
        }
    }

    fn evaluate_seeded(
        graph: &GraphProto<'static>,
        feed: &[ConstantLiteral],
    ) -> Vec<ConstantLiteral> {
        let lowered = lower_graph(graph).expect("a seeded draw lowers");
        let named: Vec<(&str, &[ConstantLiteral])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .chain([("x", feed)])
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate the seeded draw");
        evaluated.get(output).expect("y present").0.to_vec()
    }

    /// test_bernoulli_seed_expanded's `RandomUniformLike` arm: seed 0 gives numpy's
    /// `RandomState(0).rand` rounded once to binary32, the node test's own `input_0` values.
    #[test]
    fn a_seeded_random_uniform_like_rounds_the_numpy_samples_once() {
        let graph = seeded_graph(seeded_node("RandomUniformLike", Some(0.0)), 3);
        let drawn = evaluate_seeded(&graph, &[0.0; 3]);
        let expected = [0x3f0c_7f0b_u32, 0x3f37_16a6, 0x3f1a_4eb3].map(ConstantLiteral::from_bits);
        assert_eq!(drawn, expected);
        assert_ne!(drawn, [expected[0], expected[1], expected[1]]);
    }

    fn bernoulli_graph(
        probabilities: &[ConstantLiteral],
        seed: Option<ConstantLiteral>,
    ) -> GraphProto<'static> {
        let probability = TensorProto {
            dims: alloc::vec![probabilities.len() as i64],
            data_type: 1,
            float_data: probabilities.to_vec(),
            name: "x",
            ..TensorProto::default()
        };
        GraphProto {
            node: alloc::vec![seeded_node("Bernoulli", seed)],
            name: "bernoulli_graph",
            initializer: alloc::vec![probability],
            output: alloc::vec![typed_output("y", 1)],
            ..GraphProto::default()
        }
    }

    /// test_bernoulli_seed's `input_0.pb` as x with seed 0 draws from `RandomState(0)` at draw 0,
    /// where every x is its own draw rounded to binary32. The node test's `output_0.pb` is not
    /// this: it came from numpy's global stream after x's ten draws, which the generator test in
    /// `seeded.rs` reproduces exactly.
    #[test]
    fn a_seeded_bernoulli_draws_from_the_start_of_the_seeded_stream() {
        let feed = [
            0x3f0c_7f0b_u32,
            0x3f37_16a6,
            0x3f1a_4eb3,
            0x3f0b_7d77,
            0x3ed8_e948,
            0x3f25_5951,
            0x3ee0_0b6e,
            0x3f64_4b3c,
            0x3f76_b29a,
            0x3ec4_5272,
        ]
        .map(ConstantLiteral::from_bits);
        let expected = [1., 0., 0., 1., 0., 0., 0., 0., 0., 0.];
        let drawn = evaluate_seeded(&bernoulli_graph(&feed, Some(0.0)), &[]);
        assert_eq!(drawn, expected);
        let mut altered = expected;
        altered[0] = 0.0;
        assert_ne!(drawn, altered, "an altered expected sample must not match");
    }

    /// p = 0 gives 0 and, as in numpy's legacy inversion, consumes one draw, so the next element
    /// reads draw 1 (0.7152, above 0.6) and drops.
    #[test]
    fn a_zero_probability_gives_zero_and_consumes_a_draw() {
        let drawn = evaluate_seeded(&bernoulli_graph(&[0.0, 0.6], Some(0.0)), &[]);
        assert_eq!(drawn, [0., 0.]);
        assert_ne!(drawn, [0., 1.], "an altered expected sample must not match");
    }

    /// p = 1 gives 1 and consumes one draw, so the next element reads draw 1 and drops.
    #[test]
    fn a_probability_of_one_gives_one_and_consumes_a_draw() {
        let drawn = evaluate_seeded(&bernoulli_graph(&[1.0, 0.6], Some(0.0)), &[]);
        assert_eq!(drawn, [1., 0.]);
        assert_ne!(drawn, [1., 1.], "an altered expected sample must not match");
    }

    /// numpy's binomial raises ValueError for p < 0, p > 1 and NaN, so each is refused by name.
    #[test]
    fn a_probability_outside_zero_to_one_is_refused_quoting_numpy() {
        for probability in [-0.1, 1.5, ConstantLiteral::NAN] {
            let error = lower_graph(&bernoulli_graph(&[0.5, probability], Some(0.0)))
                .expect_err("an out-of-range probability is unsupported");
            assert!(
                matches!(&error, LowerError::UnsupportedShape { reason, .. } if reason.contains("ValueError")),
                "{probability}: expected UnsupportedShape quoting ValueError, got {error:?}"
            );
        }
    }

    /// An unseeded Bernoulli is refused naming the seed.
    #[test]
    fn an_unseeded_bernoulli_is_refused_naming_the_seed() {
        let error = lower_graph(&bernoulli_graph(&[0.5], None)).expect_err("unseeded");
        assert!(
            matches!(&error, LowerError::UnsupportedShape { reason, .. } if reason.contains("seed")),
            "expected UnsupportedShape naming the seed, got {error:?}"
        );
    }

    /// A uniform draw with no seed attribute is unseeded, refused naming the seed.
    #[test]
    fn a_uniform_draw_with_no_seed_is_refused_naming_the_seed() {
        let error = lower_graph(&seeded_graph(seeded_node("RandomUniformLike", None), 3))
            .expect_err("an unseeded draw is unsupported");
        assert!(
            matches!(&error, LowerError::UnsupportedShape { reason, .. } if reason.contains("seed")),
            "expected UnsupportedShape naming the seed, got {error:?}"
        );
    }

    /// test_dropout_default_mask: the optional `mask` output of an inference
    /// `Dropout` is bound, bool, `data`'s shape, all true.
    #[test]
    fn dropout_binds_an_all_true_mask_at_inference() {
        let feed = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let node = NodeProto {
            input: alloc::vec!["x"],
            output: alloc::vec!["y", "z"],
            op_type: "Dropout",
            name: "dropout",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: alloc::vec![node],
            name: "dropout_mask_graph",
            input: alloc::vec![input_value_info("x", &[3, 2])],
            output: alloc::vec![typed_output("y", 1), typed_output("z", 9)],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower Dropout with a mask output");
        let named = [("x", feed.as_slice())];
        let mask = lowered.graph_outputs[1].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[mask])
            .expect("evaluate the Dropout mask");
        let (typed, shape) = evaluated.get_typed(mask).expect("z present");
        let values = typed.to_words();

        assert_eq!(shape, &[3, 2]);
        assert_eq!(values, Some(alloc::vec![1.0; 6]));
        assert_ne!(
            values,
            Some(alloc::vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0]),
            "an altered expected value must not match"
        );
        let declared = element_dtype(9).expect("bool is a known element type");
        assert_eq!(lowered.program[mask.0 as usize].dtype(), declared);
    }

    /// `Dropout` with a lower-time-constant, nonzero `training_mode` --
    /// this pass supports inference only, so this is a named
    /// [`LowerError::UnsupportedShape`], never a silently-wrong identity.
    #[test]
    fn dropout_with_training_mode_true_is_a_named_unsupported_shape() {
        let x = f32_initializer("x", &[3], &[1.0, 2.0, 3.0]);
        let training_mode = constant_tensor_node(
            "training_mode",
            "training_mode_const",
            alloc::vec![],
            alloc::vec![1.0],
        );
        let node = NodeProto {
            input: alloc::vec!["x", "", "training_mode"],
            output: alloc::vec!["y"],
            op_type: "Dropout",
            name: "dropout",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: alloc::vec![training_mode, node],
            name: "dropout_training_graph",
            initializer: alloc::vec![x],
            output: alloc::vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let error = lower_graph(&graph).expect_err("Dropout with training_mode=1 is unsupported");
        assert!(
            matches!(error, LowerError::UnsupportedShape { .. }),
            "expected UnsupportedShape, got {error:?}"
        );
    }

    fn typed_output(name: &'static str, elem_type: i32) -> ValueInfoProto<'static> {
        let mut info = input_value_info(name, &[]);
        if let Some(TypeProto {
            value: Some(TypeValue::Tensor(tensor)),
            ..
        }) = info.r#type.as_mut()
        {
            tensor.elem_type = elem_type;
        }
        info
    }

    /// test_reduce_max_bool_inputs: a bool reduce whose keepdims output is
    /// retagged to the declared element type through its view's physical read.
    #[test]
    fn keepdims_graph_output_retags_through_its_view() {
        let feed = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let mut x = input_value_info("x", &[4, 2]);
        if let Some(TypeProto {
            value: Some(TypeValue::Tensor(tensor)),
            ..
        }) = x.r#type.as_mut()
        {
            tensor.elem_type = 9;
        }
        let node = NodeProto {
            input: alloc::vec!["x"],
            output: alloc::vec!["y"],
            op_type: "ReduceMax",
            name: "reduce_max",
            attribute: alloc::vec![ints_attribute("axes", alloc::vec![1])],
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: alloc::vec![node],
            name: "keepdims_retag_graph",
            input: alloc::vec![x],
            output: alloc::vec![typed_output("y", 9)],
            ..GraphProto::default()
        };

        let lowered = lower_graph(&graph).expect("lower keepdims ReduceMax with a retag");
        let named = [("x", feed.as_slice())];
        let output = lowered.graph_outputs[0].1;
        let evaluated = evaluate_named(&lowered.program, &[], &named, &[output])
            .expect("evaluate a retagged keepdims graph output");
        let (values, _) = evaluated.get_typed(output).expect("y present");

        assert_eq!(
            values,
            &TypedBuffer::Bool(alloc::vec![true, true, true, false])
        );
        assert_ne!(
            values,
            &TypedBuffer::Bool(alloc::vec![true, true, false, false]),
            "an altered expected value must not match"
        );
    }

    /// [`lower_graph_pinned_cached`]'s own contract: a graph with a
    /// symbolic (`Param`) leading dimension, pinned via `pins`, lowered
    /// through the cache twice at the SAME `cache_key` — the second call
    /// must report `hit=true` and must not grow the cache, and the cached
    /// [`Lowered`] must be bit-identical (program AND initializers) to
    /// calling [`lower_graph_pinned`] directly with the same `pins`, since
    /// caching only ever reuses an earlier call's own output, never
    /// recomputes it differently.
    #[test]
    fn lower_graph_pinned_cached_hits_on_repeat_and_matches_uncached() {
        let mut activation = input_value_info("activation", &[2]);
        if let Some(TypeProto {
            value: Some(TypeValue::Tensor(tensor)),
            ..
        }) = activation.r#type.as_mut()
        {
            tensor.shape = Some(TensorShapeProto {
                dim: vec![
                    Dimension {
                        value: Some(DimensionValue::Param("m")),
                        denotation: "",
                    },
                    Dimension {
                        value: Some(DimensionValue::Value(4)),
                        denotation: "",
                    },
                ],
            });
        }
        let weight = f32_initializer(
            "weight",
            &[4, 3],
            &[
                0.5, -1.0, 2.0, 0.25, 1.5, -0.5, 3.0, 0.0, -2.0, 1.0, 0.75, -1.25,
            ],
        );
        let node = NodeProto {
            input: vec!["activation", "weight"],
            output: vec!["y"],
            op_type: "MatMul",
            name: "matmul",
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "pinned_cache_graph",
            initializer: vec![weight],
            input: vec![activation],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };

        let mut pins: BTreeMap<&str, u64> = BTreeMap::new();
        pins.insert("m", 5);

        let mut cache: BTreeMap<u64, Lowered> = BTreeMap::new();
        let (first, first_hit) = lower_graph_pinned_cached(&mut cache, &graph, &pins, 5)
            .expect("first lowering populates the cache");
        assert!(
            !first_hit,
            "cache must be empty on the first call for a fresh shape"
        );
        let first_program_len = first.program.len();
        let first_initializers = first.initializers.clone();

        let (second, second_hit) = lower_graph_pinned_cached(&mut cache, &graph, &pins, 5)
            .expect("second lowering reuses the cache");
        assert!(
            second_hit,
            "repeat call at the same cache_key must report a cache hit"
        );
        assert_eq!(
            second.program.len(),
            first_program_len,
            "cached program must be the SAME lowering, not a fresh one"
        );
        assert_eq!(
            second.initializers, first_initializers,
            "cached initializers must be bit-identical to the first lowering"
        );
        let second_program_len = second.program.len();
        let second_initializers = second.initializers.clone();
        assert_eq!(
            cache.len(),
            1,
            "a second call at the SAME shape must not grow the cache"
        );

        let uncached = lower_graph_pinned(&graph, &pins)
            .expect("uncached lowering for the bit-identity oracle");
        assert_eq!(
            second_initializers, uncached.initializers,
            "cached lowering must be bit-identical to an independently, freshly lowered call at the same pins"
        );
        assert_eq!(
            second_program_len,
            uncached.program.len(),
            "cached program length must match a fresh lowering's own program length"
        );

        let mut other_pins: BTreeMap<&str, u64> = BTreeMap::new();
        other_pins.insert("m", 7);
        let (_third, third_hit) = lower_graph_pinned_cached(&mut cache, &graph, &other_pins, 7)
            .expect("a genuinely different shape misses the cache");
        assert!(
            !third_hit,
            "a different cache_key must miss even though the graph and other pins are unchanged"
        );
        assert_eq!(
            cache.len(),
            2,
            "a genuinely new shape grows the cache by exactly one entry"
        );
    }

    #[test]
    fn dtype_of_a_missing_node_is_none() {
        let program: Vec<Op> = Vec::new();

        assert_eq!(dtype_of(&program, NodeId(7)), None);
    }

    #[test]
    fn missing_operand_node_error_names_the_node_and_the_op() {
        let program: Vec<Op> = Vec::new();
        let node = NodeProto {
            op_type: "Expand",
            name: "expand_missing",
            ..NodeProto::default()
        };

        let error = dtype_or_error(&program, NodeId(7), &node).expect_err("node 7 is absent");

        let message = error.to_string();
        assert!(message.contains("expand_missing"), "{message}");
        assert!(message.contains("operand node 7"), "{message}");
    }

    #[test]
    fn constant_dtypes_record_the_wire_type_of_each_constant_form() {
        let tensor = |data_type| TensorProto {
            data_type,
            ..TensorProto::default()
        };
        let valued = |name, data_type| AttributeProto {
            name,
            t: Some(tensor(data_type)),
            ..AttributeProto::default()
        };
        let plain = |name| AttributeProto {
            name,
            ..AttributeProto::default()
        };
        assert_eq!(constant_data_type(&valued("value", 7)), 7);
        assert_eq!(constant_data_type(&valued("value", 1)), 1);
        assert_eq!(constant_data_type(&plain("value_ints")), 7);
        assert_eq!(constant_data_type(&plain("value_float")), 1);
        let sparse = AttributeProto {
            name: "sparse_value",
            sparse_tensor: Some(crate::messages::SparseTensorProto {
                values: Some(tensor(6)),
                ..Default::default()
            }),
            ..AttributeProto::default()
        };
        assert_eq!(constant_data_type(&sparse), 6);
    }

    const NOT_A_NUMBER: ConstantLiteral = ConstantLiteral::NAN;

    type NamedInput<'a> = (&'static str, &'a [i64], &'a [ConstantLiteral]);

    fn evaluate_numeric_node(
        op_type: &'static str,
        inputs: &[NamedInput<'_>],
    ) -> Vec<ConstantLiteral> {
        evaluate_attributed_node(op_type, inputs, Vec::new())
    }

    fn evaluate_attributed_node(
        op_type: &'static str,
        inputs: &[NamedInput<'_>],
        attribute: Vec<AttributeProto<'static>>,
    ) -> Vec<ConstantLiteral> {
        let node = NodeProto {
            input: inputs.iter().map(|(name, _, _)| *name).collect(),
            output: vec!["y"],
            op_type,
            name: "under_test",
            attribute,
            ..NodeProto::default()
        };
        let graph = GraphProto {
            node: vec![node],
            name: "nan_graph",
            initializer: inputs
                .iter()
                .map(|(name, dims, data)| TensorProto {
                    dims: dims.to_vec(),
                    data_type: 1,
                    float_data: data.to_vec(),
                    name,
                    ..TensorProto::default()
                })
                .collect(),
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };
        let lowered = lower_graph(&graph).expect("lower node");
        let named: Vec<(&str, &[ConstantLiteral])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate node");
        let (stored, _) = evaluated.get_typed(output).expect("y present");
        stored.to_words().expect("y reads as words")
    }

    fn nan_pattern(values: &[ConstantLiteral]) -> Vec<bool> {
        values.iter().map(|value| value.is_nan()).collect()
    }

    #[test]
    fn max_returns_nan_where_the_first_operand_is_nan() {
        let lhs = [NOT_A_NUMBER, 2.0, 5.0];
        let rhs = [1.0, 3.0, -1.0];
        let out = evaluate_numeric_node("Max", &[("a", &[3], &lhs), ("b", &[3], &rhs)]);
        assert_eq!(nan_pattern(&out), [true, false, false]);
        assert_eq!(&out[1..], &[3.0, 5.0]);
        assert_ne!(nan_pattern(&out), [false, false, false], "control");
    }

    #[test]
    fn max_returns_nan_where_the_second_operand_is_nan() {
        let lhs = [1.0, 2.0, 5.0];
        let rhs = [1.0, NOT_A_NUMBER, -1.0];
        let out = evaluate_numeric_node("Max", &[("a", &[3], &lhs), ("b", &[3], &rhs)]);
        assert_eq!(nan_pattern(&out), [false, true, false]);
        assert_eq!(&out[2..], &[5.0]);
        assert_ne!(out[0], 2.0, "control");
    }

    #[test]
    fn min_returns_nan_where_either_or_both_operands_are_nan() {
        let lhs = [NOT_A_NUMBER, 2.0, NOT_A_NUMBER, 4.0];
        let rhs = [1.0, NOT_A_NUMBER, NOT_A_NUMBER, 3.0];
        let out = evaluate_numeric_node("Min", &[("a", &[4], &lhs), ("b", &[4], &rhs)]);
        assert_eq!(nan_pattern(&out), [true, true, true, false]);
        assert_eq!(out[3], 3.0);
        assert_ne!(out[3], 4.0, "control");
    }

    #[test]
    fn max_of_three_operands_keeps_a_nan_from_any_position() {
        let first = [1.0, 2.0];
        let second = [0.0, NOT_A_NUMBER];
        let third = [7.0, 1.0];
        let inputs = [
            ("a", &[2][..], &first[..]),
            ("b", &[2][..], &second[..]),
            ("c", &[2][..], &third[..]),
        ];
        let out = evaluate_numeric_node("Max", &inputs);
        assert_eq!(out[0], 7.0);
        assert!(out[1].is_nan());
        assert_ne!(out[0], 1.0, "control");
    }

    #[test]
    fn max_without_nan_matches_the_plain_maximum_with_broadcast() {
        let matrix = [1.0, 9.0, 3.0, 4.0, 5.0, 6.0];
        let row = [2.0, 2.0, 2.0];
        let out = evaluate_numeric_node("Max", &[("a", &[2, 3], &matrix), ("b", &[3], &row)]);
        assert_eq!(out, [2.0, 9.0, 3.0, 4.0, 5.0, 6.0]);
        assert_ne!(out, [1.0, 9.0, 3.0, 4.0, 5.0, 6.0], "control");
    }

    #[test]
    fn clip_keeps_a_nan_input_nan_and_still_clamps_the_rest() {
        let data = [NOT_A_NUMBER, -3.0, 0.5, 9.0];
        let inputs = [
            ("x", &[4][..], &data[..]),
            ("lo", &[][..], &[0.0][..]),
            ("hi", &[][..], &[1.0][..]),
        ];
        let out = evaluate_numeric_node("Clip", &inputs);
        assert_eq!(nan_pattern(&out), [true, false, false, false]);
        assert_eq!(&out[1..], &[0.0, 0.5, 1.0]);
        assert_ne!(&out[1..], &[0.0, 0.5, 9.0], "control");
    }

    fn cast_attributes(to: i64, saturate: Option<i64>) -> Vec<AttributeProto<'static>> {
        let target = AttributeProto {
            name: "to",
            i: to,
            ..AttributeProto::default()
        };
        let policy = saturate.map(|value| AttributeProto {
            name: "saturate",
            i: value,
            ..AttributeProto::default()
        });
        core::iter::once(target).chain(policy).collect()
    }

    fn cast_to_float8(to: i64, saturate: Option<i64>) -> Vec<ConstantLiteral> {
        let data = [1000.0, -ConstantLiteral::INFINITY, NOT_A_NUMBER, 1.5];
        let inputs = [("x", &[4][..], &data[..])];
        evaluate_attributed_node("Cast", &inputs, cast_attributes(to, saturate))
    }

    const NODE_TEST_INPUT: [ConstantLiteral; 8] = [
        0.0,
        ConstantLiteral::from_bits(0x3dfd_f3b6),
        0.25,
        0.5,
        ConstantLiteral::from_bits(0x3f8c_cccd),
        2.0,
        4.0,
        8.0,
    ];

    const POWER_SPELLING: &str = "float8_e8m0";

    fn decoded(codes: &[u32]) -> Vec<ConstantLiteral> {
        let layout = FloatLayout::from_name(POWER_SPELLING).expect("the spelling names a layout");
        codes
            .iter()
            .map(|code| float_layout_codec::decode(*code, layout))
            .collect()
    }

    fn cast_to_power_layout(
        data: &[ConstantLiteral],
        round_mode: Option<&'static str>,
        saturate: Option<i64>,
    ) -> Vec<ConstantLiteral> {
        let mode = round_mode.map(|text| AttributeProto {
            name: "round_mode",
            s: text.as_bytes(),
            ..AttributeProto::default()
        });
        let attributes = cast_attributes(24, saturate)
            .into_iter()
            .chain(mode)
            .collect();
        let extent = [i64::try_from(data.len()).expect("a short test input")];
        let inputs = [("x", &extent[..], data)];
        evaluate_attributed_node("Cast", &inputs, attributes)
    }

    #[test]
    fn cast_to_float8_e8m0_up_matches_the_float_node_test() {
        let out = cast_to_power_layout(&NODE_TEST_INPUT, Some("up"), Some(1));
        let want = decoded(&[0, 0x7c, 0x7d, 0x7e, 0x80, 0x80, 0x81, 0x82]);
        assert_eq!(out, want);
        let altered = decoded(&[0, 0x7b, 0x7d, 0x7e, 0x7f, 0x80, 0x81, 0x82]);
        assert_ne!(out, altered, "control: the store's nearer power");
    }

    #[test]
    fn cast_to_float8_e8m0_defaults_to_up() {
        let absent = cast_to_power_layout(&NODE_TEST_INPUT, None, None);
        let named = cast_to_power_layout(&NODE_TEST_INPUT, Some("up"), None);
        assert_eq!(absent, named);
        let down = cast_to_power_layout(&NODE_TEST_INPUT, Some("down"), None);
        assert_ne!(absent, down, "control");
    }

    #[test]
    fn cast_to_float8_e8m0_down_keeps_the_exponent() {
        let out = cast_to_power_layout(&NODE_TEST_INPUT, Some("down"), Some(1));
        let want = decoded(&[0, 0x7b, 0x7d, 0x7e, 0x7f, 0x80, 0x81, 0x82]);
        assert_eq!(out, want);
        let altered = decoded(&[0, 0x7c, 0x7d, 0x7e, 0x80, 0x80, 0x81, 0x82]);
        assert_ne!(out, altered, "control: up's powers");
    }

    #[test]
    fn cast_to_float8_e8m0_nearest_rounds_a_mantissa_of_one_half_up() {
        let data = [
            ConstantLiteral::from_bits(0x3dfd_f3b6),
            ConstantLiteral::from_bits(0x3f8c_cccd),
            1.5,
            ConstantLiteral::from_bits(0x3fbf_ffff),
            3.0,
        ];
        let out = cast_to_power_layout(&data, Some("nearest"), Some(1));
        assert_eq!(out, decoded(&[0x7c, 0x7f, 0x80, 0x7f, 0x81]));
        let ties_down = decoded(&[0x7c, 0x7f, 0x7f, 0x7f, 0x80]);
        assert_ne!(out, ties_down, "control: ties down");
    }

    #[test]
    fn cast_to_float8_e8m0_drops_the_sign_and_sends_infinity_and_nan_to_nan() {
        let infinity = ConstantLiteral::INFINITY;
        let data = [-3.0, infinity, -infinity, NOT_A_NUMBER];
        let out = cast_to_power_layout(&data, Some("up"), Some(1));
        assert_eq!(out[0], decoded(&[0x81])[0]);
        assert!(out[1..].iter().all(|value| value.is_nan()));
        assert_ne!(out[0], decoded(&[0x80])[0], "control");
    }

    #[test]
    fn cast_to_float8_e8m0_caps_at_the_codecs_largest_finite_power() {
        let data = [3.0e38, 1.5e38];
        let largest = ConstantLiteral::powi(2.0, 127);
        let saturated = cast_to_power_layout(&data, Some("up"), Some(1));
        assert_eq!(saturated, [largest, largest]);
        assert_eq!(saturated[0], decoded(&[0xfe])[0]);
        let unsaturated = cast_to_power_layout(&data, Some("up"), Some(0));
        assert!(unsaturated[0].is_nan());
        assert_eq!(unsaturated[1], largest, "1.5e38 rounds up onto the cap");
        assert_ne!(saturated[0], decoded(&[0xfd])[0], "control");
    }

    #[test]
    fn cast_round_mode_refuses_a_mode_it_does_not_know() {
        let node = NodeProto::default();
        let refused = extra::PowerRounding::parse(&node, Some(b"sideways".as_slice()));
        let reason = format!("{:?}", refused.expect_err("sideways is not a mode"));
        assert!(reason.contains("sideways"), "{reason}");
        let known = extra::PowerRounding::parse(&node, Some(b"nearest".as_slice()));
        assert_eq!(
            known.expect("nearest is a mode"),
            extra::PowerRounding::Nearest
        );
    }

    #[test]
    fn cast_to_float8_e4m3fn_saturates_overflow_and_negative_infinity() {
        let out = cast_to_float8(17, None);
        let bound = ConstantLiteral::from(448u16);
        assert_eq!(out[0], bound);
        assert_eq!(out[1], -bound);
        assert_eq!(out[3], 1.5);
        assert_ne!(out[0], bound * 2.0, "control");
    }

    #[test]
    fn cast_to_float8_e4m3fn_keeps_nan_nan() {
        let out = cast_to_float8(17, Some(1));
        assert!(out[2].is_nan());
        assert!(!out[3].is_nan(), "control");
    }

    #[test]
    fn cast_to_float8_e5m2_saturates_to_its_own_max_normal() {
        let out = cast_to_float8(19, None);
        let bound = ConstantLiteral::from(57344u16);
        assert_eq!(out[0], 1024.0);
        assert_eq!(out[1], -bound);
        assert!(out[2].is_nan());
        assert_ne!(
            out[0], 1000.0,
            "control: the store rounds 1000 to the layout's neighbour"
        );
        assert_ne!(out[1], bound, "control");
    }

    #[test]
    fn cast_to_float8_without_saturation_overflows_to_nan_without_an_infinity() {
        let out = cast_to_float8(17, Some(0));
        assert!(out[0].is_nan());
        assert!(out[1].is_nan());
        assert_eq!(out[3], 1.5);
        assert!(!out[3].is_nan(), "control");
    }

    #[test]
    fn cast_to_float8_fnuz_without_saturation_overflows_to_nan() {
        let e4m3 = cast_to_float8(18, Some(0));
        let data = [1.0e6, -ConstantLiteral::INFINITY, NOT_A_NUMBER, 1.5];
        let inputs = [("x", &[4][..], &data[..])];
        let e5m2 = evaluate_attributed_node("Cast", &inputs, cast_attributes(20, Some(0)));
        assert!(e4m3[0].is_nan());
        assert!(e5m2[0].is_nan() && e5m2[1].is_nan());
        assert_eq!(e5m2[3], 1.5);
        assert!(!e5m2[3].is_nan(), "control");
    }

    #[test]
    fn cast_to_float8_without_saturation_keeps_a_value_that_rounds_to_max_normal() {
        let data = [464.0, 465.0, -464.0];
        let inputs = [("x", &[3][..], &data[..])];
        let out = evaluate_attributed_node("Cast", &inputs, cast_attributes(17, Some(0)));
        assert_eq!(out[0], ConstantLiteral::from(448u16));
        assert!(out[1].is_nan());
        assert_eq!(out[2], -ConstantLiteral::from(448u16));
        assert_ne!(out[0], 480.0, "control");
    }

    #[test]
    fn no_saturate_node_test_index_six_input_overflows_to_nan() {
        let data = [0.48, 983_040.0, 0.572];
        let inputs = [("x", &[3][..], &data[..])];
        let out = evaluate_attributed_node("Cast", &inputs, cast_attributes(17, Some(0)));
        assert!(out[1].is_nan());
        assert!(!out[0].is_nan(), "control");
    }

    fn cast_integer_row(to: i64, data: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
        let extent = i64::try_from(data.len()).expect("a short row");
        let dims = [extent];
        let inputs = [("x", &dims[..], data)];
        evaluate_attributed_node("Cast", &inputs, cast_attributes(to, None))
    }

    #[test]
    fn cast_float_to_int4_wraps_as_twos_complement() {
        let out = cast_integer_row(22, &[-9.0, -8.0, 0.0, 7.0, 8.0, 15.0]);
        assert_eq!(out, [7.0, -8.0, 0.0, 7.0, -8.0, -1.0]);
        assert_ne!(out[0], -9.0, "control");
    }

    #[test]
    fn cast_float_to_uint4_wraps_modulo_the_range() {
        let out = cast_integer_row(21, &[-1.0, 0.0, 15.0, 16.0]);
        assert_eq!(out, [15.0, 0.0, 15.0, 0.0]);
        assert_ne!(out[0], -1.0, "control");
    }

    #[test]
    fn cast_to_float4_stores_nan_as_the_sign_only_code() {
        let data = [ConstantLiteral::INFINITY, NOT_A_NUMBER, 0.48];
        let inputs = [("x", &[3][..], &data[..])];
        let out = evaluate_attributed_node("Cast", &inputs, cast_attributes(23, None));
        assert_eq!(out[1], 0.0);
        assert!(out[1].is_sign_negative());
        assert_eq!(out[2], 0.5);
        assert!(!out[1].is_sign_positive(), "control");
    }

    #[test]
    fn cast_to_float8_e5m2_without_saturation_still_overflows_to_infinity() {
        let out = cast_to_float8(19, Some(0));
        assert_eq!(out[0], 1024.0);
        assert_eq!(out[1], -ConstantLiteral::INFINITY);
        assert_ne!(out[1], -ConstantLiteral::from(57344u16), "control");
    }

    fn exp_in_double(values: &[ConstantLiteral]) -> Vec<ConstantLiteral> {
        let data = TensorProto {
            dims: alloc::vec![3],
            data_type: 1,
            float_data: values.to_vec(),
            name: "x",
            ..TensorProto::default()
        };
        let step = |op_type: &'static str, input: &'static str, output: &'static str| NodeProto {
            input: alloc::vec![input],
            output: alloc::vec![output],
            op_type,
            name: output,
            ..NodeProto::default()
        };
        let cast = |input: &'static str, output: &'static str, to: i64| NodeProto {
            attribute: alloc::vec![int_attribute("to", to)],
            ..step("Cast", input, output)
        };
        let graph = GraphProto {
            node: alloc::vec![
                cast("x", "wide", 11),
                step("Exp", "wide", "grown"),
                cast("grown", "y", 1)
            ],
            name: "exp_in_double_graph",
            initializer: alloc::vec![data],
            output: alloc::vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };
        let lowered = lower_graph(&graph).expect("lower Cast, Exp, Cast");
        let named: Vec<(&str, &[_])> = lowered
            .initializers
            .iter()
            .map(|(name, data)| (name.as_str(), data.as_slice()))
            .collect();
        let output = lowered.graph_outputs[0].1;
        let evaluated =
            evaluate_named(&lowered.program, &[], &named, &[output]).expect("evaluate Exp");
        let (data, _) = evaluated.get(output).expect("y present");
        data.to_vec()
    }

    #[test]
    fn exp_of_a_double_operand_applies_its_body_not_a_convert() {
        let input = [1.0, 2.0, 5.0];
        let out = exp_in_double(&input);
        for (got, source) in out.iter().zip(input) {
            let expected = source.exp();
            assert!(
                (got - expected).abs() <= expected * 1e-6,
                "{got} vs {expected}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "vs")]
    fn exp_of_a_double_operand_control_rejects_the_input_as_the_answer() {
        let input = [1.0, 2.0, 5.0];
        let out = exp_in_double(&input);
        for (got, expected) in out.iter().zip(input) {
            assert!(
                (got - expected).abs() <= expected * 1e-6,
                "{got} vs {expected}"
            );
        }
    }
}
