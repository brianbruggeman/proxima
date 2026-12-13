//! The one block-contract check every GPU planner runs between shape inference and the bind: the
//! block count, each block's element count against its node's shape, the dtype gate and the
//! output ids. What a backend accepts beyond the exact contract is a fact in its [`Executes`]
//! ([`Form::PartialScalarUnit`], [`Form::FloatDeviceOperands`], [`Form::OutputIdsAtBind`], [`Form::BlocksPairedAtBind`]), never
//! the backend's identity.

#[cfg(proxima_lower_front)]
use alloc::collections::BTreeSet;
#[cfg(proxima_lower_front)]
use alloc::vec::Vec;

#[cfg(proxima_lower_front)]
use proxima_numeric::DType;
#[cfg(proxima_lower_front)]
use proxima_tensor::bind::LeafFormats;
#[cfg(proxima_lower_front)]
use proxima_tensor::{
    Executes, Form, IndexMap, Op, QuantizedBlock, Shapes, block_node_ids, index_subgraph_ids,
};
use proxima_tensor::{NodeId, TensorError};

#[cfg(proxima_lower_front)]
use crate::lowering::Codec;

/// A refused block contract; converts into each backend's own error so a planner reports the
/// refusal it always did.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum BlockContractError {
    #[error("block count {found} does not match the {expected} input nodes")]
    CountMismatch { expected: usize, found: usize },
    #[error("input {node:?} holds {found} elements, the program shapes it as {expected}")]
    SizeMismatch {
        node: NodeId,
        expected: usize,
        found: usize,
    },
    #[error("input element count overflows")]
    Overflow,
    #[error("malformed packed input: {0}")]
    Malformed(TensorError),
    #[error(transparent)]
    Tensor(TensorError),
}

impl From<TensorError> for BlockContractError {
    fn from(error: TensorError) -> Self {
        Self::Tensor(error)
    }
}

/// A float dtype no wider than the device word its facts state; none stated admits nothing.
#[cfg(proxima_lower_front)]
fn within_device_word(dtype: DType, facts: &Executes) -> bool {
    match (dtype, facts.word_layout) {
        (DType::Layout(layout), Some(word)) => layout.is_float() && layout.width() <= word.width(),
        _ => false,
    }
}

// a gather's `indices` node and the integer subgraph that computes it (a negative-index wrap's compare, add
// and select over an index input) are exact integers carried in the device word, and a packed
// operand's declared dtype only marks "these are bytes"; both are exempt as in the reference
// executor's own gate
#[cfg(proxima_lower_front)]
pub(crate) fn reject_unsupported_gpu_dtype(
    program: &[Op],
    packed_nodes: &BTreeSet<NodeId>,
    facts: &Executes,
) -> Result<(), TensorError> {
    let index_nodes = index_subgraph_ids(program);
    for (position, expr) in program.iter().enumerate() {
        let node = NodeId(position as u32);
        if index_nodes.contains(&node) || packed_nodes.contains(&node) {
            continue;
        }
        if !within_device_word(expr.dtype(), facts) {
            return Err(TensorError::NotLowerable {
                node,
                reason: "the device holds only float operands within its word, \
                         except for a gather's indices and the integers that compute them",
            });
        }
    }
    Ok(())
}

/// A gather's gathered axis, resolved in `shapes`, must fit the largest integer the device word
/// holds exactly: every GPU backend carries the index in that word, a float, so a wider row
/// would let a fetched index round to a neighbouring one. The CPU reads an integer index exactly
/// and bounds it by the index dtype's own range instead (`shape::check_gather_extent`).
#[cfg(proxima_lower_front)]
pub(crate) fn reject_inexact_gather_extent(
    program: &[Op],
    shapes: &Shapes,
    facts: &Executes,
) -> Result<(), TensorError> {
    let Some(word) = facts.word_layout else {
        return Ok(());
    };
    let limit = word.exact_integer_limit();
    let gathered = |operand: NodeId, map: &IndexMap| {
        let IndexMap::Computed { gathered_dim, .. } = map else {
            return None;
        };
        Some(shapes.of(operand)[*gathered_dim as usize])
    };
    for (position, expr) in program.iter().enumerate() {
        let extents: Vec<u64> = match expr {
            Op::Elementwise { operands, .. } => operands
                .iter()
                .filter_map(|(operand, map)| gathered(*operand, map))
                .collect(),
            Op::Reduce(reduce) => gathered(reduce.operand, &reduce.in_map).into_iter().collect(),
            _ => Vec::new(),
        };
        if let Some(extent) = extents
            .into_iter()
            .find(|extent| u128::from(*extent) > limit)
        {
            return Err(TensorError::GatherExtentExceedsDeviceWord {
                node: NodeId(position as u32),
                extent,
            });
        }
    }
    Ok(())
}

/// The dtype gate (when `facts` grant [`Form::FloatDeviceOperands`]), the empty-program check and
/// the output-id check ([`Form::OutputIdsAtBind`]): what must hold of the leaf formats and the requested outputs before a
/// bind, shared by the first plan and a rebind.
#[cfg(proxima_lower_front)]
pub(crate) fn validate_bind_inputs(
    program: &[Op],
    block_nodes: &[NodeId],
    formats: &LeafFormats,
    outputs: &[NodeId],
    facts: &Executes,
) -> Result<(), TensorError> {
    if facts.forms.contains(Form::FloatDeviceOperands) {
        let packed_operand_nodes: BTreeSet<NodeId> = block_nodes
            .iter()
            .copied()
            .filter(|node| formats.get(*node).is_some())
            .collect();
        reject_unsupported_gpu_dtype(program, &packed_operand_nodes, facts)?;
    }
    if program.is_empty() {
        return Err(TensorError::Empty);
    }
    if !facts.forms.contains(Form::OutputIdsAtBind) {
        return Ok(());
    }
    match outputs
        .iter()
        .find(|output| output.0 as usize >= program.len())
    {
        Some(output) => Err(TensorError::UnknownOutput(*output)),
        None => Ok(()),
    }
}

#[cfg(proxima_lower_front)]
fn expected_elements(shape: &[u64]) -> Result<usize, BlockContractError> {
    shape.iter().try_fold(1_usize, |count, extent| {
        usize::try_from(*extent)
            .ok()
            .and_then(|extent| count.checked_mul(extent))
            .ok_or(BlockContractError::Overflow)
    })
}

#[cfg(proxima_lower_front)]
fn partial_unit_allowance(block: &QuantizedBlock<'_>, facts: &Executes) -> usize {
    match block {
        QuantizedBlock::Packed {
            codec: codec @ Codec::Scalar(_),
            ..
        } if facts.forms.contains(Form::PartialScalarUnit) => {
            usize::from(codec.packed_elements()).saturating_sub(1)
        }
        _ => 0,
    }
}

/// `block_nodes[i]` is the only node `blocks[i]` may be attributed to, so the pairing is checked
/// before any format is stamped: a caller's node/block order mismatch surfaces as the precise,
/// node-carrying count or size error and not as an unrelated downstream refusal. A node in
/// `placed_input_nodes` is bound from a placement, so its block is not read.
#[cfg(proxima_lower_front)]
pub(crate) fn check_block_contract(
    program: &[Op],
    blocks: &[QuantizedBlock<'_>],
    placed_input_nodes: &[NodeId],
    outputs: &[NodeId],
    shapes: &Shapes,
    facts: &Executes,
) -> Result<(), BlockContractError> {
    let block_nodes: Vec<NodeId> = block_node_ids(program);
    if facts.forms.contains(Form::BlocksPairedAtBind) && blocks.len() != block_nodes.len() {
        return Err(BlockContractError::CountMismatch {
            expected: block_nodes.len(),
            found: blocks.len(),
        });
    }
    for (node, block) in block_nodes.iter().zip(blocks.iter()) {
        if placed_input_nodes.contains(node) {
            continue;
        }
        let expected = expected_elements(shapes.of(*node))?;
        let found = block
            .element_count()
            .map_err(BlockContractError::Malformed)?;
        if found < expected || found - expected > partial_unit_allowance(block, facts) {
            return Err(BlockContractError::SizeMismatch {
                node: *node,
                expected,
                found,
            });
        }
    }
    let formats = LeafFormats::from_blocks(program, blocks);
    Ok(validate_bind_inputs(
        program,
        &block_nodes,
        &formats,
        outputs,
        facts,
    )?)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl From<BlockContractError> for crate::metal::MetalError {
    fn from(error: BlockContractError) -> Self {
        match error {
            BlockContractError::CountMismatch { expected, found } => {
                TensorError::InputCountMismatch { expected, found }.into()
            }
            BlockContractError::SizeMismatch {
                node,
                expected,
                found,
            } => TensorError::InputSizeMismatch {
                node,
                expected,
                found,
            }
            .into(),
            BlockContractError::Overflow => Self::ResourceOverflow {
                field: "input_elements",
            },
            BlockContractError::Malformed(inner) | BlockContractError::Tensor(inner) => {
                inner.into()
            }
        }
    }
}

#[cfg(feature = "wgpu-backend")]
impl From<BlockContractError> for crate::wgpu_driver::WgpuError {
    fn from(error: BlockContractError) -> Self {
        match error {
            BlockContractError::CountMismatch { expected, found } => {
                TensorError::InputCountMismatch { expected, found }.into()
            }
            BlockContractError::SizeMismatch {
                node,
                expected,
                found,
            } => TensorError::InputSizeMismatch {
                node,
                expected,
                found,
            }
            .into(),
            BlockContractError::Overflow => Self::ResourceOverflow,
            BlockContractError::Malformed(inner) | BlockContractError::Tensor(inner) => {
                inner.into()
            }
        }
    }
}

#[cfg(feature = "cuda-driver")]
impl From<BlockContractError> for crate::cuda_driver::CudaDriverError {
    fn from(error: BlockContractError) -> Self {
        match error {
            BlockContractError::CountMismatch { expected, found } => {
                TensorError::InputCountMismatch { expected, found }.into()
            }
            BlockContractError::SizeMismatch { node, .. } => Self::InputContractChanged {
                node,
                reason: "element count does not match the planned shape",
            },
            BlockContractError::Overflow => Self::ResourceOverflow,
            BlockContractError::Malformed(_) => Self::InputContractChanged {
                node: NodeId(0),
                reason: "malformed packed input",
            },
            BlockContractError::Tensor(inner) => inner.into(),
        }
    }
}

impl From<BlockContractError> for crate::backend::BackendError {
    fn from(error: BlockContractError) -> Self {
        match error {
            BlockContractError::CountMismatch { expected, found } => {
                TensorError::InputCountMismatch { expected, found }.into()
            }
            BlockContractError::SizeMismatch {
                node,
                expected,
                found,
            } => TensorError::InputSizeMismatch {
                node,
                expected,
                found,
            }
            .into(),
            BlockContractError::Overflow => Self::ResourceOverflow {
                backend: "block contract",
                field: "input_elements",
            },
            BlockContractError::Malformed(inner) | BlockContractError::Tensor(inner) => {
                inner.into()
            }
        }
    }
}
