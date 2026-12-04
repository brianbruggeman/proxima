//! The shared path a model takes with no door: `parse_complete`, `lower_graph_pinned_decoded`,
//! `plan_named`, `execute_plan_named`, each called by hand (the same calls `examples/wire_to_weights.rs`
//! makes). It keeps the one thing the real-model parity cells need beyond those calls: a lowering and a
//! plan kept per pin set, so a corpus of batches at one extent plans once.
//!
//! A refusal at any step is returned with the stage that raised it, so a model the shared path cannot
//! take surfaces as a named op (`LowerError::UnsupportedOp`), never as a silent skip.

// each test binary that mounts this file reads a subset of it
#![allow(dead_code)]

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ops::Deref;

use anyhow::{Context, Result, anyhow};
use omega::backend::{Engine, GpuDriver, Plan, execute_plan_named, plan_named};
use proxima_numeric::NumericPolicy;
use proxima_onnx::lower::{decode_initializers, lower_graph_pinned_decoded};
use proxima_onnx::pipe::parse_complete;
use proxima_tensor::{Evaluated, Lowered, NodeId, QuantizedBlock};

/// Symbolic dimension name to extent.
pub type Pins = BTreeMap<String, u64>;

/// One call's input: the pins, and a tensor per program input (integers carried as the exact value).
/// `Data` is whatever buffer the caller holds; the bound on [`SharedPath::call`] is that the
/// evaluator can read it as a block, so no element type is named here.
#[derive(Debug, Clone)]
pub struct SharedBatch<Data> {
    pub pins: Pins,
    pub inputs: Vec<(String, Data)>,
}

/// One call's result: the evaluated tensors and which node is which graph output.
#[derive(Debug)]
pub struct SharedOutput {
    pub evaluated: Evaluated,
    pub outputs: Vec<(String, NodeId)>,
}

impl SharedOutput {
    /// The node of the graph output called `name`; read its values with `self.evaluated.get(node)`.
    pub fn node(&self, name: &str) -> Option<NodeId> {
        let (_, node) = self.outputs.iter().find(|(output, _)| output == name)?;
        Some(*node)
    }
}

/// Where the program runs and under which numeric policy.
#[derive(Debug, Clone, Copy)]
pub struct Target {
    pub engine: Engine,
    pub gpu_driver: Option<GpuDriver>,
}

impl Target {
    pub const CPU: Self = Self {
        engine: Engine::Cpu,
        gpu_driver: None,
    };

    #[cfg(feature = "metal")]
    pub const METAL: Self = Self {
        engine: Engine::Gpu,
        gpu_driver: Some(GpuDriver::Metal),
    };
}

/// A model's bytes, the target it runs on, and the lowering and plan kept for each pin set.
pub struct SharedPath {
    bytes: Vec<u8>,
    target: Target,
    cache: RefCell<BTreeMap<Pins, (Lowered, Plan)>>,
    decoded_bytes: RefCell<u64>,
}

impl SharedPath {
    pub fn from_bytes(bytes: impl Into<Vec<u8>>, target: Target) -> Self {
        Self {
            bytes: bytes.into(),
            target,
            cache: RefCell::new(BTreeMap::new()),
            decoded_bytes: RefCell::new(0),
        }
    }

    /// Bytes of initializer data this path has decoded so far.
    pub fn decoded_bytes(&self) -> u64 {
        *self.decoded_bytes.borrow()
    }

    fn lower_and_plan<Data>(&self, batch: &SharedBatch<Data>) -> Result<(Lowered, Plan)>
    where
        Data: Deref,
        for<'block> QuantizedBlock<'block>: From<&'block Data::Target>,
    {
        let model = parse_complete(&self.bytes).map_err(|error| anyhow!("parse: {error}"))?;
        let graph = model.graph.as_ref().context("the model has no graph")?;
        let decoded = decode_initializers(graph).map_err(|error| anyhow!("decode: {error}"))?;
        let decoded_bytes: usize = decoded
            .values()
            .map(|values| size_of_val(values.as_slice()))
            .sum();
        *self.decoded_bytes.borrow_mut() += decoded_bytes as u64;
        let pins: BTreeMap<&str, u64> = batch
            .pins
            .iter()
            .map(|(name, extent)| (name.as_str(), *extent))
            .collect();
        let lowered = lower_graph_pinned_decoded(graph, &pins, &decoded)
            .map_err(|error| anyhow!("lower: {error}"))?;
        let roots: Vec<NodeId> = lowered
            .graph_outputs
            .iter()
            .map(|(_, node)| *node)
            .collect();
        let named = named_blocks(&lowered, &batch.inputs);
        let plan = plan_named(
            self.target.engine,
            self.target.gpu_driver,
            &lowered.program,
            &[],
            &named,
            &roots,
            NumericPolicy::bit_exact(),
        )
        .map_err(|error| anyhow!("plan: {error}"))?;
        drop(named);
        Ok((lowered, plan))
    }

    /// Lowers and plans on the first call at a pin set, then executes; later calls at the same pins
    /// reuse the lowering and the plan.
    pub async fn call<Data>(&self, batch: SharedBatch<Data>) -> Result<SharedOutput>
    where
        Data: Deref,
        for<'block> QuantizedBlock<'block>: From<&'block Data::Target>,
    {
        let cached = self.cache.borrow_mut().remove(&batch.pins);
        let (lowered, mut plan) = match cached {
            Some(kept) => kept,
            None => self.lower_and_plan(&batch)?,
        };
        let named = named_blocks(&lowered, &batch.inputs);
        let evaluated =
            execute_plan_named(&mut plan, &named).map_err(|error| anyhow!("execute: {error}"))?;
        drop(named);
        let outputs = lowered.graph_outputs.clone();
        self.cache.borrow_mut().insert(batch.pins, (lowered, plan));
        Ok(SharedOutput { evaluated, outputs })
    }
}

fn named_blocks<'a, Data>(
    lowered: &'a Lowered,
    inputs: &'a [(String, Data)],
) -> Vec<(&'a str, QuantizedBlock<'a>)>
where
    Data: Deref,
    for<'block> QuantizedBlock<'block>: From<&'block Data::Target>,
{
    weight_blocks(lowered)
        .into_iter()
        .chain(fed_blocks(inputs))
        .collect()
}

fn weight_blocks<'a>(lowered: &'a Lowered) -> Vec<(&'a str, QuantizedBlock<'a>)> {
    lowered
        .initializers
        .iter()
        .map(|(name, data)| (name.as_str(), QuantizedBlock::from(data.as_slice())))
        .collect()
}

fn fed_blocks<'a, Data>(inputs: &'a [(String, Data)]) -> Vec<(&'a str, QuantizedBlock<'a>)>
where
    Data: Deref,
    for<'block> QuantizedBlock<'block>: From<&'block Data::Target>,
{
    inputs
        .iter()
        .map(|(name, data)| (name.as_str(), QuantizedBlock::from(&**data)))
        .collect()
}
