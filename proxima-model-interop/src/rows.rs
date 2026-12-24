//! Lift lookups outside the exact range of a target's index word before planning.
//! The producer reads integer indices on the host. The target sees only selected rows.

use alloc::vec::Vec;
use proxima_primitives::pipe::Pipe;
use proxima_tensor::TensorError;
use proxima_tensor::cpu::{
    Evaluated, QuantizedBlock, evaluate_quantized_named_with_scratch_with_binder,
};
use proxima_tensor::op::{Extent, Op};
use proxima_tensor::partition::{Hoisted, hoist_row_gather, row_gathers};
use proxima_tensor::{Executes, NodeId};

/// Retain each producer result until execution finishes.
struct PreparedRows {
    producer: Hoisted,
    rows: Evaluated,
    slot: usize,
}

impl PreparedRows {
    /// Replace the table binding with a borrowed view into this request's rows.
    fn bind<'a>(&'a self, blocks: &mut [(&'a str, QuantizedBlock<'a>)]) -> Result<(), TensorError> {
        let (rows, _) = self
            .rows
            .get(self.producer.output)
            .ok_or(TensorError::NotLowerable {
                node: self.producer.output,
                reason: "missing row producer output",
            })?;
        *blocks.get_mut(self.slot).ok_or(TensorError::NotLowerable {
            node: self.producer.output,
            reason: "missing table binding",
        })? = (&self.producer.leaf, QuantizedBlock::from(&rows[..]));
        Ok(())
    }
}

fn input(op: &Op) -> Option<(&str, &[Extent])> {
    match op {
        Op::Input {
            name: Some(name),
            shape,
            ..
        } => Some((name, shape)),
        _ => None,
    }
}

/// One producer per distinct table and index input, even when layers repeat a lookup.
fn prepare(
    program: &mut [Op],
    symbols: &[u64],
    blocks: &[(&str, QuantizedBlock<'_>)],
    max_exact_index: u128,
) -> Result<Vec<PreparedRows>, TensorError> {
    let mut prepared: Vec<PreparedRows> = Vec::new();
    if !program.iter().any(|op| matches!(input(op), Some((_, [Extent::Static(rows), ..])) if u128::from(*rows) > max_exact_index)) {
        return Ok(prepared);
    }
    for gather in row_gathers(program) {
        let Some((table, [Extent::Static(rows), ..])) = input(&program[gather.table.0 as usize])
        else {
            continue;
        };
        if u128::from(*rows) <= max_exact_index {
            continue;
        }
        let refuse = |reason| TensorError::NotLowerable {
            node: gather.gather,
            reason,
        };
        let find = |key: &str| {
            blocks
                .iter()
                .position(|(name, _)| name.as_bytes() == key.as_bytes())
                .ok_or_else(|| refuse("missing row producer input"))
        };
        let slot = find(table)?;
        let (indices, _) = input(&program[gather.indices.0 as usize])
            .ok_or_else(|| refuse("expected row indices input"))?;
        let ids = find(indices)?;
        let producer = hoist_row_gather(program, &gather)?;
        if let Some(previous) = prepared.iter().find(|item| item.slot == slot) {
            if previous.producer.producer != producer.producer {
                return Err(refuse("different gathers share a table binding"));
            }
            continue;
        }
        let rows = evaluate_quantized_named_with_scratch_with_binder(
            &producer.producer,
            symbols,
            &[blocks[ids], blocks[slot]],
            &[producer.output],
            &mut proxima_tensor::cpu::BufferPools::default(),
            &mut None,
            omega::cpu_step::cpu_step_binder,
        )?;
        prepared.push(PreparedRows {
            producer,
            rows,
            slot,
        });
    }
    Ok(prepared)
}

/// Lower only the tables whose indices the target word cannot represent.
pub struct LowerRows<'a> {
    pub target: Executes,
    pub symbols: &'a [u64],
    pub blocks: &'a [(&'a str, QuantizedBlock<'a>)],
}

/// The program and its request-scoped gathered inputs share one lifetime.
pub struct DeviceProgram {
    pub program: Vec<Op>,
    pub root: NodeId,
    rows: Vec<PreparedRows>,
}

impl DeviceProgram {
    /// Replace the original table slots, preserving the order supplied to the pipe.
    pub fn bind<'a>(
        &'a self,
        blocks: &mut [(&'a str, QuantizedBlock<'a>)],
    ) -> Result<(), TensorError> {
        for row in &self.rows {
            row.bind(blocks)?;
        }
        Ok(())
    }

    /// Row results change on every request, so never mark them resident.
    pub fn transient(&self, slot: usize) -> bool {
        self.rows.iter().any(|row| row.slot == slot)
    }
}

impl Pipe for LowerRows<'_> {
    type In = (Vec<Op>, NodeId);
    type Out = DeviceProgram;
    type Err = TensorError;

    async fn call(&self, (mut program, mut root): Self::In) -> Result<Self::Out, Self::Err> {
        let rows = match self.target.word_layout {
            None => Vec::new(),
            Some(word) => prepare(
                &mut program,
                self.symbols,
                self.blocks,
                word.exact_integer_limit(),
            )?,
        };
        if !rows.is_empty() {
            // The index inputs are host-only now. Remove unused nodes before the dtype gate.
            let (device, _, mapping) =
                proxima_tensor::partition::partition_between_with_mapping_ancestor_closed(
                    &program,
                    &proxima_tensor::shape::infer(&program, self.symbols)?,
                    None,
                    root,
                )?;
            root = *mapping.get(&root).ok_or(TensorError::UnknownOutput(root))?;
            program = device;
        }
        Ok(DeviceProgram {
            program,
            root,
            rows,
        })
    }
}

impl LowerRows<'_> {
    /// Drive the synchronous planning stage without an executor.
    pub fn lower(&self, program: Vec<Op>, root: NodeId) -> Result<DeviceProgram, TensorError> {
        proxima_primitives::driver::block_on(self.call((program, root)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proxima_numeric::{DType, NumericFormat, decode::HostElement};
    use crate::hf_bind::affine_gate::tests::{UNIT_SCALE, scale_dtype};
    use proxima_tensor::spec::{embedding_lookup, input_leaf};

    #[test]
    fn only_the_target_with_a_narrow_index_word_receives_rows() -> Result<(), TensorError> {
        let narrow = scale_dtype(UNIT_SCALE).numeric_format().element_layout().unwrap();
        let native = NumericFormat::host_element();
        let limit = narrow.exact_integer_limit() as u32;
        let count = limit + 2;
        let data: Vec<HostElement> = (0..count).map(|i| i as HostElement).collect();
        let indices = [(limit + 1) as i32, 0];
        let inputs = [
            ("indices", QuantizedBlock::Int32(&indices)),
            ("table", QuantizedBlock::from(data.as_slice())),
        ];
        let mut graph = Vec::new();
        let ids = input_leaf(&mut graph, DType::integer_word(i32::BITS, true).unwrap(), vec![Extent::Static(2)], "indices");
        let table = input_leaf(
            &mut graph,
            native.to_dtype().unwrap(),
            vec![Extent::Static(count), Extent::Static(1)],
            "table",
        );
        let output = embedding_lookup(&mut graph, table, ids);
        for word in [None, native.element_layout(), Some(narrow)] {
            let stage = LowerRows {
                target: Executes::CPU.with_word_layout(word),
                symbols: &[],
                blocks: &inputs,
            };
            let device = stage.lower(graph.clone(), output)?;
            assert_eq!(device.transient(1), word == Some(narrow));
            assert!(!device.transient(0));
            let mut bindings = inputs;
            device.bind(&mut bindings)?;
            let result = proxima_tensor::cpu::evaluate_quantized_named(
                &device.program,
                &[],
                &bindings,
                &[device.root],
            )?;
            assert_eq!(result.root(), &[(limit + 1) as HostElement, 0.0]);
        }
        Ok(())
    }
}
