//! Function ops lowered through their body: a body is data (a list of
//! [`BodyStep`]s over named values), and each step becomes a [`NodeProto`]
//! handed back to `lower_node`, so every op the body names reuses its own
//! lowering. A schema's context-dependent body builder is mirrored by a
//! per-op function that returns the steps; see [`super::causal_conv`].

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::{FoldState, LowerError, Value, lower_node};
use crate::messages::{AttributeProto, GraphProto, NodeProto, ValueInfoProto};

/// One node of a function body: owned names so the body outlives the builder.
pub(super) struct BodyStep {
    op_type: &'static str,
    inputs: Vec<String>,
    outputs: Vec<String>,
    attributes: Vec<AttributeProto<'static>>,
    graphs: Vec<(&'static str, BodyGraph)>,
}

impl BodyStep {
    pub(super) fn new(op_type: &'static str, inputs: &[&str], outputs: &[&str]) -> Self {
        Self {
            op_type,
            inputs: inputs.iter().map(|name| (*name).to_string()).collect(),
            outputs: outputs.iter().map(|name| (*name).to_string()).collect(),
            attributes: Vec::new(),
            graphs: Vec::new(),
        }
    }

    #[cfg(test)]
    pub(super) fn op_type(&self) -> &'static str {
        self.op_type
    }

    pub(super) fn int(mut self, name: &'static str, value: i64) -> Self {
        self.attributes.push(AttributeProto {
            name,
            i: value,
            ..AttributeProto::default()
        });
        self
    }

    pub(super) fn ints_constant(output: &str, values: &[i64]) -> Self {
        let mut step = Self::new("Constant", &[], &[output]);
        step.attributes.push(AttributeProto {
            name: "value_ints",
            ints: values.to_vec(),
            ..AttributeProto::default()
        });
        step
    }

    pub(super) fn floats_constant(output: &str, values: &[ConstantLiteral]) -> Self {
        let mut step = Self::new("Constant", &[], &[output]);
        step.attributes.push(AttributeProto {
            name: "value_floats",
            floats: values.to_vec(),
            ..AttributeProto::default()
        });
        step
    }

    pub(super) fn ints(mut self, name: &'static str, values: &[i64]) -> Self {
        self.attributes.push(AttributeProto {
            name,
            ints: values.to_vec(),
            ..AttributeProto::default()
        });
        self
    }

    /// A scalar float `Constant` holding a value computed at lower time.
    pub(super) fn float_constant(output: &str, value: ConstantLiteral) -> Self {
        let mut step = Self::new("Constant", &[], &[output]);
        step.attributes.push(AttributeProto {
            name: "value_float",
            f: value,
            ..AttributeProto::default()
        });
        step
    }

    /// A scalar float `Constant` that copies the value of a node attribute,
    /// so the body never spells the float type.
    pub(super) fn float_constant_from(output: &str, source: &AttributeProto<'_>) -> Self {
        let mut step = Self::new("Constant", &[], &[output]);
        step.attributes.push(AttributeProto {
            name: "value_float",
            f: source.f,
            ..AttributeProto::default()
        });
        step
    }

    /// Attaches a subgraph attribute (a `Scan` body) built from owned steps.
    pub(super) fn graph(mut self, name: &'static str, body: BodyGraph) -> Self {
        self.graphs.push((name, body));
        self
    }

    fn node(&self) -> NodeProto<'_> {
        let mut attribute: Vec<AttributeProto<'_>> = self.attributes.clone();
        for (name, body) in &self.graphs {
            attribute.push(AttributeProto {
                name,
                g: Some(body.proto()),
                ..AttributeProto::default()
            });
        }
        NodeProto {
            input: self.inputs.iter().map(String::as_str).collect(),
            output: self.outputs.iter().map(String::as_str).collect(),
            op_type: self.op_type,
            attribute,
            ..NodeProto::default()
        }
    }
}

fn value_info(name: &str) -> ValueInfoProto<'_> {
    ValueInfoProto {
        name,
        ..ValueInfoProto::default()
    }
}

/// A subgraph body as data: named inputs and outputs around owned steps.
pub(super) struct BodyGraph {
    inputs: Vec<String>,
    outputs: Vec<String>,
    steps: Vec<BodyStep>,
}

impl BodyGraph {
    pub(super) fn new(inputs: &[&str], outputs: &[&str], steps: Vec<BodyStep>) -> Self {
        Self {
            inputs: inputs.iter().map(|name| (*name).to_string()).collect(),
            outputs: outputs.iter().map(|name| (*name).to_string()).collect(),
            steps,
        }
    }

    fn proto(&self) -> GraphProto<'_> {
        GraphProto {
            node: self.steps.iter().map(BodyStep::node).collect(),
            input: self.inputs.iter().map(|name| value_info(name)).collect(),
            output: self.outputs.iter().map(|name| value_info(name)).collect(),
            ..GraphProto::default()
        }
    }
}

/// Lowers each step in order; later steps read the names earlier ones bound.
pub(super) fn lower_body(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    body: &[BodyStep],
) -> Result<(), LowerError> {
    for step in body {
        lower_node(program, values, fold, &step.node())?;
    }
    Ok(())
}
