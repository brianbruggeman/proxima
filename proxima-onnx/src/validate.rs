//! The format-side check between [`crate::census::census`] and
//! [`crate::lower::lower_graph_pinned`]: refuse a graph that cannot lower
//! before paying for decode and lowering, reporting every reason at once.
//!
//! alloc tier: it composes [`census`] and owns only `Vec`/`String`/`BTreeSet`.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;

use thiserror::Error;

use crate::census::census;
use crate::messages::{DimensionValue, GraphProto, TypeValue};

/// Why validation refused a graph before paying for lowering.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ValidationError {
    /// The model parsed but its `graph` field is absent.
    #[error("model carries no graph")]
    NoGraph,

    /// Every reason the graph cannot lower, gathered in one pass so a caller
    /// fixes them together instead of one lowering error at a time.
    #[error(
        "graph cannot lower: unlowerable ops (name, nodes) {unlowerable:?}, unpinned dimensions {unpinned:?}"
    )]
    Rejected {
        /// Op types with no lowering arm and their node counts, e.g.
        /// `[("DequantizeLinear", 12)]`.
        unlowerable: Vec<(String, usize)>,
        /// Symbolic input dimension names with no entry in the batch pins,
        /// e.g. `["batch_size", "sequence_length"]`.
        unpinned: Vec<String>,
    },
}

/// Checks that every op type of `graph` has a lowering arm and every symbolic
/// input dimension is named in `pins`.
///
/// # Errors
/// [`ValidationError::Rejected`] listing all unlowerable ops and all unpinned
/// dimensions together.
pub fn validate(
    graph: &GraphProto<'_>,
    pins: &BTreeMap<String, u64>,
) -> Result<(), ValidationError> {
    let counted = census(graph);
    let unpinned = unpinned_dimensions(graph, pins);
    if counted.unlowerable.is_empty() && unpinned.is_empty() {
        return Ok(());
    }
    let unlowerable = counted
        .unlowerable
        .iter()
        .map(|&(op_type, count)| (String::from(op_type), count))
        .collect();
    Err(ValidationError::Rejected {
        unlowerable,
        unpinned,
    })
}

fn unpinned_dimensions(graph: &GraphProto<'_>, pins: &BTreeMap<String, u64>) -> Vec<String> {
    graph
        .input
        .iter()
        .filter_map(|input| match input.r#type.as_ref()?.value.as_ref()? {
            TypeValue::Tensor(tensor) => tensor.shape.as_ref(),
            _ => None,
        })
        .flat_map(|shape| shape.dim.iter())
        .filter_map(|dimension| match &dimension.value {
            Some(DimensionValue::Param(name)) if !pins.contains_key(*name) => Some(*name),
            _ => None,
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(String::from)
        .collect()
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::{ValidationError, validate};
    use crate::messages::{
        Dimension, DimensionValue, GraphProto, ModelProto, NodeProto, TensorShapeProto, TypeProto,
        TypeProtoTensor, TypeValue, ValueInfoProto,
    };
    use crate::pipe::parse_complete;
    use crate::writer::write_model_proto;

    use alloc::collections::BTreeMap;
    use alloc::string::String;
    use alloc::vec::Vec;

    fn node(
        op_type: &'static str,
        input: &'static str,
        output: &'static str,
    ) -> NodeProto<'static> {
        NodeProto {
            input: vec![input],
            output: vec![output],
            op_type,
            ..NodeProto::default()
        }
    }

    fn float_input(
        name: &'static str,
        dims: Vec<DimensionValue<'static>>,
    ) -> ValueInfoProto<'static> {
        ValueInfoProto {
            name,
            r#type: Some(TypeProto {
                value: Some(TypeValue::Tensor(TypeProtoTensor {
                    elem_type: 1,
                    shape: Some(TensorShapeProto {
                        dim: dims
                            .into_iter()
                            .map(|value| Dimension {
                                value: Some(value),
                                denotation: "",
                            })
                            .collect(),
                    }),
                })),
                denotation: "",
            }),
            doc_string: "",
        }
    }

    fn model_bytes(graph: Option<GraphProto<'static>>) -> Vec<u8> {
        write_model_proto(&ModelProto {
            ir_version: 8,
            producer_name: "proxima-test",
            graph,
            ..ModelProto::default()
        })
    }

    fn unlowerable_graph() -> GraphProto<'static> {
        GraphProto {
            node: vec![
                node("Foo", "x", "a"),
                node("Bar", "a", "b"),
                node("Foo", "b", "c"),
                node("Bar", "c", "d"),
                node("Foo", "d", "e"),
                node("Bar", "e", "y"),
            ],
            name: "unlowerable",
            input: vec![float_input(
                "x",
                vec![DimensionValue::Value(2), DimensionValue::Value(3)],
            )],
            ..GraphProto::default()
        }
    }

    fn symbolic_relu_graph() -> GraphProto<'static> {
        GraphProto {
            node: vec![node("Relu", "x", "y")],
            name: "relu_over_symbolic_batch",
            input: vec![float_input(
                "x",
                vec![
                    DimensionValue::Param("batch_size"),
                    DimensionValue::Value(3),
                ],
            )],
            ..GraphProto::default()
        }
    }

    fn validate_bytes(bytes: &[u8], pins: &BTreeMap<String, u64>) -> Result<(), ValidationError> {
        let model = parse_complete(bytes).expect("writer output parses as a model");
        let graph = model.graph.ok_or(ValidationError::NoGraph)?;
        validate(&graph, pins)
    }

    #[test]
    fn validate_lists_every_unlowerable_op_with_its_node_count() {
        let bytes = model_bytes(Some(unlowerable_graph()));

        let error = validate_bytes(&bytes, &BTreeMap::new()).expect_err("Foo and Bar cannot lower");

        let ValidationError::Rejected {
            unlowerable,
            unpinned,
        } = error
        else {
            panic!("expected a rejected graph");
        };
        assert_eq!(unlowerable.len(), 2);
        assert_eq!(
            unlowerable,
            vec![(String::from("Bar"), 3), (String::from("Foo"), 3)]
        );
        assert!(unpinned.is_empty());
    }

    #[test]
    fn validate_unpinned_symbolic_dimension_names_the_dimension_until_pinned() {
        let bytes = model_bytes(Some(symbolic_relu_graph()));
        let mut pins = BTreeMap::new();

        let error = validate_bytes(&bytes, &pins).expect_err("batch_size is unpinned");
        pins.insert(String::from("batch_size"), 2);
        let pinned = validate_bytes(&bytes, &pins);

        let ValidationError::Rejected {
            unlowerable,
            unpinned,
        } = error
        else {
            panic!("expected a rejected graph");
        };
        assert_eq!(unpinned.len(), 1);
        assert_eq!(unpinned, vec![String::from("batch_size")]);
        assert!(unlowerable.is_empty());
        assert_eq!(pinned, Ok(()));
    }

    #[test]
    fn validate_reports_unlowerable_ops_and_unpinned_dimensions_in_one_error() {
        let mut graph = unlowerable_graph();
        graph.input = symbolic_relu_graph().input;
        let bytes = model_bytes(Some(graph));

        let error = validate_bytes(&bytes, &BTreeMap::new()).expect_err("both defects present");

        let ValidationError::Rejected {
            unlowerable,
            unpinned,
        } = error
        else {
            panic!("expected a rejected graph");
        };
        assert_eq!(unlowerable.len(), 2);
        assert_eq!(unpinned, vec![String::from("batch_size")]);
    }

    #[test]
    fn validate_bytes_of_a_model_without_a_graph_is_no_graph() {
        let bytes = model_bytes(None);

        let error = validate_bytes(&bytes, &BTreeMap::new()).expect_err("no graph field");

        assert_eq!(error, ValidationError::NoGraph);
    }
}
