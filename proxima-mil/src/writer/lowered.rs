//! The writing half of a lowered program as plain functions: [`emit_lowered`],
//! [`package_lowered`] and [`verify_package`], chained by [`write_lowered`].
//! The caller supplies the weight views: a lowered program carries decoded
//! values, not the format they came from.
//!
//! They compose [`crate::census::census`] and
//! [`MilWriter`](super::MilWriter) over a [`Lowered`] and the [`Shapes`] its
//! caller inferred once (`proxima_tensor::infer`), so a caller holding a
//! lowered ONNX program needs no wrapper around the writer. Call the three
//! stages by hand to act between them, or [`write_lowered`] for the whole run.

use proxima_tensor::{Lowered, Shapes};

use super::{MilError, MilPackage, MilRequest, MilWriter, WeightView};
use crate::census::census;

/// Refuses a program the census has no MIL form for, against the `shapes` the
/// caller inferred.
///
/// # Errors
/// [`MilError::NoOutput`] or [`MilError::OutputNotFinal`] when the declared
/// output is missing or not the last node, [`MilError::ShapesShort`] when the
/// shapes cover fewer nodes than the program, [`MilError::NoMilForm`] when the
/// census refuses a node.
pub fn emit_lowered(lowered: &Lowered, shapes: &Shapes) -> Result<(), MilError> {
    output_name(lowered)?;
    let offenders = census(&lowered.program, shapes)?.refused;
    match offenders.is_empty() {
        true => Ok(()),
        false => Err(MilError::NoMilForm { offenders }),
    }
}

/// Writes the package for `lowered` through [`MilWriter`], with the weights the
/// caller holds.
///
/// # Errors
/// [`MilError`] for a program the writer cannot express.
pub fn package_lowered(
    lowered: &Lowered,
    shapes: &Shapes,
    weights: &[WeightView<'_>],
) -> Result<MilPackage, MilError> {
    let request = MilRequest {
        program: &lowered.program,
        shapes,
        weights,
        output: output_name(lowered)?,
    };
    MilWriter::new().write(&request)
}

/// Checks no package file the compiler reads is empty.
///
/// # Errors
/// [`MilError::EmptyPackageFile`] naming the first empty file.
pub fn verify_package(package: &MilPackage) -> Result<(), MilError> {
    match package.files().iter().find(|(_, bytes)| bytes.is_empty()) {
        Some((path, _)) => Err(MilError::EmptyPackageFile { path }),
        None => Ok(()),
    }
}

/// Emits, packages and verifies `lowered` in one call.
///
/// # Errors
/// The first [`MilError`] any of the three stages raises.
pub fn write_lowered(
    lowered: &Lowered,
    shapes: &Shapes,
    weights: &[WeightView<'_>],
) -> Result<MilPackage, MilError> {
    emit_lowered(lowered, shapes)?;
    let package = package_lowered(lowered, shapes, weights)?;
    verify_package(&package)?;
    Ok(package)
}

fn output_name(lowered: &Lowered) -> Result<&str, MilError> {
    let (name, node) = lowered.graph_outputs.first().ok_or(MilError::NoOutput)?;
    match node.0 as usize + 1 == lowered.program.len() {
        true => Ok(name),
        false => Err(MilError::OutputNotFinal { node: *node }),
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use proxima_onnx::lower::lower_graph;
    use proxima_onnx::messages::{
        Dimension, DimensionValue, GraphProto, ModelProto, NodeProto, TensorProto,
        TensorShapeProto, TypeProto, TypeProtoTensor, TypeValue, ValueInfoProto,
    };
    use proxima_onnx::pipe::parse_complete;
    use proxima_onnx::write_model_proto;
    use proxima_tensor::{Keep, NodeId, Op, ReduceInit, ScalarOp, infer};

    use super::*;
    use crate::census::Refusal;

    fn node<'a>(op_type: &'a str, inputs: &[&'a str], output: &'a str) -> NodeProto<'a> {
        NodeProto {
            input: inputs.to_vec(),
            output: vec![output],
            name: output,
            op_type,
            ..NodeProto::default()
        }
    }

    fn dimension(extent: i64) -> Dimension<'static> {
        Dimension {
            value: Some(DimensionValue::Value(extent)),
            denotation: "",
        }
    }

    fn lowered_mlp() -> Lowered {
        let input = ValueInfoProto {
            name: "x",
            r#type: Some(TypeProto {
                value: Some(TypeValue::Tensor(TypeProtoTensor {
                    elem_type: 1,
                    shape: Some(TensorShapeProto {
                        dim: vec![dimension(2), dimension(3)],
                    }),
                })),
                denotation: "",
            }),
            doc_string: "",
        };
        let graph = GraphProto {
            node: vec![
                node("Gemm", &["x", "W1", "b1"], "h"),
                node("Relu", &["h"], "y"),
            ],
            name: "mlp",
            initializer: vec![
                TensorProto {
                    dims: vec![3, 4],
                    data_type: 1,
                    name: "W1",
                    float_data: vec![
                        0.1, 0.2, -0.1, 0.05, 0.3, -0.2, 0.4, 0.1, -0.5, 0.1, 0.2, -0.3,
                    ],
                    ..TensorProto::default()
                },
                TensorProto {
                    dims: vec![4],
                    data_type: 1,
                    name: "b1",
                    float_data: vec![0.1, -0.1, 0.05, 0.0],
                    ..TensorProto::default()
                },
            ],
            input: vec![input],
            output: vec![ValueInfoProto {
                name: "y",
                ..ValueInfoProto::default()
            }],
            ..GraphProto::default()
        };
        let bytes = write_model_proto(&ModelProto {
            ir_version: 8,
            graph: Some(graph),
            ..ModelProto::default()
        });
        let model = parse_complete(&bytes).expect("the mlp parses");
        lower_graph(&model.graph.expect("the mlp carries a graph")).expect("the mlp lowers")
    }

    fn error_of<T>(result: Result<T, MilError>) -> MilError {
        result.err().expect("the program must be refused")
    }

    fn shapes_of(lowered: &Lowered) -> Shapes {
        infer(&lowered.program, &[]).expect("the program infers")
    }

    #[test]
    fn write_lowered_writes_every_package_file_of_an_onnx_mlp_non_empty() {
        let lowered = lowered_mlp();

        let package = write_lowered(&lowered, &shapes_of(&lowered), &[]).expect("the mlp writes");

        assert!(
            package.files().iter().all(|(_, bytes)| !bytes.is_empty()),
            "{:?}",
            package.files().map(|(path, bytes)| (path, bytes.len()))
        );
    }

    #[test]
    fn staged_functions_produce_the_bytes_write_lowered_does() {
        let lowered = lowered_mlp();

        let shapes = shapes_of(&lowered);
        emit_lowered(&lowered, &shapes).expect("the mlp emits");
        let staged = package_lowered(&lowered, &shapes, &[]).expect("the mlp packages");

        assert_eq!(Ok(staged), write_lowered(&lowered, &shapes, &[]));
    }

    #[test]
    fn emit_lowered_without_a_declared_output_is_no_output() {
        let mut lowered = lowered_mlp();
        lowered.graph_outputs.clear();
        let shapes = shapes_of(&lowered);

        assert_eq!(
            error_of(emit_lowered(&lowered, &shapes)),
            MilError::NoOutput
        );
    }

    #[test]
    fn emit_lowered_names_an_output_that_is_not_the_final_node() {
        let mut lowered = lowered_mlp();
        lowered.graph_outputs = vec![("y".into(), NodeId(0))];
        let shapes = shapes_of(&lowered);

        assert_eq!(
            error_of(emit_lowered(&lowered, &shapes)),
            MilError::OutputNotFinal { node: NodeId(0) }
        );
    }

    #[test]
    fn emit_lowered_refuses_a_scan_body_mil_has_no_operator_for() {
        let mut lowered = lowered_mlp();
        let reduce = lowered
            .program
            .iter_mut()
            .find_map(|op| match op {
                Op::Reduce(reduce) => Some(reduce),
                _ => None,
            })
            .expect("a gemm lowers to a reduce");
        reduce.body = ScalarOp::Maximum;
        reduce.init = ReduceInit::NegativeInfinity;
        reduce.keep = Keep::Scan;

        let shapes = shapes_of(&lowered);

        let MilError::NoMilForm { offenders } = error_of(emit_lowered(&lowered, &shapes)) else {
            panic!("expected a typed refusal");
        };

        assert!(
            offenders
                .iter()
                .any(|offender| matches!(offender.reason, Refusal::ScanBody { .. })),
            "{offenders:?}"
        );
    }

    #[test]
    fn verify_package_names_the_empty_file() {
        let lowered = lowered_mlp();
        let package = write_lowered(&lowered, &shapes_of(&lowered), &[]).expect("the mlp writes");
        let emptied = MilPackage {
            weights: Vec::new(),
            ..package.clone()
        };

        assert_eq!(verify_package(&package), Ok(()));
        assert_eq!(
            verify_package(&emptied),
            Err(MilError::EmptyPackageFile {
                path: "Data/com.apple.CoreML/weights/weight.bin"
            })
        );
    }
}
