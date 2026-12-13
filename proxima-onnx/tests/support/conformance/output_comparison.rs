use proxima_onnx::lower::{NamedStrings, StringTensor, decode_element_payload};
use proxima_onnx::{GraphProto, Lowered, TensorProto, decode_numeric_tensor};
use proxima_tensor::cpu::{Evaluated, TypedBuffer};
use proxima_tensor::op::ConstantLiteral;

use super::evaluation::evaluate_and_compare;
use super::evaluator::Evaluator;
use super::graph_lowering::{LoweredStrings, STRING_DATA_TYPE};
use super::input_split::LiveFeeds;
use super::outcome_types::{Outcome, Stage, error};

fn is_string_want(want: &TensorProto<'_>) -> bool {
    want.data_type == STRING_DATA_TYPE
}

// string outputs have no node: they compare against the lowering's string map, the rest against the evaluator
pub(super) fn compare_all(
    graph: &GraphProto<'_>,
    (lowered, strings): &LoweredStrings,
    (live, wants): (LiveFeeds<'_>, &[TensorProto<'_>]),
    evaluator: Evaluator<'_>,
) -> Outcome {
    if wants.is_empty() {
        return error(Stage::Compare, "no output files to compare");
    }
    let string_wants = wants.iter().filter(|want| is_string_want(want));
    let numeric_wants = wants
        .iter()
        .filter(|want| !is_string_want(want))
        .cloned()
        .collect::<Vec<_>>();
    match compare_strings(graph, strings, &string_wants.collect::<Vec<_>>()) {
        Outcome::Pass => evaluate_and_compare(lowered, live, &numeric_wants, evaluator),
        failed => failed,
    }
}

fn compare_strings(
    graph: &GraphProto<'_>,
    strings: &NamedStrings,
    wants: &[&TensorProto<'_>],
) -> Outcome {
    let names = graph
        .output
        .iter()
        .map(|output| output.name)
        .filter(|name| strings.contains_key(*name))
        .collect::<Vec<_>>();
    if names.len() != wants.len() {
        let message = format!(
            "{} string outputs lowered, {} string output files",
            names.len(),
            wants.len()
        );
        return error(Stage::Compare, message);
    }
    let compared = names.iter().zip(wants).enumerate();
    compared
        .filter_map(|(output, (name, want))| {
            let got = strings.get(*name)?;
            Some(compare_string_output(output, got, want))
        })
        .find(|outcome| *outcome != Outcome::Pass)
        .unwrap_or(Outcome::Pass)
}

fn compare_string_output(
    output: usize,
    (dims, elements): &StringTensor,
    want: &TensorProto<'_>,
) -> Outcome {
    if !shape_matches(dims, &want.dims) {
        let (got, want) = (dims.clone(), want.dims.clone());
        return Outcome::ShapeFail { output, got, want };
    }
    let mismatch = elements
        .iter()
        .zip(&want.string_data)
        .position(|(got, wanted)| got.as_bytes() != *wanted);
    match mismatch {
        Some(index) => Outcome::Fail {
            output,
            index,
            got: elements[index].clone(),
            want: String::from_utf8_lossy(want.string_data[index]).into_owned(),
        },
        None => Outcome::Pass,
    }
}

/// The ONNX shape of output `name` from [`Lowered::graph_output_shapes`]. The
/// evaluated buffer keeps the element order but may carry another shape
/// label, so the element counts must agree; a mismatch is a compare error
/// naming both shapes, never a silent reshape.
fn logical_output_shape<'lowered>(
    lowered: &'lowered Lowered,
    name: &str,
    evaluated_len: usize,
    evaluated_shape: &[u64],
) -> Result<&'lowered [u64], Outcome> {
    let Some((_, logical)) = lowered
        .graph_output_shapes
        .iter()
        .find(|(shaped, _)| shaped == name)
    else {
        return Err(error(
            Stage::Compare,
            format!("output {name} has no graph_output_shapes entry"),
        ));
    };
    let logical_len: u64 = logical.iter().product();
    if logical_len != evaluated_len as u64 {
        return Err(error(
            Stage::Compare,
            format!(
                "output {name} logical shape {logical:?} holds {logical_len} elements, evaluated shape {evaluated_shape:?} holds {evaluated_len}"
            ),
        ));
    }
    Ok(logical)
}

fn shape_matches(shape: &[u64], expected: &[i64]) -> bool {
    shape.len() == expected.len()
        && shape
            .iter()
            .zip(expected)
            .all(|(&extent, &dim)| i64::try_from(extent) == Ok(dim))
}

pub(super) fn compare_outputs(
    lowered: &Lowered,
    evaluated: &Evaluated,
    wants: &[TensorProto<'_>],
) -> Outcome {
    for (output, ((name, node), want_tensor)) in lowered.graph_outputs.iter().zip(wants).enumerate()
    {
        let Some(program_node) = lowered.program.get(node.0 as usize) else {
            return error(Stage::Compare, format!("output {name} has no program node"));
        };
        let dtype = program_node.dtype();
        let want = match decode_numeric_tensor(want_tensor) {
            Ok(want) => want,
            Err(source) => return error(Stage::Decode, format!("output: {source}")),
        };
        let Some((typed, got_shape)) = evaluated.get_typed(*node) else {
            return error(Stage::Evaluate, format!("output {name} was not returned"));
        };
        let Some(got) = output_words(typed) else {
            return error(
                Stage::Compare,
                format!("output {name} of {dtype:?} has no word view to compare"),
            );
        };
        let logical = match logical_output_shape(lowered, name, got.len(), got_shape) {
            Ok(logical) => logical,
            Err(outcome) => return outcome,
        };
        if !shape_matches(logical, &want_tensor.dims) {
            return Outcome::ShapeFail {
                output,
                got: logical.to_vec(),
                want: want_tensor.dims.clone(),
            };
        }
        if got.len() != want.len() {
            return error(
                Stage::Compare,
                format!(
                    "output {name} has {} elements, expected {}",
                    got.len(),
                    want.len()
                ),
            );
        }
        if let Some(wanted) = exact_want(typed, want_tensor) {
            if let Some((index, held, expected)) = typed.first_difference(&wanted) {
                return Outcome::Fail {
                    output,
                    index,
                    got: held.bits().to_string(),
                    want: expected.bits().to_string(),
                };
            }
            continue;
        }
        // onnx backend-test tolerance: |got - want| <= atol + rtol * |want|; equal values and NaN pairs are close, as numpy assert_allclose does
        let mismatch = got.iter().zip(&want).position(|(&got_value, &want_value)| {
            let close = got_value == want_value
                || (got_value.is_nan() && want_value.is_nan())
                || (dtype.is_float()
                    && (got_value - want_value).abs() <= 1e-7 + 1e-3 * want_value.abs());
            !close
        });
        if let Some(index) = mismatch {
            return Outcome::Fail {
                output,
                index,
                got: got[index].to_string(),
                want: want[index].to_string(),
            };
        }
    }
    Outcome::Pass
}

// an integer output compares at its own width: the expected tensor read through the element row of
// the output's dtype, never narrowed to a word; None where no row holds the dtype
fn exact_want(typed: &TypedBuffer, want: &TensorProto<'_>) -> Option<TypedBuffer> {
    let dtype = typed.dtype();
    if !dtype.is_integer() {
        return None;
    }
    let (declared, bytes) = decode_element_payload(want).ok()?;
    (declared == dtype)
        .then(|| TypedBuffer::from_le_bytes(dtype, &bytes))
        .flatten()
}

// the words an output compares as: each element of the typed buffer through its own row's exact value
fn output_words(typed: &TypedBuffer) -> Option<Vec<ConstantLiteral>> {
    typed.to_words()
}
