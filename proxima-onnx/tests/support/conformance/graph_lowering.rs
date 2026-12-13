use std::collections::BTreeMap;

use proxima_onnx::lower::{
    NamedStrings, NamedStructures, NamedTensors, decode_initializers, lower_graph_with_strings,
    lower_time_inputs,
};
use proxima_onnx::messages::DimensionValue;
use proxima_onnx::{GraphProto, LowerError, Lowered, TensorProto, TypeValue, ValueInfoProto};

use super::outcome_types::{Outcome, Stage, error, guarded, panicked};

pub(super) const STRING_DATA_TYPE: i32 = 8;

// a graph with no lower-time input lowers once; otherwise each data set lowers its own
pub(super) fn lower_fixed(graph: &GraphProto<'_>) -> Result<Option<LoweredStrings>, Outcome> {
    let structured = graph.input.iter().any(|input| {
        let value = input
            .r#type
            .as_ref()
            .and_then(|declared| declared.value.as_ref());
        matches!(
            value,
            Some(TypeValue::Sequence(_) | TypeValue::Optional(_) | TypeValue::Map(_))
        ) || is_string_declared(value)
    });
    if structured || !lower_time_inputs(graph).is_empty() || has_symbolic_dim(graph) {
        return Ok(None);
    }
    lower_with(
        graph,
        (&BTreeMap::new(), &BTreeMap::new()),
        &BTreeMap::new(),
    )
    .map(Some)
}

/// A lowered graph and the string tensors it computes.
pub(super) type LoweredStrings = (Lowered, NamedStrings);

pub(super) fn is_string_declared(declared: Option<&TypeValue<'_>>) -> bool {
    matches!(declared, Some(TypeValue::Tensor(tensor)) if tensor.elem_type == STRING_DATA_TYPE)
}

fn declared_dims<'a, 'graph>(
    info: &'a ValueInfoProto<'graph>,
) -> &'a [proxima_onnx::messages::Dimension<'graph>] {
    match info
        .r#type
        .as_ref()
        .and_then(|declared| declared.value.as_ref())
    {
        Some(TypeValue::Tensor(tensor)) => tensor.shape.as_ref().map_or(&[], |shape| &shape.dim),
        _ => &[],
    }
}

pub(super) fn has_symbolic_dim(graph: &GraphProto<'_>) -> bool {
    graph.input.iter().any(|info| {
        declared_dims(info)
            .iter()
            .any(|dim| matches!(dim.value, Some(DimensionValue::Param(_))))
    })
}

// a symbolic dimension takes the extent its data set's tensor has on that axis
pub(super) fn pin_symbolic_dims(
    info: &ValueInfoProto<'_>,
    tensor: &TensorProto<'_>,
    pins: &mut BTreeMap<String, u64>,
) {
    for (dim, &extent) in declared_dims(info).iter().zip(&tensor.dims) {
        if let Some(DimensionValue::Param(name)) = &dim.value {
            pins.insert((*name).to_string(), extent as u64);
        }
    }
}

pub(super) fn lower_with(
    graph: &GraphProto<'_>,
    (pinned, structures): (&NamedTensors, &NamedStructures),
    extents: &BTreeMap<String, u64>,
) -> Result<LoweredStrings, Outcome> {
    let pins = extents
        .iter()
        .map(|(name, &extent)| (name.as_str(), extent))
        .collect();
    let lowering = || {
        let decoded = decode_initializers(graph)?;
        lower_graph_with_strings(graph, &pins, &decoded, (pinned, structures))
    };
    match guarded(lowering) {
        Ok(Ok(lowered)) => Ok(lowered),
        Ok(Err(LowerError::UnsupportedOp { op_type, .. })) => Err(Outcome::Unsupported { op_type }),
        Ok(Err(source)) => Err(error(Stage::Lower, source)),
        Err(message) => Err(panicked(Stage::Lower, message)),
    }
}
