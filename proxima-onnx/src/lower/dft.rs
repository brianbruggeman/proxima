//! `DFT` (opset 17 to 20): a function body of twiddle tables and the shared
//! `MatMul` lowering, run through [`super::function::lower_body`]. The tables
//! are `cos` and `sin` of `n k` scaled by `2 pi / length`, built from `Range`,
//! `Unsqueeze`, `Mul`, `Atan`, `Cos` and `Sin`; the transformed axis is moved
//! last with `Transpose`, multiplied against both tables, and moved back.
//! [`super::stft`] reuses [`dft_steps`] over framed windows.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;
use proxima_tensor::op::ConstantLiteral;

use super::dft_frame::lower_complex;
use super::extra::reject;
use super::function::{BodyStep, lower_body};
use super::{FoldState, LowerError, Value, attr_int, folded_array, lookup, optional_input};
use crate::messages::NodeProto;

/// What one DFT body transforms: operand names, the operand shape (last
/// dimension 1 for real, 2 for complex), and the resolved attributes.
pub(super) struct DftSpec<'name> {
    pub(super) input: &'name str,
    pub(super) output: &'name str,
    pub(super) shape: Vec<u64>,
    pub(super) axis: usize,
    pub(super) length: u64,
    pub(super) onesided: bool,
    pub(super) inverse: bool,
}

struct Plan {
    rows: u64,
    cols: u64,
    complex: bool,
    real_output: bool,
}

/// `DFT(input, dft_length?, axis?)` into `output`.
pub(super) fn lower_dft(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let shape = lookup(values, node, 0)?.shape.clone();
    let axis = dft_axis(node, fold, shape.len())?;
    let onesided = attr_int(node, "onesided").unwrap_or(0) != 0;
    let inverse = attr_int(node, "inverse").unwrap_or(0) != 0;
    let length = dft_length(node, fold, shape[axis], (inverse, onesided))?;
    let input = node.input.first().copied().unwrap_or("");
    let output = node.output.first().copied().unwrap_or("");
    let spec = DftSpec {
        input,
        output,
        shape,
        axis,
        length,
        onesided,
        inverse,
    };
    if lower_complex(program, values, fold, node, &spec)? {
        return Ok(());
    }
    let body = dft_steps(node, &spec)?;
    lower_body(program, values, fold, &body)
}

pub(super) fn constant_scalar(
    node: &NodeProto<'_>,
    fold: &FoldState,
    index: usize,
) -> Result<Option<i64>, LowerError> {
    let Some(name) = optional_input(node, index) else {
        return Ok(None);
    };
    let data = folded_array(fold, name).filter(|data| data.len() == 1);
    let found = data.ok_or_else(|| {
        reject(
            node,
            format!("{} input {index} must be a lower-time scalar", node.op_type),
        )
    })?;
    Ok(Some(found[0] as i64))
}

fn dft_axis(node: &NodeProto<'_>, fold: &FoldState, rank: usize) -> Result<usize, LowerError> {
    let declared = match attr_int(node, "axis") {
        Some(axis) => axis,
        None => constant_scalar(node, fold, 2)?.ok_or_else(|| {
            reject(
                node,
                String::from("DFT axis is neither an attribute nor an input; its default depends on the opset"),
            )
        })?,
    };
    let signed = rank as i64;
    let axis = if declared < 0 {
        declared + signed
    } else {
        declared
    };
    if axis < 0 || axis >= signed - 1 {
        let reason = format!("DFT axis {declared} is outside the signal axes of rank {rank}");
        return Err(reject(node, reason));
    }
    Ok(axis as usize)
}

fn dft_length(
    node: &NodeProto<'_>,
    fold: &FoldState,
    extent: u64,
    (inverse, onesided): (bool, bool),
) -> Result<u64, LowerError> {
    let default = if inverse && onesided {
        2 * extent.saturating_sub(1)
    } else {
        extent
    };
    let length = constant_scalar(node, fold, 1)?.unwrap_or(default as i64);
    if length < 1 {
        return Err(reject(
            node,
            format!("DFT dft_length {length} must be positive"),
        ));
    }
    Ok(length as u64)
}

fn plan(node: &NodeProto<'_>, spec: &DftSpec<'_>) -> Result<Plan, LowerError> {
    let last = spec.shape.last().copied().unwrap_or(0);
    let complex = match last {
        1 => false,
        2 => true,
        other => {
            let reason =
                format!("DFT last dimension must be 1 (real) or 2 (complex), found {other}");
            return Err(reject(node, reason));
        }
    };
    let extent = spec.shape[spec.axis];
    let half = spec.length / 2 + 1;
    match (spec.inverse, spec.onesided, complex) {
        (false, true, true) => Err(reject(
            node,
            String::from("DFT onesided forward transform takes real input (last dimension 1)"),
        )),
        (true, true, false) => Err(reject(
            node,
            String::from("DFT onesided inverse transform takes complex input (last dimension 2)"),
        )),
        (true, true, true) => Ok(Plan {
            rows: extent.min(half),
            cols: spec.length,
            complex,
            real_output: true,
        }),
        (_, onesided, _) => Ok(Plan {
            rows: extent.min(spec.length),
            cols: if onesided { half } else { spec.length },
            complex,
            real_output: false,
        }),
    }
}

/// The whole DFT body for `spec`; the last step writes `spec.output`.
pub(super) fn dft_steps(
    node: &NodeProto<'_>,
    spec: &DftSpec<'_>,
) -> Result<Vec<BodyStep>, LowerError> {
    let plan = plan(node, spec)?;
    let scope = spec.output;
    let mut steps = table_steps(scope, spec, &plan);
    steps.extend(part_steps(scope, spec, &plan, 0));
    if plan.complex {
        steps.extend(part_steps(scope, spec, &plan, 1));
    }
    steps.extend(combine_steps(scope, spec, &plan));
    Ok(steps)
}

fn scoped(scope: &str, local: &str) -> String {
    format!("{scope}/{local}")
}

fn float_steps(scope: &str, values: &[(&str, ConstantLiteral)]) -> Vec<BodyStep> {
    values
        .iter()
        .map(|(local, value)| BodyStep::float_constant(&scoped(scope, local), *value))
        .collect()
}

// angle scale is sign * 2 pi / length, written as sign * 8 atan(1) / length
fn table_steps(scope: &str, spec: &DftSpec<'_>, plan: &Plan) -> Vec<BodyStep> {
    let name = |local: &str| scoped(scope, local);
    let sign = if spec.inverse { 1.0 } else { -1.0 };
    let length = spec.length as ConstantLiteral;
    let mut steps = float_steps(
        scope,
        &[
            ("Zero", 0.0),
            ("One", 1.0),
            ("RowLimit", plan.rows as ConstantLiteral),
            ("ColLimit", plan.cols as ConstantLiteral),
            ("AngleScale", sign * 8.0 / length),
            ("Length", length),
            ("Reciprocal", 1.0 / length),
        ],
    );
    steps.extend([
        BodyStep::ints_constant(&name("AxesZero"), &[0]),
        BodyStep::ints_constant(&name("AxesOne"), &[1]),
        BodyStep::new(
            "Range",
            &[&name("Zero"), &name("RowLimit"), &name("One")],
            &[&name("RowPos")],
        ),
        BodyStep::new(
            "Range",
            &[&name("Zero"), &name("ColLimit"), &name("One")],
            &[&name("ColPos")],
        ),
        BodyStep::new(
            "Unsqueeze",
            &[&name("RowPos"), &name("AxesOne")],
            &[&name("RowGrid")],
        ),
        BodyStep::new(
            "Unsqueeze",
            &[&name("ColPos"), &name("AxesZero")],
            &[&name("ColGrid")],
        ),
        BodyStep::new(
            "Mul",
            &[&name("RowGrid"), &name("ColGrid")],
            &[&name("Grid")],
        ),
        BodyStep::new("Atan", &[&name("One")], &[&name("Quarter")]),
        BodyStep::new(
            "Mul",
            &[&name("Quarter"), &name("AngleScale")],
            &[&name("Omega")],
        ),
        BodyStep::new("Mod", &[&name("Grid"), &name("Length")], &[&name("Turn")]).int("fmod", 1),
        BodyStep::new("Mul", &[&name("Turn"), &name("Omega")], &[&name("Angle")]),
        BodyStep::new("CastLike", &[&name("Angle"), spec.input], &[&name("Typed")]),
        BodyStep::new("Cos", &[&name("Typed")], &[&name("CosBase")]),
        BodyStep::new("Sin", &[&name("Typed")], &[&name("SinBase")]),
    ]);
    steps.extend(exact_zero_steps(scope, spec));
    steps.extend(weight_steps(scope, spec, plan));
    steps
}

// the angle of an exact multiple of pi (or of pi / 2 for cos) is off by a float ulp, which leaves
// a spurious residue where the transform is exactly zero; the integer grid says where those are
fn exact_zero_steps(scope: &str, spec: &DftSpec<'_>) -> Vec<BodyStep> {
    let name = |local: &str| scoped(scope, local);
    alloc::vec![
        BodyStep::new("Add", &[&name("Grid"), &name("Grid")], &[&name("Half")]),
        BodyStep::new(
            "Mod",
            &[&name("Half"), &name("Length")],
            &[&name("HalfTurn")]
        )
        .int("fmod", 1),
        BodyStep::new(
            "Min",
            &[&name("HalfTurn"), &name("One")],
            &[&name("SinKeep")]
        ),
        BodyStep::new(
            "CastLike",
            &[&name("SinKeep"), spec.input],
            &[&name("SinMask")]
        ),
        BodyStep::new(
            "Mul",
            &[&name("SinBase"), &name("SinMask")],
            &[&name("SinRaw")]
        ),
        BodyStep::new("Add", &[&name("Half"), &name("Half")], &[&name("Quarter4")]),
        BodyStep::new(
            "Add",
            &[&name("Length"), &name("Length")],
            &[&name("Period")]
        ),
        BodyStep::new(
            "Mod",
            &[&name("Quarter4"), &name("Period")],
            &[&name("QuarterTurn")]
        )
        .int("fmod", 1),
        BodyStep::new(
            "Sub",
            &[&name("QuarterTurn"), &name("Length")],
            &[&name("QuarterGap")]
        ),
        BodyStep::new("Abs", &[&name("QuarterGap")], &[&name("QuarterSize")]),
        BodyStep::new(
            "Min",
            &[&name("QuarterSize"), &name("One")],
            &[&name("CosKeep")]
        ),
        BodyStep::new(
            "CastLike",
            &[&name("CosKeep"), spec.input],
            &[&name("CosMask")]
        ),
        BodyStep::new(
            "Mul",
            &[&name("CosBase"), &name("CosMask")],
            &[&name("CosRaw")]
        ),
    ]
}

// scales both tables: the inverse's 1 / length, and for the one-sided inverse the
// row weights min(k, 1) + min(|2k - length|, 1), which are 1 at the ends and 2 between
fn weight_steps(scope: &str, spec: &DftSpec<'_>, plan: &Plan) -> Vec<BodyStep> {
    let name = |local: &str| scoped(scope, local);
    if !spec.inverse {
        return alloc::vec![
            BodyStep::new("Identity", &[&name("CosRaw")], &[&name("Cos")]),
            BodyStep::new("Identity", &[&name("SinRaw")], &[&name("Sin")]),
        ];
    }
    let mut steps = Vec::new();
    let factor = if plan.real_output {
        steps.extend([
            BodyStep::new(
                "Add",
                &[&name("RowPos"), &name("RowPos")],
                &[&name("Double")],
            ),
            BodyStep::new("Sub", &[&name("Double"), &name("Length")], &[&name("Gap")]),
            BodyStep::new("Abs", &[&name("Gap")], &[&name("GapSize")]),
            BodyStep::new(
                "Min",
                &[&name("RowPos"), &name("One")],
                &[&name("Interior")],
            ),
            BodyStep::new(
                "Min",
                &[&name("GapSize"), &name("One")],
                &[&name("Nyquist")],
            ),
            BodyStep::new(
                "Add",
                &[&name("Interior"), &name("Nyquist")],
                &[&name("Weight")],
            ),
            BodyStep::new(
                "Unsqueeze",
                &[&name("Weight"), &name("AxesOne")],
                &[&name("WeightCol")],
            ),
            BodyStep::new(
                "Mul",
                &[&name("WeightCol"), &name("Reciprocal")],
                &[&name("Factor")],
            ),
        ]);
        name("Factor")
    } else {
        name("Reciprocal")
    };
    steps.extend([
        BodyStep::new("CastLike", &[&factor, spec.input], &[&name("FactorTyped")]),
        BodyStep::new(
            "Mul",
            &[&name("CosRaw"), &name("FactorTyped")],
            &[&name("Cos")],
        ),
        BodyStep::new(
            "Mul",
            &[&name("SinRaw"), &name("FactorTyped")],
            &[&name("Sin")],
        ),
    ]);
    steps
}

fn perm_forward(rank: usize, axis: usize) -> Vec<i64> {
    (0..rank - 1)
        .filter(|&dim| dim != axis)
        .chain([axis])
        .map(|dim| dim as i64)
        .collect()
}

fn perm_back(rank: usize, axis: usize) -> Vec<i64> {
    (0..rank)
        .map(|dim| match dim {
            _ if dim < axis => dim,
            _ if dim == axis => rank - 2,
            _ if dim < rank - 1 => dim - 1,
            _ => dim,
        } as i64)
        .collect()
}

fn permute(input: &str, output: &str, perm: &[i64]) -> BodyStep {
    let identity = perm
        .iter()
        .enumerate()
        .all(|(index, &dim)| index as i64 == dim);
    if identity {
        return BodyStep::new("Identity", &[input], &[output]);
    }
    BodyStep::new("Transpose", &[input], &[output]).ints("perm", perm)
}

// one real or imaginary part, cut to the table rows and moved so the transformed axis is last
fn part_steps(scope: &str, spec: &DftSpec<'_>, plan: &Plan, part: i64) -> Vec<BodyStep> {
    let name = |local: &str| scoped(scope, &format!("P{part}{local}"));
    let rank = spec.shape.len();
    let last = (rank - 1) as i64;
    alloc::vec![
        BodyStep::ints_constant(&name("Starts"), &[0, part]),
        BodyStep::ints_constant(&name("Ends"), &[plan.rows as i64, part + 1]),
        BodyStep::ints_constant(&name("Axes"), &[spec.axis as i64, last]),
        BodyStep::new(
            "Slice",
            &[spec.input, &name("Starts"), &name("Ends"), &name("Axes")],
            &[&name("Cut")],
        ),
        BodyStep::ints_constant(&name("Drop"), &[last]),
        BodyStep::new("Squeeze", &[&name("Cut"), &name("Drop")], &[&name("Flat")]),
        permute(
            &name("Flat"),
            &name("Moved"),
            &perm_forward(rank, spec.axis),
        ),
    ]
}

fn product(scope: &str, part: i64, table: &str, output: &str) -> BodyStep {
    let moved = scoped(scope, &format!("P{part}Moved"));
    BodyStep::new("MatMul", &[&moved, &scoped(scope, table)], &[output])
}

fn combine_steps(scope: &str, spec: &DftSpec<'_>, plan: &Plan) -> Vec<BodyStep> {
    let name = |local: &str| scoped(scope, local);
    let rank = spec.shape.len();
    let last = (rank - 1) as i64;
    let mut steps = alloc::vec![
        product(scope, 0, "Cos", &name("RealCos")),
        product(scope, 0, "Sin", &name("RealSin")),
        BodyStep::ints_constant(&name("NewLast"), &[last]),
    ];
    if plan.complex {
        steps.extend([
            product(scope, 1, "Cos", &name("ImagCos")),
            product(scope, 1, "Sin", &name("ImagSin")),
            BodyStep::new("Sub", &[&name("RealCos"), &name("ImagSin")], &[&name("Re")]),
        ]);
    } else {
        steps.push(BodyStep::new(
            "Identity",
            &[&name("RealCos")],
            &[&name("Re")],
        ));
    }
    steps.extend(finish_steps(scope, spec, plan));
    steps
}

fn finish_steps(scope: &str, spec: &DftSpec<'_>, plan: &Plan) -> Vec<BodyStep> {
    let name = |local: &str| scoped(scope, local);
    let rank = spec.shape.len();
    let back = perm_back(rank, spec.axis);
    let mut steps = alloc::vec![BodyStep::new(
        "Unsqueeze",
        &[&name("Re"), &name("NewLast")],
        &[&name("ReLast")]
    )];
    if plan.real_output {
        steps.push(permute(&name("ReLast"), spec.output, &back));
        return steps;
    }
    let imaginary = if plan.complex {
        BodyStep::new("Add", &[&name("RealSin"), &name("ImagCos")], &[&name("Im")])
    } else {
        BodyStep::new("Identity", &[&name("RealSin")], &[&name("Im")])
    };
    steps.extend([
        imaginary,
        BodyStep::new(
            "Unsqueeze",
            &[&name("Im"), &name("NewLast")],
            &[&name("ImLast")],
        ),
        BodyStep::new(
            "Concat",
            &[&name("ReLast"), &name("ImLast")],
            &[&name("Joined")],
        )
        .int("axis", (rank - 1) as i64),
        permute(&name("Joined"), spec.output, &back),
    ]);
    steps
}
