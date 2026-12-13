//! The kernels of `op_svm_helper.py:52-68` as [`BodyStep`] lists over ops that already lower.
//!
//! `POLY` is `(gamma * <a,b> + coef0) ** degree`, `SIGMOID` is `tanh(gamma * <a,b> + coef0)`,
//! `RBF` is `exp(-gamma * sum((a-b)^2))` and `LINEAR` is `<a,b>`. The degree is
//! `int(kernel_params[2])` (`:42`), so it truncates. Degrees 0, 1 and 2 lower: a lone multiply
//! rounds once, as a correctly rounded power does. A larger or negative degree needs the power
//! taken at a wider precision than the scores, and no source of that element type exists in
//! the lowering yet, so those degrees are refused by name.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::op::ConstantLiteral;

use super::LowerError;
use super::function::BodyStep;
use super::ml::scope_name;
use super::string_tensor::refuse;
use crate::messages::NodeProto;

const FAMILY: &str = "svm";

#[derive(Clone, Copy, PartialEq)]
pub(super) enum KernelKind {
    Linear,
    Poly,
    Sigmoid,
    Rbf,
}

pub(super) struct Kernel {
    pub(super) kind: KernelKind,
    gamma: ConstantLiteral,
    coef0: ConstantLiteral,
    degree: i64,
}

impl Kernel {
    pub(super) fn read(
        node: &NodeProto<'_>,
        (kind_name, params): (&[u8], &[ConstantLiteral]),
    ) -> Result<Self, LowerError> {
        let kind = kind_of(node, kind_name)?;
        let (gamma, coef0, degree) = match params {
            [] => (0.0, 0.0, 0),
            [gamma, coef0, degree, ..] => (*gamma, *coef0, *degree as i64),
            _ => {
                let reason = format!("kernel_params has {} entries, not 3", params.len());
                return Err(refuse(node, reason));
            }
        };
        let kernel = Self {
            kind,
            gamma,
            coef0,
            degree,
        };
        kernel.refuse_degree(node)?;
        Ok(kernel)
    }

    fn refuse_degree(&self, node: &NodeProto<'_>) -> Result<(), LowerError> {
        if self.kind != KernelKind::Poly || (0..=2).contains(&self.degree) {
            return Ok(());
        }
        let sign = if self.degree < 0 { "negative " } else { "" };
        let reason = format!(
            "kernel POLY with {sign}degree {} needs a wide-precision power, which lowers once the wide element type has a source; degrees 0, 1 and 2 lower",
            self.degree
        );
        Err(refuse(node, reason))
    }
}

fn kind_of(node: &NodeProto<'_>, named: &[u8]) -> Result<KernelKind, LowerError> {
    match named.to_ascii_lowercase().as_slice() {
        b"" | b"linear" => Ok(KernelKind::Linear),
        b"poly" => Ok(KernelKind::Poly),
        b"sigmoid" => Ok(KernelKind::Sigmoid),
        b"rbf" => Ok(KernelKind::Rbf),
        _ => {
            let shown = String::from_utf8_lossy(named);
            Err(refuse(
                node,
                format!("kernel_type {shown:?} is not LINEAR, POLY, RBF or SIGMOID"),
            ))
        }
    }
}

/// A scalar constant carried at the element type of `input`.
pub(super) fn like_steps(
    node: &NodeProto<'_>,
    (local, value): (&str, ConstantLiteral),
    input: &str,
) -> [BodyStep; 2] {
    let raw = scope_name(node, FAMILY, &format!("{local}Raw"));
    let named = scope_name(node, FAMILY, local);
    [
        BodyStep::float_constant(&raw, value),
        BodyStep::new("CastLike", &[&raw, input], &[&named]),
    ]
}

pub(super) fn shared_steps(kernel: &Kernel, node: &NodeProto<'_>, input: &str) -> Vec<BodyStep> {
    let mut steps = Vec::new();
    steps.extend(like_steps(node, ("One", 1.0), input));
    match kernel.kind {
        KernelKind::Poly | KernelKind::Sigmoid => {
            steps.extend(like_steps(node, ("Gamma", kernel.gamma), input));
            steps.extend(like_steps(node, ("Coef0", kernel.coef0), input));
        }
        KernelKind::Rbf => steps.extend(like_steps(node, ("NegGamma", -kernel.gamma), input)),
        KernelKind::Linear => {}
    }
    steps
}

/// Steps leaving the kernel of `input` against one support vector in `output`, shape `[N, 1]`.
pub(super) fn support_steps(
    kernel: &Kernel,
    node: &NodeProto<'_>,
    (input, index): (&str, usize),
    (vector, output): (&[ConstantLiteral], &str),
) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, FAMILY, &format!("{local}{index}"));
    let mut steps = column_steps(kernel, node, (input, index), vector);
    steps.extend(match kernel.kind {
        KernelKind::Rbf => rbf_steps(node, (input, index), output),
        KernelKind::Linear => alloc::vec![BodyStep::new(
            "MatMul",
            &[input, &name("Column")],
            &[output]
        )],
        KernelKind::Poly | KernelKind::Sigmoid => {
            scaled_steps(kernel, node, (input, index), output)
        }
    });
    steps
}

fn column_steps(
    kernel: &Kernel,
    node: &NodeProto<'_>,
    (input, index): (&str, usize),
    vector: &[ConstantLiteral],
) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, FAMILY, &format!("{local}{index}"));
    let shape: [i64; 2] = match kernel.kind {
        KernelKind::Rbf => [1, vector.len() as i64],
        _ => [vector.len() as i64, 1],
    };
    alloc::vec![
        BodyStep::floats_constant(&name("SupportRaw"), vector),
        BodyStep::new(
            "CastLike",
            &[&name("SupportRaw"), input],
            &[&name("Support")]
        ),
        BodyStep::ints_constant(&name("Dims"), &shape),
        BodyStep::new(
            "Reshape",
            &[&name("Support"), &name("Dims")],
            &[&name("Column")]
        ),
    ]
}

fn rbf_steps(node: &NodeProto<'_>, (input, index): (&str, usize), output: &str) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, FAMILY, &format!("{local}{index}"));
    let neg_gamma = scope_name(node, FAMILY, "NegGamma");
    alloc::vec![
        BodyStep::new("Sub", &[input, &name("Column")], &[&name("Diff")]),
        BodyStep::new("Mul", &[&name("Diff"), &name("Diff")], &[&name("Square")]),
        BodyStep::new("ReduceSum", &[&name("Square")], &[&name("Total")])
            .ints("axes", &[1])
            .int("keepdims", 1),
        BodyStep::new("Mul", &[&neg_gamma, &name("Total")], &[&name("Exponent")]),
        BodyStep::new("Exp", &[&name("Exponent")], &[output]),
    ]
}

fn scaled_steps(
    kernel: &Kernel,
    node: &NodeProto<'_>,
    (input, index): (&str, usize),
    output: &str,
) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, FAMILY, &format!("{local}{index}"));
    let mut steps = shift_steps(node, (input, index));
    steps.extend(match kernel.kind {
        KernelKind::Sigmoid => alloc::vec![BodyStep::new("Tanh", &[&name("Shifted")], &[output])],
        _ => power_steps(kernel.degree, node, index, output),
    });
    steps
}

fn shift_steps(node: &NodeProto<'_>, (input, index): (&str, usize)) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, FAMILY, &format!("{local}{index}"));
    let shared = |local: &str| scope_name(node, FAMILY, local);
    alloc::vec![
        BodyStep::new("MatMul", &[input, &name("Column")], &[&name("Dot")]),
        BodyStep::new("Mul", &[&name("Dot"), &shared("Gamma")], &[&name("Scaled")]),
        BodyStep::new(
            "Add",
            &[&name("Scaled"), &shared("Coef0")],
            &[&name("Shifted")]
        ),
    ]
}

fn power_steps(degree: i64, node: &NodeProto<'_>, index: usize, output: &str) -> Vec<BodyStep> {
    let name = |local: &str| scope_name(node, FAMILY, &format!("{local}{index}"));
    let one = scope_name(node, FAMILY, "One");
    match degree {
        0 => alloc::vec![
            BodyStep::new(
                "Equal",
                &[&name("Shifted"), &name("Shifted")],
                &[&name("Same")]
            ),
            BodyStep::new("Where", &[&name("Same"), &one, &one], &[output]),
        ],
        1 => alloc::vec![BodyStep::new("Identity", &[&name("Shifted")], &[output])],
        _ => alloc::vec![BodyStep::new(
            "Mul",
            &[&name("Shifted"), &name("Shifted")],
            &[output]
        )],
    }
}
