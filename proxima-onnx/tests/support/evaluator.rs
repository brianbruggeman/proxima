//! The evaluator seam of the conformance runner. [`Evaluator`] has the
//! signature of [`proxima_tensor::cpu::evaluate_named_exact`], so the CPU
//! reference ([`cpu_reference`]) and any other backend that evaluates a lowered
//! program by names (omega's planned engines) run the same suite.
//!
//! An evaluator that declines a program, or an input it cannot be fed, answers
//! [`EvaluateFailure::Refused`]; the runner reports it as an error at the plan
//! stage, never as a failure and never through another evaluator.

use core::fmt;

use proxima_tensor::cpu::{Evaluated, TypedBuffer, evaluate_named_exact};
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{NodeId, Op, TensorError};

/// Why an evaluator returned no [`Evaluated`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvaluateFailure {
    /// The evaluator declined the program or a feed before running anything.
    Refused(String),
    /// The evaluator ran and failed.
    Failed(String),
}

impl fmt::Display for EvaluateFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(message) | Self::Failed(message) => formatter.write_str(message),
        }
    }
}

impl From<TensorError> for EvaluateFailure {
    fn from(source: TensorError) -> Self {
        Self::Failed(source.to_string())
    }
}

/// An evaluator in the shape of `evaluate_named_exact`: program, symbols, word
/// feeds by name, then the exactly typed feeds and the output nodes.
pub type Evaluator<'eval> = &'eval dyn Fn(
    &[Op],
    &[u64],
    &[(&str, &[ConstantLiteral])],
    (&[(&str, &TypedBuffer)], &[NodeId]),
) -> Result<Evaluated, EvaluateFailure>;

/// The CPU reference the suite is defined against.
///
/// # Errors
///
/// The evaluator's own error, as [`EvaluateFailure::Failed`].
pub fn cpu_reference(
    program: &[Op],
    symbols: &[u64],
    named: &[(&str, &[ConstantLiteral])],
    fed: (&[(&str, &TypedBuffer)], &[NodeId]),
) -> Result<Evaluated, EvaluateFailure> {
    evaluate_named_exact(program, symbols, named, fed).map_err(EvaluateFailure::from)
}

/// The capability a device plan lacks when an input is held past the word: card 198's ruling is
/// that a refusal names what the device cannot do, never a format.
pub const DEVICE_WITHOUT_TYPED_INPUT: &str =
    "the device has no typed input buffer, so an input held past the word cannot be bound";

/// Every feed as words, for an evaluator that binds words only: the named word
/// feeds, then each exactly typed feed read through its own element row.
///
/// # Errors
///
/// [`EvaluateFailure::Refused`] naming the input and the capability `lacking`
/// when a typed feed holds a value the word cannot carry exactly; a value is
/// never narrowed.
pub fn word_feeds(
    named: &[(&str, &[ConstantLiteral])],
    exact: &[(&str, &TypedBuffer)],
    lacking: &str,
) -> Result<Vec<(String, Vec<ConstantLiteral>)>, EvaluateFailure> {
    let held = named
        .iter()
        .map(|(name, words)| Ok(((*name).to_string(), words.to_vec())));
    let typed = exact
        .iter()
        .map(|(name, buffer)| exact_words(name, buffer, lacking));
    held.chain(typed).collect()
}

fn exact_words(
    name: &str,
    buffer: &TypedBuffer,
    lacking: &str,
) -> Result<(String, Vec<ConstantLiteral>), EvaluateFailure> {
    buffer
        .words_are_exact()
        .then(|| buffer.to_words())
        .flatten()
        .map(|words| (name.to_string(), words))
        .ok_or_else(|| EvaluateFailure::Refused(format!("input {name} is refused: {lacking}")))
}
