//! The one walk over a composed body's steps every backend declares them with.
//!
//! Teaching pointer: [`crate::epilogue::declare_steps`] names each step's arguments and hands back
//! the result name; this wrapper spells each expression with [`Dialect::scalar_op`] and each
//! statement with [`Dialect::declare`], so a dialect that spells those two has its body steps
//! (`docs/omega/08-the-ir.md`, section 6).

use alloc::format;
use alloc::string::String;

use proxima_tensor::ComposedBody;

use super::dialect::Dialect;
use super::refusal::Refusal;
use crate::epilogue::declare_steps;

/// Declare `body`'s steps in `source`, each at `indent`, reading `scratch[i]` and declaring
/// `step{k}`, and return the name holding the body's result.
///
/// # Errors
/// [`Refusal::NoSpelling`] when `dialect` does not spell one of the step ops; `source` is left as
/// it was.
pub fn body_steps<D: Dialect + ?Sized>(
    dialect: &D,
    source: &mut String,
    body: &ComposedBody,
    indent: &str,
    element_type: &str,
) -> Result<String, Refusal> {
    walk(
        dialect,
        source,
        body,
        indent,
        element_type,
        ("scratch", "step"),
    )
}

/// [`body_steps`] for a reduce epilogue: it reads `epi_scratch[i]` and declares `epi_step{k}`, so
/// the epilogue's own operand table never collides with the fold's.
///
/// # Errors
/// [`Refusal::NoSpelling`] when `dialect` does not spell one of the step ops; `source` is left as
/// it was.
pub fn epilogue_body_steps<D: Dialect + ?Sized>(
    dialect: &D,
    source: &mut String,
    body: &ComposedBody,
    indent: &str,
    element_type: &str,
) -> Result<String, Refusal> {
    walk(
        dialect,
        source,
        body,
        indent,
        element_type,
        ("epi_scratch", "epi_step"),
    )
}

fn walk<D: Dialect + ?Sized>(
    dialect: &D,
    source: &mut String,
    body: &ComposedBody,
    indent: &str,
    element_type: &str,
    (operand_prefix, step_prefix): (&str, &str),
) -> Result<String, Refusal> {
    let start = source.len();
    let mut refusal = None;
    let result = declare_steps(
        source,
        body,
        (operand_prefix, step_prefix, element_type),
        |op, args| {
            dialect.scalar_op(op, args).unwrap_or_else(|| {
                refusal = Some(Refusal::NoSpelling("scalar op"));
                String::new()
            })
        },
        |source, index, expr| {
            let name = format!("{step_prefix}{index}");
            let statement = dialect.declare(element_type, &name, expr);
            source.push_str(&format!("{indent}{statement}\n"));
        },
    );
    match refusal {
        Some(reason) => {
            source.truncate(start);
            Err(reason)
        }
        None => Ok(result),
    }
}
