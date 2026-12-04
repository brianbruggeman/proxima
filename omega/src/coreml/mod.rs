//! The Core ML edge: the calls that leave the sans-IO pipes.
//!
//! [`compile`] runs `xcrun coremlcompiler` on the
//! [`MilPackage`](proxima_mil::writer::MilPackage) `proxima_mil::writer::write_lowered` produced,
//! as `plan_named` is the edge to Metal.

pub mod compile;
