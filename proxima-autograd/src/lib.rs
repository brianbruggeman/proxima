//! Reverse-mode autodiff over a [`proxima_tensor`] program.
//!
//! There is no `Tensor<B, D>` value type here and no `Optimizer` trait —
//! the graph already IS the value (`proxima_tensor`'s own crate doc:
//! "there is no `Tensor` type... what writing it produces is a program"),
//! and Adam is nine elementwise nodes over existing `Op::Input` leaves,
//! not a method on anything. Four pieces:
//!
//! - [`adjoint::differentiate`] — the adjoint transform, `&[Op] -> Differentiated`,
//!   a pure synchronous function, not a [`proxima_primitives::pipe::Pipe`]
//!   (see that module's own doc for why forcing one would be wrong).
//! - [`activation::relu`] / [`activation::softmax`] / [`activation::sigmoid`]
//!   / [`activation::silu`] / [`activation::gelu`] — graph-building functions
//!   composing existing [`proxima_tensor::op::ScalarOp`]s, never a new
//!   variant.
//! - [`conv::conv2d`] / [`conv::conv1d`] — the same graph-building shape, `Conv2d` as a
//!   mask-composed sliding window (`Iota`/`Equal`/`Multiply`/`Reduce(Add)`,
//!   never a window-shaped `IndexMap`) feeding an ordinary
//!   `Elementwise(Multiply)` + `Reduce(Add)` matmul against the reshaped
//!   kernel — both already-differentiable primitives, so no new adjoint rule
//!   and, unlike a gather-built window, gradient keeps flowing through the
//!   image operand into whatever built it (see that module's own doc for why
//!   that matters for a stacked conv net).
//! - [`loss::mse`] / [`loss::cross_entropy`] / [`loss::softmax_cross_entropy`]
//!   — the same graph-building shape, for the scalar objective a training
//!   loop differentiates.
//! - [`norm::dropout`] / [`norm::batchnorm2d_train`] /
//!   [`norm::batchnorm2d_eval`] / [`norm::update_running_stats`] — the same
//!   graph-building shape again: an inverted-dropout composition over a
//!   caller-supplied 0/1 mask `Op::Input`, and train/eval batchnorm built
//!   from existing `Reduce`/elementwise nodes, batch statistics returned as
//!   graph outputs for the caller to persist across steps exactly like
//!   [`optimizer::adam_step`]'s `m`/`v`.
//! - [`optimizer::adam_step`] / [`optimizer::sgd_step`] /
//!   [`optimizer::rmsprop_step`] / [`optimizer::adamw_step`] — parameter
//!   updates as elementwise expressions over `(param, grad, ...)`.
//! - [`train::train_step`] / [`train::fit`] — the host-buffer bookkeeping a
//!   training loop repeats every step ([`proxima_tensor::cpu::evaluate_named_with_binder`]
//!   plus rebinding every updated buffer by name), as two free functions,
//!   `std`-only (see this module's own `# Tiers` section).
//! - `persist::save_state` / `persist::load_state` — [`train::State`]
//!   through `proxima_safetensors::write_complete`/`SafetensorsParser`,
//!   closing train -> checkpoint -> serve; `safetensors`-feature-gated (not
//!   an intra-doc link here on purpose -- the module does not exist in a
//!   default `cargo doc` build; see its own doc, built under the
//!   `safetensors` feature, for the real links and why `program: &[Op]` is
//!   the shape source).
//! - [`sparse::dedupe_and_sum_rows`] — the host-side scatter-add a gathered
//!   operand's adjoint (`adjoint::GatheredContribution`) needs applied back
//!   onto its full shape, `O(touched x row_len)` rather than the dense
//!   `O(vocab x touched)` mask composition `proxima-tensor` itself uses for
//!   a statically-known destination.
//!
//! Gradient-to-parameter binding is `Differentiated::gradient_of_named`
//! (dense) or `Differentiated::gathered_gradients_of_named` (a gathered
//! operand, e.g. an embedding table), both lookups over
//! [`proxima_tensor::op::Op::Input::name`] — the same name
//! [`proxima_tensor::cpu::evaluate_named_with_binder`] already binds by — not a second
//! tree structure next to the program.
//!
//! # Tiers
//!
//! [`adjoint`], [`activation`], [`conv`], `expr` (private), and [`sparse`] touch nothing but
//! `proxima-tensor`'s alloc-tier surface (`op`/`map`/`shape`/`error`) and
//! build under `--no-default-features --features alloc`: pure graph
//! construction and host-side buffer reduction, no evaluation. `sparse`
//! additionally touches nothing but `alloc::collections::BTreeMap`, so it
//! needs no new dependency to stay off the `O(n^2)` linear-scan path a
//! `Vec`-based dedupe would otherwise take.
//! [`optimizer::adam_step`]/[`optimizer::step_input`] are the same tier.
//! `optimizer::AdamConfig`'s `bon`/`conflaguration`/`serde` derive stack is
//! behind the `config` feature (std-gated, mirroring `proxima-tensor`'s own
//! `config` feature); running any of it — [`proxima_tensor::cpu::evaluate_named_with_binder`]
//! — needs `std`.

#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(not(any(feature = "std", feature = "alloc")))]
compile_error!(
    "proxima-autograd currently requires the `alloc` feature (or `std`, which implies \
     it) -- proxima-tensor's own op/map/shape modules need it"
);

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod activation;
pub mod adjoint;
mod affine_scatter;
pub mod conv;
pub mod error;
pub(crate) mod expr;
pub mod loss;
pub mod low_precision;
pub mod norm;
pub mod optimizer;
#[cfg(all(test, feature = "config"))]
mod optimizer_config;
// `save_state`/`load_state`: `train::State` through `proxima-safetensors`'s
// writer/parser -- see this module's own doc for why `State` stays
// shapeless and `program: &[Op]` is the shape source instead.
#[cfg(feature = "safetensors")]
pub mod persist;
pub mod sparse;
#[cfg(all(test, feature = "std"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod generic_lowering_grad;
// `evaluate_named` (proxima-tensor's own std-gated `cpu` module) is what
// `train_step` actually runs a compiled step through -- see this crate's own
// `std` feature doc for the same gate on `optimizer::AdamConfig`'s config
// derive stack.
#[cfg(feature = "std")]
pub mod train;

pub use error::AutogradError;
