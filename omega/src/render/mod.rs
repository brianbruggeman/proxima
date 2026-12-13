//! Backend-neutral rendering of numeric layouts.
//!
//! The integer steps that decode and encode a [`proxima_numeric::float_layout::FloatLayout`] are
//! one algorithm; a [`Dialect`] spells them for a target language and a [`HardwareScalar`] names
//! the wide scalar the steps compute in. `msl::dialect::Msl` is the first dialect.
//!
//! Teaching pointer: `proxima_numeric::float_layout_codec::{decode, encode}` is the CPU algorithm
//! these functions render step for step. `docs/omega/08-the-ir.md` builds the IR a backend lowers
//! and says which of that lowering is already shared here and which is still per backend.

mod block;
mod block_quantize;
mod body_steps;
mod dialect;
mod dot;
mod elementwise;
mod fragment;
mod group_fold;
mod hardware;
mod layout;
mod leaf;
mod reduce;
mod refusal;
mod selection;
mod softmax_weights;

#[cfg(all(
    feature = "std",
    any(all(feature = "metal", target_os = "macos"), feature = "cuda-driver")
))]
pub(crate) use block::carried_format;
#[cfg(all(
    test,
    feature = "std",
    any(
        all(feature = "metal", target_os = "macos"),
        feature = "wgpu-backend",
        feature = "cuda-driver"
    )
))]
pub(crate) use block::packed_format;
pub use block::{
    RunLevelOutputs, element, lowers, read, run, run_admits, run_call, run_levels_call,
};
pub use block_quantize::{block_quantize, quantize_device};
pub use body_steps::{body_steps, epilogue_body_steps};
pub use dialect::{Dialect, Intrinsic};
pub use dot::dot_tile;
pub(crate) use elementwise::dimension_is_outermost;
pub use elementwise::elementwise;
pub use fragment::{FragmentShape, render_fragments};
pub use group_fold::{group_fold, lane_accumulate};
pub(crate) use hardware::HARDWARE_COUNT;
pub use hardware::{HardwareScalar, hardware_facts};
pub use layout::{load, store, store_nan_branch, unpack};
pub use leaf::{float_text, leaf};
pub use reduce::{
    accumulator_row, identity_init, lane_fold, lane_identity, lane_loop, ordered_fold,
    reduce_epilogue_value, reduce_epilogue_write, reduce_serial, scan,
};
pub use refusal::Refusal;
pub use selection::top_fraction_select;
pub use softmax_weights::cached_softmax_weights;
#[cfg(all(test, any(feature = "cuda", feature = "wgpu-backend")))]
pub(crate) use softmax_weights::sample_op as softmax_weights_sample_op;
