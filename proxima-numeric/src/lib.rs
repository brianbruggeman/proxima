//! `proxima-numeric` is the one place this workspace defines, describes or converts a number.
//!
//! Nothing here is a re-export and nothing outside this crate declares a numeric type: a format
//! that another crate needs, that crate depends on this one to name.
//!
//! Three representations, one per kind of storage:
//!
//! - [`FloatLayout`] — one number per value, as exponent width, mantissa width, special-value
//!   policy, bias and sign encoding. This workspace's `llvm::fltSemantics`. The arithmetic over
//!   it is [`float_layout_codec`].
//! - [`BlockLayout`] — a run of codes under a shared scale, with the exact bit planes, sub-block
//!   scales and mixed-radix codes that a block format needs.
//! - [`LevelFormat`] — a run of codes whose value is an explicit level set rather than the code's
//!   own layout: ternary, IQ4_NL's trained ladder, and the IQ magnitude codebooks.
//!
//! [`NumericFormat`] unites the three; [`decode::decode_blocks`] is the one place they become numbers;
//! [`encode::encode_blocks`] is the inverse; [`Numeric`] is the value that carries a format so one
//! call converts across any two of them; [`convert`] is where a value narrows into one with a named
//! rounding and overflow policy; [`DType`], [`NumericPolicy`] and [`Numerics`] are the numeric
//! decisions a tensor operation and a serving plan carry.
//!
//! Teaching pointer: start at [`NumericFormat::ALL`] to see every format this workspace knows,
//! then [`Numeric::decode`] and [`Numeric::to`] for the conversion surface. The per-format routines
//! in `proxima-gguf::quant::*` are the incumbents this crate is checked against.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![deny(rustdoc::broken_intra_doc_links, rustdoc::private_intra_doc_links)]
// an eager `ok_or(f())` ran a linear format-name scan per decoded element; build errors lazily
#![deny(clippy::or_fun_call)]
// The wire format constants keep the sidecar's own variant spellings (`Q4K`, `Iq1S`, `Mxfp4`,
// `Float16`): renaming them to upper case would rewrite 2600 call sites and every on-disk tag
// spelling for no gain.
#![expect(
    non_upper_case_globals,
    reason = "the format constants keep the wire enum's variant spellings by design"
)]

#[cfg(test)]
extern crate std;

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod block_codec;
pub mod block_layout;
/// The historical name for [`crate::NumericFormat`], kept so an existing call site reads
/// `Codec::Q4_0` while there is still exactly one type and one constant table.
pub mod codec {
    pub use crate::format::NumericFormat as Codec;
}
#[cfg(feature = "alloc")]
pub mod compare;
pub mod convert;
pub mod decode;
pub mod decode_plan;
pub mod decode_run;
pub mod dtype;
pub mod encode;
pub mod encode_rule;
pub mod error;
pub mod fit_scalar;
pub mod float_layout;
pub mod float_layout_codec;
pub mod flow_match;
pub mod format;
pub mod format_codec;
pub mod format_id;
pub mod fused;
pub mod int8_dot;
pub mod lane;
pub mod lane_run;
mod layout_exactness;
mod narrow_fields;
pub mod numeric;
pub mod numerics;
#[cfg(feature = "alloc")]
pub mod packed_rows;
pub mod range_fit;
pub mod rng;
pub mod row_block;
pub mod run_plan;
pub mod schedule;
pub mod sized;
mod symmetric_fit;
pub mod tables;
mod two_level;
pub mod value;
pub mod wide;

pub use block_layout::{BlockLayout, Coded, Field, Plane, SubFit, SubSearch};
pub use convert::{Overflow, Rounding, narrow_to_format, narrow_to_layout};
pub use decode::{decode_block, decode_blocks, decode_scalar, encode_scalar};
pub use decode_plan::DecodePlan;
pub use dtype::DType;
pub use encode::{encode_blocks, reach};
pub use encode_rule::{
    CodeClamp, CodeRounding, EncodeRule, FitError, FitWeighting, RangeFit, ScaleArithmetic,
    ScaleRounding, ScaleStatistic, StoredMin, SubRule,
};
pub use error::NumericError;
pub use float_layout::{FloatLayout, SignEncoding, Specials};
pub use flow_match::{EmpiricalMu, FlowMatchSchedule};
pub use format::{LevelFormat, LevelTable, NumericFormat};
pub use format_codec::FormatCodec;
pub use format_id::FormatId;
pub use int8_dot::{Int8DotShape, int8_dot_shape, level_exact_in};
pub use lane::all_lanes_mask;
pub use numeric::{NumericPolicy, NumericRewrite, admit, dense_matmul_uses_bf16_tiles};
pub use numerics::Numerics;
#[cfg(feature = "alloc")]
pub use packed_rows::PackedRows;
pub use rng::{Mt19937, Philox, RngError, RngKind};
pub use row_block::{RowBlockShape, row_block_shape};
pub use schedule::{Schedule, ScheduleError, StepRule, euler_step, step};
pub use value::Numeric;
