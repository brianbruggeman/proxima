//! Why no int8 reader can read an activation held in a layout a block quantize produces.

#[cfg(feature = "cuda-driver")]
use proxima_numeric::block_layout::BlockLayout;
pub use proxima_tensor::Missing;
#[cfg(feature = "cuda-driver")]
use proxima_tensor::is_int8_run_layout;

/// Why no int8 reader (gemm, staged matvec, mma gemm) can read an activation held in `layout`.
#[cfg(feature = "cuda-driver")]
pub(crate) fn consumer_missing(layout: &BlockLayout) -> Result<(), Missing> {
    if is_int8_run_layout(layout) {
        return Ok(());
    }
    Err(Missing {
        piece: "an activation reader for this layout: the int8 gemm and staged matvec unpack int8 byte-run codes under an f16 scale with a stored sum (int8_gemm.rs activation_code_words)",
        file: file!(),
        line: line!(),
    })
}
