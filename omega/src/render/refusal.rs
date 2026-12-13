//! The typed reasons a backend-neutral render declines a layout.

/// Why [`crate::render`] could not spell a layout; each variant names the property that failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Refusal {
    /// The element neither fills whole bytes nor divides a byte, and is too wide to straddle two.
    #[error("a {width}-bit element has no flat byte address")]
    NoFlatAddress { width: u8 },
    /// An integer layout's power-of-two scale is not a value of the wide scalar.
    #[error("the integer scale is not a value of the wide scalar")]
    ScaleUnrepresentable,
    /// The layout's code is wider than the word the wide scalar's steps are spelled in.
    #[error("a {width}-bit code is wider than the wide scalar's word")]
    CodeWiderThanWord { width: u8 },
    /// The dialect does not spell the wide row.
    #[error("the dialect does not spell the wide row")]
    NoWideScalar,
    /// The dialect has no integer type of this many bytes.
    #[error("the dialect has no {bytes}-byte integer")]
    NoIntegerOfWidth { bytes: u8 },
    /// The description contradicts itself, so no element address follows from it.
    #[error("the format description is malformed: {0}")]
    Malformed(&'static str),
    /// A run of this many elements would cross a scale run, a sub-block or the packed unit.
    #[error("a run of {count} elements crosses a scale unit of the format")]
    RunCrossesScaleUnit { count: u16 },
    /// The dialect does not spell this token of a shared kernel body.
    #[error("the dialect does not spell the {0}")]
    NoSpelling(&'static str),
    /// The shared reduce fold was asked to render an op that is not a reduce.
    #[error("the op is not a reduce")]
    NotAReduce,
    /// The shared leaf body was asked to render an op that is neither an iota nor a constant.
    #[error("the op is not a leaf")]
    NotALeaf,
    /// The shared block-quantize render was asked to render an op that is not a block quantize.
    #[error("the op is not a block quantize")]
    NotABlockQuantize,
    /// The shared top-fraction-select render was asked to render another op.
    #[error("the op is not a top fraction select")]
    NotATopFractionSelect,
    /// The shared cached-softmax-weights render was asked to render another op.
    #[error("the op is not a cached softmax weights")]
    NotACachedSoftmaxWeights,
    /// `lower` refused the block-quantize schedule, for the layout, word size or source density
    /// it names, or left it unwritten.
    #[error("the block quantize is refused: {0}")]
    BlockQuantizeRefused(&'static str),
}
