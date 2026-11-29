//! The dot product of two lane runs, spelled once for every dialect.
//!
//! Teaching pointer: this is the IR's one `Reduce(Add)` over an `Elementwise(Multiply)` body
//! (`docs/omega/08-the-ir.md`), chunked four lanes at a time. A dialect with a vector dot spells it
//! through [`Dialect::dot`]; one without falls back to the [`Intrinsic::Fma`] chain.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::dialect::{Dialect, Intrinsic};
use super::hardware::HardwareScalar;

const CHUNK: usize = 4;

/// `accumulator` plus the dot of `left[0..count]` and `right[0..count]`, one statement per line.
///
/// Each chunk of up to four lanes is the dialect's own vector dot in `row`; a lone remainder lane,
/// or a dialect with no vector dot, accumulates through the fused multiply-add intrinsic.
#[must_use]
pub fn dot_tile<D: Dialect>(
    dialect: &D,
    row: HardwareScalar,
    left: &str,
    right: &str,
    count: usize,
    accumulator: &str,
) -> String {
    let mut text = String::new();
    let mut start = 0;
    while start < count {
        let width = (count - start).min(CHUNK);
        let lefts: Vec<String> = (start..start + width)
            .map(|lane| format!("{left}[{lane}]"))
            .collect();
        let rights: Vec<String> = (start..start + width)
            .map(|lane| format!("{right}[{lane}]"))
            .collect();
        let left_refs: Vec<&str> = lefts.iter().map(String::as_str).collect();
        let right_refs: Vec<&str> = rights.iter().map(String::as_str).collect();
        match (width >= 2)
            .then(|| dialect.dot(row, &left_refs, &right_refs))
            .flatten()
        {
            Some(dot) => text.push_str(&format!("{accumulator} += {dot};\n")),
            None => {
                for (lane_left, lane_right) in left_refs.iter().zip(&right_refs) {
                    let fma =
                        dialect.intrinsic(Intrinsic::Fma, &[lane_left, lane_right, accumulator]);
                    text.push_str(&format!("{accumulator} = {fma};\n"));
                }
            }
        }
        start += width;
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "cuda")]
    use crate::backend::cuda::dialect::Cuda;
    #[cfg(feature = "wgpu-backend")]
    use crate::backend::wgpu::dialect::Wgsl;
    #[cfg(feature = "cuda")]
    use crate::cuda::target::Target;
    use crate::msl::dialect::Msl;

    fn wide<D: Dialect>(dialect: &D) -> HardwareScalar {
        HardwareScalar::widest(dialect).expect("the dialect spells a wide row")
    }

    #[test]
    fn msl_eight_lanes_are_two_four_wide_dots_over_both_halves() {
        let row = wide(&Msl);
        let name = Msl.scalar(row).expect("msl spells the wide row");

        let text = dot_tile(&Msl, row, "levels", "(acts + c * 8)", 8, "raw_acc");

        let first = format!(
            "raw_acc += dot({name}4(levels[0], levels[1], levels[2], levels[3]), {name}4((acts + c * 8)[0], (acts + c * 8)[1], (acts + c * 8)[2], (acts + c * 8)[3]));"
        );
        let second = format!(
            "raw_acc += dot({name}4(levels[4], levels[5], levels[6], levels[7]), {name}4((acts + c * 8)[4], (acts + c * 8)[5], (acts + c * 8)[6], (acts + c * 8)[7]));"
        );
        assert_eq!(text.lines().collect::<Vec<_>>(), [first, second]);
    }

    #[test]
    fn msl_six_lanes_are_a_four_wide_dot_then_a_two_wide_dot() {
        let row = wide(&Msl);
        let name = Msl.scalar(row).expect("msl spells the wide row");

        let text = dot_tile(&Msl, row, "x", "y", 6, "acc");

        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].starts_with(&format!("acc += dot({name}4(x[0]")));
        assert_eq!(
            lines[1],
            format!("acc += dot({name}2(x[4], x[5]), {name}2(y[4], y[5]));")
        );
    }

    #[test]
    fn msl_a_lone_remainder_lane_is_one_fma() {
        let row = wide(&Msl);

        let text = dot_tile(&Msl, row, "x", "y", 5, "acc");

        assert_eq!(text.lines().last(), Some("acc = fma(x[4], y[4], acc);"));
        assert_eq!(text.lines().count(), 2);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_eight_lanes_are_eight_fma_lines() {
        let cuda = Cuda {
            target: Target::CUDA,
        };
        let row = wide(&cuda);

        let text = dot_tile(&cuda, row, "levels", "acts", 8, "raw_acc");

        assert_eq!(text.lines().count(), 8);
        assert!(
            text.lines()
                .all(|line| line.starts_with("raw_acc = fma(levels["))
        );
        assert!(text.contains("raw_acc = fma(levels[7], acts[7], raw_acc);"));
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn wgsl_four_lanes_are_a_vec4_dot() {
        let wgsl = Wgsl::default();
        let row = wide(&wgsl);
        let name = wgsl.scalar(row).expect("wgsl spells the wide row");

        let text = dot_tile(&wgsl, row, "x", "y", 4, "acc");

        assert!(text.contains(&format!("dot(vec4<{name}>(")), "{text}");
    }
}
