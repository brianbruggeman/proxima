use alloc::vec::Vec;

use proxima_numeric::NumericFormat;
use proxima_tensor::{ContractionLimits, Executes, Form};

/// The formats `[tiled_gemm] early_formats` names, a comma separated list of format names. A name
/// no format answers to is dropped here and caught by the unit test below.
fn early_tiled_formats() -> Vec<NumericFormat> {
    crate::sized::TILED_GEMM_EARLY_FORMATS
        .split(',')
        .filter_map(|name| NumericFormat::from_name(name.trim()))
        .collect()
}

/// `base` plus the contraction forms the Metal renderer executes, with the dense
/// token minimum from `[tiled_gemm] min_tokens` (and `early_min_tokens` for the formats
/// `early_formats` names) and the gathered-weight minimum from `[grouped_gemm] min_tokens`,
/// read against the expected tokens per expert. The renderer's classifier and
/// `crate::metal::executes` both read these values, so what the binder admits and what the
/// emitter renders cannot drift.
#[must_use]
pub(crate) fn with_contraction_grants(base: Executes) -> Executes {
    let limits = ContractionLimits::new(
        crate::sized::TILED_GEMM_MIN_TOKENS,
        crate::sized::GROUPED_GEMM_MIN_TOKENS,
    )
    .with_early_tiled(
        &early_tiled_formats(),
        crate::sized::TILED_GEMM_EARLY_MIN_TOKENS,
    )
    .with_mma_operand(NumericFormat::from_name(crate::sized::METAL_MMA_OPERAND));
    let granted = base.with(Form::TiledContraction).with_contraction(limits);
    if cfg!(feature = "metal-grouped-gemm") {
        granted.with(Form::GroupedContraction)
    } else {
        granted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_configured_early_format_names_a_real_format() {
        let named = crate::sized::TILED_GEMM_EARLY_FORMATS
            .split(',')
            .filter(|name| !name.trim().is_empty())
            .count();

        assert_eq!(early_tiled_formats().len(), named);
        assert!(
            named > 0,
            "the sizing config names at least one early format"
        );
    }

    #[test]
    fn the_granted_limits_carry_the_early_minimum_for_exactly_the_configured_formats() {
        let limits = with_contraction_grants(Executes::BASE)
            .contraction
            .expect("the grant states contraction limits");
        let early = early_tiled_formats();

        for format in NumericFormat::ALL {
            let expected = if early.contains(&format) {
                crate::sized::TILED_GEMM_EARLY_MIN_TOKENS
            } else {
                crate::sized::TILED_GEMM_MIN_TOKENS
            };
            assert_eq!(limits.tiled_min_tokens_for(Some(&format)), expected);
        }
        assert_eq!(
            limits.tiled_min_tokens_for(None),
            crate::sized::TILED_GEMM_MIN_TOKENS
        );
    }
}
