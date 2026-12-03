//! The Metal kernel cache key of the tiled GEMM fixture, pinned per codec, token count and
//! operator knob before the switches move into `lower`. Set `PROXIMA_WRITE_TILED_KEY_GOLDEN`
//! to re-record `tiled_key_golden.txt`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::emit_and_classify::tiled_gemm_format_switched_off;
use super::tests::tiled_gemm_op;
use super::*;
use crate::fixture_format::reading_packed;

const GOLDEN: &str = include_str!("tiled_key_golden.txt");
const WRITE_VAR: &str = "PROXIMA_WRITE_TILED_KEY_GOLDEN";
const REDUCTION: u32 = 256;
const FEATURES: u32 = 4;

pub(super) fn switched_off_label() -> Option<String> {
    let off = EmitKnobs::default().with_tiled_gemm_q4_0(false);
    Codec::every()
        .find(|codec| tiled_gemm_format_switched_off(&off, *codec))
        .map(|switched| format!("{switched:?}").to_lowercase())
}

pub(super) fn knob_cells(codec: Codec, switched: &str) -> Vec<(String, EmitKnobs)> {
    let own = alloc::vec![codec_cache_key(codec)];
    let other = alloc::vec![String::from("not_a_codec")];
    alloc::vec![
        (String::from("default"), EmitKnobs::default()),
        (
            format!("{switched}_off"),
            EmitKnobs::default().with_tiled_gemm_q4_0(false)
        ),
        (
            String::from("disable_own"),
            EmitKnobs::default().with_tiled_gemm_disable(own.clone())
        ),
        (
            String::from("disable_other"),
            EmitKnobs::default().with_tiled_gemm_disable(other)
        ),
        (
            String::from("unsafe_expert"),
            EmitKnobs::default().with_enable_unsafe_metal_expert_sources(true),
        ),
        (
            format!("{switched}_off_and_disable_own"),
            EmitKnobs::default()
                .with_tiled_gemm_q4_0(false)
                .with_tiled_gemm_disable(own),
        ),
    ]
}

fn token_cells() -> [u32; 3] {
    let minimum = crate::sized::TILED_GEMM_MIN_TOKENS as u32;
    [minimum - 1, minimum, 512]
}

fn render_cell(codec: Codec, tokens: u32, knobs: &EmitKnobs) -> String {
    let bound = tiled_gemm_op(tokens, REDUCTION, FEATURES);
    let weight = bound.operands()[0].0;
    let packed = reading_packed(bound, weight, codec);
    match kernel_cache_key_with_knobs(&packed, NumericPolicy::default(), knobs) {
        Ok(key) => key,
        Err(reason) => format!("refused {reason:?}"),
    }
}

fn render_all(switched: &str) -> String {
    let mut text = String::new();
    for codec in Codec::every().filter(|codec| codec.packed_len(REDUCTION as usize).is_some()) {
        for tokens in token_cells() {
            for (label, knobs) in knob_cells(codec, switched) {
                let key = render_cell(codec, tokens, &knobs);
                text.push_str(&format!("{codec:?} tokens={tokens} knobs={label} {key}\n"));
            }
        }
    }
    text
}

#[test]
fn the_tiled_kernel_cache_key_of_every_codec_token_count_and_knob_equals_the_recorded_text() {
    let switched = switched_off_label().expect("the tiled switch turns one format off");
    let rendered = render_all(&switched);
    if std::env::var_os(WRITE_VAR).is_some() {
        std::fs::write(
            concat!(env!("CARGO_MANIFEST_DIR"), "/src/msl/tiled_key_golden.txt"),
            &rendered,
        )
        .expect("write golden");
        return;
    }
    let first = rendered
        .lines()
        .zip(GOLDEN.lines())
        .position(|(left, right)| left != right);
    assert_eq!(
        first,
        None,
        "first differing line (0-based); rendered {} lines, golden {}",
        rendered.lines().count(),
        GOLDEN.lines().count()
    );
    assert!(rendered == GOLDEN, "the texts differ past the shared lines");
    assert!(rendered.lines().count() > 0, "the golden has rows");
    assert!(
        rendered.contains("_tgq0"),
        "at least one key folds the q4_0 switch token"
    );
}
