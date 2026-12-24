//! Metal-vs-CPU parity for the partial-rotary pass plane
//! (`render_cached_attention`'s own doc, `omega/src/msl.rs`): qwen35's real
//! per-head shape (`kv_heads` 2, `group` 8 -> 16 query heads, `attn_head_dim`
//! 256, `rotary_dim` 64 -> 192-wide un-rotated pass plane) is the one caller
//! today whose fused `BoundOpKind::CachedAttention` carries the trailing
//! `pass_query`/`pass_cached_key`/`pass_new_key` operands
//! (`BoundOpKind::CachedAttention`'s own doc). Run at two capacities -- 40
//! keys with 3 trailing rows padded past the real 37-row `cached_len`
//! (exercises the padding mask on a short context) and 512 keys with no
//! padding (exercises a context past the split-at-scale knee under the
//! production numeric policy) -- because a kernel that only reads the
//! compiled bucket extent instead of the runtime `cached_len` would only
//! diverge once padding is nonzero, the same argument
//! `cached_attention_coop_load_parity.rs` already makes for the full-rotary
//! case.

#![cfg(all(
    feature = "metal",
    feature = "cached-attention-streaming",
    target_os = "macos"
))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use omega::CachedAttentionForm;
use proxima_numeric::NumericPolicy;
use proxima_tensor::{BoundOpKind, bind};

mod support;
use support::{
    as_named_blocks, evaluate_gpu_oracle, production_numeric_policy,
    qwen35_partial_rotary_forward_fixture, partial_rotary_fixture,
};

/// Shared body: binds the fixture, asserts the fusion actually carries the
/// pass-plane operand count `BoundOpKind::CachedAttention`'s own doc
/// describes (twelve: eight base sources, the runtime `cached_len`, and the
/// three pass-plane sources), then runs CPU and Metal against the same
/// named-block data and compares the fused output within `1e-5` relative
/// error. The CPU arm is `evaluate_gpu_oracle` (flash narrowing granted) because
/// Metal runs the f32 online attention, not llama.cpp's f16 flash arithmetic
/// the CPU binds by default -- the CPU fused path is itself proven against an f64 reference
/// (`proxima_tensor::bind`'s own `qwen35_partial_rotary_dense_attention_
/// matches_an_independent_f64_reference`), so this test's job is only to
/// prove the Metal kernel agrees with that already-proven CPU path.
fn assert_partial_rotary_parity_at(cached_extent: u64, cached_len: u64, policy: NumericPolicy) {
    let (program, symbols, roots, owned) =
        qwen35_partial_rotary_forward_fixture(1, cached_extent, cached_len);
    let named = as_named_blocks(&owned);

    let shapes =
        proxima_tensor::infer(&program, &symbols).expect("qwen35 partial-rotary fixture infers");
    let resolved =
        bind(&program, &shapes, &roots, policy).expect("qwen35 partial-rotary fixture binds");
    let fused = resolved
        .iter()
        .find(|bound| matches!(bound.kind, BoundOpKind::CachedAttention { .. }))
        .expect("the qwen35 chain fuses into a CachedAttention op");
    let BoundOpKind::CachedAttention {
        rotary_dim,
        head_dim,
        ..
    } = &fused.kind
    else {
        unreachable!("just matched CachedAttention above");
    };
    assert_eq!(*rotary_dim, 64, "qwen35's own rotary width");
    assert_eq!(*head_dim, 256, "qwen35's own full head width");
    assert_eq!(
        fused.operands().len(),
        12,
        "cached_extent={cached_extent} cached_len={cached_len}: partial rotary must carry the \
         eight base sources, the runtime cached_len, and the three pass-plane sources"
    );

    let cpu = evaluate_gpu_oracle(&program, &symbols, &named, &roots);

    let plan = omega::plan_named(&program, &symbols, &named, &roots, policy)
        .expect("metal plans the qwen35 partial-rotary program");
    let metal = omega::execute_plan_named(&plan, &named)
        .expect("metal runs the qwen35 partial-rotary program on a real device");

    let expected = cpu.root();
    let actual = metal.root();
    assert_eq!(
        actual.len(),
        expected.len(),
        "cached_extent={cached_extent} cached_len={cached_len}"
    );

    let max_magnitude = expected
        .iter()
        .map(|value| value.abs())
        .fold(0.0f32, f32::max);
    let max_diff = expected
        .iter()
        .zip(actual.iter())
        .map(|(want, got)| (want - got).abs())
        .fold(0.0f32, f32::max);
    let relative = max_diff / max_magnitude.max(f32::MIN_POSITIVE);
    eprintln!(
        "partial-rotary parity: cached_extent={cached_extent} cached_len={cached_len} \
         max_diff={max_diff} max_magnitude={max_magnitude} relative={relative}"
    );
    assert!(
        relative < 1e-5,
        "cached_extent={cached_extent} cached_len={cached_len}: metal disagrees with cpu on the \
         partial-rotary fused root: relative={relative} max_diff={max_diff}"
    );
}

#[test]
fn forty_keys_with_three_padded_rows_holds_partial_rotary_parity() {
    assert_partial_rotary_parity_at(40, 37, production_numeric_policy());
}

/// ROW 388: previously blew Metal's 32768-byte `threadgroup` ceiling --
/// `head_dim=256`/`query_groups=8` at the shape-independent compiled cap (4)
/// declares `8 * 4 * (256 + 2) * 4 = 33024` bytes of `shared_m`/`shared_l`/
/// `shared_o`, past the driver's own `maxThreadgroupMemoryLength` and a hard
/// `CompileFailed`. `msl::effective_context_chunk_cap` now clamps the
/// compiled cap down per-shape (`query_groups`/`head_dim`) to whatever the
/// 32768-byte budget actually admits -- 3 for this shape, `8 * 3 * 258 * 4 =
/// 24768` bytes -- so this cell compiles and this test asserts parity holds
/// past the split knee at the clamped chunk count too.
#[test]
fn five_hundred_twelve_keys_holds_partial_rotary_parity_past_the_split_knee() {
    assert_partial_rotary_parity_at(512, 512, production_numeric_policy());
}

/// `NumericPolicy::default()` (bit-exact) never admits `ContextSplitMerge`
/// or `TreeReduce` -- pinning it here proves the sequential fallback
/// (`render_cached_attention`'s own doc on why partial rotary forces
/// `block_width <= 1`) is correct on its own, independent of whichever
/// policy production actually runs under.
#[test]
fn forty_keys_holds_partial_rotary_parity_under_bit_exact() {
    assert_partial_rotary_parity_at(40, 37, NumericPolicy::default());
}

/// The MMA form a partial-rotary cell must take: the decode split below the row-tiled tile, the
/// row-tiled form from it up.
#[derive(Clone, Copy, Debug)]
enum Form {
    DecodeSplit,
    RowTiled,
}

fn form_matches(form: Option<CachedAttentionForm>, expected: Form) -> bool {
    matches!(
        (form, expected),
        (Some(CachedAttentionForm::TwoRangeDecodeSplit { .. }), Form::DecodeSplit)
            | (Some(CachedAttentionForm::TwoRangeRowTiled { .. }), Form::RowTiled)
    )
}

/// Binds the qwen35 partial-rotary program (kv_heads 2, `group` query heads per kv head, head 256, rotary 64) at `rows`
/// new rows over a cache of `cached_extent` rows of which `cached_len` are live, asserts the lowered fused op takes
/// `expected`, then compares Metal against the CPU oracle over every root and reports the worst absolute error.
fn assert_form_and_parity(rows: u64, group: u32, cached_extent: u64, cached_len: u64, expected: Form) {
    check_shape::<256, 64>(rows, group, cached_extent, cached_len, expected);
}

#[test]
fn split_decode_handles_odd_vector_counts_in_each_rotary_plane() {
    check_shape::<16, 8>(3, 2, 32, 29, Form::DecodeSplit);
    check_shape::<64, 24>(1, 4, 40, 37, Form::DecodeSplit);
}

fn check_shape<const HEAD: u32, const ROTARY: u32>(
    rows: u64, group: u32, cached_extent: u64, cached_len: u64, expected: Form,
) {
    let policy = production_numeric_policy();
    let (program, symbols, roots, owned) =
        partial_rotary_fixture::<HEAD, ROTARY>(rows, cached_extent, cached_len, group);
    let named = as_named_blocks(&owned);
    let cell = format!("rows={rows} group={group} extent={cached_extent} live={cached_len}");

    let shapes = proxima_tensor::infer(&program, &symbols).expect("the partial-rotary fixture infers");
    let mut bound = bind(&program, &shapes, &roots, policy).expect("the partial-rotary fixture binds");
    omega::lower(&mut bound, policy, &omega::msl::executes());
    let forms: Vec<_> = bound
        .iter()
        .filter(|op| matches!(op.kind, BoundOpKind::CachedAttention { .. }))
        .map(|op| op.attention_form)
        .collect();
    assert_eq!(forms.len(), 1, "{cell}: one fused attention op, got {forms:?}");
    assert!(form_matches(forms[0], expected), "{cell}: expected {expected:?}, lowered {:?}", forms[0]);

    let cpu = evaluate_gpu_oracle(&program, &symbols, &named, &roots);
    let plan = omega::plan_named(&program, &symbols, &named, &roots, policy)
        .expect("metal plans the partial-rotary program: a refusal is a missing MMA fit");
    let metal = omega::execute_plan_named(&plan, &named).expect("metal runs the partial-rotary program");

    let (expected_root, actual_root) = (cpu.root(), metal.root());
    assert!(!expected_root.is_empty(), "{cell}: an empty root compares nothing");
    assert_eq!(actual_root.len(), expected_root.len(), "{cell}");
    let magnitude = expected_root
        .iter()
        .map(|value| value.abs())
        .reduce(|left, right| left.max(right))
        .expect("a non-empty root has a magnitude");
    let max_abs = expected_root
        .iter()
        .zip(actual_root.iter())
        .map(|(want, got)| (want - got).abs())
        .reduce(|left, right| left.max(right))
        .expect("a non-empty root has a difference");
    eprintln!("partial-rotary form parity: {cell} form={:?} max_abs_err={max_abs} magnitude={magnitude}", forms[0]);
    assert!(magnitude > 0.0, "{cell}: an all-zero root compares nothing");
    assert!(max_abs / magnitude < 1e-4, "{cell}: max_abs_err={max_abs} magnitude={magnitude}");
}

#[test]
fn a_single_decode_row_at_four_groups_takes_the_decode_split_with_a_pass_plane() {
    assert_form_and_parity(1, 4, 40, 37, Form::DecodeSplit);
}

#[test]
fn a_single_decode_row_at_eight_groups_takes_the_decode_split_with_a_pass_plane() {
    assert_form_and_parity(1, 8, 40, 37, Form::DecodeSplit);
}

#[test]
fn a_twelve_row_prefill_at_eight_groups_takes_the_row_tiled_form_with_a_pass_plane() {
    assert_form_and_parity(12, 8, 40, 37, Form::RowTiled);
}

#[test]
fn a_twelve_row_prefill_at_four_groups_takes_the_row_tiled_form_with_a_pass_plane() {
    assert_form_and_parity(12, 4, 40, 37, Form::RowTiled);
}

#[test]
fn a_prefill_past_the_split_knee_takes_the_row_tiled_form_with_a_pass_plane() {
    assert_form_and_parity(33, 8, 512, 500, Form::RowTiled);
}
