//! The greedy token pick as the last ops of the decode program.
//!
//! A greedy step used to read the whole `[1, vocab]` logits row back to the
//! host (262,144 floats, 1 MiB) and scan it with `proxima_tokenizer::
//! greedy_pick` -- about 0.45 ms on the critical path between one token's
//! last GPU dispatch and the next token's first. [`with_greedy_argmax`]
//! appends `proxima_tensor::spec::greedy_argmax` to a copy of the program, so
//! the device finishes the pick and the host reads two scalars
//! ([`device_token`]). The logits row itself is written to a caller-owned
//! [`PlacedBuffer`] (`omega::execute_plan_named_with_placements`) rather than
//! read back, which is what keeps a row that [`device_token`] refuses --
//! NaN or an infinity, which have no defined argmax -- recoverable by the host
//! path with exactly the values the device saw.
//!
//! Only plain greedy qualifies: `temperature <= 0` with neutral penalties,
//! because anything else (repetition/frequency/presence penalties,
//! temperature sampling, a forced `token_override`) needs the row's values,
//! not only its peak, and keeps the host path through
//! `select_decoded_token`. Speculative verify batches also keep it: they read
//! `new_count` rows and stop at the first mismatch, so the host already pays
//! only for the rows it uses.

use super::*;
use proxima_numeric::DType;
use proxima_tensor::op::{ScalarOp, append};
use proxima_tensor::shape::Shapes;
use proxima_tensor::spec::{elementwise, scalar_constant};

/// `program` plus the greedy-pick ops over `logits_root`, with the `(token,
/// finite)` nodes to request, or `None` when the program does not accept
/// them -- a logits root that is not `[rows, vocab]`, say. The original ops
/// keep their node ids, so every layer root and cache leaf resolved against
/// `program` stays valid against the copy.
pub(super) fn with_greedy_argmax(
    program: &[Op],
    logits_root: NodeId,
    vocab: u32,
    shapes: &Shapes,
    suppressed_ids: &[u32],
) -> Option<(Vec<Op>, NodeId, NodeId)> {
    let logits = shapes.extents().get(logits_root.0 as usize)?;
    if logits.len() != 2 || logits[1] != u64::from(vocab) {
        return None;
    }
    let mut augmented = program.to_vec();
    let candidates = if suppressed_ids.is_empty() {
        logits_root
    } else {
        suppress_ids(&mut augmented, logits_root, vocab, suppressed_ids)?
    };
    let (token, finite) =
        proxima_tensor::spec::greedy_argmax(&mut augmented, candidates, vocab).ok()?;
    Some((augmented, token, finite))
}

/// `logits_root` with every `suppressed_ids` entry replaced by the smallest
/// finite floor that still passes [`device_token`]'s guard (that guard
/// requires `> f32::MIN`, and an infinity would hand every row to the host).
/// llama.cpp's `ignore_eos` biases these ids to `-inf`; any non-eog entry
/// above the floor wins on both. Ops: one `Iota` over the vocabulary, one
/// `Equal` against each id's scalar constant, `Add` to merge the hits, and a
/// `Select` of the floor over the logits.
fn suppress_ids(
    program: &mut Vec<Op>,
    logits_root: NodeId,
    vocab: u32,
    suppressed_ids: &[u32],
) -> Option<NodeId> {
    let position = append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(vocab),
        },
    );
    let mut hits: Option<NodeId> = None;
    for &suppressed_id in suppressed_ids {
        let id_constant = scalar_constant(program, suppressed_id as f32);
        let hit = elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::Equal,
            &[(position, "v->v"), (id_constant, "->v")],
        )
        .ok()?;
        hits = Some(match hits {
            None => hit,
            Some(merged) => elementwise(
                program,
                DType::FLOAT32,
                ScalarOp::Add,
                &[(merged, "v->v"), (hit, "v->v")],
            )
            .ok()?,
        });
    }
    let floor = scalar_constant(program, f32::MIN.next_up());
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Select,
        &[(hits?, "v->sv"), (floor, "->sv"), (logits_root, "sv->sv")],
    )
    .ok()
}



#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use proxima_numeric::{DType, NumericPolicy};
    use proxima_tensor::{cpu::QuantizedBlock, spec::input_leaf};
    use proxima_tokenizer::{SamplingConfig, sample_next_token};

    const VOCAB: usize = 262_144;

    fn greedy_config() -> SamplingConfig {
        SamplingConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        }
    }

    /// A softcapped row shaped like the sliding-pattern family's real logits: every entry inside
    /// `(-30, 30)`, spread unevenly, none repeating the peak by accident.
    fn softcapped_row() -> Vec<f32> {
        (0..VOCAB)
            .map(|index| {
                let scrambled = (index as u64).wrapping_mul(2_654_435_761) % 1_000_003;
                30.0 * ((scrambled as f32 / 1_000_003.0 - 0.5) * 6.0).tanh()
            })
            .collect()
    }

    fn pick_on_device(row: &[f32]) -> Option<u32> {
        pick_on_device_suppressing(row, &[])
    }

    fn pick_on_device_suppressing(row: &[f32], suppressed_ids: &[u32]) -> Option<u32> {
        let (program, logits) = logits_program(alloc::vec![
            proxima_tensor::Extent::Symbolic(0),
            proxima_tensor::Extent::Static(VOCAB as u32)
        ]);
        let (augmented, token, finite) = with_greedy_argmax(
            &program,
            logits,
            VOCAB as u32,
            &fixture_shapes(&program, &[1]),
            suppressed_ids,
        )
        .expect("argmax fits [1, vocab]");
        let named = [("logits", QuantizedBlock::Float32(row))];
        let plan = omega::plan_named(
            &augmented,
            &[1],
            &named,
            &[token, finite],
            NumericPolicy::default(),
        )
        .expect("plans on the real Metal device");
        let evaluated =
            omega::execute_plan_named(&plan, &named).expect("argmax runs on the device");
        device_token(&evaluated, token, finite, VOCAB)
    }

    #[test]
    fn verification_picks_read_each_row_and_decline_nonfinite_rows() {
        let (program, logits) = logits_program(alloc::vec![
            proxima_tensor::Extent::Symbolic(0),
            proxima_tensor::Extent::Static(VOCAB as u32)
        ]);
        let mut rows = alloc::vec![0.0; 3 * VOCAB];
        rows[13] = 2.0;
        rows[VOCAB + 59] = 3.0;
        rows[2 * VOCAB + 11] = HostElement::NAN;
        let (augmented, token, finite) = with_greedy_argmax(
            &program,
            logits,
            VOCAB as u32,
            &fixture_shapes(&program, &[3]),
            &[],
        )
        .expect("argmax fits three rows");
        let named = [("logits", QuantizedBlock::from(&rows[..]))];
        let plan = omega::plan_named(
            &augmented,
            &[3],
            &named,
            &[token, finite],
            NumericPolicy::default(),
        )
        .unwrap();
        let evaluated = omega::execute_plan_named(&plan, &named).unwrap();
        let pick = |r| super::super::device_token_at(&evaluated, token, finite, VOCAB, r);
        assert_eq!(
            [pick(0), pick(1), pick(2), pick(3)],
            [Some(13), Some(59), None, None]
        );
    }

    fn pick_on_host(row: &[f32]) -> Option<u32> {
        sample_next_token(row, &[], greedy_config(), &mut fastrand::Rng::with_seed(1))
    }

    fn fixture_shapes(program: &[Op], symbols: &[u64]) -> Shapes {
        proxima_tensor::bind::shapes_at(program, symbols, None).expect("the fixture infers")
    }

    fn logits_program(extents: Vec<proxima_tensor::Extent>) -> (Vec<Op>, NodeId) {
        let mut program = Vec::new();
        let logits = input_leaf(&mut program, DType::FLOAT32, extents, "logits");
        (program, logits)
    }

    #[test]
    fn the_device_pick_is_the_host_pick_on_a_softcapped_row() {
        let row = softcapped_row();

        assert_eq!(pick_on_device(&row), pick_on_host(&row));
    }

    #[test]
    fn a_tie_across_distant_blocks_resolves_to_the_lowest_index_as_on_the_host() {
        let mut row = softcapped_row();
        for index in [262_143, 131_071, 5, 200_000] {
            row[index] = 31.5;
        }

        assert_eq!(pick_on_device(&row), Some(5));
        assert_eq!(pick_on_device(&row), pick_on_host(&row));
    }

    fn masked_for_host(row: &[f32], suppressed_ids: &[u32]) -> Vec<f32> {
        let mut masked = row.to_vec();
        for &suppressed_id in suppressed_ids {
            masked[suppressed_id as usize] = f32::NEG_INFINITY;
        }
        masked
    }

    #[test]
    fn suppressed_top_entry_loses_on_the_device_exactly_as_on_the_masked_host_row() {
        let mut row = softcapped_row();
        row[1] = 31.0;
        row[106] = 31.5;
        let suppressed_ids = [1, 106];

        let device = pick_on_device_suppressing(&row, &suppressed_ids);

        assert_eq!(
            device,
            pick_on_host(&masked_for_host(&row, &suppressed_ids))
        );
        assert!(device.is_some_and(|picked| !suppressed_ids.contains(&picked)));
    }

    #[test]
    fn an_empty_suppressed_set_appends_the_same_ops_as_the_unmasked_call() {
        let mut program = Vec::new();
        let logits = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                proxima_tensor::Extent::Symbolic(0),
                proxima_tensor::Extent::Static(VOCAB as u32)
            ],
            "logits",
        );
        let mut direct = program.clone();
        proxima_tensor::spec::greedy_argmax(&mut direct, logits, VOCAB as u32)
            .expect("argmax fits [1, vocab]");

        let (augmented, _, _) = with_greedy_argmax(
            &program,
            logits,
            VOCAB as u32,
            &fixture_shapes(&program, &[1]),
            &[],
        )
        .expect("argmax fits [1, vocab]");
        let (masked, _, _) = with_greedy_argmax(
            &program,
            logits,
            VOCAB as u32,
            &fixture_shapes(&program, &[1]),
            &[0],
        )
        .expect("masked argmax fits [1, vocab]");

        assert_eq!(augmented.len(), direct.len());
        assert!(masked.len() > direct.len());
    }

    /// `(accepted by the extent check, accepted by the infer it replaced)` for one logits root.
    fn greedy_case(extents: &[proxima_tensor::Extent], suppressed_ids: &[u32]) -> (bool, bool) {
        let (program, logits) = logits_program(extents.to_vec());
        let shapes = fixture_shapes(&program, &[1]);
        let accepted =
            with_greedy_argmax(&program, logits, VOCAB as u32, &shapes, suppressed_ids).is_some();

        let mut direct = program.clone();
        let candidates = if suppressed_ids.is_empty() {
            logits
        } else {
            suppress_ids(&mut direct, logits, VOCAB as u32, suppressed_ids)
                .expect("the mask builds")
        };
        let built =
            proxima_tensor::spec::greedy_argmax(&mut direct, candidates, VOCAB as u32).is_ok();
        let old = built && proxima_tensor::shape::infer(&direct, &[1]).is_ok();
        (accepted, old)
    }

    #[test]
    fn the_extent_check_agrees_with_the_infer_it_replaced_except_where_the_host_refuses() {
        let vocab = VOCAB as u32;
        let two_axes = |second: u32| {
            alloc::vec![
                proxima_tensor::Extent::Symbolic(0),
                proxima_tensor::Extent::Static(second)
            ]
        };
        let cases = [
            (two_axes(vocab), Vec::new()),
            (two_axes(vocab - 1), Vec::new()),
            (alloc::vec![proxima_tensor::Extent::Symbolic(0)], Vec::new()),
            (two_axes(vocab + 1), alloc::vec![0]),
        ];
        for (extents, suppressed_ids) in cases {
            let (accepted, old) = greedy_case(&extents, &suppressed_ids);
            assert_eq!(
                accepted, old,
                "extents {extents:?}, suppressed {suppressed_ids:?}"
            );
        }

        // [rows, vocab + 1] passed the infer; the host refuses logits.len() != vocab_size
        // (decode.rs:6226), so the extent check refuses it on purpose.
        let (accepted, old) = greedy_case(&two_axes(vocab + 1), &[]);
        assert!(!accepted);
        assert!(old, "the infer it replaced accepted the wider row");
    }

    /// a resident repeat request binds `new_count` and the kv bound at values the first request never did; the extended
    /// program is the same ops either way, so its hash is too and a cache can serve both.
    #[test]
    fn other_symbol_values_over_the_same_shape_build_the_same_program() {
        let mut program = Vec::new();
        let logits = input_leaf(
            &mut program,
            DType::FLOAT32,
            alloc::vec![
                proxima_tensor::Extent::Symbolic(0),
                proxima_tensor::Extent::Static(VOCAB as u32)
            ],
            "logits",
        );
        let mut cases_run = 0;

        let (first, first_token, first_finite) = with_greedy_argmax(
            &program,
            logits,
            VOCAB as u32,
            &fixture_shapes(&program, &[1]),
            &[],
        )
        .expect("fits at one row");
        for symbols in [[7u64], [4_070], [4_071]] {
            let (other, token, finite) = with_greedy_argmax(
                &program,
                logits,
                VOCAB as u32,
                &fixture_shapes(&program, &symbols),
                &[],
            )
            .expect("fits at another symbol value");
            assert_eq!(
                program_hash(&other),
                program_hash(&first),
                "symbols {symbols:?} built another program"
            );
            assert_eq!(
                (token, finite),
                (first_token, first_finite),
                "symbols {symbols:?} moved the result nodes"
            );
            cases_run += 1;
        }
        assert_eq!(cases_run, 3);
    }

    #[test]
    fn the_masked_device_path_still_returns_a_pick_instead_of_handing_the_row_to_the_host() {
        let mut row = softcapped_row();
        row[0] = 31.0;

        assert!(pick_on_device_suppressing(&row, &[0]).is_some());
    }

    #[test]
    fn a_row_with_nan_or_an_infinity_is_handed_back_to_the_host() {
        let mut with_nan = softcapped_row();
        with_nan[77] = f32::NAN;
        let mut with_infinity = softcapped_row();
        with_infinity[9] = f32::INFINITY;

        assert_eq!(pick_on_device(&with_nan), None);
        assert_eq!(pick_on_device(&with_infinity), None);
    }
}
