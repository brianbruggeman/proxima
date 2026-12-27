#![cfg(all(
    target_os = "macos",
    feature = "metal",
    feature = "instrument",
    feature = "top-fraction-fusion"
))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use proxima_tensor::spec::{input_leaf, top_fraction_mask};
use proxima_tensor::{Extent, NodeId, Op, QuantizedBlock};
use proxima_numeric::{DType, NumericPolicy};
use proxima_numeric::decode::HostElement;
const SCORE_TYPE: DType = DType::FLOAT32;
const HEAD_SCALE: HostElement = core::f32::consts::FRAC_1_SQRT_2;

const TWELVE_SCORES: [HostElement; 12] = [0.5, 3.0, 1.5, 3.0, 0.1, 2.5, 0.9, 4.0, 1.1, 2.0, 0.3, 5.0];

struct Fixture {
    program: Vec<Op>,
    mask: NodeId,
}

fn fixture(with_keep_rows: bool) -> Fixture {
    let mut program = Vec::new();
    let scores = input_leaf(
        &mut program,
        SCORE_TYPE,
        vec![Extent::Symbolic(0)],
        "scores",
    );
    let keep_count = input_leaf(&mut program, SCORE_TYPE, Vec::new(), "keep_count");
    let keep_rows = with_keep_rows.then(|| {
        input_leaf(
            &mut program,
            SCORE_TYPE,
            vec![Extent::Symbolic(0)],
            "keep_rows",
        )
    });
    let mask = top_fraction_mask(&mut program, scores, keep_count, keep_rows).expect("mask lowers");
    Fixture { program, mask }
}

fn tiled_scores(rows: usize) -> Vec<f32> {
    (0..rows).map(|row| TWELVE_SCORES[row % 12]).collect()
}

fn quarter_of_rows(rows: usize) -> usize {
    rows.div_ceil(4)
}

fn hand_derived_set(rows: usize) -> Vec<usize> {
    (0..rows)
        .filter(|row| match row % 12 {
            11 | 7 => true,
            1 | 3 => row / 12 <= 10,
            _ => false,
        })
        .collect()
}

fn selected(values: &[f32]) -> Vec<usize> {
    values
        .iter()
        .enumerate()
        .filter(|(_, value)| **value == 1.0)
        .map(|(row, _)| row)
        .collect()
}

fn run_metal(rows: usize, keep_count: usize, keep_rows_data: Option<&[f32]>) -> Vec<f32> {
    let fixture = fixture(keep_rows_data.is_some());
    let scores = tiled_scores(rows);
    let keep = [keep_count as f32];
    let mut named = vec![
        ("scores", QuantizedBlock::Float32(&scores)),
        ("keep_count", QuantizedBlock::Float32(&keep)),
    ];
    if let Some(data) = keep_rows_data {
        named.push(("keep_rows", QuantizedBlock::Float32(data)));
    }
    let symbols = [rows as u64];
    let plan = omega::plan_named(
        &fixture.program,
        &symbols,
        &named,
        &[fixture.mask],
        NumericPolicy::default(),
    )
    .expect("metal plan builds");
    let evaluated = omega::execute_plan_named(&plan, &named).expect("metal evaluates");
    let (values, _shape) = evaluated.get(fixture.mask).expect("mask requested");
    values.to_vec()
}

fn run_cpu_plain(rows: usize, keep_count: usize, keep_rows_data: Option<&[f32]>) -> Vec<f32> {
    let fixture = fixture(keep_rows_data.is_some());
    let scores = tiled_scores(rows);
    let keep = [keep_count as f32];
    let mut inputs: Vec<(&str, &[f32])> = vec![("scores", &scores), ("keep_count", &keep)];
    if let Some(data) = keep_rows_data {
        inputs.push(("keep_rows", data));
    }
    let evaluated = proxima_tensor::cpu::evaluate_named(
        &fixture.program,
        &[rows as u64],
        &inputs,
        &[fixture.mask],
    )
    .expect("cpu evaluates");
    let (values, _shape) = evaluated.get(fixture.mask).expect("mask requested");
    values.to_vec()
}

fn ranked_reference_set(rows: usize) -> Vec<usize> {
    let scores = tiled_scores(rows);
    let mut order: Vec<usize> = (0..rows).collect();
    order.sort_by(|left, right| {
        scores[*right]
            .total_cmp(&scores[*left])
            .then(left.cmp(right))
    });
    let mut chosen: Vec<usize> = order.into_iter().take(quarter_of_rows(rows)).collect();
    chosen.sort_unstable();
    chosen
}

#[test]
fn fixed_selection_uses_radix_and_preserves_ties() {
    use proxima_tensor::spec::{AttentionHistory, KeyPool, count_constant};
    let pool = KeyPool::new(2048, 4).unwrap();
    let rows = 517;
    let visible = rows * pool.width() + 1;
    let mut program = Vec::new();
    let keys = input_leaf(&mut program, SCORE_TYPE, vec![Extent::Static(rows as u32), Extent::Static(1)], "keys");
    let queries = input_leaf(&mut program, SCORE_TYPE, vec![Extent::Static(1), Extent::Static(1)], "queries");
    let scale = input_leaf(&mut program, SCORE_TYPE, vec![], "scale");
    let cached_len = count_constant(&mut program, (visible - 1) as u32);
    let AttentionHistory::Selected { cached, .. } =
        pool.decode_history(&mut program, visible, cached_len, keys, queries, scale).unwrap()
        else { panic!("expected pooled selection") };
    let scores = tiled_scores(rows);
    let named = [
        ("keys", QuantizedBlock::from(scores.as_slice())),
        ("queries", QuantizedBlock::from(&[1.][..])),
        ("scale", QuantizedBlock::from(&[1.][..])),
    ];
    // Only request the addresses. The mask is internal in a real decode.
    let plan = omega::plan_named(&program, &[], &named, &[cached.rows], NumericPolicy::default()).unwrap();
    let evaluated = omega::execute_plan_named(&plan, &named).unwrap();
    let (addresses, _) = evaluated.get(cached.rows).unwrap();
    let mut order: Vec<_> = (0..rows).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order.truncate(pool.keep(visible));
    order.sort_unstable();
    let expected = order.into_iter().flat_map(|i| i * pool.width()..(i + 1) * pool.width());
    assert!(addresses.iter().copied().eq(expected.map(|i| i as HostElement)));
    assert!(omega::pipeline_cache_keys().iter().any(|key| key.contains("top_fraction_select_r517_k0")));
}

#[test]
fn selection_kernel_matches_hand_derived_set_at_threshold() {
    let rows = 256;
    let metal = run_metal(rows, quarter_of_rows(rows), None);
    assert_eq!(metal.len(), rows);
    assert_eq!(selected(&metal), hand_derived_set(rows));
    assert_eq!(metal, run_cpu_plain(rows, quarter_of_rows(rows), None));
    let keys = omega::pipeline_cache_keys();
    assert!(
        keys.iter()
            .any(|key| key.contains("top_fraction_select_r256_k0")),
        "the selection kernel must be what ran, got {keys:?}"
    );
}

#[test]
fn plain_expression_matches_hand_derived_set_below_threshold() {
    let rows = 255;
    let metal = run_metal(rows, quarter_of_rows(rows), None);
    assert_eq!(metal.len(), rows);
    assert_eq!(selected(&metal), hand_derived_set(rows));
    assert_eq!(metal, run_cpu_plain(rows, quarter_of_rows(rows), None));
    let keys = omega::pipeline_cache_keys();
    assert!(
        keys.iter().all(|key| !key.contains("top_fraction_select_r255_")),
        "below the threshold only the plain expression may run, got {keys:?}"
    );
}

#[test]
fn selection_kernel_unions_keep_rows() {
    let rows = 256;
    let mut keep = vec![0.0_f32; rows];
    keep[0] = 1.0;
    keep[255] = 1.0;
    let metal = run_metal(rows, quarter_of_rows(rows), Some(&keep));
    let mut expected = hand_derived_set(rows);
    expected.extend([0, 255]);
    expected.sort_unstable();
    assert_eq!(selected(&metal), expected);
    assert_eq!(
        metal,
        run_cpu_plain(rows, quarter_of_rows(rows), Some(&keep))
    );
    assert!(
        omega::pipeline_cache_keys()
            .iter()
            .any(|key| key.contains("top_fraction_select_r256_k1")),
        "the selection kernel must be what ran with the keep flags operand"
    );
}

#[test]
fn selection_kernel_breaks_ties_by_index_across_thread_chunks() {
    for rows in [3000_usize, 4097] {
        let metal = run_metal(rows, quarter_of_rows(rows), None);
        assert_eq!(metal.len(), rows);
        assert_eq!(selected(&metal), ranked_reference_set(rows), "rows {rows}");
        let expected_key = format!("top_fraction_select_r{rows}_k0");
        assert!(
            omega::pipeline_cache_keys()
                .iter()
                .any(|key| key.contains(&expected_key)),
            "the selection kernel must be what ran at {rows} rows"
        );
    }
}

#[test]
fn selection_kernel_keeps_only_flagged_rows_when_the_count_is_zero() {
    let rows = 256;
    let mut keep = vec![0.0_f32; rows];
    keep[5] = 1.0;
    let metal = run_metal(rows, 0, Some(&keep));
    assert_eq!(metal.len(), rows);
    assert_eq!(selected(&metal), vec![5]);
    assert_eq!(metal, run_cpu_plain(rows, 0, Some(&keep)));
    assert!(selected(&run_metal(rows, 0, None)).is_empty());
    let keys = omega::pipeline_cache_keys();
    for expected_key in ["top_fraction_select_r256_k0", "top_fraction_select_r256_k1"] {
        assert!(
            keys.iter().any(|key| key.contains(expected_key)),
            "the selection kernel must be what ran, missing {expected_key} in {keys:?}"
        );
    }
}

#[test]
fn pooled_scores_rank_rectified_heads_and_preserve_the_incomplete_tail() {
    use proxima_tensor::spec::{KeyPool, pooled_key_mask};
    let pool = KeyPool::new(4, 2).unwrap();
    let mut program = Vec::new();
    let raw = input_leaf(
        &mut program,
        SCORE_TYPE,
        vec![Extent::Symbolic(0), Extent::Static(2), Extent::Static(2)],
        "raw",
    );
    let queries = input_leaf(
        &mut program,
        SCORE_TYPE,
        vec![Extent::Static(2), Extent::Static(2)],
        "queries",
    );
    let scale = input_leaf(&mut program, SCORE_TYPE, vec![], "scale");
    let keep = input_leaf(&mut program, SCORE_TYPE, vec![], "keep");
    // Identity transform between the two stages isolates pooling and ranking.
    let means = pool.mean(&mut program, raw).unwrap();
    let mask = pooled_key_mask(&mut program, means, queries, scale, keep).unwrap();
    let raw = [
        6., -9., 4., -7., 2., 1., 2., 1., 1., 5., 1., 1., 3., 0., 3., 0.,
    ];
    let queries = [1., 0., 0., 1.];
    let scale = [HEAD_SCALE];
    let visible = 9;
    let keep = [pool.keep(visible) as HostElement];
    let inputs: [(&str, &[HostElement]); 4] = [
        ("raw", &raw),
        ("queries", &queries),
        ("scale", &scale),
        ("keep", &keep),
    ];
    let symbols = [4];
    let outputs = [means, mask];
    let cpu = proxima_tensor::cpu::evaluate_named(&program, &symbols, &inputs, &outputs).unwrap();
    let named = inputs.map(|(name, data)| (name, QuantizedBlock::from(data)));
    let plan = omega::plan_named(
        &program,
        &symbols,
        &named,
        &outputs,
        NumericPolicy::default(),
    )
    .unwrap();
    let gpu = omega::execute_plan_named(&plan, &named).unwrap();
    for (node, expected) in [
        (means, &[5., -8., 2., 1., 1., 3., 3., 0.][..]),
        (mask, &[1., 0., 1., 0.][..]),
    ] {
        assert_eq!(cpu.get(node).unwrap().0, expected);
        assert_eq!(gpu.get(node).unwrap().0, expected);
    }
    let selected = gpu.get(mask).unwrap().0;
    assert!(
        pool.cells(visible, |id| selected[id] == 1.)
            .eq([0, 1, 4, 5, 8])
    );
    assert!(pool.cells(pool.dense_limit(), |_| unreachable!()).eq(0..5));
}

#[test]
fn first_sparse_pool_uses_the_fused_selector() {
    use proxima_tensor::spec::{KeyPool, pooled_key_mask};
    let pool = KeyPool::new(2048, 4).unwrap();
    let visible = pool.dense_limit() + 1;
    let rows = visible / 4;
    let mut program = Vec::new();
    let keys = input_leaf(
        &mut program,
        SCORE_TYPE,
        vec![Extent::Symbolic(0), Extent::Static(2)],
        "keys",
    );
    let queries = input_leaf(
        &mut program,
        SCORE_TYPE,
        vec![Extent::Static(2), Extent::Static(2)],
        "queries",
    );
    let scale = input_leaf(&mut program, SCORE_TYPE, vec![], "scale");
    let keep = input_leaf(&mut program, SCORE_TYPE, vec![], "keep");
    let mask = pooled_key_mask(&mut program, keys, queries, scale, keep).unwrap();
    let addresses = pool.row_map(&mut program, visible, mask).unwrap();
    let mut data = vec![1.; rows * 2];
    let omitted = rows / 2;
    data[2 * omitted..2 * omitted + 2].fill(-1.);
    let budget = [pool.keep(visible) as HostElement];
    let named = [
        ("keys", QuantizedBlock::from(data.as_slice())),
        ("queries", QuantizedBlock::from(&[1., 0., 0., 1.][..])),
        (
            "scale",
            QuantizedBlock::from(&[HEAD_SCALE][..]),
        ),
        ("keep", QuantizedBlock::from(budget.as_slice())),
    ];
    let plan = omega::plan_named(
        &program,
        &[rows as u64],
        &named,
        &[mask, addresses],
        NumericPolicy::default(),
    )
    .unwrap();
    let evaluated = omega::execute_plan_named(&plan, &named).unwrap();
    let selected = evaluated.get(mask).unwrap().0;
    assert!(evaluated.get(addresses).unwrap().0.iter().copied()
        .eq(pool.cells(visible, |id| selected[id] == 1.).map(|id| id as HostElement)));
    assert!(
        pool.cells(visible, |id| selected[id] == 1.)
            .eq((0..visible).filter(|i| i / 4 != omitted))
    );
    assert!(
        omega::pipeline_cache_keys()
            .iter()
            .any(|key| key.contains("top_fraction_select_r513_k0"))
    );
}

#[test]
fn learned_pool_projects_before_ranking_and_keeps_the_causal_tail() {
    use proxima_tensor::spec::{IndexProjection, KeyPool, pooled_key_mask};
    let pool = KeyPool::new(2, 2).unwrap();
    let mut program = Vec::new();
    let index_dtype = proxima_tensor::cpu::TypedBuffer::Int32(Vec::new()).dtype();
    let partner = input_leaf(&mut program, index_dtype, vec![Extent::Static(2)], "partner");
    let dimension = proxima_tensor::spec::count_constant(&mut program, 2);
    let mut leaf = |name, shape| input_leaf(&mut program, SCORE_TYPE, shape, name);
    let pools = Extent::Symbolic(0);
    let d = Extent::Static(2);
    let heads = Extent::Static(1);
    let hidden = leaf("hidden", vec![pools, d, d]);
    let current = leaf("current", vec![d]);
    let key = IndexProjection {
        weight: leaf("kw", vec![d, d]),
        gamma: leaf("gamma", vec![d]),
        dimension,
        epsilon: leaf("epsilon", vec![]),
        partner,
        cosine: leaf("kc", vec![pools, d]),
        signed_sine: leaf("ks", vec![pools, d]),
    };
    let query = IndexProjection {
        weight: leaf("qw", vec![heads, d, d]),
        cosine: leaf("qc", vec![heads, d]),
        signed_sine: leaf("qs", vec![heads, d]),
        ..key
    };
    let scale = leaf("scale", vec![]);
    let keep = leaf("keep", vec![]);
    let keys = key.keys(&mut program, pool, hidden).unwrap();
    let queries = query.query(&mut program, current).unwrap();
    let mask = pooled_key_mask(&mut program, keys, queries, scale, keep).unwrap();
    let rows = pool.row_map(&mut program, 7, mask).unwrap();
    let one = Extent::Static(1);
    let cache = vec![Extent::Static(7), one, one];
    let q = input_leaf(&mut program, SCORE_TYPE, vec![one; 4], "q");
    let k = input_leaf(&mut program, SCORE_TYPE, cache.clone(), "k");
    let v = input_leaf(&mut program, SCORE_TYPE, cache, "v");
    let attention = proxima_tensor::spec::AttentionSelection { rows, padding: None }
        .attend(&mut program, (q, k), &[], v, scale).unwrap();
    let inputs: [(&str, &[HostElement]); 15] = [
        ("q", &[1.]),
        ("k", &[100., 100., 0., 0., 100., 100., 0.]),
        ("v", &[900., 900., 3., 6., 900., 900., 12.]),
        ("hidden", &[2., 2., 0., 0., 0., -3., 0., -1., -1., -1., -1., -1.]),
        ("current", &[1., 0.]),
        ("kw", &[1., 0., 0., 1.]),
        ("qw", &[1., 0., 0., 1.]),
        ("gamma", &[1., 1.]),
        ("epsilon", &[1.]),
        ("kc", &[1., 1., 0., 0., 1., 1.]),
        ("ks", &[0., 0., -1., 1., 0., 0.]),
        ("qc", &[1., 1.]),
        ("qs", &[0., 0.]),
        ("scale", &[HEAD_SCALE]),
        ("keep", &[1.]),
    ];
    let mut named = inputs.map(|(name, data)| (name, QuantizedBlock::from(data))).to_vec();
    named.push(("partner", QuantizedBlock::Int32(&[1, 0])));
    let outputs = [keys, queries, mask, rows, attention];
    let cpu = proxima_tensor::cpu::evaluate_named_operands(&program, &[3], &named, &outputs).unwrap();
    let plan = omega::plan_named(&program, &[3], &named, &outputs, NumericPolicy::default()).unwrap();
    let gpu = omega::execute_plan_named(&plan, &named).unwrap();
    for result in [&cpu, &gpu] {
        let projected = result.get(keys).unwrap().0;
        let rotated = 2. / (3. as HostElement).sqrt();
        for (&actual, expected) in projected.iter().zip([HEAD_SCALE, HEAD_SCALE, rotated, 0., -HEAD_SCALE, -HEAD_SCALE]) {
            assert!((actual - expected).abs() < 1e-5);
        }
        let selected = result.get(mask).unwrap().0;
        assert_eq!(selected, &[0., 1., 0.]);
        assert_eq!(result.get(rows).unwrap().0, &[2., 3., 6.]);
        assert!((result.get(attention).unwrap().0[0] - 7.).abs() < 1e-5);
        assert!(pool.cells(7, |id| selected[id] == 1.).eq([2, 3, 6]));
    }
}

#[test]
fn speculative_pool_commits_only_the_delivered_prefix() {
    use proxima_primitives::{block_on, pipe::Pipe};
    use proxima_tensor::spec::{IndexCommit, IndexProjection, KeyPool, count_constant};
    let pool = KeyPool::new(8, 4).unwrap();
    let mut program = Vec::new();
    let dimension = count_constant(&mut program, 2);
    let d = Extent::Static(2);
    let row = Extent::Static(1);
    let index_dtype = proxima_tensor::cpu::TypedBuffer::Int32(Vec::new()).dtype();
    let partner = input_leaf(&mut program, index_dtype, vec![d], "partner");
    let mut leaf = |name, shape| input_leaf(&mut program, SCORE_TYPE, shape, name);
    let hidden = leaf("hidden", vec![Extent::Static(4), d]);
    let past_sum = leaf("sum", vec![row, d]);
    let key = IndexProjection {
        weight: leaf("weight", vec![d, d]),
        gamma: leaf("gamma", vec![d]),
        dimension,
        epsilon: leaf("epsilon", vec![]),
        partner,
        cosine: leaf("cos", vec![row, d]),
        signed_sine: leaf("sin", vec![row, d]),
    };
    let before = program.len();
    assert!(key.stage::<4>(&mut program, pool, 2, hidden, None).is_err());
    assert!(key.stage::<4>(&mut program, pool, 0, hidden, Some(past_sum)).is_err());
    assert!(key.stage::<5>(&mut program, pool, 0, hidden, None).is_err());
    assert_eq!(before, program.len());
    let stage = key.stage::<4>(&mut program, pool, 2, hidden, Some(past_sum)).unwrap();
    let [first, complete, next, last] = *stage.roots();
    assert_eq!(block_on(stage.call(0)).unwrap(), None);
    for (delivered, key, sum) in [
        (1, None, Some(first)),
        (2, Some(complete), None),
        (3, Some(complete), Some(next)),
        (4, Some(complete), Some(last)),
    ] {
        assert_eq!(block_on(stage.call(delivered)).unwrap(), Some(IndexCommit { key, sum }));
    }
    assert!(block_on(stage.call(5)).is_err());
    let inputs: [(&str, &[HostElement]); 7] = [
        ("hidden", &[1., 2., 1., 0., 3., -4., 10., 20.]),
        ("sum", &[2., 2.]),
        ("weight", &[1., 0., 0., 1.]),
        ("gamma", &[1., 1.]),
        ("epsilon", &[1.]),
        ("cos", &[0., 0.]),
        ("sin", &[-1., 1.]),
    ];
    let mut named = inputs.map(|(name, data)| (name, QuantizedBlock::from(data))).to_vec();
    named.push(("partner", QuantizedBlock::Int32(&[1, 0])));
    let cpu = proxima_tensor::cpu::evaluate_named_operands(&program, &[], &named, stage.roots()).unwrap();
    let plan = omega::plan_named(&program, &[], &named, stage.roots(), NumericPolicy::default()).unwrap();
    let gpu = omega::execute_plan_named(&plan, &named).unwrap();
    for result in [&cpu, &gpu] {
        assert_eq!(result.get(first).unwrap().0, &[3., 4.]);
        let rotated = result.get(complete).unwrap().0;
        assert!((rotated[0] + HEAD_SCALE).abs() < 1e-5);
        assert!((rotated[1] - HEAD_SCALE).abs() < 1e-5);
        assert_eq!(result.get(next).unwrap().0, &[3., -4.]);
        assert_eq!(result.get(last).unwrap().0, &[13., 16.]);
    }
}

#[test]
fn selected_attention_uses_per_query_rows_for_keys_and_values() {
    use proxima_tensor::spec::AttentionSelection;
    let mut program = Vec::new();
    let one = Extent::Static(1);
    let two = Extent::Static(2);
    let four = Extent::Static(4);
    let index_dtype = proxima_tensor::cpu::TypedBuffer::Int32(Vec::new()).dtype();
    let rows = input_leaf(&mut program, index_dtype, vec![two, two], "rows");
    let mut leaf = |name, shape| input_leaf(&mut program, SCORE_TYPE, shape, name);
    let q = leaf("q", vec![two, one, one, one]);
    let k = leaf("k", vec![four, one, one]);
    let pass = leaf("pass", vec![four, one, one]);
    let v = leaf("v", vec![four, one, two]);
    let scale = leaf("scale", vec![]);
    let padding = leaf("padding", vec![two, two]);
    let excluded = leaf("excluded", vec![]);
    let selection = AttentionSelection { rows, padding: Some((padding, excluded)) };
    let output = selection.attend(&mut program, (q, k), &[(q, pass)], v, scale).unwrap();
    // The first query sees just cell two. The second sees cells zero and
    // three with odds 1:3. Cell one would dominate if either read were dense.
    let inputs: [(&str, &[HostElement]); 7] = [
        ("q", &[1., 1.]),
        ("k", &[0., 100., -1., 1.]),
        ("pass", &[0., 100., 1., (3. as HostElement).ln() - 1.]),
        ("v", &[4., 8., 900., 999., 6., 9., 12., 24.]),
        ("scale", &[1.]),
        ("padding", &[0., 1., 0., 0.]),
        ("excluded", &[HostElement::NEG_INFINITY]),
    ];
    let mut named = inputs.map(|(name, data)| (name, QuantizedBlock::from(data))).to_vec();
    named.push(("rows", QuantizedBlock::Int32(&[2, 1, 0, 3])));
    let cpu = proxima_tensor::cpu::evaluate_named_operands(&program, &[], &named, &[output]).unwrap();
    let plan = omega::plan_named(&program, &[], &named, &[output], NumericPolicy::default()).unwrap();
    let gpu = omega::execute_plan_named(&plan, &named).unwrap();
    for result in [&cpu, &gpu] {
        let values = result.get(output).unwrap().0;
        assert_eq!(values.len(), 4);
        for (&actual, expected) in values.iter().zip([6., 9., 10., 20.]) {
            assert!((actual - expected).abs() < 1e-4, "{values:?}");
        }
    }
}

mod support;

#[test]
fn selected_history_matches_compacted_gated_attention() {
    use proxima_tensor::spec::{AttentionHistory, AttentionSelection};
    let (program, symbols, roots, mut source) =
        support::partial_rotary_with_history::<64, 32>(2, 5, 5, 2, |program, _| {
            let rows = input_leaf(program, SCORE_TYPE,
                vec![Extent::Symbolic(0), Extent::Static(2)], "rows");
            AttentionHistory::Selected {
                cached: AttentionSelection { rows, padding: None },
                exclude_current: None,
            }
        });
    let (dense, dims, outputs, mut packed) =
        support::partial_rotary_fixture::<64, 32>(2, 2, 2, 2);
    for (name, data) in &mut source {
        if name == "rows" {
            data.copy_from_slice(&[1., 4., 1., 4.]);
        } else if name.ends_with("_cache") {
            let width = data.len() / 5;
            let (_, destination) = packed.iter_mut().find(|(n, _)| n == name).unwrap();
            destination[..width].copy_from_slice(&data[width..2 * width]);
            destination[width..].copy_from_slice(&data[4 * width..]);
        }
    }
    let packed_named = support::as_named_blocks(&packed);
    let expected = support::evaluate_gpu_oracle(&dense, &dims, &packed_named, &outputs);
    let packed_plan = omega::plan_named(&dense, &dims, &packed_named, &outputs, NumericPolicy::default()).unwrap();
    let packed_gpu = omega::execute_plan_named(&packed_plan, &packed_named).unwrap();
    let named = support::as_named_blocks(&source);
    let indexed_cpu = support::evaluate_gpu_oracle(&program, &symbols, &named, &roots);
    let plan = omega::plan_named(&program, &symbols, &named, &roots, NumericPolicy::default()).unwrap();
    let actual = omega::execute_plan_named(&plan, &named).unwrap();
    for (node, reference) in roots.into_iter().zip(outputs) {
        let target = expected.get(reference).unwrap().0;
        let magnitude = target.iter().map(|v| v.abs()).fold(HostElement::MIN_POSITIVE, HostElement::max);
        for (kind, values) in [
            ("dense Metal", packed_gpu.get(reference).unwrap().0),
            ("indexed CPU", indexed_cpu.get(node).unwrap().0),
            ("indexed Metal", actual.get(node).unwrap().0),
        ] {
            assert_eq!(values.len(), target.len());
            for (&x, &y) in values.iter().zip(target) {
                assert!((x-y).abs() < 1e-5 * magnitude, "{kind} {node:?} {x} vs {y} magnitude={magnitude}");
            }
        }
    }
}

#[test]
fn pooled_decode_matches_dense_compaction_across_the_first_sparse_boundary() {
    use proxima_tensor::spec::KeyPool;
    let pool = KeyPool::new(2048, 4).unwrap();
    let first = pool.dense_limit() + 1;
    for visible in (first..first + 4).chain([8192]) {
        let prefix = visible - 1;
        let blocks = visible / 4;
        let dropped = blocks - pool.keep(visible);
        let skip = (blocks - dropped) / 2;
        let omitted = skip..skip + dropped;
        let (program, symbols, roots, mut source) =
            support::partial_rotary_with_history::<64, 32>(1, prefix as u64, prefix as u64, 2, |p, len| {
                let keys = input_leaf(p, SCORE_TYPE, vec![Extent::Static(blocks as u32), Extent::Static(1)], "index_keys");
                let query = input_leaf(p, SCORE_TYPE, vec![Extent::Static(1), Extent::Static(1)], "index_query");
                let scale = input_leaf(p, SCORE_TYPE, vec![], "index_scale");
                pool.decode_history(p, visible, len, keys, query, scale).unwrap()
            });
        let retained = (prefix - dropped * 4) as u64;
        let (dense, dims, outputs, mut packed) =
            support::partial_rotary_fixture::<64, 32>(1, retained, retained, 2);
        for (name, data) in &mut source {
            match name.as_str() {
                "index_keys" => {
                    data.fill(1.);
                    data[omitted.clone()].fill(-1.);
                }
                "index_query" | "index_scale" => data.fill(1.),
                _ if name.ends_with("_cache") => {
                    let width = data.len() / prefix;
                    let (_, dest) = packed.iter_mut().find(|(n, _)| n == name).unwrap();
                    for (out, row) in dest.chunks_exact_mut(width).zip((0..prefix).filter(|i| !omitted.contains(&(i / 4)))) {
                        out.copy_from_slice(&data[row * width..(row + 1) * width]);
                    }
                }
                _ => {}
            }
        }
        let named = support::as_named_blocks(&source);
        let plan = omega::plan_named(&program, &symbols, &named, &roots, NumericPolicy::default()).unwrap();
        let actual = omega::execute_plan_named(&plan, &named).unwrap();
        let packed_named = support::as_named_blocks(&packed);
        let expected = support::evaluate_gpu_oracle(&dense, &dims, &packed_named, &outputs);
        for (node, reference) in roots.into_iter().zip(outputs) {
            let target = expected.get(reference).unwrap().0;
            let values = actual.get(node).unwrap().0;
            let magnitude = target.iter().map(|v| v.abs()).fold(HostElement::MIN_POSITIVE, HostElement::max);
            assert_eq!(values.len(), target.len());
            for (&x, &y) in values.iter().zip(target) {
                assert!((x-y).abs() < 1e-4 * magnitude, "visible={visible} {node:?} {x} vs {y}");
            }
        }
    }
}

#[test]
fn losing_the_newest_pool_excludes_the_uncommitted_query() {
    use proxima_tensor::spec::{AttentionHistory, KeyPool};
    let mut program = Vec::new();
    let keys = input_leaf(&mut program, SCORE_TYPE, vec![Extent::Static(3), Extent::Static(1)], "keys");
    let query = input_leaf(&mut program, SCORE_TYPE, vec![Extent::Static(1), Extent::Static(1)], "query");
    let scale = input_leaf(&mut program, SCORE_TYPE, vec![], "scale");
    let len = input_leaf(&mut program, SCORE_TYPE, vec![], "len");
    let pool = KeyPool::new(8, 4).unwrap();
    let AttentionHistory::Selected { cached, exclude_current: Some(exclude) } =
        pool.decode_history(&mut program, 12, len, keys, query, scale).unwrap()
    else { panic!("expected sparse boundary") };
    let named = [
        ("keys", QuantizedBlock::from(&[1., 2., -1.][..])),
        ("query", QuantizedBlock::from(&[1.][..])),
        ("scale", QuantizedBlock::from(&[1.][..])),
        ("len", QuantizedBlock::from(&[11.][..])),
    ];
    let (padding, _) = cached.padding.unwrap();
    let roots = [cached.rows, padding, exclude];
    let plan = omega::plan_named(&program, &[], &named, &roots, NumericPolicy::default()).unwrap();
    let values = omega::execute_plan_named(&plan, &named).unwrap();
    assert_eq!(values.get(cached.rows).unwrap().0, &[0., 1., 2., 3., 4., 5., 6., 7.]);
    assert_eq!(values.get(padding).unwrap().0, &[0.; 8]);
    assert_eq!(values.get(exclude).unwrap().0, &[1.]);
}

#[test]
fn verifier_masks_new_rows_only_after_the_pool_closes() {
    use proxima_tensor::spec::{AttentionHistory, KeyPool};
    const WIDTH: usize = 4;
    const BUDGET: usize = 8;
    let pool = KeyPool::new(BUDGET, WIDTH).unwrap();
    for past in BUDGET..BUDGET + 2 * WIDTH {
        let offset = past % WIDTH;
        let boundary = WIDTH - offset;
        let blocks = past / WIDTH + 1;
        let mut p = Vec::new();
        let keys = input_leaf(&mut p, SCORE_TYPE, vec![Extent::Static(blocks as u32), Extent::Static(2)], "keys");
        let q = input_leaf(&mut p, SCORE_TYPE, vec![Extent::Static(1), Extent::Static(2)], "q");
        let r = input_leaf(&mut p, SCORE_TYPE, vec![Extent::Static(1), Extent::Static(2)], "r");
        let scale = input_leaf(&mut p, SCORE_TYPE, vec![], "scale");
        let AttentionHistory::Selected { cached, exclude_current: Some(exclude) } =
            pool.verify_history(&mut p, past, scale, keys, [q, r, q, r], scale).unwrap()
        else { panic!("segment crosses a sparse boundary") };
        let roots = [cached.rows, cached.padding.unwrap().0, exclude];
        let scores: Vec<HostElement> = (0..blocks).flat_map(|i| [(i+1) as HostElement, (blocks-i) as HostElement]).collect();
        let named = [
            ("keys", QuantizedBlock::from(scores.as_slice())),
            ("q", QuantizedBlock::from(&[1., 0.][..])),
            ("r", QuantizedBlock::from(&[0., 1.][..])),
            ("scale", QuantizedBlock::from(&[1.][..])),
        ];
        let cpu = proxima_tensor::cpu::evaluate_named_operands(&p, &[], &named, &roots).unwrap();
        let plan = omega::plan_named(&p, &[], &named, &roots, NumericPolicy::default()).unwrap();
        let gpu = omega::execute_plan_named(&plan, &named).unwrap();
        for result in [&cpu, &gpu] {
            let [rows, pads, excluded] = roots.map(|id| result.get(id).unwrap().0);
            let slots = BUDGET + offset;
            assert_eq!(rows.len(), WIDTH * slots);
            assert_eq!(pads.len(), rows.len());
            assert_eq!(excluded.len(), WIDTH * WIDTH);
            for i in 0..WIDTH {
                let closed = i + 1 >= boundary;
                let complete = past / WIDTH + usize::from(closed);
                let first = if i % 2 == 0 { complete - BUDGET / WIDTH } else { 0 };
                let wanted = (0..past).filter(|t| {
                    let block = t / WIDTH;
                    block >= complete || (first..first + BUDGET / WIDTH).contains(&block)
                });
                let actual = (i*slots..(i+1)*slots).filter_map(|j| {
                    assert!(rows[j] < past as HostElement);
                    (pads[j] == 0.).then_some(rows[j] as usize)
                });
                assert!(actual.eq(wanted), "past {past}, query {i}, {rows:?}, {pads:?}");
                for j in 0..WIDTH {
                    let reject = closed && i % 2 == 1 && j < boundary;
                    assert_eq!(excluded[i*WIDTH+j] != 0., reject, "past {past}, query {i}, new {j}");
                }
            }
        }
    }
}

#[test]
fn projected_verifier_reads_tentative_pool_and_commits_only_accepted_rows() {
    use proxima_primitives::{block_on, pipe::Pipe};
    use proxima_tensor::spec::{AttentionHistory, IndexProjection, KeyPool, PooledIndex, count_constant};
    let pool = KeyPool::new(4, 2).unwrap();
    let mut p = Vec::new();
    let d = Extent::Static(2);
    let one = Extent::Static(1);
    let dimension = count_constant(&mut p, 2);
    let partner = input_leaf(&mut p, proxima_tensor::cpu::TypedBuffer::Int32(Vec::new()).dtype(), vec![d], "partner");
    let mut leaf = |name, shape| input_leaf(&mut p, SCORE_TYPE, shape, name);
    let key = IndexProjection {
        weight: leaf("kw", vec![d, d]),
        gamma: leaf("gamma", vec![d]),
        dimension,
        epsilon: leaf("epsilon", vec![]),
        partner,
        cosine: leaf("cos", vec![one, d]),
        signed_sine: leaf("sin", vec![one, d]),
    };
    let query = IndexProjection { weight: leaf("qw", vec![one, d, d]), ..key };
    let index = PooledIndex {
        completed: leaf("completed", vec![d, d]),
        partial: Some(leaf("partial", vec![one, d])),
        key,
        queries: [query; 2],
        scale: leaf("scale", vec![]),
    };
    let hidden = leaf("hidden", vec![d, d]);
    let len = count_constant(&mut p, 5);
    let (history, updates) = index.lower(&mut p, pool, 5, len, hidden).unwrap();
    let AttentionHistory::Selected { cached, exclude_current: Some(exclude) } = history else { panic!() };
    let first = block_on(updates.call(1)).unwrap().unwrap();
    assert_eq!(first.sum, None);
    let both = block_on(updates.call(2)).unwrap().unwrap();
    assert_eq!(both.key, first.key);
    let roots = [cached.rows, cached.padding.unwrap().0, exclude, first.key.unwrap(), both.sum.unwrap()];
    let inputs: [(&str, &[HostElement]); 10] = [
        ("completed", &[0.5, 0.5, 0., 1.]),
        ("partial", &[2., 0.]),
        ("hidden", &[2., 0., 0., 1.]),
        ("kw", &[1., 0., 0., 1.]),
        ("qw", &[1., 0., 0., 1.]),
        ("gamma", &[1., 1.]),
        ("epsilon", &[1.]),
        ("cos", &[1., 1.]),
        ("sin", &[0., 0.]),
        ("scale", &[1.]),
    ];
    let mut named = inputs.map(|(name, data)| (name, QuantizedBlock::from(data))).to_vec();
    named.push(("partner", QuantizedBlock::Int32(&[1, 0])));
    let cpu = proxima_tensor::cpu::evaluate_named_operands(&p, &[], &named, &roots).unwrap();
    let plan = omega::plan_named(&p, &[], &named, &roots, NumericPolicy::default()).unwrap();
    let gpu = omega::execute_plan_named(&plan, &named).unwrap();
    for result in [&cpu, &gpu] {
        let [rows, pads, excluded, key, sum] = roots.map(|id| result.get(id).unwrap().0);
        assert_eq!(rows, &[0., 1., 4., 4., 4., 0., 1., 2., 3., 4.]);
        assert_eq!(pads, &[0., 0., 0., 1., 1., 0., 0., 0., 0., 1.]);
        assert_eq!(excluded, &[0., 0., 1., 0.]);
        assert!(key[0] > 1. && key[1] == 0.);
        assert_eq!(sum, &[0., 1.]);
    }
}

#[test]
fn four_row_verifier_matches_compacted_attention_at_the_first_sparse_token() {
    use proxima_tensor::spec::KeyPool;
    const WIDTH: usize = 4;
    let pool = KeyPool::new(2048, WIDTH).unwrap();
    let prefix = pool.dense_limit();
    let blocks = (prefix + WIDTH) / WIDTH;
    let (program, symbols, roots, mut source) = support::partial_rotary_with_history::<64, 32>(
        WIDTH as u64, prefix as u64, prefix as u64, 2, |p, len| {
            let one = Extent::Static(1);
            let keys = input_leaf(p, SCORE_TYPE, vec![Extent::Static(blocks as u32), one], "index_keys");
            let query = input_leaf(p, SCORE_TYPE, vec![one, one], "index_query");
            let scale = input_leaf(p, SCORE_TYPE, vec![], "index_scale");
            pool.verify_history(p, prefix, len, keys, [query; WIDTH], scale).unwrap()
        },
    );
    let retained = (prefix - WIDTH) as u64;
    let (dense, dims, outputs, mut packed) =
        support::partial_rotary_fixture::<64, 32>(WIDTH as u64, retained, retained, 2);
    for (name, data) in &mut source {
        match name.as_str() {
            "index_keys" => {
                data.fill(1.);
                data[0] = -1.;
            }
            "index_query" | "index_scale" => data.fill(1.),
            _ if name.ends_with("_cache") => {
                let width = data.len() / prefix;
                let (_, dest) = packed.iter_mut().find(|(n, _)| n == name).unwrap();
                dest.copy_from_slice(&data[WIDTH * width..]);
            }
            _ => {}
        }
    }
    let expected = support::evaluate_gpu_oracle(&dense, &dims, &support::as_named_blocks(&packed), &outputs);
    let named = support::as_named_blocks(&source);
    let plan = omega::plan_named(&program, &symbols, &named, &roots, NumericPolicy::default()).unwrap();
    let actual = omega::execute_plan_named(&plan, &named).unwrap();
    for (node, reference) in roots.into_iter().zip(outputs) {
        let target = expected.get(reference).unwrap().0;
        let measured = actual.get(node).unwrap().0;
        assert_eq!(measured.len(), target.len());
        let magnitude = target.iter().map(|x| x.abs()).fold(HostElement::MIN_POSITIVE, HostElement::max);
        for (&a, &b) in measured.iter().zip(target) {
            assert!((a-b).abs() < 1e-5 * magnitude, "{node:?}: {a} vs {b}");
        }
    }
}

#[test]
fn pooled_offsets_expand_in_cache_order_for_every_tail() {
    use proxima_tensor::spec::KeyPool;

    const BLOCKS: usize = 7;
    const KEEP: usize = 3;
    for width in [2, 4, 8] {
        let pool = KeyPool::new(KEEP * width, width).unwrap();
        for tail in 0..width {
            let visible = BLOCKS * width + tail;
            let mut program = Vec::new();
            let mask = input_leaf(
                &mut program,
                SCORE_TYPE,
                vec![Extent::Static(BLOCKS as u32)],
                "winners",
            );
            let rows = pool.row_map(&mut program, visible, mask).unwrap();
            assert!(program.iter().any(|op| matches!(
                op, Op::Iota { extent: Extent::Static(n), .. } if *n as usize == KEEP
            )));
            for bits in (0u32..1 << BLOCKS).filter(|bits| bits.count_ones() as usize == KEEP) {
                let selected = |i: usize| bits & (1 << i) != 0;
                let flags: [HostElement; BLOCKS] =
                    core::array::from_fn(|i| if selected(i) { 1. } else { 0. });
                let named = [("winners", QuantizedBlock::from(flags.as_slice()))];
                let cpu = proxima_tensor::cpu::evaluate_named_operands(
                    &program, &[], &named, &[rows],
                ).unwrap();
                let plan = omega::plan_named(
                    &program, &[], &named, &[rows], NumericPolicy::default(),
                ).unwrap();
                let gpu = omega::execute_plan_named(&plan, &named).unwrap();
                for result in [&cpu, &gpu] {
                    assert!(result.get(rows).unwrap().0.iter().copied()
                        .eq(pool.cells(visible, selected).map(|i| i as HostElement)),
                        "width {width} tail {tail} mask {bits:b}");
                }
            }
        }
    }
}

#[test]
fn wide_verifier_ranks_only_visible_pools() {
    use proxima_tensor::spec::{AttentionHistory, KeyPool, count_constant};
    let mut p = Vec::new();
    let pool = KeyPool::new(4, 2).unwrap();
    let one = Extent::Static(1);
    let keys = input_leaf(&mut p, SCORE_TYPE, vec![Extent::Static(5), one], "keys");
    let query = input_leaf(&mut p, SCORE_TYPE, vec![one, one], "query");
    let scale = input_leaf(&mut p, SCORE_TYPE, vec![], "scale");
    let len = count_constant(&mut p, 5);
    let history = pool.verify_history(&mut p, 5, len, keys, [query; 5], scale).unwrap();
    let AttentionHistory::Selected { cached, exclude_current: Some(exclude) } = history else { panic!() };
    let roots = [cached.rows, cached.padding.unwrap().0, exclude];
    let inputs: [(&str, &[HostElement]); 3] = [
        ("keys", &[1., 3., 2., 5., 4.]), ("query", &[1.]), ("scale", &[1.]),
    ];
    let named = inputs.map(|(name, data)| (name, QuantizedBlock::from(data)));
    let cpu = proxima_tensor::cpu::evaluate_named_operands(&p, &[], &named, &roots).unwrap();
    let plan = omega::plan_named(&p, &[], &named, &roots, NumericPolicy::default()).unwrap();
    let gpu = omega::execute_plan_named(&plan, &named).unwrap();
    for result in [&cpu, &gpu] {
        let [rows, pads, excluded] = roots.map(|id| result.get(id).unwrap().0);
        for (i, winners) in [[1, 2], [1, 2], [1, 3], [1, 3], [3, 4]].iter().enumerate() {
            let cells: Vec<_> = pool.cells(6 + i, |block| winners.contains(&block)).collect();
            let prefix: Vec<_> = cells.iter().copied().take_while(|&x| x < 5).collect();
            for j in 0..5 {
                let slot = i * 5 + j;
                assert_eq!(pads[slot] != 0., j >= prefix.len());
                assert_eq!(rows[slot] as usize, prefix.get(j).copied().unwrap_or(4));
                assert_eq!(excluded[slot] != 0., j <= i && !cells.contains(&(5 + j)));
            }
        }
    }
}

#[test]
fn projected_span_rotates_each_pool_at_its_first_position() {
    use proxima_primitives::{block_on, pipe::Pipe};
    use proxima_tensor::spec::{AttentionHistory, IndexProjection, KeyPool, PooledIndex, count_constant};
    let pool = KeyPool::new(4, 2).unwrap();
    let mut p = Vec::new();
    let d = Extent::Static(2);
    let one = Extent::Static(1);
    let dimension = count_constant(&mut p, 2);
    let partner = input_leaf(&mut p, proxima_tensor::cpu::TypedBuffer::Int32(Vec::new()).dtype(), vec![d], "partner");
    let mut leaf = |name, shape| input_leaf(&mut p, SCORE_TYPE, shape, name);
    let key = IndexProjection {
        weight: leaf("kw", vec![d, d]),
        gamma: leaf("gamma", vec![d]),
        dimension,
        epsilon: leaf("epsilon", vec![]),
        partner,
        cosine: leaf("cos", vec![one, d]),
        signed_sine: leaf("sin", vec![one, d]),
    };
    let query = IndexProjection {
        weight: leaf("qw", vec![d, d, d]),
        cosine: leaf("qc", vec![d, d]),
        signed_sine: leaf("qs", vec![d, d]),
        ..key
    };
    let flipped = IndexProjection { cosine: leaf("flip", vec![d, d]), ..query };
    let index = PooledIndex {
        completed: leaf("completed", vec![d, d]),
        partial: Some(leaf("partial", vec![one, d])),
        key,
        queries: [query, flipped, query, query, query],
        scale: leaf("scale", vec![]),
    };
    let hidden = leaf("hidden", vec![Extent::Static(5), d]);
    let len = count_constant(&mut p, 5);
    let (history, updates) = index.lower(&mut p, pool, 5, len, hidden).unwrap();
    let AttentionHistory::Selected { cached, exclude_current: Some(exclude) } = history else { panic!() };
    assert!(block_on(updates.call(5)).is_err());
    let (keys, tail) = updates.accepted(4).unwrap();
    assert!(keys.eq([updates.roots()[0], updates.roots()[2]]));
    assert_eq!(tail, Some(updates.roots()[3]));
    let [a, _, b, _, c] = *updates.roots();
    let roots = [cached.rows, cached.padding.unwrap().0, exclude, a, b, c];
    let inputs: [(&str, &[HostElement]); 13] = [
        ("completed", &[0.5, 0.5, 0., 1.]),
        ("partial", &[2., 0.]),
        ("hidden", &[2., 0., 0., 1., 0., 1., 1., 0., 1., 0.]),
        ("flip", &[-1.; 4]),
        ("qc", &[1.; 4]),
        ("qs", &[0.; 4]),
        ("kw", &[1., 0., 0., 1.]),
        ("qw", &[1., 0., 0., 1., 0., 1., 1., 0.]),
        ("gamma", &[1., 1.]),
        ("epsilon", &[1.]),
        ("cos", &[1., 1.]),
        ("sin", &[0., 0.]),
        ("scale", &[1.]),
    ];
    let mut named = inputs.map(|(name, data)| (name, QuantizedBlock::from(data))).to_vec();
    named.push(("partner", QuantizedBlock::Int32(&[1, 0])));
    let cpu = proxima_tensor::cpu::evaluate_named_operands(&p, &[], &named, &roots).unwrap();
    let plan = omega::plan_named(&p, &[], &named, &roots, NumericPolicy::default()).unwrap();
    let gpu = omega::execute_plan_named(&plan, &named).unwrap();
    for id in roots {
        let reference = cpu.get(id).unwrap().0;
        let actual = gpu.get(id).unwrap().0;
        assert_eq!(reference.len(), actual.len());
        assert!(reference.iter().zip(actual).all(|(a, b)| (a - b).abs() < 1e-5));
    }
    let [first, second, third] = [a, b, c].map(|id| gpu.get(id).unwrap().0);
    assert!(first[0] > 1. && first[1] == 0.);
    assert!(second[0] == 0. && second[1] < 0.);
    assert!(third[0] > 0. && third[1] == 0.);
}

#[test]
fn wide_index_lowering_retains_every_accepted_boundary() {
    use proxima_tensor::spec::{AttentionHistory, IndexProjection, KeyPool, PooledIndex, count_constant};
    fn check<const N: usize>() {
        let mut p = Vec::new();
        let d = Extent::Static(2);
        let one = Extent::Static(1);
        let dimension = count_constant(&mut p, 2);
        let len = count_constant(&mut p, 2049);
        let partner = input_leaf(&mut p, proxima_tensor::cpu::TypedBuffer::Int32(Vec::new()).dtype(), vec![d], "partner");
        let mut leaf = |name, shape| input_leaf(&mut p, SCORE_TYPE, shape, name);
        let key = IndexProjection {
            weight: leaf("kw", vec![d, d]),
            gamma: leaf("gamma", vec![d]),
            dimension,
            epsilon: leaf("epsilon", vec![]),
            partner,
            cosine: leaf("cos", vec![one, d]),
            signed_sine: leaf("sin", vec![one, d]),
        };
        let query = IndexProjection { weight: leaf("qw", vec![one, d, d]), ..key };
        let index = PooledIndex {
            completed: leaf("completed", vec![Extent::Static(512), d]),
            partial: Some(leaf("partial", vec![one, d])),
            key,
            queries: [query; N],
            scale: leaf("scale", vec![]),
        };
        let hidden = leaf("hidden", vec![Extent::Static(N as u32), d]);
        let pool = KeyPool::new(2048, 4).unwrap();
        let (history, updates) = index.lower(&mut p, pool, 2049, len, hidden).unwrap();
        assert!(matches!(history, AttentionHistory::Selected { exclude_current: Some(_), .. }));
        for n in 0..=N {
            let (keys, tail) = updates.accepted(n).unwrap();
            assert!(keys.eq((2..n).step_by(4).map(|i| updates.roots()[i])));
            assert_eq!(tail, (n > 0 && !(n + 1).is_multiple_of(4)).then(|| updates.roots()[n - 1]));
        }
        assert!(updates.accepted(N + 1).is_err());
    }
    check::<128>();
    check::<512>();
}

#[test]
fn sparse_tile_shares_one_scan_with_independent_causal_winners() {
    check_tile::<32>(false);
}

#[test]
fn recent_window_preserves_budget_and_causality_across_verification_widths() {
    check_tile::<3>(true);
    check_tile::<4>(true);
    check_tile::<5>(true);
    check_tile::<6>(true);
    check_tile::<7>(true);
    check_tile::<32>(true);
}

fn check_tile<const ROWS: usize>(recent: bool) {
    use proxima_tensor::spec::{AttentionHistory, KeyPool, count_constant};
    let pool = KeyPool::new(8, 4).unwrap();
    let pool = if recent { pool.with_recent_window() } else { pool };
    for past in pool.dense_limit()..=pool.dense_limit() + pool.width() {
        let mut p = Vec::new();
        let one = Extent::Static(1);
        let count = (past + ROWS) / pool.width();
        let keys = input_leaf(&mut p, SCORE_TYPE, vec![Extent::Static(count as u32), one], "keys");
        let up = input_leaf(&mut p, SCORE_TYPE, vec![one, one], "up");
        let down = input_leaf(&mut p, SCORE_TYPE, vec![one, one], "down");
        let scale = input_leaf(&mut p, SCORE_TYPE, vec![], "scale");
        let len = count_constant(&mut p, past as u32);
        let queries = core::array::from_fn::<_, ROWS, _>(|i| if i % 2 == 0 { up } else { down });
        let history = pool.verify_history(&mut p, past, len, keys, queries, scale).unwrap();
        if ROWS > pool.width() {
            assert_eq!(p.iter().filter(|op| matches!(op,
                Op::Reduce(r) if r.keep == proxima_tensor::Keep::Scan
            )).count(), 1);
        }
        let AttentionHistory::Selected { cached, exclude_current } = history else { panic!() };
        let mut roots = vec![cached.rows];
        roots.extend(cached.padding.map(|p| p.0));
        roots.extend(exclude_current);
        let inputs: [(&str, &[HostElement]); 4] = [
            ("keys", &[-3., -2., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10.][..count]),
            ("up", &[1.]), ("down", &[-1.]), ("scale", &[1.]),
        ];
        let named = inputs.map(|(name, data)| (name, QuantizedBlock::from(data)));
        let cpu = proxima_tensor::cpu::evaluate_named_operands(&p, &[], &named, &roots).unwrap();
        let plan = omega::plan_named(&p, &[], &named, &roots, NumericPolicy::default()).unwrap();
        let gpu = omega::execute_plan_named(&plan, &named).unwrap();
        for result in [&cpu, &gpu] {
            let rows = result.get(cached.rows).unwrap().0;
            let pads = cached.padding.map(|p| result.get(p.0).unwrap().0);
            let excluded = exclude_current.map(|id| result.get(id).unwrap().0);
            for i in 0..ROWS {
                let length = past + i + 1;
                let blocks = length / pool.width();
                let cells: Vec<_> = pool.cells(length, |b| {
                    let protected = if recent {
                        let window = match length % 16 {
                            0 => 6, 8 => 5, 4 | 12 => 4, 2 | 6 | 10 | 14 => 3, _ => 2,
                        };
                        blocks - (length - window) / pool.width()
                    } else { 0 };
                    if b >= blocks - protected { true }
                    else if i % 2 == 1 { b < 2 - protected } else if blocks == 3 { b == 0 || b == 2 } else { b >= blocks - 2 }
                }).collect();
                let slots = pool.keep(past) * pool.width() + past % pool.width();
                for j in 0..slots {
                    let expected = cells.get(j).copied().filter(|&x| x < past);
                    assert_eq!(pads.is_some_and(|p| p[i * slots + j] != 0.), expected.is_none(), "past {past} row {i} slot {j}");
                    assert_eq!(rows[i * slots + j] as usize, expected.unwrap_or(past - 1));
                }
                for j in 0..ROWS {
                    assert_eq!(excluded.is_some_and(|e| e[i * ROWS + j] != 0.), j <= i && !cells.contains(&(past + j)));
                }
            }
        }
    }
}

#[test]
fn indexed_prefill_tiles_fit_device_bindings() {
    use proxima_tensor::spec::KeyPool;
    const ROWS: usize = 32;
    let pool = KeyPool::new(2048, 4).unwrap();
    for prefix in [2048, 2080, 2051] {
        let blocks = (prefix + ROWS) / pool.width();
        let (program, symbols, roots, source) = support::partial_rotary_with_history::<64, 32>(
            ROWS as u64, prefix as u64, prefix as u64, 2, |p, len| {
                let one = Extent::Static(1);
                let keys = input_leaf(p, SCORE_TYPE, vec![Extent::Static(blocks as u32), one], "index_keys");
                let query = input_leaf(p, SCORE_TYPE, vec![one, one], "index_query");
                let scale = input_leaf(p, SCORE_TYPE, vec![], "index_scale");
                pool.verify_history(p, prefix, len, keys, [query; ROWS], scale).unwrap()
            },
        );
        let named = support::as_named_blocks(&source);
        let plan = omega::plan_named(&program, &symbols, &named, &roots, support::production_numeric_policy()).unwrap();
        eprintln!("prefix {prefix}");
        omega::execute_plan_named(&plan, &named).unwrap();
    }
}
