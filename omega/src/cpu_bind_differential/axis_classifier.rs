//! Every place that reads a bound op's iteration axes must give each axis the same role. This
//! compares the shared reading in proxima-tensor (`product_contraction`,
//! `unit_batched_product_contraction`, `dense_batched_contraction`) with omega's packed-row
//! reading (`split_token_feature_axes`, `routed_axes_leave_one_token_row`) over a host-only
//! corpus, and prints one line per (op, classifier) so a disagreement is read from data.

use std::collections::{BTreeMap, BTreeSet};

use proxima_numeric::{DType, NumericPolicy};
use proxima_tensor::axis_ownership;
use proxima_tensor::spec::{
    elementwise, grouped_gathered_expert_product, input_leaf, non_causal_attention_heads,
    reduce_like, scalar_constant_like, slotwise_gathered_expert_product,
};
use proxima_tensor::{
    BoundOp, BoundOpKind, ContractionLimits, Executes, Extent, Keep, NodeId, Op,
    ProductContraction, ReduceInit, ScalarOp, dense_batched_contraction, infer,
    product_contraction, unit_batched_product_contraction,
};

use super::{
    BindConfig, Fixture, all_fixtures, bind_and_lower, block_formats, input, input_dtype,
    leaf_formats, model_fixtures, plain, root_of,
};
use crate::lowering::token_split::{routed_axes_leave_one_token_row, split_token_feature_axes};
use crate::msl::executes;

type Roles = Vec<&'static str>;
type ProductBuilder = fn(&mut Vec<Op>, NodeId, NodeId, NodeId) -> NodeId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Allowed {
    RoutedSelAxisTheActivationDoesNotStride,
    RoutedCollapseBelowTiledMinimum,
}

fn allow_list(contraction: Option<ContractionLimits>) -> [(Allowed, usize); 2] {
    [
        (Allowed::RoutedSelAxisTheActivationDoesNotStride, 26),
        (
            Allowed::RoutedCollapseBelowTiledMinimum,
            if contraction.is_some() { 26 } else { 0 },
        ),
    ]
}

struct Reading<'op> {
    op: &'op BoundOp,
    output_axes: &'op [u16],
    weight: usize,
}

impl Reading<'_> {
    fn strided(&self, slot: usize, axis: u16) -> bool {
        self.op.operands()[slot].1.stride(axis) != 0
    }

    fn broadcast(&self, axis: u16) -> bool {
        !self.strided(0, axis) && !self.strided(1, axis)
    }
}

fn shared_roles(reading: &Reading<'_>, facts: &ProductContraction) -> Roles {
    reading
        .output_axes
        .iter()
        .enumerate()
        .map(|(position, &axis)| {
            if facts.routed_positions.contains(&position) {
                "routed"
            } else if facts.token_positions.contains(&position) {
                "token"
            } else if facts.feature_positions.contains(&position) {
                "feature"
            } else if reading.broadcast(axis) {
                "broadcast"
            } else {
                "batch"
            }
        })
        .collect()
}

fn packed_row_roles(output_axes: &[u16], token_axes: &[u16]) -> Roles {
    output_axes
        .iter()
        .map(|axis| {
            if token_axes.contains(axis) {
                "token"
            } else {
                "feature"
            }
        })
        .collect()
}

fn token_set(output_axes: &[u16], roles: &Roles) -> BTreeSet<u16> {
    output_axes
        .iter()
        .zip(roles)
        .filter(|(_, role)| matches!(**role, "token" | "routed"))
        .map(|(&axis, _)| axis)
        .collect()
}

fn weight_slot(bound: &BoundOp) -> usize {
    let operands = bound.operands();
    let gathered: Vec<usize> = (0..operands.len())
        .filter(|&slot| operands[slot].2.is_some())
        .collect();
    let packed: Vec<usize> = (0..operands.len())
        .filter(|&slot| operands[slot].3.is_some())
        .collect();
    match (gathered.as_slice(), packed.as_slice()) {
        ([slot], _) | ([], [slot]) => *slot,
        _ => dense_batched_contraction(bound).map_or(0, |(slot, _)| slot),
    }
}

#[derive(Default)]
struct Tally {
    ops: usize,
    shared: usize,
    unit_batched: usize,
    dense_batched: usize,
    packed_row: usize,
    observed: BTreeMap<Allowed, usize>,
    unlisted: Vec<String>,
}

fn note(tally: &mut Tally, allowed: Allowed, line: &str) {
    println!("axis_classifier disagreement allowed={allowed:?} {line}");
    *tally.observed.entry(allowed).or_default() += 1;
}

fn compare(
    label: &str,
    bound: &BoundOp,
    contraction: Option<ContractionLimits>,
    tally: &mut Tally,
) {
    let BoundOpKind::Reduce {
        keep: Keep::Reduce,
        output_axes,
        operands,
        ..
    } = &bound.kind
    else {
        return;
    };
    if operands.len() != 2 {
        return;
    }
    let weight = weight_slot(bound);
    let reading = Reading {
        op: bound,
        output_axes,
        weight,
    };
    let a1 = product_contraction(bound, weight);
    let a2 = unit_batched_product_contraction(bound, weight);
    let a3 = dense_batched_contraction(bound);
    if a1.is_none() && a2.is_none() && a3.is_none() {
        return;
    }
    tally.ops += 1;
    let a1_roles = a1.as_ref().map(|facts| shared_roles(&reading, facts));
    let a2_roles = a2.as_ref().map(|facts| shared_roles(&reading, facts));
    let a3_roles = a3.as_ref().map(|(_, facts)| shared_roles(&reading, facts));
    println!(
        "axis_classifier op={label} weight={weight} axes={output_axes:?} extents={:?}",
        bound.extents
    );
    for (name, roles, total) in [
        ("A1", &a1_roles, a1.as_ref().map(|facts| facts.token_total)),
        ("A2", &a2_roles, a2.as_ref().map(|facts| facts.token_total)),
        (
            "A3",
            &a3_roles,
            a3.as_ref().map(|(_, facts)| facts.token_total),
        ),
    ] {
        println!(
            "axis_classifier op={label} classifier={name} roles={roles:?} token_total={total:?}"
        );
    }
    tally.shared += usize::from(a1.is_some());
    tally.unit_batched += usize::from(a2.is_some());
    tally.dense_batched += usize::from(a3.is_some());
    assert_eq!(
        a1,
        a2.clone().filter(|_| a1.is_some()),
        "{label}: A2 widens A1 only where batch is non-empty"
    );
    let (Some(a1), Some(a1_roles)) = (a1, a1_roles) else {
        return;
    };
    if let (Some((a3_weight, a3_facts)), Some(a3_roles)) = (&a3, &a3_roles)
        && (a1_roles != *a3_roles || a3_facts.token_total != a1.token_total)
    {
        let line = format!(
            "op={label} A1={a1_roles:?} total={} A3[w{a3_weight}]={a3_roles:?} total={}",
            a1.token_total, a3_facts.token_total
        );
        tally.unlisted.push(format!("A1 vs A3: {line}"));
    }
    compare_packed_row(label, &reading, &a1, &a1_roles, contraction, tally);
}

fn compare_packed_row(
    label: &str,
    reading: &Reading<'_>,
    a1: &ProductContraction,
    a1_roles: &Roles,
    contraction: Option<ContractionLimits>,
    tally: &mut Tally,
) {
    let bound = reading.op;
    let BoundOpKind::Reduce { out_layout, .. } = &bound.kind else {
        return;
    };
    let (weight_layout, other_layout) = (
        &bound.operands()[reading.weight].1,
        &bound.operands()[1 - reading.weight].1,
    );
    let split = split_token_feature_axes(
        reading.output_axes,
        weight_layout,
        other_layout,
        out_layout,
        &bound.extents,
    );
    tally.packed_row += 1;
    let collapsed = split.clone().map(|(split_tokens, split_features)| {
        let (final_tokens, _) = routed_axes_leave_one_token_row(
            bound,
            reading.weight,
            split_tokens.clone(),
            split_features,
            reading.output_axes,
            contraction,
        );
        (split_tokens, final_tokens)
    });
    let split_roles = collapsed
        .as_ref()
        .map(|(tokens, _)| packed_row_roles(reading.output_axes, tokens));
    let final_roles = collapsed
        .as_ref()
        .map(|(_, tokens)| packed_row_roles(reading.output_axes, tokens));
    println!(
        "axis_classifier op={label} classifier=B split={} roles={split_roles:?} after_routed_collapse={final_roles:?}",
        if split.is_some() { "some" } else { "none" }
    );
    let expected: BTreeSet<u16> = token_set(reading.output_axes, a1_roles)
        .into_iter()
        .filter(|&axis| {
            !(a1_roles[reading
                .output_axes
                .iter()
                .position(|&candidate| candidate == axis)
                .unwrap_or(0)]
                == "routed"
                && !reading.strided(1 - reading.weight, axis))
        })
        .collect();
    let unstridden_routed = token_set(reading.output_axes, a1_roles).len() != expected.len();
    let line = format!("op={label} A1={a1_roles:?} B={split_roles:?} B_collapsed={final_roles:?}");
    if let Some(roles) = &split_roles
        && token_set(reading.output_axes, roles) != expected
    {
        tally.unlisted.push(format!(
            "B split token set != A1 minus unstrided routed axes: {line}"
        ));
    }
    if split.is_none() && unstridden_routed {
        note(
            tally,
            Allowed::RoutedSelAxisTheActivationDoesNotStride,
            &line,
        );
    } else if split.is_none() && !a1.token_positions.is_empty() {
        let feature_before_token = a1.feature_positions.iter().min()
            < a1.token_positions.iter().max()
            && !a1.feature_positions.is_empty();
        if !feature_before_token {
            tally.unlisted.push(format!(
                "B declined an ordering the ownership reading folds: {line}"
            ));
        }
    }
    if collapsed.is_some_and(|(split_tokens, final_tokens)| split_tokens != final_tokens) {
        note(tally, Allowed::RoutedCollapseBelowTiledMinimum, &line);
    }
}

fn float_and_route() -> (DType, DType) {
    let models = model_fixtures();
    (
        input_dtype(&models[0].program, DType::is_float),
        input_dtype(&models[1].program, DType::is_integer),
    )
}

fn two_activation_axes(
    dtype: DType,
    activation_shape: &[u32],
    weight_shape: &[u32],
    maps: (&str, &str, &str),
    name: &str,
) -> Fixture {
    let mut program = Vec::new();
    let activation = input(&mut program, dtype, activation_shape);
    let weight = input(&mut program, dtype, weight_shape);
    let product = elementwise(
        &mut program,
        dtype,
        ScalarOp::Multiply,
        &[(weight, maps.0), (activation, maps.1)],
    )
    .expect("product appends");
    reduce_like(
        &mut program,
        ScalarOp::Add,
        ReduceInit::Zero,
        product,
        "abok->abok",
        maps.2,
    )
    .expect("reduce appends");
    plain(name, program.clone(), &[], vec![root_of(&program)])
}

fn gathered_fixtures(dtype: DType, route_dtype: DType) -> Vec<Fixture> {
    let mut fixtures = Vec::new();
    for sequence in [1u32, 4] {
        for selected in [2u32, 3] {
            for slotwise in [false, true] {
                let mut program = Vec::new();
                let stack = input(&mut program, dtype, &[4, 16, 8]);
                let route = input(&mut program, route_dtype, &[sequence, selected]);
                let (activation, build): (_, ProductBuilder) = if slotwise {
                    (
                        input(&mut program, dtype, &[sequence, selected, 16]),
                        slotwise_gathered_expert_product,
                    )
                } else {
                    (
                        input(&mut program, dtype, &[sequence, 16]),
                        grouped_gathered_expert_product,
                    )
                };
                let product = build(&mut program, stack, route, activation);
                reduce_like(
                    &mut program,
                    ScalarOp::Add,
                    ReduceInit::Zero,
                    product,
                    "skio->skio",
                    "sko->skio",
                )
                .expect("reduce appends");
                let form = if slotwise { "slotwise" } else { "grouped" };
                fixtures.push(plain(
                    &format!("{form} gathered experts s={sequence} sel={selected}"),
                    program.clone(),
                    &[],
                    vec![root_of(&program)],
                ));
            }
        }
    }
    fixtures
}

fn down_fold_fixtures(dtype: DType, route_dtype: DType) -> Vec<Fixture> {
    [1u32, 4]
        .into_iter()
        .map(|sequence| {
            let mut program = Vec::new();
            let stack = input(&mut program, dtype, &[4, 16, 8]);
            let route = input(&mut program, route_dtype, &[sequence, 3]);
            let activation = input(&mut program, dtype, &[sequence, 3, 16]);
            let product = slotwise_gathered_expert_product(&mut program, stack, route, activation);
            reduce_like(
                &mut program,
                ScalarOp::Add,
                ReduceInit::Zero,
                product,
                "skio->skio",
                "so->skio",
            )
            .expect("reduce appends");
            plain(
                &format!("slotwise down fold with combine s={sequence} sel=3"),
                program.clone(),
                &[],
                vec![root_of(&program)],
            )
        })
        .collect()
}

fn attention_fixture(dtype: DType) -> Fixture {
    let mut program = Vec::new();
    let leaf = |program: &mut Vec<Op>, name: &str, shape: &[u32]| {
        input_leaf(
            program,
            dtype,
            shape.iter().map(|&size| Extent::Static(size)).collect(),
            name,
        )
    };
    let query = leaf(&mut program, "q", &[3, 3, 2]);
    let key = leaf(&mut program, "k", &[5, 3, 2]);
    let value = leaf(&mut program, "v", &[5, 3, 2]);
    let scale = scalar_constant_like(&mut program, 0.5, query).expect("scale builds");
    non_causal_attention_heads(&mut program, &[(query, key)], value, scale, "u", "i", "d")
        .expect("attention builds");
    plain(
        "attention heads",
        program.clone(),
        &[],
        vec![root_of(&program)],
    )
}

fn extra_fixtures() -> Vec<Fixture> {
    let (dtype, route_dtype) = float_and_route();
    let mut fixtures = gathered_fixtures(dtype, route_dtype);
    fixtures.push(two_activation_axes(
        dtype,
        &[2, 3, 16],
        &[8, 16],
        ("ok->abok", "abk->abok", "abo->abok"),
        "dense two activation-only axes",
    ));
    fixtures.push(two_activation_axes(
        dtype,
        &[1, 3, 16],
        &[8, 16],
        ("ok->abok", "abk->abok", "abo->abok"),
        "dense activation strides an extent-1 axis",
    ));
    fixtures.push(two_activation_axes(
        dtype,
        &[3, 16],
        &[1, 8, 16],
        ("aok->abok", "bk->abok", "abo->abok"),
        "dense weight strides an extent-1 axis",
    ));
    fixtures.push(attention_fixture(dtype));
    fixtures.extend(down_fold_fixtures(dtype, route_dtype));
    for format in block_formats() {
        let block = u32::from(format.elements_per_block());
        let mut program = Vec::new();
        let stack = input(&mut program, dtype, &[4, block, 8]);
        let route = input(&mut program, route_dtype, &[4, 3]);
        let activation = input(&mut program, dtype, &[4, block]);
        let product = grouped_gathered_expert_product(&mut program, stack, route, activation);
        reduce_like(
            &mut program,
            ScalarOp::Add,
            ReduceInit::Zero,
            product,
            "skio->skio",
            "sko->skio",
        )
        .expect("reduce appends");
        fixtures.push(Fixture {
            name: format!(
                "{} packed grouped gathered experts s=4 sel=3",
                format.name().unwrap_or("unnamed")
            ),
            outputs: vec![root_of(&program)],
            program,
            symbols: Vec::new(),
            packed: vec![(stack, format)],
        });
    }
    fixtures
}

#[test]
fn every_axis_classifier_assigns_the_same_role_where_it_answers_the_same_question() {
    let mut fixtures = all_fixtures();
    fixtures.extend(extra_fixtures());
    let mut tally = Tally::default();
    let contraction = executes().contraction;
    let mut bound_ops = 0;
    for fixture in &fixtures {
        let shapes = infer(&fixture.program, &fixture.symbols).expect("fixture infers");
        let formats = leaf_formats(fixture);
        let config = BindConfig::new(NumericPolicy::bit_exact(), true, &formats)
            .with_fused_cached_attention(true);
        let bound = bind_and_lower(
            &fixture.program,
            &shapes,
            &fixture.outputs,
            &config,
            &Executes::CPU,
        )
        .expect("the shared stage binds the fixture");
        for (index, op) in bound.resolved.iter().enumerate() {
            bound_ops += 1;
            compare(
                &format!("{}#{index}", fixture.name),
                op,
                contraction,
                &mut tally,
            );
        }
    }
    println!(
        "axis_classifier corpus fixtures={} bound_ops={bound_ops} compared_ops={} A1={} A2={} A3={} B={} observed={:?}",
        fixtures.len(),
        tally.ops,
        tally.shared,
        tally.unit_batched,
        tally.dense_batched,
        tally.packed_row,
        tally.observed
    );
    assert!(
        bound_ops > 0 && tally.ops > 0,
        "the corpus bound no two-operand reduce"
    );
    for (name, seen) in [
        ("A1", tally.shared),
        ("A2", tally.unit_batched),
        ("A3", tally.dense_batched),
        ("B", tally.packed_row),
    ] {
        assert!(seen > 0, "classifier {name} saw no op");
    }
    assert!(
        tally.unlisted.is_empty(),
        "disagreements not on the allow-list:\n{}",
        tally.unlisted.join("\n")
    );
    for (entry, expected) in allow_list(contraction) {
        let seen = tally.observed.get(&entry).copied().unwrap_or(0);
        assert_eq!(
            seen, expected,
            "allow-list entry {entry:?} fired {seen} times"
        );
    }
}

struct CpuReading {
    row_positions: Vec<usize>,
    leading_total: u64,
}

fn cpu_quantized_reading(reading: &Reading<'_>) -> Option<CpuReading> {
    let mut row_positions = Vec::new();
    let mut leading_total = 1;
    for (position, &axis) in reading.output_axes.iter().enumerate() {
        match (
            reading.strided(reading.weight, axis),
            reading.strided(1 - reading.weight, axis),
        ) {
            (true, false) => row_positions.push(position),
            (true, true) => return None,
            (false, _) => leading_total *= reading.op.extents[usize::from(axis)],
        }
    }
    Some(CpuReading {
        row_positions,
        leading_total,
    })
}

#[test]
fn the_cpu_quantized_reduce_reads_rows_and_leading_from_the_ownership_reading() {
    let mut fixtures = all_fixtures();
    fixtures.extend(extra_fixtures());
    let (mut both, mut selection, mut replicated, mut ownership_only) = (0, 0, 0, 0);
    let mut disagreements = Vec::new();
    for fixture in &fixtures {
        let shapes = infer(&fixture.program, &fixture.symbols).expect("fixture infers");
        let formats = leaf_formats(fixture);
        let config = BindConfig::new(NumericPolicy::bit_exact(), true, &formats)
            .with_fused_cached_attention(true);
        let bound = bind_and_lower(
            &fixture.program,
            &shapes,
            &fixture.outputs,
            &config,
            &Executes::CPU,
        )
        .expect("the shared stage binds the fixture");
        for (index, op) in bound.resolved.iter().enumerate() {
            let BoundOpKind::Reduce {
                keep: Keep::Reduce,
                output_axes,
                operands,
                ..
            } = &op.kind
            else {
                continue;
            };
            if operands.len() != 2 {
                continue;
            }
            let weight = weight_slot(op);
            let reading = Reading {
                op,
                output_axes,
                weight,
            };
            let (cpu, owned) = (cpu_quantized_reading(&reading), axis_ownership(op, weight));
            let label = format!(
                "{}#{index} cpu={} ownership={}",
                fixture.name,
                cpu.is_some(),
                owned.is_some()
            );
            let (Some(cpu), Some(owned)) = (cpu, owned) else {
                ownership_only += 1;
                println!(
                    "axis_classifier cpu one-sided {label} axes={output_axes:?} extents={:?}",
                    op.extents
                );
                continue;
            };
            both += 1;
            selection += usize::from(!owned.selection_axes.is_empty());
            replicated += usize::from(!owned.replicated_positions.is_empty());
            let unowned_extent: u64 = owned
                .replicated_positions
                .iter()
                .map(|&position| op.extents[usize::from(output_axes[position])])
                .product();
            if cpu.row_positions != owned.feature_positions
                || cpu.leading_total != owned.token_total * unowned_extent
            {
                disagreements.push(format!(
                    "{label}: cpu rows={:?} leading={} ownership features={:?} token_total={} replicated_extent={unowned_extent}",
                    cpu.row_positions, cpu.leading_total, owned.feature_positions, owned.token_total
                ));
            }
        }
    }
    println!(
        "axis_classifier cpu companion fixtures={} both={both} selection_axis_ops={selection} replicated_ops={replicated} one_sided={ownership_only}",
        fixtures.len()
    );
    assert!(
        both > 0 && selection > 0,
        "the corpus read no selection axis"
    );
    assert!(
        disagreements.is_empty(),
        "cpu rows/leading disagree with the ownership reading:\n{}",
        disagreements.join("\n")
    );
}

#[cfg(feature = "cuda")]
#[test]
fn the_cuda_activation_row_reader_agrees_with_the_ownership_reading_over_the_corpus() {
    let mut fixtures = all_fixtures();
    fixtures.extend(extra_fixtures());
    let (mut two_operand, mut owned, mut unowned, mut varying) = (0, 0, 0, 0);
    for fixture in &fixtures {
        let shapes = infer(&fixture.program, &fixture.symbols).expect("fixture infers");
        let formats = leaf_formats(fixture);
        let config = BindConfig::new(NumericPolicy::bit_exact(), true, &formats)
            .with_fused_cached_attention(true);
        let bound = bind_and_lower(
            &fixture.program,
            &shapes,
            &fixture.outputs,
            &config,
            &Executes::CPU,
        )
        .expect("the shared stage binds the fixture");
        for (index, op) in bound.resolved.iter().enumerate() {
            let BoundOpKind::Reduce {
                keep: Keep::Reduce,
                output_axes,
                operands,
                ..
            } = &op.kind
            else {
                continue;
            };
            if operands.len() != 2 {
                continue;
            }
            two_operand += 1;
            let weight = weight_slot(op);
            let Some(facts) = axis_ownership(op, weight).and_then(ProductContraction::plain_roles)
            else {
                unowned += 1;
                continue;
            };
            owned += 1;
            let activation = &operands[1 - weight].1;
            let by_ownership = facts.activation_varying_axes(&op.extents, output_axes, activation);
            let by_strides: Vec<u16> = output_axes
                .iter()
                .copied()
                .filter(|&axis| activation.stride(axis) != 0 && op.extents[usize::from(axis)] != 1)
                .collect();
            varying += by_ownership.len();
            assert_eq!(
                by_ownership, by_strides,
                "{}#{index}: the activation-varying axes leave the ownership reading",
                fixture.name
            );
        }
    }
    println!(
        "axis_classifier cuda companion fixtures={} two_operand={two_operand} owned={owned} unowned={unowned} varying_axes={varying}",
        fixtures.len()
    );
    assert!(
        owned > 0 && varying > 0,
        "the corpus read no activation-varying axis"
    );
}
