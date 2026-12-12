//! Moving a retained [`BoundOp`] list to a new row count without binding again.
//!
//! Within one kernel class, binding the same program at two row counts gives the same ops
//! (same kinds, fusion bodies and operand nodes) whose integers (extents, strides, bases,
//! lookup extents) are affine in the row count. [`row_template`] proves that for the
//! reference binds it is handed and records each integer as `base + slope * (rows - base_rows)`;
//! [`apply_row_template`] evaluates it. A cached-attention op is also handed back: its counts
//! follow its operands shapes ([`refresh_cached_attention`]).

use alloc::vec::Vec;
use core::cell::{Cell, RefCell};

use super::refit_cached_attention::refresh_attention;
use super::types_layout_boundop::{BoundOp, BoundOpKind, BoundOperands, Layout, Lookup};
#[cfg(feature = "std")]
use crate::error::TensorError;
#[cfg(feature = "std")]
use crate::op::Op;
use crate::shape::Shapes;
#[cfg(feature = "std")]
use crate::shape::infer;

type Fields = Vec<(i128, i128)>;

/// `(rows of the base bind, one entry per op)`.
pub type RowTemplate = (u64, Vec<Fields>);

type Unsigned<'visit> = &'visit mut dyn FnMut(&mut u64);
type Signed<'visit> = &'visit mut dyn FnMut(&mut i64);

/// `refresh_attention` for a caller outside this crate: the op moved to `next`'s shapes.
#[must_use]
pub fn refresh_cached_attention(bound: &BoundOp, next: &Shapes) -> Option<BoundOp> {
    refresh_attention(bound, next)
}

fn visit_layout(layout: &mut Layout, signed: Signed<'_>) {
    signed(&mut layout.base);
    layout.strides.iter_mut().for_each(signed);
}

fn visit_lookup(lookup: &mut Lookup, unsigned: Unsigned<'_>, signed: Signed<'_>) {
    visit_layout(&mut lookup.index_layout, signed);
    signed(&mut lookup.element_stride);
    unsigned(&mut lookup.extent);
}

fn visit_operands(operands: &mut BoundOperands, unsigned: Unsigned<'_>, signed: Signed<'_>) {
    for (_, layout, lookup, _) in operands {
        visit_layout(layout, signed);
        if let Some(lookup) = lookup {
            visit_lookup(lookup, unsigned, signed);
        }
    }
}

/// Every integer `bound` carries, in a fixed order; `false` for a kind this does not enumerate.
/// `counts` adds a cached-attention op's row and key counts, which follow its operands' shapes
/// rather than the row count alone, so only the structural comparison visits them.
fn visit_integers(
    bound: &mut BoundOp,
    counts: bool,
    unsigned: Unsigned<'_>,
    signed: Signed<'_>,
) -> bool {
    bound.extents.iter_mut().for_each(&mut *unsigned);
    match &mut bound.kind {
        BoundOpKind::Iota | BoundOpKind::Constant { .. } => true,
        BoundOpKind::BlockQuantize { operands, .. } => {
            visit_operands(operands, unsigned, signed);
            true
        }
        BoundOpKind::Elementwise { operands, .. }
        | BoundOpKind::ElementwiseTwin { operands, .. } => {
            visit_operands(operands, unsigned, signed);
            true
        }
        BoundOpKind::Reduce {
            operands,
            out_layout,
            out_scatter,
            epilogue_operands,
            ..
        } => {
            visit_operands(operands, unsigned, signed);
            visit_layout(out_layout, signed);
            if let Some(lookup) = out_scatter {
                visit_lookup(lookup, unsigned, signed);
            }
            visit_operands(epilogue_operands, unsigned, signed);
            true
        }
        BoundOpKind::CachedAttention {
            operands,
            query_rows,
            cached_key_rows,
            new_key_rows,
            cached_lower_inclusive,
            new_upper_inclusive,
            ..
        } => {
            visit_operands(operands, unsigned, signed);
            if counts {
                [query_rows, cached_key_rows, new_key_rows]
                    .into_iter()
                    .for_each(unsigned);
            }
            signed(cached_lower_inclusive);
            signed(new_upper_inclusive);
            true
        }
        BoundOpKind::MoeTopK { operands, .. } => {
            visit_operands(operands, unsigned, signed);
            true
        }
        _ => false,
    }
}

/// Whether every op in `resolved` is a kind whose integers a [`RowTemplate`] can move.
#[must_use]
pub fn rows_enumerable(resolved: &[BoundOp]) -> bool {
    resolved.iter().all(|bound| {
        let mut copy = bound.clone();
        visit_integers(&mut copy, true, &mut |_| {}, &mut |_| {})
    })
}

fn integers(bound: &BoundOp) -> Option<Vec<i128>> {
    let values = RefCell::new(Vec::new());
    let mut copy = bound.clone();
    let enumerated = visit_integers(
        &mut copy,
        false,
        &mut |value| values.borrow_mut().push(i128::from(*value)),
        &mut |value| values.borrow_mut().push(i128::from(*value)),
    );
    enumerated.then(|| values.into_inner())
}

fn skeleton(bound: &BoundOp) -> Option<BoundOp> {
    let mut copy = bound.clone();
    // `lower` rewrites this form from the moved extents after every refit, so it may differ across binds
    copy.attention_per_query_head_grid = false;
    copy.attention_splits = None;
    copy.attention_tile_rows = None;
    copy.reduce_lane_major = false;
    copy.attention_form = None;
    copy.attention_row_decision = None;
    copy.quantize_groups = None;
    copy.quantize_block_width = None;
    copy.quantize_refusal = None;
    copy.row_tile_position = None;
    copy.row_tile_rows = None;
    copy.contraction_tile = None;
    copy.batched_contraction_form = None;
    copy.packed_row_k_split = None;
    copy.packed_row_simdgroup_rows = None;
    copy.packed_row_lane_run_bytes = None;
    copy.packed_row_rows = None;
    copy.packed_row_block = None;
    copy.packed_row_header_hoist = false;
    copy.packed_row_body = None;
    copy.cpu_packed_dot = None;
    copy.packed_row_refusal = None;
    copy.packed_row_level_stage_words = None;
    copy.elementwise_decoded_axes = None;
    copy.elementwise_dense_operands = Vec::new();
    copy.elementwise_coordinate_bytes = None;
    copy.elementwise_divmod_reciprocal = false;
    copy.reduce_static_extents = None;
    copy.reduce_static_unrolled = false;
    visit_integers(&mut copy, true, &mut |value| *value = 0, &mut |value| {
        *value = 0
    })
    .then_some(copy)
}

fn is_attention(bound: &BoundOp) -> bool {
    matches!(bound.kind, BoundOpKind::CachedAttention { .. })
}

fn affine_columns(rows: &[u64], columns: &[Vec<i128>]) -> Option<Fields> {
    let base_rows = i128::from(rows[0]);
    let run = i128::from(rows[1]) - base_rows;
    (0..columns[0].len())
        .map(|field| {
            let start = columns[0][field];
            let delta = columns[1][field] - start;
            let slope = (delta % run == 0).then_some(delta / run)?;
            let holds = rows
                .iter()
                .zip(columns)
                .all(|(at, column)| column[field] == start + slope * (i128::from(*at) - base_rows));
            holds.then_some((start, slope))
        })
        .collect()
}

fn three_distinct_rows(rows: &[u64]) -> bool {
    let mut distinct = rows.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    rows.len() >= 3 && distinct.len() == rows.len()
}

fn node_columns(shapes: &Shapes) -> Vec<Vec<i128>> {
    shapes
        .extents()
        .iter()
        .map(|extents| extents.iter().map(|extent| i128::from(*extent)).collect())
        .collect()
}

/// `(symbol values of the base bind, which symbols the fit varied, one entry per node and
/// dimension holding the constant followed by one coefficient per symbol)`.
pub type SymbolsTemplate = (Vec<u64>, Vec<bool>, Vec<Vec<Vec<i128>>>);

fn single_symbol_move(base: &[u64], symbols: &[u64]) -> Option<usize> {
    let mut moved = (0..base.len()).filter(|index| base[*index] != symbols[*index]);
    let index = moved.next()?;
    moved.next().is_none().then_some(index)
}

fn fitted_slopes(
    base: &[u64],
    tables: &[Vec<Vec<i128>>],
    binds: &[(&[u64], &Shapes)],
) -> Vec<Option<Vec<Vec<i128>>>> {
    (0..base.len())
        .map(|symbol| {
            let at = binds
                .iter()
                .position(|(symbols, _)| single_symbol_move(base, symbols) == Some(symbol))?;
            let run = i128::from(binds[at].0[symbol]) - i128::from(base[symbol]);
            let slopes = tables[at]
                .iter()
                .zip(&tables[0])
                .map(|(moved, start)| {
                    moved
                        .iter()
                        .zip(start)
                        .map(|(end, begin)| (end - begin) / run)
                        .collect()
                })
                .collect();
            Some(slopes)
        })
        .collect()
}

/// The template that reproduces every [`Shapes`] in `binds` (each `(symbol values, shapes)`, the
/// first being the base) with every extent affine in all symbols, or `None` when a symbol that
/// changed in some bind never changed alone, the shape tables differ in node count or rank, or an
/// extent is not affine. A symbol no bind changed is pinned to the base value.
#[must_use]
pub fn symbols_shapes_template(binds: &[(&[u64], &Shapes)]) -> Option<SymbolsTemplate> {
    let (base, base_shapes) = binds.first()?;
    let width = base.len();
    let shaped = binds.iter().all(|(symbols, shapes)| {
        symbols.len() == width && shapes.extents().len() == base_shapes.extents().len()
    });
    shaped.then_some(())?;
    let tables: Vec<Vec<Vec<i128>>> = binds
        .iter()
        .map(|(_, shapes)| node_columns(shapes))
        .collect();
    let uniform = tables.iter().all(|table| {
        table
            .iter()
            .zip(&tables[0])
            .all(|(column, first)| column.len() == first.len())
    });
    uniform.then_some(())?;
    let slopes = fitted_slopes(base, &tables, binds);
    let varying: Vec<bool> = slopes.iter().map(Option::is_some).collect();
    let nodes: Vec<Vec<Vec<i128>>> = (0..tables[0].len())
        .map(|node| {
            (0..tables[0][node].len())
                .map(|dim| {
                    let mut fields = alloc::vec![tables[0][node][dim]];
                    fields.extend(
                        slopes
                            .iter()
                            .map(|slope| slope.as_ref().map_or(0, |per_node| per_node[node][dim])),
                    );
                    fields
                })
                .collect()
        })
        .collect();
    let template = (base.to_vec(), varying, nodes);
    let reproduces = binds.iter().all(|(symbols, shapes)| {
        apply_symbols_template(&template, symbols).as_ref() == Some(*shapes)
    });
    let moved_somewhere = binds.iter().any(|(symbols, _)| symbols != base);
    let checked_apart = binds.iter().filter(|(symbols, _)| symbols != base).count()
        > template.1.iter().filter(|varied| **varied).count();
    (reproduces && moved_somewhere && checked_apart).then_some(template)
}

/// The shapes a [`symbols_shapes_template`] gives at `symbols`, or `None` when a symbol the fit
/// pinned differs from its base value, the width differs, or an extent leaves `u64`.
#[must_use]
pub fn apply_symbols_template(template: &SymbolsTemplate, symbols: &[u64]) -> Option<Shapes> {
    let (base, varying, nodes) = template;
    let pinned_hold = symbols.len() == base.len()
        && (0..base.len()).all(|index| varying[index] || symbols[index] == base[index]);
    pinned_hold.then_some(())?;
    nodes
        .iter()
        .map(|dims| {
            dims.iter()
                .map(|fields| {
                    let moved: i128 = fields[1..]
                        .iter()
                        .zip(symbols.iter().zip(base))
                        .map(|(slope, (now, was))| slope * (i128::from(*now) - i128::from(*was)))
                        .sum();
                    u64::try_from(fields[0] + moved).ok()
                })
                .collect::<Option<Vec<u64>>>()
        })
        .collect::<Option<Vec<_>>>()
        .map(Shapes::from_extents)
}

/// The fewest rows the prefill kernels share one form for: below it cached attention runs untiled.
#[cfg(feature = "std")]
pub const ROW_CLASS_MIN: u64 = 16;

/// Two row counts in the wide class other than `rows`, the points a shapes template is fitted at.
#[cfg(feature = "std")]
#[must_use]
pub fn learning_rows(rows: u64) -> Option<[u64; 2]> {
    let mut others = [rows / 2, rows / 4, rows * 2]
        .into_iter()
        .filter(|candidate| *candidate >= ROW_CLASS_MIN && *candidate != rows);
    Some([others.next()?, others.next()?])
}

/// The shapes of `program` at `symbols`: the learned `template` when it covers them (every symbol
/// it pinned holds, the row count is in the wide class or the build's own, and it yields one
/// extent row per node), else [`infer`]. The one place a refit's shapes come from.
///
/// # Errors
/// [`TensorError`] from inference when the template does not cover `symbols`.
#[cfg(feature = "std")]
pub fn shapes_at(
    program: &[Op],
    symbols: &[u64],
    template: Option<&SymbolsTemplate>,
) -> Result<Shapes, TensorError> {
    let rows = symbols.first().copied().unwrap_or(0);
    let moved = template
        .filter(|(base, varying, _)| {
            varying.first() != Some(&true) || rows >= ROW_CLASS_MIN || base.first() == Some(&rows)
        })
        .and_then(|template| apply_symbols_template(template, symbols))
        .filter(|shapes| shapes.extents().len() == program.len());
    match moved {
        Some(shapes) => Ok(shapes),
        None => infer(program, symbols),
    }
}

/// Fits every extent affine in all symbols from shape inference at the build `symbols`, at two
/// other row counts when the plan is wide, at each later symbol moved alone, and at every symbol
/// moved together, so a refit at a new row count and a new kv is [`shapes_at`] without inference.
/// `None` when inference fails at a point or the extents are not affine. A point repeated by the
/// walk is inferred once, and `known` is the caller's own shapes at `symbols`, taken as the base
/// point instead of inferring it again.
#[cfg(feature = "std")]
#[must_use]
pub fn learn_shapes_template(
    program: &[Op],
    symbols: &[u64],
    known: Option<&Shapes>,
) -> Option<SymbolsTemplate> {
    let wide_rows = learning_rows(symbols.first().copied().unwrap_or(0));
    let moved_alone = |index: usize, value: u64| {
        let mut moved = symbols.to_vec();
        moved[index] = value;
        moved
    };
    let mut points = alloc::vec![symbols.to_vec()];
    points.extend(
        wide_rows
            .into_iter()
            .flatten()
            .map(|rows| moved_alone(0, rows)),
    );
    points.extend((1..symbols.len()).map(|index| moved_alone(index, symbols[index] + 1)));
    let joint: Vec<u64> = symbols
        .iter()
        .enumerate()
        .map(|(index, value)| match (index, wide_rows) {
            (0, Some([_, second])) => second,
            (0, None) => *value,
            _ => value + 3,
        })
        .collect();
    points.push(joint);
    let mut distinct: Vec<Vec<u64>> = Vec::with_capacity(points.len());
    for point in points {
        if !distinct.contains(&point) {
            distinct.push(point);
        }
    }
    let points = distinct;
    let inferred: Option<Vec<Shapes>> = points
        .iter()
        .map(|point| match known {
            Some(shapes) if point == symbols => Some(shapes.clone()),
            _ => shapes_at(program, point, None).ok(),
        })
        .collect();
    let binds: Option<Vec<(&[u64], &Shapes)>> = inferred
        .as_ref()
        .map(|all| points.iter().map(Vec::as_slice).zip(all).collect());
    binds.as_deref().and_then(symbols_shapes_template)
}

fn fit(binds: &[(u64, &[BoundOp])], position: usize) -> Option<Fields> {
    let rows: Vec<u64> = binds.iter().map(|(at, _)| *at).collect();
    let reference = skeleton(&binds[0].1[position])?;
    let columns: Vec<Vec<i128>> = binds
        .iter()
        .map(|(_, ops)| {
            let same = skeleton(&ops[position])? == reference;
            same.then(|| integers(&ops[position])).flatten()
        })
        .collect::<Option<_>>()?;
    let uniform = columns
        .iter()
        .all(|column| column.len() == columns[0].len());
    uniform.then(|| affine_columns(&rows, &columns)).flatten()
}

/// The template that reproduces every bind in `binds` (each `(rows, ops)`, the first being the
/// base), or `None` when fewer than three binds are given (two points cannot show affinity),
/// the lists differ in length, two binds share a row count, any op differs in more than its
/// integers, an integer is not affine in the row count, or a kind is not enumerated.
#[must_use]
pub fn row_template(binds: &[(u64, &[BoundOp])]) -> Option<RowTemplate> {
    let (base_rows, base) = binds.first()?;
    let rows: Vec<u64> = binds.iter().map(|(at, _)| *at).collect();
    let shaped = three_distinct_rows(&rows) && binds.iter().all(|(_, ops)| ops.len() == base.len());
    shaped.then_some(())?;
    let positions = (0..base.len())
        .map(|position| fit(binds, position))
        .collect::<Option<Vec<_>>>()?;
    Some((*base_rows, positions))
}

fn set_fields(bound: &mut BoundOp, fields: &Fields, delta: i128) -> bool {
    let index = Cell::new(0_usize);
    let valid = Cell::new(true);
    let next = || {
        let current = index.get();
        index.set(current + 1);
        fields
            .get(current)
            .map(|(start, slope)| start + slope * delta)
    };
    let enumerated = visit_integers(
        bound,
        false,
        &mut |value| match next().map(u64::try_from) {
            Some(Ok(set)) => *value = set,
            _ => valid.set(false),
        },
        &mut |value| match next().map(i64::try_from) {
            Some(Ok(set)) => *value = set,
            _ => valid.set(false),
        },
    );
    enumerated && valid.get() && index.get() == fields.len()
}

/// Sets every integer of every enumerated op in `resolved` to its value at `rows`; returns the
/// cached-attention positions the caller refreshes against the new shapes, or `None` when `resolved` is not the
/// list the template was fitted to.
#[must_use]
pub fn apply_row_template(
    template: &RowTemplate,
    rows: u64,
    resolved: &mut [BoundOp],
) -> Option<Vec<usize>> {
    let (base_rows, positions) = template;
    (resolved.len() == positions.len()).then_some(())?;
    let delta = i128::from(rows) - i128::from(*base_rows);
    let mut left = Vec::new();
    for (position, (bound, fields)) in resolved.iter_mut().zip(positions).enumerate() {
        set_fields(bound, fields, delta).then_some(())?;
        if is_attention(bound) {
            left.push(position);
        }
    }
    Some(left)
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::map::{self, IndexMap};
    use crate::op::{Extent, Keep, NodeId, Op, Reduce, ReduceInit, ScalarOp, append};
    use crate::{bind_with_fusion, shape};
    use proxima_numeric::DType;
    use proxima_numeric::NumericPolicy;

    type Check = Result<(), &'static str>;

    fn matmul_program() -> (Vec<Op>, NodeId) {
        let mut program = Vec::new();
        let input = |shape: Vec<Extent>| Op::Input {
            dtype: DType::FLOAT32,
            shape,
            name: None,
        };
        let lhs = append(
            &mut program,
            input(vec![Extent::Symbolic(0), Extent::Static(8)]),
        );
        let rhs = append(
            &mut program,
            input(vec![Extent::Static(8), Extent::Static(4)]),
        );
        let product = append(
            &mut program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Multiply,
                operands: vec![
                    (lhs, IndexMap::Affine(map::projection(3, &[0, 2]))),
                    (rhs, IndexMap::Affine(map::projection(3, &[2, 1]))),
                ],
                name: None,
            },
        );
        let sum = append(
            &mut program,
            Op::Reduce(Reduce {
                dtype: DType::FLOAT32,
                body: ScalarOp::Add,
                init: ReduceInit::Zero,
                operand: product,
                in_map: IndexMap::Affine(map::projection(3, &[0, 1, 2])),
                out_map: IndexMap::Affine(map::projection(3, &[0, 1])),
                keep: Keep::Reduce,
                name: None,
            }),
        );
        (program, sum)
    }

    fn shapes_at(program: &[Op], rows: u64) -> Result<Shapes, &'static str> {
        shape::infer(program, &[rows]).map_err(|_| "the program infers")
    }

    fn bind_at(program: &[Op], output: NodeId, rows: u64) -> Result<Vec<BoundOp>, &'static str> {
        let shapes = shapes_at(program, rows)?;
        bind_with_fusion(
            program,
            &shapes,
            &[output],
            true,
            NumericPolicy::bit_exact(),
        )
        .map_err(|_| "the program binds")
    }

    #[test]
    fn a_template_fitted_at_three_row_counts_reproduces_a_fourth_bind() -> Check {
        let (program, output) = matmul_program();
        let (base, next, between) = (
            bind_at(&program, output, 16)?,
            bind_at(&program, output, 40)?,
            bind_at(&program, output, 28)?,
        );
        let template = row_template(&[(16, &base), (40, &next), (28, &between)])
            .ok_or("every integer is affine in rows")?;

        let mut moved = base.clone();
        let attention =
            apply_row_template(&template, 123, &mut moved).ok_or("the template fits these ops")?;

        assert!(attention.is_empty());
        assert_eq!(moved, bind_at(&program, output, 123)?);
        Ok(())
    }

    #[test]
    fn two_binds_cannot_show_affinity() -> Check {
        let (program, output) = matmul_program();
        let (base, next) = (
            bind_at(&program, output, 16)?,
            bind_at(&program, output, 40)?,
        );

        assert_eq!(row_template(&[(16, &base), (40, &next)]), None);
        Ok(())
    }

    #[test]
    fn a_bind_that_is_not_on_the_line_refuses_the_template() -> Check {
        let (program, output) = matmul_program();
        let (base, next) = (
            bind_at(&program, output, 16)?,
            bind_at(&program, output, 40)?,
        );
        let mut off_line = bind_at(&program, output, 28)?;
        off_line[0].extents[0] += 1;

        assert_eq!(
            row_template(&[(16, &base), (40, &next), (28, &off_line)]),
            None
        );
        Ok(())
    }

    #[test]
    fn binds_of_different_structure_refuse_the_template() -> Check {
        let (program, output) = matmul_program();
        let (base, next, between) = (
            bind_at(&program, output, 16)?,
            bind_at(&program, output, 40)?,
            bind_at(&program, output, 28)?,
        );

        assert_eq!(
            row_template(&[(16, &base), (40, &next[..next.len() - 1]), (28, &between)]),
            None
        );
        Ok(())
    }

    fn two_symbol_program() -> Vec<Op> {
        let mut program = Vec::new();
        let input = |shape: Vec<Extent>| Op::Input {
            dtype: DType::FLOAT32,
            shape,
            name: None,
        };
        append(
            &mut program,
            input(vec![Extent::Symbolic(0), Extent::Static(8)]),
        );
        append(
            &mut program,
            input(vec![Extent::Static(3), Extent::Symbolic(1)]),
        );
        program
    }

    fn shapes_for(program: &[Op], symbols: &[u64]) -> Result<Shapes, &'static str> {
        shape::infer(program, symbols).map_err(|_| "the program infers")
    }

    #[test]
    fn a_symbols_template_moves_rows_and_kv_together_to_an_unseen_pair() -> Check {
        let program = two_symbol_program();
        let at = |symbols: &[u64]| shapes_for(&program, symbols);
        let (base, rows_move, rows_again, kv_move, joint) = (
            at(&[16, 100])?,
            at(&[40, 100])?,
            at(&[28, 100])?,
            at(&[16, 101])?,
            at(&[40, 103])?,
        );
        let binds: [(&[u64], &Shapes); 5] = [
            (&[16, 100], &base),
            (&[40, 100], &rows_move),
            (&[28, 100], &rows_again),
            (&[16, 101], &kv_move),
            (&[40, 103], &joint),
        ];

        let template =
            symbols_shapes_template(&binds).ok_or("every extent is affine in both symbols")?;

        let moved =
            apply_symbols_template(&template, &[123, 777]).ok_or("the template evaluates")?;
        assert_eq!(moved, at(&[123, 777])?);
        Ok(())
    }

    #[test]
    fn a_symbols_template_pins_a_symbol_no_bind_moved() -> Check {
        let program = two_symbol_program();
        let at = |symbols: &[u64]| shapes_for(&program, symbols);
        let (base, rows_move, rows_again) = (at(&[16, 100])?, at(&[40, 100])?, at(&[28, 100])?);
        let binds: [(&[u64], &Shapes); 3] = [
            (&[16, 100], &base),
            (&[40, 100], &rows_move),
            (&[28, 100], &rows_again),
        ];

        let template = symbols_shapes_template(&binds).ok_or("rows alone is affine")?;

        assert_eq!(
            apply_symbols_template(&template, &[64, 100]),
            Some(at(&[64, 100])?)
        );
        assert_eq!(apply_symbols_template(&template, &[64, 101]), None);
        Ok(())
    }

    #[test]
    fn a_symbols_template_refuses_a_product_of_symbols() -> Check {
        let product = |rows: u64, kv: u64| Shapes::from_extents(vec![vec![rows * kv]]);
        let (base, rows_move, rows_again, kv_move, joint) = (
            product(16, 100),
            product(40, 100),
            product(28, 100),
            product(16, 101),
            product(40, 103),
        );
        let binds: [(&[u64], &Shapes); 5] = [
            (&[16, 100], &base),
            (&[40, 100], &rows_move),
            (&[28, 100], &rows_again),
            (&[16, 101], &kv_move),
            (&[40, 103], &joint),
        ];

        assert_eq!(symbols_shapes_template(&binds), None);
        Ok(())
    }

    #[test]
    fn a_symbols_template_needs_a_bind_that_checks_the_fit() -> Check {
        let program = two_symbol_program();
        let (base, rows_move) = (
            shapes_for(&program, &[16, 100])?,
            shapes_for(&program, &[40, 100])?,
        );

        assert_eq!(
            symbols_shapes_template(&[(&[16, 100], &base), (&[40, 100], &rows_move)]),
            None
        );
        Ok(())
    }

    fn moe_topk_at(rows: u64, top_k: u64, score_stride: i64) -> BoundOp {
        let scores = Layout {
            base: 0,
            strides: [score_stride, 1].into_iter().collect(),
        };
        BoundOp::new(
            NodeId(7),
            DType::INT32,
            vec![rows],
            BoundOpKind::MoeTopK {
                operands: vec![(NodeId(3), scores, None, None)],
                weighting: super::super::types_layout_boundop::MoeWeighting::ShiftedExponential,
                expert_count: 64,
                top_k,
                routes: vec![NodeId(7), NodeId(8)],
                weights: vec![NodeId(9), NodeId(10)],
                weight_total: NodeId(11),
                stacked: None,
            },
        )
    }

    #[test]
    fn a_template_fitted_at_three_row_counts_reproduces_a_fourth_moe_topk_bind() -> Check {
        let bind = |rows: u64| vec![moe_topk_at(rows, 2, 64)];
        let (base, next, between) = (bind(16), bind(40), bind(28));
        let template = row_template(&[(16, &base), (40, &next), (28, &between)])
            .ok_or("moe top-k integers are affine in rows")?;

        let mut moved = base.clone();
        let attention =
            apply_row_template(&template, 123, &mut moved).ok_or("the template fits these ops")?;

        assert!(attention.is_empty());
        assert_eq!(moved, bind(123));
        Ok(())
    }

    #[test]
    fn a_moe_topk_whose_top_k_differs_between_binds_refuses_the_template() {
        let (base, next, between) = (
            vec![moe_topk_at(16, 2, 64)],
            vec![moe_topk_at(40, 3, 64)],
            vec![moe_topk_at(28, 2, 64)],
        );

        assert_eq!(
            row_template(&[(16, &base), (40, &next), (28, &between)]),
            None
        );
    }
}
