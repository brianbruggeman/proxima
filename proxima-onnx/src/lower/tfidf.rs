//! `TfIdfVectorizer` in TF mode over an integer pool, lowered through
//! [`super::function::lower_body`] from shifted equalities. The pool, the
//! skips and the output columns are lower-time constants, so the count of an
//! n-gram `(t0, .., tn-1)` at gap `d` is `sum_i prod_m [X[i + m*d] == t_m]`:
//! each factor is a `Slice` of the row shifted by `m*d`, an `Equal` against
//! the token, and the product is cast and summed along the last axis. A
//! unigram counts once; a longer n-gram sums over every gap `1..=skip + 1`.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::extra::{reject, require_exact_integer_operands};
use super::function::{BodyStep, lower_body};
use super::{FoldState, LowerError, Value, attr_int, attr_ints, attr_str, lookup};
use crate::messages::NodeProto;

struct Gram {
    column: usize,
    tokens: Vec<i64>,
}

struct Plan {
    rank: usize,
    extent: usize,
    max_skip: usize,
    columns: usize,
    grams: Vec<Gram>,
}

type Namer<'name> = &'name dyn Fn(&str) -> String;

/// `TfIdfVectorizer(X)` in `TF` mode over `pool_int64s`, for a rank-1 or rank-2 `X`.
pub(super) fn lower_tfidf(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let input = lookup(values, node, 0)?.clone();
    require_exact_integer_operands(program, fold, node, &input)?;
    let plan = plan_of(node, &input.shape)?;
    let body = body_steps(node, &plan);
    lower_body(program, values, fold, &body)
}

fn plan_of(node: &NodeProto<'_>, shape: &[u64]) -> Result<Plan, LowerError> {
    require_tf_integer_pool(node)?;
    let rank = shape.len();
    if !(1..=2).contains(&rank) {
        return Err(reject(
            node,
            format!("TfIdfVectorizer needs a rank-1 or rank-2 input, got rank {rank}"),
        ));
    }
    let indexes = attr_ints(node, "ngram_indexes").unwrap_or(&[]);
    let grams = pooled_grams(node, indexes)?;
    let top = indexes.iter().copied().max().unwrap_or(-1);
    let columns = usize::try_from(top + 1).map_err(|_| reject(node, negative_index()))?;
    Ok(Plan {
        rank,
        extent: shape.last().copied().unwrap_or(0) as usize,
        max_skip: usize::try_from(attr_int(node, "max_skip_count").unwrap_or(0)).map_err(|_| {
            reject(
                node,
                "TfIdfVectorizer max_skip_count is negative".to_string(),
            )
        })?,
        columns,
        grams,
    })
}

fn negative_index() -> String {
    "TfIdfVectorizer ngram_indexes holds a negative column".to_string()
}

fn require_tf_integer_pool(node: &NodeProto<'_>) -> Result<(), LowerError> {
    let mode = attr_str(node, "mode").unwrap_or(b"TF");
    if mode != b"TF" {
        let named = String::from_utf8_lossy(mode);
        return Err(reject(
            node,
            format!("TfIdfVectorizer mode {named:?} needs weights; only TF is lowered"),
        ));
    }
    if attr_ints(node, "pool_int64s").is_none_or(<[i64]>::is_empty) {
        return Err(reject(
            node,
            "TfIdfVectorizer lowers an int64 pool; pool_strings has no numeric format".to_string(),
        ));
    }
    Ok(())
}

fn pooled_grams(node: &NodeProto<'_>, indexes: &[i64]) -> Result<Vec<Gram>, LowerError> {
    let pool = attr_ints(node, "pool_int64s").unwrap_or(&[]);
    let counts = attr_ints(node, "ngram_counts").unwrap_or(&[]);
    let low = attr_int(node, "min_gram_length").unwrap_or(1);
    let high = attr_int(node, "max_gram_length").unwrap_or(1);
    let mut grams = Vec::new();
    let mut ordinal = 0;
    for (offset, &start) in counts.iter().enumerate() {
        let length = offset + 1;
        let end = counts.get(length).copied().unwrap_or(pool.len() as i64);
        for tokens in pool_span(node, pool, (start, end), length)?.chunks_exact(length) {
            let column = indexes.get(ordinal).copied().ok_or_else(|| {
                reject(
                    node,
                    "TfIdfVectorizer ngram_indexes is shorter than the pool".to_string(),
                )
            })?;
            let kept = (low..=high).contains(&(length as i64));
            let column = usize::try_from(column).map_err(|_| reject(node, negative_index()))?;
            if kept {
                grams.push(Gram {
                    column,
                    tokens: tokens.to_vec(),
                });
            }
            ordinal += 1;
        }
    }
    require_distinct_columns(node, &grams)?;
    Ok(grams)
}

fn pool_span<'pool>(
    node: &NodeProto<'_>,
    pool: &'pool [i64],
    (start, end): (i64, i64),
    length: usize,
) -> Result<&'pool [i64], LowerError> {
    let span = usize::try_from(start)
        .ok()
        .zip(usize::try_from(end).ok())
        .and_then(|(from, to)| pool.get(from..to))
        .filter(|span| span.len() % length == 0);
    span.ok_or_else(|| {
        let reason = format!(
            "TfIdfVectorizer ngram_counts {start}..{end} does not hold {length}-grams of the pool"
        );
        reject(node, reason)
    })
}

fn require_distinct_columns(node: &NodeProto<'_>, grams: &[Gram]) -> Result<(), LowerError> {
    let mut columns: Vec<usize> = grams.iter().map(|gram| gram.column).collect();
    columns.sort_unstable();
    columns.dedup();
    if columns.len() != grams.len() {
        let reason = "TfIdfVectorizer ngram_indexes maps two counted n-grams to one column";
        return Err(reject(node, reason.to_string()));
    }
    Ok(())
}

fn match_steps(
    node: &NodeProto<'_>,
    name: Namer<'_>,
    plan: &Plan,
    local: &str,
    (token, offset, width): (i64, usize, usize),
) -> Vec<BodyStep> {
    let input = node.input.first().copied().unwrap_or("");
    let (token_name, typed) = (
        name(&format!("{local}Token")),
        name(&format!("{local}Typed")),
    );
    let window = name(&format!("{local}Window"));
    let mut steps = Vec::new();
    let source = if offset == 0 && width == plan.extent {
        input.to_string()
    } else {
        steps.extend(slice_steps(name, local, (input, &window), (offset, width)));
        window
    };
    steps.push(BodyStep::ints_constant(&token_name, &[token]));
    steps.push(BodyStep::new("CastLike", &[&token_name, input], &[&typed]));
    let hit = name(&format!("{local}Hit"));
    steps.push(BodyStep::new("Equal", &[&source, &typed], &[&hit]));
    steps
}

fn slice_steps(
    name: Namer<'_>,
    local: &str,
    (input, window): (&str, &str),
    (offset, width): (usize, usize),
) -> Vec<BodyStep> {
    let (starts, ends) = (
        name(&format!("{local}Starts")),
        name(&format!("{local}Ends")),
    );
    alloc::vec![
        BodyStep::ints_constant(&starts, &[offset as i64]),
        BodyStep::ints_constant(&ends, &[(offset + width) as i64]),
        BodyStep::new("Slice", &[input, &starts, &ends, &name("Axes")], &[window]),
    ]
}

fn skip_steps(
    node: &NodeProto<'_>,
    name: Namer<'_>,
    plan: &Plan,
    (gram, tag, gap): (&Gram, &str, usize),
) -> Option<(Vec<BodyStep>, String)> {
    let reach = (gram.tokens.len() - 1) * gap;
    let width = plan.extent.checked_sub(reach).filter(|width| *width > 0)?;
    let mut steps = Vec::new();
    let mut product: Option<String> = None;
    for (position, &token) in gram.tokens.iter().enumerate() {
        let local = format!("{tag}m{position}");
        steps.extend(match_steps(
            node,
            name,
            plan,
            &local,
            (token, position * gap, width),
        ));
        let hit = name(&format!("{local}Hit"));
        product = Some(match product {
            None => hit,
            Some(earlier) => {
                let both = name(&format!("{local}Both"));
                steps.push(BodyStep::new("Mul", &[&earlier, &hit], &[&both]));
                both
            }
        });
    }
    let (counted, matched) = (name(&format!("{tag}Count")), name(&format!("{tag}Matched")));
    steps.push(BodyStep::new("Cast", &[&product?], &[&matched]).int("to", 1));
    let sum = BodyStep::new("ReduceSum", &[&matched, &name("Axes")], &[&counted]);
    steps.push(sum.int("keepdims", 1));
    Some((steps, counted))
}

fn gram_steps(
    node: &NodeProto<'_>,
    name: Namer<'_>,
    plan: &Plan,
    (ordinal, gram): (usize, &Gram),
) -> (Vec<BodyStep>, Option<String>) {
    let skips = if gram.tokens.len() == 1 {
        0
    } else {
        plan.max_skip.min(plan.extent)
    };
    let mut steps = Vec::new();
    let mut total: Option<String> = None;
    for skip in 0..=skips {
        let tag = format!("g{ordinal}k{skip}");
        let Some((more, counted)) = skip_steps(node, name, plan, (gram, &tag, skip + 1)) else {
            continue;
        };
        steps.extend(more);
        total = Some(match total {
            None => counted,
            Some(earlier) => {
                let summed = name(&format!("{tag}Total"));
                steps.push(BodyStep::new("Add", &[&earlier, &counted], &[&summed]));
                summed
            }
        });
    }
    (steps, total)
}

fn zero_column_steps(node: &NodeProto<'_>, name: Namer<'_>) -> Vec<BodyStep> {
    let input = node.input.first().copied().unwrap_or("");
    let (wide, total, zero) = (name("InputWide"), name("InputTotal"), name("ZeroScale"));
    alloc::vec![
        BodyStep::new("Cast", &[input], &[&wide]).int("to", 1),
        BodyStep::new("ReduceSum", &[&wide, &name("Axes")], &[&total]).int("keepdims", 1),
        BodyStep::float_constant(&zero, 0.0),
        BodyStep::new("Mul", &[&total, &zero], &[&name("ZeroColumn")]),
    ]
}

fn assemble_steps(
    node: &NodeProto<'_>,
    name: Namer<'_>,
    plan: &Plan,
    placed: &BTreeMap<usize, String>,
) -> Vec<BodyStep> {
    let output = node.output.first().copied().unwrap_or("");
    let mut steps = if placed.len() < plan.columns {
        zero_column_steps(node, name)
    } else {
        Vec::new()
    };
    let zero = name("ZeroColumn");
    let columns: Vec<&str> = (0..plan.columns)
        .map(|column| placed.get(&column).map_or(zero.as_str(), String::as_str))
        .collect();
    let axis = plan.rank as i64 - 1;
    steps.push(BodyStep::new("Concat", &columns, &[output]).int("axis", axis));
    steps
}

fn body_steps(node: &NodeProto<'_>, plan: &Plan) -> Vec<BodyStep> {
    let scope = node.output.first().copied().unwrap_or(node.name);
    let name = |local: &str| format!("{scope}/tfidf/{local}");
    let mut steps = alloc::vec![BodyStep::ints_constant(
        &name("Axes"),
        &[plan.rank as i64 - 1]
    )];
    let mut placed = BTreeMap::new();
    for (ordinal, gram) in plan.grams.iter().enumerate() {
        let (more, total) = gram_steps(node, &name, plan, (ordinal, gram));
        steps.extend(more);
        if let Some(counted) = total {
            placed.insert(gram.column, counted);
        }
    }
    steps.extend(assemble_steps(node, &name, plan, &placed));
    steps
}
