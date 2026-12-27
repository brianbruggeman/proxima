use super::*;

const EXPRESSION_LEN: usize = 8;

fn rebuilt_expression(
    program: &[Op],
    root: usize,
    keep_rows: Option<NodeId>,
) -> Option<(usize, NodeId, NodeId)> {
    let selected = root.checked_sub(usize::from(keep_rows.is_some()))?;
    let first = selected.checked_sub(EXPRESSION_LEN - 1)?;
    // Check the fixed mask boundaries before rebuilding the reference.
    // Most nodes are unrelated and must never allocate a graph-sized prefix.
    let Op::Elementwise {
        body: ScalarOp::Greater,
        operands: select,
        ..
    } = program.get(selected)?
    else {
        return None;
    };
    let Op::Iota {
        dtype,
        extent,
    } = program.get(first)?
    else {
        return None;
    };
    if !dtype.numeric_format().is_host_element() {
        return None;
    }
    let Op::Elementwise {
        body: ScalarOp::Greater,
        operands: compare,
        ..
    } = program.get(first + 1)?
    else {
        return None;
    };
    let keep_count = select.first()?.0;
    let scores = compare.first()?.0;
    if [Some(scores), Some(keep_count), keep_rows]
        .into_iter().flatten().any(|id| id.0 as usize >= first)
    {
        return None;
    }
    // Compare a local expression. Padding a reference to the current graph
    // offset makes each successive query cost more than the last.
    let mut reference = Vec::new();
    let mut translation = BTreeMap::new();
    let mut input = |source| {
        let local = NodeId(reference.len() as u32);
        translation.insert(local, source);
        reference.push(Op::Constant { dtype: *dtype, shape: Vec::new(), value: 0.0 });
        local
    };
    let score = input(scores);
    let count = input(keep_count);
    let keep = keep_rows.map(input);
    let offset = reference.len();
    crate::spec::top_fraction_mask_at(&mut reference, score, count, keep, *extent).ok()?;
    for (i, op) in reference[offset..].iter().enumerate() {
        let actual = NodeId((first + i) as u32);
        if crate::partition::remap(op, &translation, actual).ok()? != program[first + i] {
            return None;
        }
        translation.insert(NodeId((offset + i) as u32), actual);
    }
    Some((first, scores, keep_count))
}

/// Every `spec::top_fraction_mask` expression in `program` whose score row count is at least
/// `min_rows`, as the `BoundOpKind::TopFractionSelect` that could replace it and the node ids
/// it would absorb. Skipped: an expression with an absorbed node that is a requested output or
/// is read outside it, and one whose operands `resolved` does not read as plain layouts, so
/// `resolved` must be bound with every operand requested as an output.
pub fn top_fraction_candidates(
    program: &[Op],
    shapes: &Shapes,
    resolved: &[BoundOp],
    effective_outputs: &[NodeId],
    min_rows: u64,
) -> Vec<(BoundOp, BTreeSet<NodeId>)> {
    let patterns = patterns(program, shapes, effective_outputs, min_rows);
    resolve(program.len(), resolved, patterns)
        .into_iter()
        .map(|(fused, first)| {
            let absorbed = (first..fused.node.0).map(NodeId).collect();
            (fused, absorbed)
        })
        .collect()
}

struct Pattern {
    first: u32,
    root: NodeId,
    rows: u64,
    sources: [Option<NodeId>; 3],
}

fn patterns(
    program: &[Op],
    shapes: &Shapes,
    effective_outputs: &[NodeId],
    min_rows: u64,
) -> Vec<Pattern> {
    let mut candidates = Vec::new();
    let mut last_reads = None;
    let mut live = None;
    for (root, operation) in program.iter().enumerate() {
        let union_keep = match operation {
            Op::Elementwise {
                body: ScalarOp::Maximum,
                operands,
                ..
            } => operands.get(1).map(|(node, _)| *node),
            _ => None,
        };
        let Some((first, scores, keep_count)) = rebuilt_expression(program, root, union_keep)
        else {
            continue;
        };
        let rows = shapes.of(scores).first().copied().unwrap_or(0);
        if shapes.of(scores).len() != 1 || rows < min_rows {
            continue;
        }
        if shapes.of(NodeId(first as u32)) != [rows]
            || !live.get_or_insert_with(|| crate::live::reachable_mask(program, effective_outputs))[root]
        {
            continue;
        }
        // SSA operands only point backwards. A later reader outside the
        // expression, including a requested output, prevents absorption.
        let reads = last_reads.get_or_insert_with(|| {
            let mut last = alloc::vec![0; program.len()];
            for (position, op) in program.iter().enumerate() {
                for source in crate::live::uses(op) {
                    if let Some(last_read) = last.get_mut(source.0 as usize) {
                        *last_read = position;
                    }
                }
            }
            for output in effective_outputs {
                if let Some(position) = last.get_mut(output.0 as usize) {
                    *position = program.len();
                }
            }
            last
        });
        if reads[first..root].iter().any(|&reader| reader > root) {
            continue;
        }
        if union_keep.is_some() && candidates.last().is_some_and(|prior: &Pattern| prior.first == first as u32) {
            candidates.pop();
        }
        candidates.push(Pattern {
            first: first as u32,
            root: NodeId(root as u32),
            rows,
            sources: [Some(scores), Some(keep_count), union_keep],
        });
    }
    candidates
}

fn resolve(
    nodes: usize,
    resolved: &[BoundOp],
    patterns: Vec<Pattern>,
) -> Vec<(BoundOp, u32)> {
    let mut candidates = Vec::with_capacity(patterns.len());
    let mut first_sources = None;
    for Pattern { first, root, rows, sources } in patterns {
        // Resolve the first read once for the entire graph, even when a
        // multi-row verifier ranks a different mask for every query.
        let layouts = first_sources.get_or_insert_with(|| {
            let mut sources = alloc::vec![None; nodes];
            for source in resolved.iter().flat_map(BoundOp::all_read_sources) {
                if let Some(slot) = sources.get_mut(source.0.0 as usize) {
                    slot.get_or_insert(source);
                }
            }
            sources
        });

        let operands = sources
            .into_iter()
            .flatten()
            .map(|node| {
                let (_, layout, lookup, _) = layouts[node.0 as usize]?;
                (lookup.is_none() && layout.strides.iter().all(|stride| *stride >= 0))
                    .then(|| (node, layout.clone(), None, None))
            })
            .collect::<Option<Vec<_>>>();
        let Some(operands) = operands else {
            continue;
        };
        let kind = BoundOpKind::TopFractionSelect {
            operands,
            rows,
            has_keep_rows: sources[2].is_some(),
        };
        let fused = BoundOp::new(root, DType::FLOAT32, alloc::vec![rows], kind);
        candidates.push((fused, first));
    }
    candidates
}

/// [`bind_with_fusion`], then collapses every `spec::top_fraction_mask` expression whose score
/// row count is at least `min_rows` into one `BoundOpKind::TopFractionSelect`. The threshold is
/// an argument because it lives in `omega`'s sizing file, which this crate cannot see. Expressions
/// below the threshold, and expressions whose intermediate nodes are requested outputs or are read
/// outside the expression, are left exactly as `bind_with_fusion` binds them.
pub fn bind_with_top_fraction(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    fuse_cached_attention: bool,
    numeric_policy: NumericPolicy,
    min_rows: u64,
) -> Result<Vec<BoundOp>, TensorError> {
    bind_with_top_fraction_and_leaf_formats(
        program,
        shapes,
        outputs,
        (fuse_cached_attention, numeric_policy),
        min_rows,
        &LeafFormats::none(),
        &Executes::CPU,
    )
}

/// [`bind_with_top_fraction`] with the leaf formats stamped on every operand, as
/// [`bind_with_fusion_and_leaf_formats`] does for [`bind_with_fusion`].
pub fn bind_with_top_fraction_and_leaf_formats(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    (fuse_cached_attention, numeric_policy): (bool, NumericPolicy),
    min_rows: u64,
    leaf_formats: &LeafFormats,
    executes: &Executes,
) -> Result<Vec<BoundOp>, TensorError> {
    let bind = |outputs: &[NodeId]| bind_with_fusion_and_leaf_formats(
        program,
        shapes,
        outputs,
        fuse_cached_attention,
        numeric_policy,
        leaf_formats,
        executes,
    );
    // Pin selector inputs and results before the normal bind. Building the
    // complete graph twice is particularly expensive for multi-query masks.
    let implicit;
    let effective = if outputs.is_empty() && !program.is_empty() {
        implicit = [NodeId((program.len() - 1) as u32)];
        &implicit[..]
    } else {
        outputs
    };
    let patterns = patterns(program, shapes, effective, min_rows);
    if patterns.is_empty() {
        return bind(outputs);
    }
    let mut pinned = effective.to_vec();
    for pattern in &patterns {
        pinned.push(pattern.root);
        pinned.extend(pattern.sources.into_iter().flatten());
    }
    pinned.sort_unstable();
    pinned.dedup();
    let mut built = bind(&pinned)?;
    let candidates = resolve(program.len(), &built, patterns);
    // Bound operations can be rescheduled by earlier passes. Index the
    // replacement by node, never by the position in the bound stream.
    let mut replacements = BTreeMap::new();
    let mut absorbed = alloc::vec![false; program.len()];
    for (fused, first) in candidates {
        absorbed[first as usize..fused.node.0 as usize].fill(true);
        replacements.insert(fused.node, fused);
    }
    built.retain_mut(|op| {
        if let Some(fused) = replacements.remove(&op.node) {
            *op = fused;
        }
        !absorbed.get(op.node.0 as usize).copied().unwrap_or(false)
    });
    Ok(stamp_formats(built, leaf_formats))
}
