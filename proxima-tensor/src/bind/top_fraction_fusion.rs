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
    let mut candidates = Vec::new();
    let mut last_reads = None;
    let mut first_sources = None;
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
        {
            continue;
        }
        // SSA operands only point backwards. A later reader outside the
        // expression, including a requested output, prevents absorption.
        let reads = last_reads.get_or_insert_with(|| {
            let mut last = alloc::vec![0; program.len()];
            for (position, op) in program.iter().enumerate() {
                for source in op.iter_dependencies() {
                    last[source.0 as usize] = position;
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
        let absorbed: BTreeSet<NodeId> = (first..root)
            .map(|position| NodeId(position as u32))
            .collect();
        // Resolve the first read once for the entire graph, even when a
        // multi-row verifier ranks a different mask for every query.
        let layouts = first_sources.get_or_insert_with(|| {
            let mut sources = alloc::vec![None; program.len()];
            for source in resolved.iter().flat_map(BoundOp::all_read_sources) {
                if let Some(slot) = sources.get_mut(source.0.0 as usize) {
                    slot.get_or_insert(source);
                }
            }
            sources
        });
        let sources = [Some(scores), Some(keep_count), union_keep];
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
            has_keep_rows: union_keep.is_some(),
        };
        let fused = BoundOp::new(NodeId(root as u32), DType::FLOAT32, alloc::vec![rows], kind);
        candidates.push((fused, absorbed));
    }
    let covered: BTreeSet<NodeId> = candidates
        .iter()
        .flat_map(|(_, absorbed)| absorbed.iter().copied())
        .collect();
    candidates.retain(|(fused, _)| !covered.contains(&fused.node));
    candidates
}

fn apply_top_fraction_fusion(
    built: Vec<BoundOp>,
    rebind: impl FnOnce(&[NodeId]) -> Result<Vec<BoundOp>, TensorError>,
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    min_rows: u64,
) -> Result<Vec<BoundOp>, TensorError> {
    let initial = top_fraction_candidates(program, shapes, &built, outputs, min_rows);
    if initial.is_empty() {
        return Ok(built);
    }
    let mut planning_outputs = outputs.to_vec();
    if planning_outputs.is_empty() {
        let root = program
            .len()
            .checked_sub(1)
            .map(|position| NodeId(position as u32))
            .ok_or(TensorError::Empty)?;
        planning_outputs.push(root);
    }
    for (fused, _) in &initial {
        if !planning_outputs.contains(&fused.node) {
            planning_outputs.push(fused.node);
        }
        for (source, _, _, _) in fused.operands() {
            if !planning_outputs.contains(source) {
                planning_outputs.push(*source);
            }
        }
    }
    // Keep the same target capabilities, numeric policy and leaf formats.
    // A plain graph rebind disables unrelated attention and expert fusions.
    let rebuilt = rebind(&planning_outputs)?;
    let candidates = top_fraction_candidates(program, shapes, &rebuilt, outputs, min_rows);
    if candidates.is_empty() {
        return Ok(built);
    }
    let fused_by_node = candidates
        .iter()
        .map(|(fused, _)| (fused.node, fused))
        .collect::<BTreeMap<_, _>>();
    let absorbed = candidates
        .iter()
        .flat_map(|(_, absorbed)| absorbed.iter().copied())
        .collect::<BTreeSet<_>>();
    let mut rewritten = Vec::with_capacity(rebuilt.len());
    for bound in rebuilt {
        if let Some(fused) = fused_by_node.get(&bound.node) {
            rewritten.push((*fused).clone());
        } else if !absorbed.contains(&bound.node) {
            rewritten.push(bound);
        }
    }
    Ok(rewritten)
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
    let built = bind(outputs)?;
    Ok(stamp_formats(
        apply_top_fraction_fusion(built, bind, program, shapes, outputs, min_rows)?,
        leaf_formats,
    ))
}
