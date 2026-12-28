//! Recover a sequence scan only when all row reads, state edges and output
//! placements agree. Checkpoints and other intermediate readers keep the steps.
use super::*;

type Candidate = (BoundOp, BTreeSet<NodeId>);

fn projection(map: &IndexMap, start: usize, end: usize) -> bool {
    !map.is_data_dependent()
        && map.affine().axes.len() == end - start
        && map.affine().axes.iter().zip(start..end).all(|(a, i)| {
            a.offset == 0
                && matches!(a.terms.as_slice(), [t] if t.coeff == 1 && t.axis as usize == i)
        })
}

fn binary(
    program: &[Op],
    node: NodeId,
    op: ScalarOp,
    left: core::ops::Range<usize>,
    right: core::ops::Range<usize>,
) -> Option<(NodeId, NodeId)> {
    let Op::Elementwise { body, operands, .. } = &program[node.0 as usize] else {
        return None;
    };
    let [(a, x), (b, y)] = operands.as_slice() else {
        return None;
    };
    (*body == op && projection(x, left.start, left.end) && projection(y, right.start, right.end))
        .then_some((*a, *b))
}

fn row(program: &[Op], node: NodeId, p: u64) -> Option<NodeId> {
    let Op::Elementwise {
        body: ScalarOp::Identity,
        operands,
        ..
    } = &program[node.0 as usize]
    else {
        return None;
    };
    let [(source, map)] = operands.as_slice() else {
        return None;
    };
    let (first, rest) = map.affine().axes.split_first()?;
    (!map.is_data_dependent()
        && first.terms.is_empty()
        && u64::try_from(first.offset).ok() == Some(p)
        && rest.iter().enumerate().all(|(i, a)| {
            a.offset == 0 && matches!(a.terms.as_slice(),[t] if t.coeff==1 && t.axis as usize==i)
        }))
    .then_some(*source)
}

// Recognize exactly [s,u,d] -> [s,u,g,d] -> [s,d,u,g]. The scan can
// address u = value_head / g directly. Leave both nodes for ordinary
// liveness analysis because diagnostics may also request either output.
fn compact_heads(
    program: &[Op],
    shapes: &Shapes,
    sequence: NodeId,
    dtype: DType,
    width: u64,
    dim: u64,
    heads: u64,
) -> Option<(NodeId, u64)> {
    let Op::Reduce(r) = &program[sequence.0 as usize] else {
        return None;
    };
    let &[s, d, u, g] = shapes.of(sequence) else {
        return None;
    };
    if s != width
        || d != dim
        || u == 0
        || g == 0
        || u.checked_mul(g)? != heads
        || r.body != ScalarOp::Add
        || r.init != ReduceInit::Zero
        || r.keep != Keep::Reduce
        || r.in_map.affine().iter_rank != 4
        || !projection(&r.in_map, 0, 4)
        || shapes.of(r.operand) != [s, u, g, d]
    {
        return None;
    }
    let Op::Elementwise {
        body: ScalarOp::Multiply,
        operands,
        ..
    } = &program[r.operand.0 as usize]
    else {
        return None;
    };
    let [(source, x), (ones, y)] = operands.as_slice() else {
        return None;
    };
    let projects = |map: &IndexMap, axes: &[u16]| {
        !map.is_data_dependent()
            && map.affine().iter_rank == 4
            && map.affine().axes.len() == axes.len()
            && map.affine().axes.iter().zip(axes).all(|(a, i)| {
                a.offset == 0
                    && a.len.is_none()
                    && matches!(a.terms.as_slice(),[t] if t.coeff==1 && t.axis==*i)
            })
    };
    (projects(&r.out_map, &[0, 3, 1, 2])
        && projects(x, &[0, 1, 3])
        && projects(y, &[1, 2])
        && shapes.of(*source) == [s, u, d]
        && shapes.of(*ones) == [u, g]
        && matches!(program[ones.0 as usize], Op::Constant { value: 1.0, .. })
        && [sequence, r.operand, *source, *ones]
            .iter()
            .all(|id| program[id.0 as usize].dtype() == dtype))
    .then_some((*source, u))
}

fn scan(
    program: &[Op],
    shapes: &Shapes,
    root: NodeId,
    steps: &BTreeMap<NodeId, &Candidate>,
    uses: &[usize],
    allow_masked_sum: bool,
) -> Option<Candidate> {
    let &[width, _, _, _] = shapes.of(root) else {
        return None;
    };
    if width < 2 || width > (1 << proxima_numeric::decode::HostElement::MANTISSA_DIGITS) {
        return None;
    }
    let mut stack = root;
    let mut inner = BTreeSet::new();
    let mut sources = None;
    let mut next_state = None;
    let mut last = None;
    for p in (0..width).rev() {
        inner.insert(stack);
        let (delta, mask) = match &program[stack.0 as usize] {
            Op::Elementwise {
                body: ScalarOp::Select,
                operands,
                ..
            } => {
                let [(mask, m), (delta, d), (previous, prev)] = operands.as_slice() else {
                    return None;
                };
                if !projection(m, 0, 1) || !projection(d, 1, 4) {
                    return None;
                }
                // Row zero is overwritten unconditionally at its only live index.
                if p > 0 {
                    if !projection(prev, 0, 4) {
                        return None;
                    }
                    stack = *previous;
                }
                (*delta, *mask)
            }
            // Legacy graphs sum masked products. Dropping zero products and
            // additions requires both numeric permissions, even in mixed chains.
            _ if allow_masked_sum => {
                let placed = if p == 0 {
                    stack
                } else {
                    let (prev, placed) = binary(program, stack, ScalarOp::Add, 0..4, 0..4)?;
                    stack = prev;
                    placed
                };
                inner.insert(placed);
                binary(program, placed, ScalarOp::Multiply, 1..4, 0..1)?
            }
            _ => return None,
        };
        let (axis, index) = binary(program, mask, ScalarOp::Equal, 0..1, 0..0)?;
        if !matches!(program[axis.0 as usize], Op::Iota { .. })
            || shapes.of(axis) != [width]
            || gdn_constant_value(program, index)? != p as proxima_numeric::decode::HostElement
        {
            return None;
        }
        let (step, absorbed) = *steps.get(&delta)?;
        let BoundOpKind::GatedDeltaNet {
            operands,
            state_out,
            inv_sqrt_key_dim,
            kv_heads,
            num_v_heads,
            query_key_dim_stride,
            query_key_head_stride,
            ..
        } = &step.kind
        else {
            return None;
        };
        if next_state.is_some_and(|s| s != *state_out)
            || kv_heads != num_v_heads
            || *query_key_dim_stride != *kv_heads
            || *query_key_head_stride != 1
        {
            return None;
        }
        let [q, k, v, g, b, s] = operands.as_slice() else {
            return None;
        };
        let inputs = [
            row(program, q.0, p)?,
            row(program, k.0, p)?,
            row(program, v.0, p)?,
            row(program, g.0, p)?,
            row(program, b.0, p)?,
        ];
        let signature = (inputs, inv_sqrt_key_dim.to_bits());
        if sources
            .replace(signature)
            .is_some_and(|old| old != signature)
        {
            return None;
        }
        if last.is_none() {
            last = Some(step)
        }
        next_state = Some(s.0);
        inner.extend([mask, delta]);
        inner.extend(absorbed.iter().copied());
    }
    let step = last?;
    let BoundOpKind::GatedDeltaNet {
        kv_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        query_key_head_stride,
        query_key_dim_stride,
        inv_sqrt_key_dim,
        state_out,
        ..
    } = step.kind
    else {
        return None;
    };
    // Count all edges out of the matched subgraph. Only its two outputs
    // can escape, including explicit roots which count as additional uses.
    let mut external = 0;
    for node in &inner {
        external += uses[node.0 as usize];
    }
    for node in &inner {
        for dep in program[node.0 as usize].iter_dependencies() {
            if inner.contains(&dep) {
                external = external.checked_sub(1)?;
            }
        }
    }
    // The final state has one internal reader (the final readout). Never
    // move its producer past a consumer that precedes the stacked result.
    if program[state_out.0 as usize + 1..root.0 as usize]
        .iter()
        .enumerate()
        .any(|(offset, op)| {
            !inner.contains(&NodeId(state_out.0 + 1 + offset as u32))
                && op.iter_dependencies().any(|id| id == state_out)
        })
    {
        return None;
    }
    if external != uses[root.0 as usize] + uses[state_out.0 as usize] - 1 {
        return None;
    }
    let mut inputs = sources?.0;
    // The transpose folds from zero and the repeat multiplies by one.
    // Preserve these operations on load when the policy requires them.
    let compact = |id| {
        compact_heads(
            program,
            shapes,
            id,
            step.dtype,
            width,
            head_k_dim,
            num_v_heads,
        )
    };
    let (kv_heads, query_key_head_stride, query_key_dim_stride, fold_query_key) =
        if let (Some((q, u)), Some((k, v))) = (compact(inputs[0]), compact(inputs[1]))
            && u == v
        {
            inputs[0] = q;
            inputs[1] = k;
            (u, head_k_dim, 1, !allow_masked_sum)
        } else {
            (kv_heads, query_key_head_stride, query_key_dim_stride, false)
        };
    let mut operands = Vec::new();
    for input in inputs.into_iter().chain(next_state) {
        operands.push((input, natural_layout(shapes.of(input)), None, None));
    }
    Some((
        BoundOp::new(
            root,
            step.dtype,
            shapes.of(root).to_vec(),
            BoundOpKind::GatedDeltaNet {
                operands,
                n_tokens: width,
                fold_query_key,
                kv_heads,
                num_v_heads,
                head_k_dim,
                head_v_dim,
                query_key_head_stride,
                query_key_dim_stride,
                inv_sqrt_key_dim,
                state_out,
            },
        ),
        inner,
    ))
}

// A checkpoint makes the state after a step observable. It does not require
// materializing the five input slices. Keep the step and use its source
// buffers directly, with offsets in elements shared by all executors.
fn borrow_step_rows(program: &[Op], shapes: &Shapes, step: &mut BoundOp, relaxed: bool) -> Option<()> {
    let BoundOpKind::GatedDeltaNet {
        operands, n_tokens: 1, kv_heads, num_v_heads, head_k_dim,
        query_key_dim_stride, query_key_head_stride, fold_query_key, ..
    } = &mut step.kind else { return None };
    let [q, k, v, g, b, _] = operands.as_mut_slice() else { return None };
    let Op::Elementwise { operands: reads, .. } = &program[q.0.0 as usize] else { return None };
    let position = u64::try_from(reads.first()?.1.affine().axes.first()?.offset).ok()?;
    let source = |input: &BoundOperand| {
        let id = row(program, input.0, position)?;
        let (width, rest) = shapes.of(id).split_first()?;
        (position < *width && rest == shapes.of(input.0)
            && program[id.0 as usize].dtype() == step.dtype
            && input.1.base == 0 && input.2.is_none() && input.3.is_none())
            .then_some(id)
    };
    let [mut query, mut key, value, gate, beta] =
        [source(q)?, source(k)?, source(v)?, source(g)?, source(b)?];
    let compact = |id| compact_heads(program, shapes, id, step.dtype,
        *shapes.of(id).first()?, *head_k_dim, *num_v_heads);
    let mut heads = None;
    if *kv_heads == *num_v_heads && *query_key_head_stride == 1
        && *query_key_dim_stride == *kv_heads
        && let (Some((a, h)), Some((b, other))) = (compact(query), compact(key))
        && h == other
    {
        query = a;
        key = b;
        heads = Some(h);
    }
    let view = |id| {
        let (_, dims) = shapes.of(id).split_first()?;
        let width = dims.iter().try_fold(1u64, |n, &d| n.checked_mul(d))?;
        let base = i64::try_from(position.checked_mul(width)?).ok()?;
        let mut layout = natural_layout(dims);
        layout.base = base;
        Some((id, layout, None, None))
    };
    let rows = [view(query)?, view(key)?, view(value)?, view(gate)?, view(beta)?];
    for (input, row) in [q, k, v, g, b].into_iter().zip(rows) {
        *input = row;
    }
    if let Some(h) = heads {
        *kv_heads = h;
        *query_key_head_stride = *head_k_dim;
        *query_key_dim_stride = 1;
        *fold_query_key = !relaxed;
    }
    Some(())
}

pub(super) fn combine(
    program: &[Op],
    shapes: &Shapes,
    outputs: &[NodeId],
    mut candidates: Vec<Candidate>,
    policy: NumericPolicy,
) -> Vec<Candidate> {
    if candidates.len() < 2 {
        return candidates;
    }
    let mut steps = BTreeMap::new();
    for c in &candidates {
        steps.insert(c.0.node, c);
    }
    let mut uses = alloc::vec![0usize; program.len()];
    for dep in program
        .iter()
        .flat_map(Op::iter_dependencies)
        .chain(outputs.iter().copied())
    {
        uses[dep.0 as usize] += 1;
    }
    let allow_masked_sum = policy.nan_assumptions && policy.signed_zero;
    let mut scans = Vec::new();
    let mut covered = BTreeSet::new();
    for (i, op) in program.iter().enumerate().rev() {
        let root = NodeId(i as u32);
        if !matches!(
            op,
            Op::Elementwise {
                body: ScalarOp::Select | ScalarOp::Add,
                ..
            }
        ) || covered.contains(&root)
        {
            continue;
        }
        if let Some(c) = scan(program, shapes, root, &steps, &uses, allow_masked_sum) {
            covered.extend(c.1.iter().copied());
            scans.push(c);
        }
    }
    candidates.retain(|c| !covered.contains(&c.0.node));
    for (step, _) in &mut candidates {
        let _ = borrow_step_rows(program, shapes, step, allow_masked_sum);
    }
    candidates.extend(scans);
    candidates
}
