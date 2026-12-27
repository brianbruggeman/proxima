//! Shifted next-token proposals. Only the target verifier commits tokens.
use super::*;

pub(super) fn requested(config: &ServingConfig<'_>) -> bool {
    config
        .speculative
        .speculative_types
        .contains(crate::SpeculativeType::DraftMtp)
}

pub(super) fn paired(settings: &crate::SpeculativeConfig<'_>) -> bool {
    settings.mtp_pair && settings.n_max > 1
}

fn invalid(reason: &'static str) -> InteropError {
    InteropError::InvalidRecurrentConfig { reason }
}

const CACHE_PLANES: usize = 4;
const DRAFT_WINDOWS: usize = 4096;
type DraftIndex = proxima_tokenizer::draft::byte_window::ByteIndex<DRAFT_WINDOWS>;
const RESIDUAL_INPUT: &str = "prediction_hidden";

pub(super) struct Head<'file> {
    pub(super) verification: PreparedVerification,
    graph: ForwardProgram,
    hash: u64,
    pick: (NodeId, NodeId),
    vocab: usize,
    weights: SharedWeights<'file>,
    shared: Vec<usize>,
    width: usize,
    residual_input: NodeId,
    planes: [(&'static str, NodeId, usize); CACHE_PLANES],
}

impl<'file> Head<'file> {
    pub(super) fn load(
        source: &WeightSource<'_, 'file>,
        header: &ParsedGguf,
        bytes: &'file [u8],
        trunk: &ModelDescriptor,
        config: &ServingConfig<'_>,
        precision: &[crate::serving::WeightPrecisionRule<'_>],
        target: (&[Op], &BoundWeights<'file>),
    ) -> Result<Self, InteropError> {
        let bind = crate::BindPrediction {
            header,
            bytes,
            trunk,
            precision,
        };
        let rows = match config.speculative.mtp_vocab_rows {
            0 => trunk.vocab,
            limit => limit.min(trunk.vocab),
        };
        let stage = crate::bind_leaves::PredictionRows(&bind, match source {
            WeightSource::Directory { shards, binding, mappings, .. } => Some((*shards, *binding, *mappings)),
            WeightSource::Gguf => None,
        }, Some(target));
        let (mut graph, weights, shared) = proxima_primitives::driver::block_on(stage.call(rows))?;
        let pick = proxima_tensor::spec::greedy_argmax(&mut graph.program, graph.logits, rows)?;
        let hash = program_hash(&graph.program);
        let [LayerCacheRoots::DenseAttention((first, second, pass, value))] =
            graph.layer_roots.as_slice()
        else {
            return Err(invalid("prediction requires one dense cache"));
        };
        let plane = |name: &'static str, root| {
            let Some(Op::Input { shape, .. }) =
                graph.program.iter().find(|op| op.name() == Some(name))
            else {
                return Err(invalid("prediction cache input missing"));
            };
            let [_, Extent::Static(h), Extent::Static(d)] = shape.as_slice() else {
                return Err(invalid("prediction cache geometry"));
            };
            Ok((name, root, *h as usize * *d as usize))
        };
        let planes = [
            plane("kv_cache.0.k_first", *first)?,
            plane("kv_cache.0.k_second", *second)?,
            plane("kv_cache.0.k_pass", *pass)?,
            plane("kv_cache.0.v", *value)?,
        ];
        let width = trunk
            .hyper_connection
            .ok_or_else(|| invalid("missing prediction streams"))?
            .streams
            * trunk.embedding as usize;
        // One sampled token and one learned proposal, plus an optional
        // continuation. The same graph verifies learned and byte proposals.
        let proposals = 1 + usize::from(paired(&config.speculative));
        let verification = PreparedVerification::compile(
            trunk, 1 + proposals, 1 + proposal_limit(&config.speculative),
        )?;
        Ok(Self {
            verification,
            residual_input: find_input_node(&graph.program, RESIDUAL_INPUT)?,
            graph,
            hash,
            pick,
            vocab: rows as usize,
            // Only private draft tensors belong here. The trunk owns the file mapping
            // and the shared slots, even when it outlives this prediction head.
            weights: SharedWeights::new(weights, &[]),
            shared,
            width,
            planes,
        })
    }
}

/// Absolute start of the proposal segment. Never replay cached prefix rows.
pub(super) fn replay_origin(prefix: usize, fresh: usize, limit: usize) -> usize {
    if limit == 0 { prefix } else { prefix + fresh.saturating_sub(limit) }
}

#[test]
fn replay_keeps_only_new_prompt_rows_and_always_includes_the_last() {
    for limit in [0, 1, 3, 8, usize::MAX] {
        for prefix in [0, 7] {
            let fresh = 8;
            let origin = replay_origin(prefix, fresh, limit);
            let retained = if limit == 0 { fresh } else { fresh.min(limit) };
            assert_eq!(prefix + fresh - origin, retained);
            assert!((prefix..prefix + fresh).contains(&origin));
        }
    }
}

/// A prefill of N tokens can form N-1 shifted pairs. The final target
/// residual pairs with the first new token on a cache hit.
pub(super) struct Prefix {
    origin: usize,
    committed: usize,
    last: Vec<HostElement>,
    planes: [Vec<HostElement>; CACHE_PLANES],
}

impl Prefix {
    pub(super) fn bytes(&self) -> usize {
        let elements = self.planes.iter().map(Vec::capacity).sum::<usize>() + self.last.capacity();
        elements * size_of::<HostElement>()
    }

    fn covers(&self, end: usize, width: usize, limit: usize) -> bool {
        self.origin.checked_add(self.committed).and_then(|n| n.checked_add(1)) == Some(end)
            && self.last.len() == width
            && (limit == 0 || self.committed < limit)
    }
}

#[test]
fn shifted_prefix_requires_the_exact_boundary_and_replay_budget() {
    let prefix = Prefix {
        origin: 5, committed: 3, last: vec![0.; 2],
        planes: core::array::from_fn(|_| vec![0.; 3]),
    };
    assert!(prefix.covers(9, 2, 0));
    assert!(prefix.covers(9, 2, 4));
    assert!(!prefix.covers(9, 2, 3));
    assert!(!prefix.covers(9, 1, 0));
    assert!(!prefix.covers(8, 2, 0));
    assert!(!prefix.covers(10, 2, 0));
    assert!(prefix.bytes() >= (3 * CACHE_PLANES + 2) * size_of::<HostElement>());
}

pub(super) enum Replay<'a> {
    /// An intermediate cache stop consumes only the target state.
    Checkpoint,
    Prepare(&'a mut Option<Prefix>),
    Resume(&'a Prefix),
}

pub(super) struct Session<'m, 'file> {
    pub(super) index: DraftIndex,
    head: &'m Head<'file>,
    target: &'m BoundWeights<'file>,
    resident: BTreeSet<&'m str>,
    inputs: PositionInputs,
    /// Absolute position of row zero in the proposal-only KV planes.
    pub(super) origin: usize,
    committed: usize,
    seed: Option<&'m Prefix>,
    // Empty between proposals. Only descriptor capacity survives a step.
    bindings: Vec<(&'static str, QuantizedBlock<'static>)>,
    pub(super) hidden: Vec<HostElement>,
    kv: segment_rows::SegmentRows<HostElement, CACHE_PLANES>,
}

impl<'m, 'file> Session<'m, 'file> {
    pub(super) fn new(head: &'m Head<'file>, target: &'m BoundWeights<'file>, origin: usize) -> Self {
        let mut resident = head.weights.names();
        resident.extend(head.shared.iter().map(|&slot| target.packed_owned[slot].0.as_str()));
        Self {
            index: DraftIndex::default(),
            head,
            target,
            resident,
            inputs: PositionInputs::default(),
            origin,
            committed: 0,
            seed: None,
            bindings: Vec::new(),
            hidden: Vec::new(),
            kv: Default::default(),
        }
    }

    pub(super) fn discard_tentative(&mut self) {
        self.hidden.clear();
    }

    pub(super) fn resume(&mut self, seed: &'m Prefix, end: usize, limit: usize) {
        if self.origin == end && seed.covers(end, self.head.width, limit) {
            #[cfg(test)]
            eprintln!("prediction prefix restored={} origin={} bytes={}", seed.committed, seed.origin, seed.bytes());
            self.origin = seed.origin;
            self.committed = seed.committed;
            self.hidden.extend_from_slice(&seed.last);
            self.seed = Some(seed);
        }
    }

    pub(super) fn into_prefix(self) -> Prefix {
        Prefix {
            origin: self.origin,
            committed: self.committed,
            last: self.hidden,
            planes: self.kv.host,
        }
    }

    pub(super) fn residual<'a>(&self, start: usize, node: NodeId, exclusive: bool) -> Residual<'a> {
        Residual {
            start, node, exclusive, origin: self.origin, committed: self.committed,
            width: self.head.width, marker: core::marker::PhantomData,
        }
    }
}

/// Move a complete verifier output into the next proposal. Partial prefill
/// chunks and outputs shared with another consumer retain their borrowed path.
pub(super) struct Residual<'a> {
    start: usize,
    node: NodeId,
    exclusive: bool,
    origin: usize,
    committed: usize,
    width: usize,
    marker: core::marker::PhantomData<&'a ()>,
}

impl<'a> Pipe for Residual<'a> {
    type In = (&'a mut Vec<HostElement>, &'a mut Evaluated);
    type Out = ();
    type Err = InteropError;

    async fn call(&self, (hidden, evaluated): Self::In) -> Result<(), InteropError> {
        let missing = || InteropError::MissingEvaluatedNode { node: self.node };
        let skip = self.origin.saturating_sub(self.start);
        let offset = self.start.max(self.origin)
            .checked_sub(self.origin)
            .and_then(|local| local.checked_sub(self.committed))
            .and_then(|n| n.checked_mul(self.width))
            .filter(|&i| i <= hidden.len())
            .ok_or_else(|| invalid("noncontiguous prediction rows"))?;
        if self.exclusive && skip == 0 && offset == 0 {
            *hidden = evaluated.take_host(self.node).ok_or_else(missing)?;
            return Ok(());
        }
        let (rows, _) = evaluated.get(self.node).ok_or_else(missing)?;
        let rows = skip.checked_mul(self.width).and_then(|offset| rows.get(offset..))
            .ok_or_else(|| invalid("short prediction residual"))?;
        hidden.truncate(offset);
        hidden.extend_from_slice(rows);
        Ok(())
    }
}

#[test]
fn residual_moves_only_complete_exclusive_outputs() {
    let node = NodeId(1);
    for (start, exclusive, expected) in [
        (2, true, &[1., 2., 3., 4.][..]),
        (2, false, &[1., 2., 3., 4.][..]),
        (1, true, &[3., 4.][..]),
        (3, true, &[9., 9., 1., 2., 3., 4.][..]),
    ] {
        let rows = vec![1., 2., 3., 4.];
        let address = rows.as_ptr();
        let mut outputs = Evaluated::from_parts(node, vec![(node, vec![2, 2], rows)], None);
        let mut hidden = vec![9.; 4];
        let stage = Residual {
            start, node, exclusive, origin: 2, committed: 0, width: 2,
            marker: core::marker::PhantomData,
        };
        proxima_primitives::driver::block_on(stage.call((&mut hidden, &mut outputs))).unwrap();
        assert_eq!(hidden, expected);
        let moved = exclusive && start == 2;
        assert_eq!(hidden.as_ptr() == address, moved);
        assert_eq!(outputs.get(node).is_none(), moved);
    }
}

const MAX_DRAFT_BYTES: usize = 128;

#[test]
#[allow(clippy::expect_used)]
fn wide_copy_checks_the_last_slot_and_respects_the_budget() {
    let vocab = Vocab::new(
        vec!["abcdefgh".into(), "i".into(), "j".into()],
        &[], None, None, None,
    ).expect("fixture vocabulary");
    let mut history = vec![0];
    history.extend([1; COPY_ROWS]);
    history.push(0);
    let mut index = DraftIndex::default();
    let lookup = |index: &mut DraftIndex, ids: &[u32]| {
        proxima_primitives::driver::block_on(byte_span::<COPY_ROWS>(index, &vocab, ids, 1))
            .expect("valid lookup")
    };
    assert_eq!(lookup(&mut index, &history), Some([1; COPY_ROWS]));
    history.extend([1; COPY_ROWS - 1]);
    history.extend([2, 0]);
    assert_eq!(lookup(&mut index, &history), None);
    let mut settings = crate::SpeculativeConfig {
        mtp_pair: true,
        mtp_byte_suffix: 1,
        n_max: COPY_ROWS as i32,
        ..crate::SpeculativeConfig::none()
    };
    assert_eq!(proposal_limit(&settings), COPY_ROWS);
    settings.n_max -= 1;
    assert_eq!(proposal_limit(&settings), ADAPTIVE_MAX);
    settings.n_max = COPY_ROWS as i32;
    settings.mtp_byte_suffix = 0;
    assert_eq!(proposal_limit(&settings), 2);
    settings.mtp_pair = false;
    assert_eq!(proposal_limit(&settings), 1);
}

/// The wide verifier amortizes one target pass over a copied run. Keep a
/// common fallback shape alongside the configured full span.
pub(super) const COPY_ROWS: usize = 8;

// Probe longer unambiguous byte continuations only after the verifier
// accepted the previous span. Pair-only and long-copy settings stay fixed.
pub(super) const ADAPTIVE_MAX: usize = 6;
const PAIR: usize = 2;

pub(super) struct CopyWindow {
    width: usize,
    limit: usize,
}

impl CopyWindow {
    pub(super) fn new(settings: &crate::SpeculativeConfig<'_>) -> Self {
        let limit = proposal_limit(settings);
        Self { width: if limit >= COPY_ROWS { limit } else { limit.min(PAIR) }, limit }
    }

    pub(super) fn span(&self, available: usize) -> usize {
        if self.limit >= COPY_ROWS { self.width } else { self.width.min(available) }
    }

    pub(super) fn observe(&mut self, proposed: usize, accepted: usize) {
        if !(PAIR..=ADAPTIVE_MAX).contains(&self.limit) || proposed < PAIR {
            return;
        }
        if accepted < proposed {
            self.width = self.width.saturating_sub(1).max(PAIR);
        } else if proposed == self.width {
            self.width = (self.width + 1).min(self.limit);
        }
    }
}

#[test]
fn adaptive_copy_requires_verified_progress_and_respects_remaining_space() {
    let mut config = crate::SpeculativeConfig {
        mtp_pair: true, mtp_byte_suffix: 1, n_max: ADAPTIVE_MAX as i32,
        ..crate::SpeculativeConfig::none()
    };
    let mut window = CopyWindow::new(&config);
    for width in PAIR..=ADAPTIVE_MAX {
        assert_eq!(window.span(ADAPTIVE_MAX), width);
        assert_eq!(window.span(1), 1);
        window.observe(width, width);
    }
    for width in (PAIR..=ADAPTIVE_MAX).rev() {
        assert_eq!(window.span(ADAPTIVE_MAX), width);
        window.observe(width, width - 1);
    }
    assert_eq!(window.span(ADAPTIVE_MAX), PAIR);
    config.mtp_byte_suffix = 0;
    assert_eq!(proposal_limit(&config), PAIR);
}

pub(super) fn proposal_limit(settings: &crate::SpeculativeConfig<'_>) -> usize {
    if !paired(settings) {
        return 1;
    }
    if !(1..=MAX_DRAFT_BYTES / COPY_ROWS).contains(&settings.mtp_byte_suffix) {
        return PAIR;
    }
    if settings.n_max as usize >= COPY_ROWS {
        (settings.n_max as usize).min(DRAFT_WINDOWS / settings.mtp_byte_suffix)
    } else {
        (settings.n_max as usize).min(ADAPTIVE_MAX)
    }
}

/// Only attempt the configured shape when the entire continuation fits.
/// Short matches and tails reuse the existing small graphs.
pub(super) async fn long_copy(
    index: &mut DraftIndex,
    vocab: &Vocab,
    history: &[u32],
    width: usize,
    count: usize,
    draft: &mut Vec<u32>,
) -> Result<bool, InteropError> {
    use proxima_tokenizer::draft::byte_window::{BorrowSpan, ByteWindow};
    if history.len() <= count {
        return Ok(false);
    }
    // Match the same suffix as the common copy graph. Scaling the query
    // with the output count could evict its own match from the index.
    let mut scratch = [0; MAX_DRAFT_BYTES];
    let query = scratch.get_mut(..width.saturating_mul(COPY_ROWS))
        .ok_or_else(|| invalid("invalid long copy suffix"))?;
    let lookup = BorrowSpan(ByteWindow { vocab, history, suffix: &[] });
    let Some(ids) = lookup.call((index, query, width, count)).await
        .map_err(|_| invalid("invalid long copy input"))? else {
        return Ok(false);
    };
    draft.extend_from_slice(ids);
    Ok(true)
}

#[test]
#[allow(clippy::expect_used)]
fn configured_spans_require_a_complete_unambiguous_continuation() {
    let vocab = Vocab::new(vec!["abcdefgh".into(), "i".into(), "j".into()], &[], None, None, None)
        .expect("fixture vocabulary");
    for count in [128, 512] {
        let settings = crate::SpeculativeConfig {
            mtp_pair: true, mtp_byte_suffix: 8, n_max: count as i32,
            ..crate::SpeculativeConfig::none()
        };
        assert_eq!(proposal_limit(&settings), count);
        let mut index = DraftIndex::default();
        let mut ids = vec![0; COPY_ROWS];
        ids.extend(core::iter::repeat_n(1, count));
        ids.extend(core::iter::repeat_n(0, COPY_ROWS));
        let mut draft = Vec::new();
        let mut propose = |history: &[u32], out: &mut Vec<u32>| {
            proxima_primitives::driver::block_on(long_copy(
                &mut index, &vocab, history, settings.mtp_byte_suffix, count, out,
            )).expect("valid span")
        };
        assert!(propose(&ids, &mut draft));
        assert_eq!(draft, vec![1; count]);
        draft.clear();
        ids.extend(core::iter::repeat_n(1, count - 1));
        ids.push(2);
        ids.extend(core::iter::repeat_n(0, COPY_ROWS));
        assert!(!propose(&ids, &mut draft));
        assert!(draft.is_empty());
    }
}

/// Require agreement on the entire span before skipping the learned head.
pub(super) async fn byte_span<const N: usize>(
    index: &mut DraftIndex,
    vocab: &Vocab,
    history: &[u32],
    width: usize,
) -> Result<Option<[u32; N]>, InteropError> {
    use proxima_tokenizer::draft::byte_window::{ByteWindow, CopySpan};
    if N == 0 || width == 0 || width > MAX_DRAFT_BYTES / N {
        return Ok(None);
    }
    CopySpan(ByteWindow { vocab, history, suffix: &[] })
        .call((index, &mut [0; MAX_DRAFT_BYTES], width))
        .await
        .map_err(|_| invalid("invalid byte span input"))
}

#[test]
#[allow(clippy::expect_used)]
fn copy_pair_requires_a_complete_unambiguous_continuation() {
    let vocab = Vocab::new(
        vec!["ab".into(), "c".into(), "d".into(), "e".into()],
        &[], None, None, None,
    ).expect("fixture vocabulary");
    let search = |ids: &[u32], width| {
        proxima_primitives::driver::block_on(byte_span::<2>(
            &mut DraftIndex::default(), &vocab, ids, width,
        )).expect("valid history")
    };
    assert_eq!(search(&[0, 1, 2, 0], 1), Some([1, 2]));
    assert_eq!(search(&[0, 1, 2, 0, 1, 3, 0], 1), None);
    assert_eq!(search(&[0, 0], 1), None);
    assert_eq!(search(&[0, 1, 2, 0], 0), None);
    assert_eq!(search(&[0, 1, 2, 0], MAX_DRAFT_BYTES), None);
}

pub(super) async fn byte_continuation(
    index: &mut DraftIndex,
    vocab: &Vocab,
    history: &[u32],
    suffix: &[u32],
    width: usize,
) -> Result<Option<u32>, InteropError> {
    use proxima_tokenizer::draft::byte_window::{ByteWindow, ResolveWindow};
    // Bound the search per proposal and keep the query entirely on the stack.
    if width == 0 {
        return Ok(None);
    }
    let mut scratch = [0; MAX_DRAFT_BYTES];
    if width > scratch.len() {
        return Err(invalid("byte suffix exceeds configured capacity"));
    }
    ResolveWindow(ByteWindow { vocab, history, suffix })
        .call((index, &mut scratch, width))
        .await
        .map_err(|_| invalid("invalid byte continuation input"))
}

pub(super) struct Proposal<'a, 'm, 'file> {
    pub session: core::marker::PhantomData<&'a Session<'m, 'file>>,
    pub positions: &'a PositionPlan,
    pub factors: Option<&'a [HostElement]>,
    pub history: &'a [u32],
    pub capacity: usize,
    pub bucket: usize,
    pub pass: Pass,
}

/// Only rows backed by target residuals may advance the prediction cache.
#[derive(Clone, Copy)]
pub(super) enum Pass {
    Prepare,
    Single,
    First,
    Last(u32),
}

impl<'a, 'm: 'a, 'file: 'm> Pipe for Proposal<'a, 'm, 'file> {
    type In = (&'a mut Session<'m, 'file>, &'a mut BackendRuntime);
    type Out = Option<u32>;
    type Err = InteropError;

    async fn call(&self, (session, runtime): Self::In) -> Result<Self::Out, InteropError> {
        let head = session.head;
        let start = session.committed;
        // History and rotary positions are absolute. Cache bindings and
        // writes are relative to the newly observed suffix.
        let absolute = session.origin + start;
        let ids = match &self.pass {
            Pass::Last(id) => core::slice::from_ref(id),
            _ => self
                .history
                .get(absolute + 1..)
                .filter(|ids| !ids.is_empty())
                .ok_or_else(|| invalid("missing shifted token"))?,
        };
        let n = ids.len();
        let Ok(()) = self
            .positions
            .batch(ids, &[], absolute, self.factors)
            .call(&mut session.inputs)
            .await;
        let position = &session.inputs;
        let cached = [start as HostElement];
        let last = [(n - 1) as HostElement];
        let step = [
            ("ids", QuantizedBlock::Int32(&position.ids_i32)),
            ("eps", QuantizedBlock::from(&position.epsilon[..])),
            ("rope_cos", QuantizedBlock::from(&position.cos[..])),
            ("rope_sin", QuantizedBlock::from(&position.sin[..])),
            ("cached_len", QuantizedBlock::from(&cached[..])),
            ("lm_head_row", QuantizedBlock::from(&last[..])),
        ];
        let [a, b, c, v] = head.planes.map(|(_, root, _)| root);
        let (token, finite) = head.pick;
        let residual = head
            .graph
            .layer_diagnostics
            .last()
            .ok_or_else(|| invalid("missing prediction residual"))?
            .stream_residual;
        let picks = [token, finite];
        let committed = [token, finite, a, b, c, v];
        let chained = [token, finite, a, b, c, v, residual];
        let outputs: &[NodeId] = match self.pass {
            Pass::Prepare => &[a, b, c, v],
            Pass::Single => &committed,
            Pass::First => &chained,
            Pass::Last(_) => &picks,
        };
        runtime.settle_kv_padding(
            &head.graph.program,
            head.hash,
            &crate::lowering::symbols::reserved(n, self.capacity.max(start + n)),
            || outputs,
        );
        let extent = cached_kv_extent(
            runtime.pads_cached_kv(head.hash, n),
            start,
            n,
            self.bucket,
            self.capacity,
        )
        .max(1);
        let call = segment_rows::SegmentCall {
            program: &head.graph.program,
            #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
            graph_hash: head.hash,
            edges: &head.planes,
            start,
            count: n,
            extent,
            outputs,
            resident: &session.resident,
            link: matches!(self.pass, Pass::First | Pass::Last(_))
                .then_some((head.residual_input, residual, head.width)),
        };
        let preparing = matches!(self.pass, Pass::Prepare);
        let host_planes = if preparing {
            CACHE_PLANES
        } else {
            let count = session.kv.prepare(runtime, &call, self.capacity, self.bucket)?;
            if let Some(seed) = session.seed.take() {
                session.kv.restore_host_prefix(&seed.planes, count)?;
            }
            count
        };
        let hidden = if host_planes == 0 && call.link.is_some() && matches!(self.pass, Pass::Last(_)) {
            None
        } else {
            let rows = session.hidden.get(..n * head.width)
                .ok_or_else(|| invalid("missing shifted residual"))?;
            Some((RESIDUAL_INPUT, QuantizedBlock::from(rows)))
        };
        let mut eval = {
            let host = &mut session.kv.host[..host_planes];
            for ((_, _, width), data) in call.edges.iter().zip(host.iter_mut()) {
                data.resize(call.extent * width, 0.);
            }
            let planes = call.edges.iter().copied().zip(session.kv.host[..host_planes].iter())
                .map(|((name, _, _), data)| (name, QuantizedBlock::from(data.as_slice())));
            let bindings = head
                .weights
                .iter_blocks()
                .chain(head.shared.iter().map(|&slot| {
                    let (name, bytes, codec) = &session.target.packed_owned[slot];
                    let block = crate::bind::as_block(*codec, bytes)
                        .ok_or_else(|| invalid("unsupported shared prediction weight"))?;
                    Ok((name.as_str(), block))
                }))
                .chain(step.into_iter().chain(hidden).chain(planes).map(Ok));
            let mut named = core::mem::take(&mut session.bindings);
            named.reserve(bindings.size_hint().0);
            for binding in bindings {
                named.push(binding?);
            }
            let result = session.kv.evaluate::<{ CACHE_PLANES + 1 }>(runtime, &call, &named);
            session.bindings = super::decode::recycle_bindings(named);
            result?
        };
        if preparing {
            // The prefix owns these results outright. Move the exact output
            // planes instead of copying into padded attention input buffers.
            for ((_, root, width), data) in call.edges.iter().zip(&mut session.kv.host) {
                *data = eval.take_host(*root)
                    .ok_or(InteropError::MissingEvaluatedNode { node: *root })?;
                if data.len() != n * width {
                    return Err(invalid("prediction prefix row width"));
                }
            }
            if session.hidden.len() != (n + 1) * head.width {
                return Err(invalid("missing final prediction row"));
            }
            session.hidden = session.hidden.split_off(n * head.width);
            session.committed = n;
            return Ok(None);
        }
        let read = |node| {
            eval.get(node)
                .map(|(data, _)| data)
                .ok_or(InteropError::MissingEvaluatedNode { node })
        };
        let proposal = Some(device_token(&eval, token, finite, head.vocab)
            .ok_or_else(|| invalid("invalid prediction logits"))?);
        session.hidden.clear();
        if matches!(self.pass, Pass::Last(_)) {
            return Ok(proposal);
        }
        if host_planes != 0 && matches!(self.pass, Pass::First) {
            let rows = read(residual)?;
            if rows.len() != n * head.width {
                return Err(invalid("prediction residual width"));
            }
            session
                .hidden
                .extend_from_slice(&rows[(n - 1) * head.width..]);
        }
        for ((_, root, width), data) in call.edges.iter().zip(&mut session.kv.host)
            .take(host_planes)
        {
            let rows = read(*root)?;
            if rows.len() != n * width {
                return Err(invalid("prediction cache row width"));
            }
            let end = (call.start + call.count) * width;
            if data.len() < end {
                data.resize(end, 0.);
            }
            data[call.start * width..end].copy_from_slice(rows);
        }
        session.committed += n;
        Ok(proposal)
    }
}

#[cfg(test)]
#[test]
#[allow(clippy::expect_used)]
fn byte_continuation_checks_tentative_suffix_and_rejects_ambiguity() {
    let vocab = Vocab::new(
        vec!["ab".into(), "c".into(), "d".into(), "e".into()],
        &[],
        None,
        None,
        None,
    )
    .expect("fixture vocabulary");
    let search = |history: &[u32], width| {
        proxima_primitives::driver::block_on(byte_continuation(
            &mut DraftIndex::default(), &vocab, history, &[1], width,
        ))
    };
    let history = &[0, 1, 2, 0];
    assert_eq!(search(history, 3).expect("unique suffix"), Some(2));
    assert_eq!(search(history, 0).expect("disabled"), None);
    assert_eq!(search(&[0, 1, 2, 0, 1, 3, 0], 3).expect("ambiguous"), None);
    // Both eight-byte suffixes are "bcabcabc". Only the earlier
    // occurrence has the same preceding context as the tentative one.
    let repeated = [0, 1, 0, 1, 0, 1];
    let context = [2; size_of::<u64>()];
    let mut trace = context.to_vec();
    trace.extend(repeated);
    trace.push(2);
    trace.extend([3; size_of::<u64>()]);
    trace.extend(repeated);
    trace.push(3);
    trace.extend(context);
    trace.extend(&repeated[..repeated.len() - 1]);
    assert_eq!(search(&trace, size_of::<u64>()).expect("longer suffix"), Some(2));
    assert!(search(history, usize::MAX).is_err());
}

#[cfg(test)]
#[test]
#[ignore = "requires PROXIMA_SERVING_MODEL_PATH with an appended prediction layer"]
#[allow(clippy::expect_used)]
fn prediction_verifies_against_target_ids() {
    let (source, header) = crate::test_support::prediction_checkpoint();
    let mut config = ServingConfig {
        temperature: 0.0,
        gpu_layers: crate::GPU_LAYERS_ALL,
        prompt_cache: crate::PromptCacheConfig::off(),
        speculative: crate::SpeculativeConfig::none(),
        ..Default::default()
    };
    config.speculative.speculative_types =
        crate::SpeculativeTypeSet::single(crate::SpeculativeType::DraftMtp);
    let model = LoadedModel::load_with_serving(&header, &source, &config).expect("load prediction");
    const LIMIT: usize = 48;
    let run = |config: ServingConfig, prompt: &str| {
        let mut streamed = [0u32; LIMIT];
        let mut delivered = 0;
        let mut first = None;
        let start = std::time::Instant::now();
        let mut stats = crate::SpeculativeDecodeStats::default();
        let (ids, _, _) = model
            .generate_streaming_with_speculative_stats(
                prompt,
                LIMIT,
                config,
                &mut |event| {
                    if !matches!(event.phase, super::Phase::Token) {
                        return core::ops::ControlFlow::Continue(());
                    }
                    first.get_or_insert_with(|| start.elapsed());
                    streamed[delivered] = event.token_id;
                    delivered += 1;
                    core::ops::ControlFlow::Continue(())
                },
                &mut stats,
                None,
            )
            .expect("generate");
        let elapsed = start.elapsed();
        assert_eq!(ids.as_slice(), &streamed[..delivered]);
        eprintln!(
            "pair={} proposals={} wall={} tok/s first={:?}",
            config.speculative.mtp_pair,
            stats.drafted_total,
            WallRate(delivered, elapsed),
            first.expect("expected a streamed token"),
        );
        (ids, stats)
    };
    let generate = |config| run(config, "fn add(a: i32, b: i32) -> i32 {");
    let (baseline, _) = generate(config.with_speculative(crate::SpeculativeConfig::none()));
    let (ids, stats) = generate(config);
    assert_eq!(ids, baseline);
    assert!(stats.draft_mtp.drafted > 0);
    assert_eq!(stats.draft_mtp.drafted, stats.drafted_total);
    #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
    {
        let count = || proxima_primitives::driver::block_on(model.serving.lock()).plan_count();
        let cold = count();
        assert!(cold > 0, "serving context lost the verification plans");
        let (warm, repeated) = generate(config);
        assert_eq!(warm, baseline);
        assert_eq!(repeated.accepted_total, stats.accepted_total);
        assert_eq!(count(), cold, "repeating a request grew the plan cache");
    }
    eprintln!(
        "VERIFY-PASS: {} target IDs matched, {} accepted of {} learned proposals",
        ids.len(),
        stats.accepted_total,
        stats.drafted_total
    );
    config.speculative.mtp_pair = true;
    config.speculative.mtp_byte_suffix = 8;
    let (paired, pairs) = generate(config);
    assert_eq!(paired, baseline);
    assert!(pairs.drafted_total > pairs.verify_steps);
    eprintln!(
        "VERIFY-PASS: {} paired IDs matched, {} accepted of {} proposals over {} passes, {} byte proposals",
        paired.len(),
        pairs.accepted_total,
        pairs.drafted_total,
        pairs.verify_steps,
        pairs.mtp_bytes.drafted
    );
    let repeated = "let a = read_value(input)?;\nlet b = read_value(input)?;\nlet c = read_value(input)?;\nlet d =";
    let (reference, _) = run(
        config.with_speculative(crate::SpeculativeConfig::none()),
        repeated,
    );
    let (actual, stats) = run(config, repeated);
    assert_eq!(actual, reference);
    assert!(stats.mtp_bytes.drafted > 0);
    eprintln!(
        "VERIFY-PASS: {} repeated-code IDs matched, {} byte proposals, {} accepted",
        actual.len(),
        stats.mtp_bytes.drafted,
        stats.mtp_bytes.accepted
    );
}

/// Replay a llama.cpp completion with its original rendered prompt. The oracle
/// is used only by the observer and never supplied to the proposal machinery.
#[cfg(all(test, feature = "std"))]
#[test]
#[ignore = "requires a prediction checkpoint and PROXIMA_GENERATION_ORACLE"]
#[allow(clippy::expect_used)]
fn streaming_matches_generation_oracle() {
    replay_completion(false, false);
}

/// Separate loss from cache compression from changes introduced by speculation.
#[cfg(all(test, feature = "std"))]
#[test]
#[ignore = "requires a prediction checkpoint and PROXIMA_GENERATION_ORACLE"]
fn streaming_matches_same_cache_greedy() {
    replay_completion(true, false);
}

#[cfg(all(test, feature = "std"))]
#[test]
#[ignore = "requires a recurrent prediction checkpoint and a multi-turn PROXIMA_GENERATION_ORACLE"]
fn streaming_restores_turn_checkpoint() {
    #[cfg(feature = "cuda")]
    let before = omega::backend::cuda_resident_buffer_count().unwrap_or_default();
    replay_completion(false, true);
    #[cfg(feature = "cuda")]
    assert_eq!(
        omega::backend::cuda_resident_buffer_count().unwrap_or_default(),
        before,
        "both target and draft weights must leave the resident ledger on unload"
    );
}

#[cfg(all(test, feature = "std"))]
#[allow(clippy::expect_used)]
fn replay_completion(same_cache: bool, restore_turn: bool) {
    let startup = std::time::Instant::now();
    #[derive(serde::Deserialize)]
    struct Completion {
        prompt: String,
        tokens_evaluated: usize,
        tokens: Vec<u32>,
    }
    let path = std::env::var_os("PROXIMA_GENERATION_ORACLE").expect("completion path");
    let completion: Completion = serde_json::from_slice(&std::fs::read(path).expect("completion"))
        .expect("llama.cpp completion");
    assert!(!completion.tokens.is_empty());
    use conflaguration::Settings;
    let settings = crate::ServingSettings::from_env().expect("serving settings");
    let precision = settings.weight_precision_rules().expect("precision rules");
    let (source, header) = crate::test_support::prediction_checkpoint();
    let prefix_len = std::env::var("PROXIMA_PROBE_PREFIX_TOKENS")
        .map(|value| value.parse::<usize>().expect("prefix length"))
        .unwrap_or_default();
    assert!(prefix_len < completion.tokens_evaluated);
    let mut config = ServingConfig {
        temperature: 0.0,
        gpu_layers: crate::GPU_LAYERS_ALL,
        prompt_cache: if prefix_len == 0 && !restore_turn {
            crate::PromptCacheConfig::off()
        } else {
            settings.as_serving_config(&precision).prompt_cache
        },
        ..settings.as_serving_config(&precision)
    };
    // A verifier-off control must generate from the target alone. Never
    // allow an unchecked draft to become an output token.
    let speculate = config.speculative_verify_override != Some(false);
    if speculate {
        config.speculative.speculative_types =
            crate::SpeculativeTypeSet::single(crate::SpeculativeType::DraftMtp);
        config.speculative.mtp_pair = true;
        if std::env::var_os("PROXIMA_SPECULATIVE_MTP_BYTE_SUFFIX").is_none() {
            config.speculative.mtp_byte_suffix = 8;
        }
    } else {
        config.speculative = crate::SpeculativeConfig::none();
    }
    let mappings;
    let mut model = if let Some(directory) = std::env::var_os("PROXIMA_MLX_DIRECTORY") {
        let table = std::env::var("PROXIMA_TABLE_GRAPH_LEAF").ok().map(|leaf| crate::DirectoryTable {
            leaf, source: std::env::var("PROXIMA_TABLE_SOURCE").expect("table source"),
        });
        mappings = crate::MappedDirectory::open(directory.as_ref(), table).expect("checkpoint directory");
        let aliases: Vec<crate::profiles::TensorAlias> = std::env::var_os("PROXIMA_DIRECTORY_ALIASES").map(|path| {
            serde_json::from_slice(&std::fs::read(path).expect("binding file")).expect("binding profile")
        }).unwrap_or_default();
        let layout = std::env::var_os("PROXIMA_DIRECTORY_LAYOUT").map(|path| {
            serde_json::from_slice(&std::fs::read(path).expect("layout file")).expect("directory layout")
        }).unwrap_or_else(|| DirectoryLayout::from(aliases));
        mappings.load(&header, &source, &config, layout).expect("directory load")
    } else {
        LoadedModel::load_with_serving(&header, &source, &config).expect("load")
    };
    if let Some(path) = std::env::var_os("PROXIMA_PROBE_DRAFT_CONFIG") {
        #[derive(serde::Deserialize)]
        struct Capture {
            target_layer_ids: Vec<usize>,
        }
        #[derive(serde::Deserialize)]
        struct Draft {
            dflash_config: Capture,
        }
        let spec: Draft = serde_json::from_slice(&std::fs::read(path).expect("draft config"))
            .expect("draft layers");
        // Some drafters read the following attention input. Others read
        // a completed stream mean. Never infer this from a matching width.
        let mut layers = spec.dflash_config.target_layer_ids;
        let select: fn(&proxima_tensor::spec::MoeLayerDiagnostics) -> NodeId =
            match std::env::var("PROXIMA_PROBE_LAYER_SOURCE").as_deref() {
                Ok("next_input") => {
                    for layer in &mut layers {
                        *layer = layer.checked_add(1).expect("next layer index");
                    }
                    |d| d.block_input
                }
                Ok("output") => |d| d.block_output,
                _ => panic!("choose next_input or output for this checkpoint"),
            };
        let mut nodes = vec![NodeId(0); layers.len()];
        let mut counts = vec![0; layers.len()];
        let mut visits = 0;
        let width = model.architecture.embedding as usize;
        model.visit_prefill_layers(&completion.prompt, &layers, select, &mut nodes, &config, |layer, data| {
            let slot = visits % layers.len();
            assert_eq!(layer, layers[slot]);
            assert_eq!(data.len() % width, 0);
            assert!(data.iter().all(|v| v.is_finite()));
            assert!(data.iter().any(|v| *v != 0.0));
            counts[slot] += data.len() / width;
            visits += 1;
            Ok(())
        }).expect("stream prefill layers");
        assert_eq!(visits % layers.len(), 0);
        assert!(counts.iter().all(|&rows| rows == completion.tokens_evaluated), "{counts:?}");
        eprintln!("VERIFY-PASS: streamed layers {layers:?} with {counts:?} rows of width {width}");
    }
    eprintln!("oracle setup including model load={:?}", startup.elapsed());
    let (entries, bytes) = model.weights.packed_owned().iter()
        .filter(|(_, payload, _)| payload.is_mapped())
        .fold((0usize, 0usize), |(n, bytes), (_, payload, _)| (n + 1, bytes + payload.len()));
    eprintln!("mapped packed weights entries={entries} bytes={bytes}");
    let alignment = crate::weight_store::device_alignment();
    let (whole, aligned) = model.weights.packed_owned().iter()
        .map(|(_, payload, _)| payload.as_slice())
        .filter(|payload| payload.len().is_multiple_of(alignment))
        .fold((0usize, 0usize), |(whole, aligned), payload| {
            let direct = payload.as_ptr().align_offset(alignment) == 0;
            (whole + payload.len(), aligned + if direct { payload.len() } else { 0 })
        });
    eprintln!("packed weight alignment={alignment} whole_bytes={whole} aligned_bytes={aligned}");
    let mut completion = completion;
    if same_cache {
        let (reference, _, _) = model
            .generate_streaming(
                &completion.prompt,
                completion.tokens.len(),
                config.with_speculative(crate::SpeculativeConfig::none()),
                &mut |_| core::ops::ControlFlow::Continue(()),
            )
            .expect("same-cache greedy reference");
        assert!(!reference.is_empty());
        if let Some((index, (greedy, external))) = reference.iter().zip(&completion.tokens)
            .enumerate().find(|(_, (a, b))| a != b)
        {
            eprintln!("greedy divergence at {index}: {greedy} vs external {external}");
        }
        completion.tokens = reference;
    }
    let boundary = if restore_turn {
        let ids = proxima_tokenizer::encode_with_bos_eos(
            &completion.prompt,
            &model.vocab,
            wants_bos(&model.vocab),
            model.vocab.add_eos_token().unwrap_or(false),
        ).expect("tokenize turn source");
        assert_eq!(ids.len(), completion.tokens_evaluated);
        let mut width = config.prefill_chunk_positions;
        if config.prompt_cache.align_turns {
            let stage = super::prompt_cache::TurnGrid { ids: &ids, end: |id| model.vocab.is_eog(id) };
            let Ok(fitted) = proxima_primitives::driver::block_on(stage.call(width));
            width = fitted;
        }
        assert_ne!(width, 0);
        let mut turns = (width..=ids.len()).filter(|&n| model.vocab.is_eog(ids[n - 1]));
        let count = turns.clone().count();
        let turn = turns.nth(count.saturating_sub(2)).expect("complete turn");
        turn.min(ids.len() - 1) / width * width
    } else {
        prefix_len
    };
    for request in ["first", "warm"].into_iter().chain(restore_turn.then_some("repeat")) {
        let prefix_len = if restore_turn && request == "first" { 0 } else { boundary };
        if !restore_turn && prefix_len > 0 {
            model.clear_prompt_cache();
            let ids = proxima_tokenizer::encode_with_bos_eos(
                &completion.prompt,
                &model.vocab,
                wants_bos(&model.vocab),
                model.vocab.add_eos_token().unwrap_or(false),
            ).expect("tokenize prefix source");
            assert_eq!(ids.len(), completion.tokens_evaluated);
            model.prewarm(&ids[..prefix_len], &config).expect("prewarm");
        }
        let mut stats = crate::SpeculativeDecodeStats::default();
        let mut first = None;
        let mut delivered = 0;
        let mut prefill = None;
        let start = std::time::Instant::now();
        let (ids, _, _) = model
            .generate_streaming_with_speculative_stats(
                &completion.prompt,
                completion.tokens.len(),
                config,
                &mut |event| {
                    match event.phase {
                        Phase::Prefill { prompt_tokens } => {
                            if !restore_turn {
                                assert_eq!(prompt_tokens, completion.tokens_evaluated - prefix_len);
                            }
                            prefill = Some(prompt_tokens);
                            eprintln!("prefill_event rows={prompt_tokens} elapsed_ns={}", event.elapsed_ns);
                        }
                        Phase::Token => {
                            first.get_or_insert_with(|| start.elapsed());
                            assert_eq!(
                                event.token_id, completion.tokens[delivered],
                                "token {delivered}"
                            );
                            delivered += 1;
                        }
                    }
                    core::ops::ControlFlow::Continue(())
                },
                &mut stats,
                None,
            )
            .expect("stream");
        let elapsed = start.elapsed();
        #[cfg(all(feature = "metal-output-placement", target_os = "macos"))]
        if restore_turn {
            let kept = proxima_primitives::driver::block_on(model.serving.lock()).footprint();
            assert!(kept.segment_bytes + kept.wide_bytes() <= config.resident_prefill_plan_bytes);
            eprintln!("segments={} segment_bytes={}", kept.segment_count, kept.segment_bytes);
        }
        if prefix_len > 0 {
            let report = model.last_prompt_cache_report().expect("cache report");
            assert_eq!(report.reused_tokens, prefix_len, "{report:?}");
            assert_eq!(report.prefilled_tokens, completion.tokens_evaluated - prefix_len);
            eprintln!("reused={} prompt={}", report.reused_tokens, completion.tokens_evaluated);
        }
        if !restore_turn {
            assert_eq!(prefill, Some(completion.tokens_evaluated - prefix_len));
        }
        eprintln!("request={request} prefill={} prefix={prefix_len}",
            completion.tokens_evaluated - prefix_len);
        if request == "first" && !same_cache && prefix_len == 0 {
            eprintln!("setup_to_first={:?}", start.duration_since(startup) + first.expect("first token"));
        }
        assert_eq!(delivered, completion.tokens.len());
        assert_eq!(ids, completion.tokens);
        assert_eq!(stats.draft_mtp.drafted > 0, speculate);
        if !speculate {
            assert_eq!((stats.verify_steps, stats.drafted_total), (0, 0));
        }
        eprintln!(
            "VERIFY-PASS: {request} {delivered} streamed IDs matched, wall={} tok/s first={:?} passes={} accepted={}/{} bytes={} byte_accepted={} suffix={}",
            WallRate(delivered, elapsed),
            first.expect("first token"),
            stats.verify_steps,
            stats.accepted_total,
            stats.drafted_total,
            stats.mtp_bytes.drafted,
            stats.mtp_bytes.accepted,
            config.speculative.mtp_byte_suffix
        );
    }
}

#[cfg(test)]
struct WallRate(usize, core::time::Duration);

#[cfg(test)]
impl core::fmt::Display for WallRate {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        const HUNDREDTHS: u128 = 100;
        let elapsed = self.1.as_nanos();
        let scaled = self.0 as u128 * core::time::Duration::from_secs(1).as_nanos() * HUNDREDTHS;
        let rate = (scaled + elapsed / 2).checked_div(elapsed).ok_or(core::fmt::Error)?;
        write!(f, "{}.{:02}", rate / HUNDREDTHS, rate % HUNDREDTHS)
    }
}
