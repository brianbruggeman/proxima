use super::*;

/// Parse `operand->iteration` into an iteration rank and one projected
/// iteration axis per operand axis.
pub(super) fn parse_projection(notation: &str) -> Result<(u16, Vec<u16>), TensorError> {
    let (operand, iteration) = notation
        .split_once("->")
        .ok_or_else(|| TensorError::MalformedMap(notation.to_string()))?;
    let space: Vec<char> = iteration.chars().collect();
    let projected = operand
        .chars()
        .map(|letter| find_axis(&space, letter, notation))
        .collect::<Result<Vec<u16>, TensorError>>()?;
    Ok((space.len() as u16, projected))
}

/// Position of `letter` in the iteration space, or the same
/// [`TensorError::UnknownIndexLetter`] every notation parser raises for it.
pub(super) fn find_axis(space: &[char], letter: char, notation: &str) -> Result<u16, TensorError> {
    space
        .iter()
        .position(|candidate| *candidate == letter)
        .map(|found| found as u16)
        .ok_or_else(|| TensorError::UnknownIndexLetter {
            notation: notation.to_string(),
            letter,
        })
}

/// Parse `operand->iteration` into a full [`IndexPattern`], where an operand
/// axis is either the legacy bare letter (`ik->ijk`, one axis per character)
/// or one axis-expression per comma-separated term (`"s,2*i->si"`). A comma
/// selects the richer grammar, and so does an expression character a
/// bare-letter map cannot contain (`*`, `+`, `@`): `"2*u+g->sug"` is one
/// operand axis read through a scaled, shifted address (a flat per-head
/// weight indexed as `kv_head * group + query_head`) and has no second axis
/// to comma-separate. Every legacy spelling stays on the character-per-axis
/// path, so it parses identically to [`parse_projection`]; a map that is
/// neither (`"3->s"`) still raises [`TensorError::UnknownIndexLetter`] rather
/// than silently becoming a constant-only axis.
pub(super) fn parse_operand_pattern(notation: &str) -> Result<IndexPattern, TensorError> {
    let (operand, iteration) = notation
        .split_once("->")
        .ok_or_else(|| TensorError::MalformedMap(notation.to_string()))?;
    let space: Vec<char> = iteration.chars().collect();
    let expression_grammar = operand.contains(',')
        || operand
            .chars()
            .any(|letter| matches!(letter, '*' | '+' | '@'));
    let axes = if expression_grammar {
        operand
            .split(',')
            .map(|token| parse_axis_expr(token, &space, notation))
            .collect::<Result<Vec<AxisIndex>, TensorError>>()?
    } else {
        operand
            .chars()
            .map(|letter| {
                let axis = find_axis(&space, letter, notation)?;
                Ok(AxisIndex {
                    terms: core::iter::once(AxisTerm::projection(axis)).collect(),
                    offset: 0,
                    len: None,
                })
            })
            .collect::<Result<Vec<AxisIndex>, TensorError>>()?
    };
    Ok(IndexPattern {
        iter_rank: space.len() as u16,
        axes,
    })
}

/// One comma-separated axis expression: a sum of `[coeff*]letter` terms and
/// bare-integer constants, e.g. `2*i+1`. Constants fold into `offset` rather
/// than becoming a term, since [`AxisTerm`] only carries a coefficient over
/// an iteration axis. An axis made of constants alone (`"s,3,d"`) reads one
/// fixed position of that operand axis and contributes no iteration axis --
/// how a `[s, layers, d]` tensor yields one layer's `[s, d]` slice.
///
/// A trailing `@length` (`"i@4"`) states [`AxisIndex::len`] directly: the
/// axis's true iteration extent, when it is narrower than the operand's own
/// width at this position. This is the address fact (`i`, everything before
/// `@`) and the extent fact (`4`) spelled as two distinct pieces of syntax
/// instead of one doing double duty — see [`AxisIndex`]'s own doc for why
/// that distinction is the fix, not the arithmetic.
pub(super) fn parse_axis_expr(
    token: &str,
    space: &[char],
    notation: &str,
) -> Result<AxisIndex, TensorError> {
    let (address, len) = match token.split_once('@') {
        Some((address, length)) => {
            let length: u32 = length
                .parse()
                .map_err(|_| TensorError::MalformedMap(notation.to_string()))?;
            (address, Some(Extent::Static(length)))
        }
        None => (token, None),
    };

    let mut terms: Vec<AxisTerm> = Vec::new();
    let mut offset: i32 = 0;
    for (sign, part) in split_signed_terms(address) {
        if let Some((coeff_text, letter_text)) = part.split_once('*') {
            let coeff: i32 = coeff_text
                .parse()
                .map_err(|_| TensorError::MalformedMap(notation.to_string()))?;
            let axis = find_axis(space, single_letter(letter_text, notation)?, notation)?;
            terms.push(AxisTerm::scaled(axis, sign * coeff));
        } else if let Ok(constant) = part.parse::<i32>() {
            offset += sign * constant;
        } else {
            let axis = find_axis(space, single_letter(part, notation)?, notation)?;
            terms.push(AxisTerm::scaled(axis, sign));
        }
    }
    if terms.is_empty() && (len.is_some() || offset < 0) {
        return Err(TensorError::MalformedMap(notation.to_string()));
    }
    let axis = AxisIndex {
        terms: terms.into_iter().collect(),
        offset,
        len,
    };
    // A `len` this crate cannot honor is a malformed map, not an accepted-
    // and-silently-ignored one: `len_target_axis` names the same
    // single-plain-term rule `shape::unify_iteration_space` resolves `len`
    // against, so a notation like `i+j@2` (two `coeff == 1` terms) rejects
    // here instead of shipping a program shape inference would either
    // silently mis-resolve or reject far from this call site.
    if axis.len.is_some() && axis.len_target_axis().is_none() {
        return Err(TensorError::MalformedMap(notation.to_string()));
    }
    Ok(axis)
}

/// A term's letter, rejecting anything but exactly one ASCII lowercase
/// character — the same alphabet the legacy bare-letter grammar uses.
pub(super) fn single_letter(text: &str, notation: &str) -> Result<char, TensorError> {
    let mut chars = text.chars();
    match (chars.next(), chars.next()) {
        (Some(letter), None) if letter.is_ascii_lowercase() => Ok(letter),
        _ => Err(TensorError::MalformedMap(notation.to_string())),
    }
}

/// Splits `2*i+1` into `[(1, "2*i"), (1, "1")]` and `d-1` into
/// `[(1, "d"), (-1, "1")]` — a `+`/`-` not at position 0 starts a new signed
/// part. There is no unary-minus support (no term ever starts with `-`)
/// because nothing built by this module needs a negative coefficient.
pub(super) fn split_signed_terms(token: &str) -> Vec<(i32, &str)> {
    let mut parts = Vec::new();
    let mut sign = 1;
    let mut start = 0;
    for (index, character) in token.char_indices() {
        if index != 0 && (character == '+' || character == '-') {
            parts.push((sign, &token[start..index]));
            sign = if character == '+' { 1 } else { -1 };
            start = index + character.len_utf8();
        }
    }
    parts.push((sign, &token[start..]));
    parts
}

/// Appends one [`Op::Elementwise`], parsing each operand's `operand->
/// iteration` notation through the same `parse_operand_pattern` the TOML
/// lowering in `program_spec` uses. This is the whole reason a hand-built full-model
/// program stays honest to the TOML one node kind spells: both paths run the
/// identical grammar, so a generated layer cannot silently drift from
/// `specs/mistral_layer.toml`'s own addressing.
pub fn elementwise(
    program: &mut Vec<Op>,
    dtype: DType,
    body: ScalarOp,
    inputs: &[(NodeId, &str)],
) -> Result<NodeId, TensorError> {
    let operands = inputs
        .iter()
        .map(|(node, notation)| Ok((*node, IndexMap::Affine(parse_operand_pattern(notation)?))))
        .collect::<Result<Vec<(NodeId, IndexMap)>, TensorError>>()?;
    Ok(op::append(
        program,
        Op::Elementwise {
            dtype,
            body,
            operands,
            name: None,
        },
    ))
}

/// Appends one [`ScalarOp::Identity`] [`elementwise`] of `dtype` over `node`, a rank-3
/// `[new rows, kv heads, head dim]` cache-row producer (`CachedLayerRoots`): the node's f32 value is
/// computed as before and rounded to `dtype` once, on the store, so a backend places the rows in
/// a cache stored as `dtype` without a host narrowing pass. The cast
/// is its own node because an op computes in its own dtype, and retyping the producer would
/// round every intermediate.
pub fn store_rows_as(
    program: &mut Vec<Op>,
    node: NodeId,
    dtype: DType,
) -> Result<NodeId, TensorError> {
    const ROW_AXES: [u16; 3] = [0, 1, 2];
    let layout = crate::projection(ROW_AXES.len() as u16, &ROW_AXES);
    Ok(op::append(
        program,
        Op::Elementwise {
            dtype,
            body: ScalarOp::Identity,
            operands: alloc::vec![(node, IndexMap::Affine(layout))],
            name: None,
        },
    ))
}

/// Lower a fixed group of row streams to graph stores before target selection.
/// Only node handles travel through this pipe. Each selected lane stays linked
/// to its producer in the same program. Unselected lanes pass through unchanged.
/// The returned builder and handles can feed the next graph stage.
pub fn row_store_pipe<'a, const N: usize>(
    formats: [Option<DType>; N],
) -> impl proxima_primitives::pipe::Pipe<
    In = (&'a mut Vec<Op>, [NodeId; N]),
    Out = (&'a mut Vec<Op>, [NodeId; N]),
    Err = TensorError,
> {
    struct Stores<'a, const N: usize> {
        formats: [Option<DType>; N],
        builder: core::marker::PhantomData<&'a mut Vec<Op>>,
    }

    impl<'a, const N: usize> proxima_primitives::pipe::Pipe for Stores<'a, N> {
        type In = (&'a mut Vec<Op>, [NodeId; N]);
        type Out = Self::In;
        type Err = TensorError;

        async fn call(&self, (program, mut nodes): Self::In) -> Result<Self::Out, Self::Err> {
            for (node, format) in nodes.iter_mut().zip(self.formats) {
                if let Some(dtype) = format {
                    *node = store_rows_as(program, *node, dtype)?;
                }
            }
            Ok((program, nodes))
        }
    }

    Stores { formats, builder: core::marker::PhantomData }
}

/// The dtype the node `node` already produces; the one place an activation-side
/// op reads the model's activation format, which entered the graph at
/// [`embedding_lookup_as`].
fn produced_dtype(program: &[Op], node: NodeId) -> Result<DType, TensorError> {
    program
        .get(node.0 as usize)
        .map(Op::dtype)
        .ok_or_else(|| TensorError::UnknownNode(alloc::format!("{node}")))
}

/// [`produced_dtype`] for the builders that return a bare [`NodeId`]: a node id
/// the caller did not get from this program falls back to binary32, the
/// contract format, and the graph's own validation rejects the dangling id.
pub(crate) fn produced_dtype_or_binary32(program: &[Op], node: NodeId) -> DType {
    produced_dtype(program, node).unwrap_or(DType::FLOAT32)
}

/// [`elementwise`] whose output dtype is the dtype `like` already carries: an
/// activation-side op takes the activation format from the data it consumes,
/// so the format is read from the graph rather than passed down every builder
/// signature. A site that must stay binary32 by contract (statistics, index
/// math) calls [`elementwise`] with an explicit `DType::FLOAT32` instead.
pub fn elementwise_like(
    program: &mut Vec<Op>,
    like: NodeId,
    body: ScalarOp,
    inputs: &[(NodeId, &str)],
) -> Result<NodeId, TensorError> {
    let dtype = produced_dtype(program, like)?;
    elementwise(program, dtype, body, inputs)
}

/// [`reduce`] whose output dtype is the dtype `operand` already carries; the
/// reduce counterpart of [`elementwise_like`].
pub fn reduce_like(
    program: &mut Vec<Op>,
    body: ScalarOp,
    init: ReduceInit,
    operand: NodeId,
    in_map: &str,
    out_map: &str,
) -> Result<NodeId, TensorError> {
    let dtype = produced_dtype(program, operand)?;
    reduce(program, dtype, body, init, operand, in_map, out_map)
}

/// [`scalar_constant_as`] at the dtype `like` already carries.
pub fn scalar_constant_like(
    program: &mut Vec<Op>,
    value: f32,
    like: NodeId,
) -> Result<NodeId, TensorError> {
    let dtype = produced_dtype(program, like)?;
    Ok(scalar_constant_as(program, value, dtype))
}

/// Appends one [`Op::Reduce`], same notation-parsing rationale as
/// [`elementwise`].
pub fn reduce(
    program: &mut Vec<Op>,
    dtype: DType,
    body: ScalarOp,
    init: ReduceInit,
    operand: NodeId,
    in_map: &str,
    out_map: &str,
) -> Result<NodeId, TensorError> {
    let in_pattern = parse_operand_pattern(in_map)?;
    let (out_rank, out_projected) = parse_projection(out_map)?;
    Ok(op::append(
        program,
        Op::Reduce(Reduce {
            dtype,
            body,
            init,
            operand,
            in_map: IndexMap::Affine(in_pattern),
            out_map: IndexMap::Affine(map::projection(out_rank, &out_projected)),
            keep: Keep::Reduce,
            name: None,
        }),
    ))
}

/// Which pairing a checkpoint's RoPE uses to split one head's channel axis
/// into rotation pairs -- interleaved (`(2*i, 2*i+1)`, llama.cpp's
/// `kernel_rope_norm`) for a checkpoint with no QK-norm, split-half
/// (`(i, i+pairs)`, llama.cpp's `kernel_rope_neox`,
/// `ggml-metal.metal:2795-2845`) for one with it -- mirroring the
/// `qk_norm.is_some()` match a few call sites below this one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub enum RopePairing {
    Interleaved,
    SplitHalf { pairs: u32 },
}

impl RopePairing {
    /// `(same, partner)` axis-expression suffixes reading a pair's two
    /// source elements off ONE `head_dim`-wide axis, given a pair index `i`
    /// (extent `pairs`) that is genuinely NARROWER than `source`'s own
    /// channel axis under [`Self::SplitHalf`] (`source` is `attn_head_dim`
    /// wide; `i` only ranges over `pairs = rotary_dim/2`). A bare `"i"`
    /// address is genuinely correct here -- `source` really is read
    /// starting at the origin with a plain identity map -- but `i`'s true
    /// extent is `pairs`, not `source`'s own on-disk width, whenever
    /// `pairs < attn_head_dim` (partial rotary). `"i@{pairs}"` states that
    /// directly via [`crate::map::AxisIndex::len`] (`parse_axis_expr`'s own
    /// doc has the grammar): the address is `i`, plain; the extent fact is
    /// `pairs`, separate. `cos_new`/`sin_new`'s own plain `"i"` (no `@`,
    /// their own width already IS `pairs`) still resolves the same value, so
    /// both agree without either lying about its arithmetic.
    /// [`Self::Interleaved`]'s `"2*i"` needs no such annotation: its
    /// coefficient-2 term already never qualifies as a size-definer (only a
    /// `coeff == 1` single term does), so it was never in tension with
    /// `cos_new`/`sin_new` the way a bare `"i"` was.
    pub(super) fn offsets(self) -> (alloc::string::String, alloc::string::String) {
        match self {
            Self::Interleaved => (
                alloc::string::String::from("2*i"),
                alloc::string::String::from("2*i+1"),
            ),
            Self::SplitHalf { pairs } => (alloc::format!("i@{pairs}"), alloc::format!("i+{pairs}")),
        }
    }

    /// [`Self::offsets`] with the pair count on BOTH halves. The rotating path
    /// gets `i`'s extent from the cos/sin operand; a rope-off layer has no such
    /// operand, and only a `coeff == 1`, `offset == 0` single term defines an
    /// extent from the source's own shape, so `2*i` (and `i + pairs`) would be
    /// an unconstrained dimension without the explicit `@`.
    pub(super) fn offsets_sized(
        self,
        pairs: u32,
    ) -> (alloc::string::String, alloc::string::String) {
        match self {
            Self::Interleaved => (
                alloc::format!("2*i@{pairs}"),
                alloc::format!("2*i+1@{pairs}"),
            ),
            Self::SplitHalf { .. } => (
                alloc::format!("i@{pairs}"),
                alloc::format!("i+{pairs}@{pairs}"),
            ),
        }
    }
}

/// Builds RoPE for one tensor (`source`, e.g. `q`/`k`/`k_new`, addressed
/// whole -- never a pre-sliced half) as two [`Op::Elementwise`] chains
/// reading `source` directly through `RopePairing::offsets` instead of
/// through a separately-materialized `per_head_channel_range` slice.
/// Returns `(first, second)`: `(rotated_even, rotated_odd)` under
/// [`RopePairing::Interleaved`], `(rotated_first, rotated_second)` under
/// [`RopePairing::SplitHalf`] -- the same two [`NodeId`]s every existing
/// downstream call site already threads separately into its own group
/// broadcast / cache dot product, unchanged.
///
/// A genuinely single-dispatch form (both halves from one
/// [`Op::Elementwise`], mirroring llama.cpp's `kernel_rope_neox`/
/// `kernel_rope_norm` writing both destinations from one pair read) was
/// tried and reverted: packing a parity axis into the source's own
/// `IndexMap` leaves that axis with no operand anywhere in the node that
/// gives `shape::infer`'s `unify_iteration_space`
/// (`shape.rs:208-256`) a pure single-coefficient-term projection to size
/// it from, since the source's own term is fused with `i` and every
/// available trig/sign operand is either broadcast-away from it or
/// entangled the same way -- `UnconstrainedDim` at construction, not a
/// runtime bug. This form still removes the two-op-per-half
/// `per_head_channel_range` mask-and-reduce this crate used to build
/// `q_first`/`q_second`/`k_first`/`k_second` before rotating them.
///
/// The single dispatch happens one level down, at bind time: the two chains read the same four
/// (source, layout) operands over the same iteration space, so
/// [`crate::bind::fuse_twin_elementwise`] collapses them into one
/// [`crate::bind::BoundOpKind::ElementwiseTwin`] that writes both nodes, for a backend that
/// renders that kind. The graph stays two ordinary nodes, so each keeps its own placement.
pub fn fused_rope_pair(
    program: &mut Vec<Op>,
    source: NodeId,
    head_letter: char,
    cos_new: NodeId,
    sin_new: NodeId,
    pairing: RopePairing,
) -> Result<(NodeId, NodeId), TensorError> {
    let out_axes = alloc::format!("s{head_letter}i");
    let out_identity = alloc::format!("{out_axes}->{out_axes}");
    let (same_offset, partner_offset) = pairing.offsets();

    let same_pattern = alloc::format!("s,{head_letter},{same_offset}->{out_axes}");
    let partner_pattern = alloc::format!("s,{head_letter},{partner_offset}->{out_axes}");
    let trig_pattern = alloc::format!("s,i->{out_axes}");

    let same_cos = elementwise_like(
        program,
        source,
        ScalarOp::Multiply,
        &[
            (source, same_pattern.as_str()),
            (cos_new, trig_pattern.as_str()),
        ],
    )?;
    let partner_sin = elementwise_like(
        program,
        source,
        ScalarOp::Multiply,
        &[
            (source, partner_pattern.as_str()),
            (sin_new, trig_pattern.as_str()),
        ],
    )?;
    let rotated_same = elementwise_like(
        program,
        same_cos,
        ScalarOp::Subtract,
        &[
            (same_cos, out_identity.as_str()),
            (partner_sin, out_identity.as_str()),
        ],
    )?;

    let partner_cos = elementwise_like(
        program,
        source,
        ScalarOp::Multiply,
        &[
            (source, partner_pattern.as_str()),
            (cos_new, trig_pattern.as_str()),
        ],
    )?;
    let same_sin = elementwise_like(
        program,
        source,
        ScalarOp::Multiply,
        &[
            (source, same_pattern.as_str()),
            (sin_new, trig_pattern.as_str()),
        ],
    )?;
    let rotated_partner = elementwise_like(
        program,
        partner_cos,
        ScalarOp::Add,
        &[
            (partner_cos, out_identity.as_str()),
            (same_sin, out_identity.as_str()),
        ],
    )?;

    Ok((rotated_same, rotated_partner))
}

/// [`fused_rope_pair`]'s two halves as ONE `[s, head, 2, P]` node (`p = 0` is its
/// first output, `p = 1` its second), so a K cache row is written contiguously
/// instead of as two planes; `half_select` is a `[2]` leaf holding `[1, 0]`, which
/// both picks each half's source channels through [`ScalarOp::Select`] and gives
/// the `p` axis the extent the reverted one-op form lacked. `cos_sin` is the rotation
/// table; `pairs` is the pair count `P` the caller rotates; a [`RopePairing::SplitHalf`]
/// carrying a different count is refused here, and the program's own `infer` refuses a
/// table whose pair axis disagrees.
pub fn fused_rope_rows(
    program: &mut Vec<Op>,
    source: NodeId,
    head_letter: char,
    cos_sin: (NodeId, NodeId),
    pairing: RopePairing,
    pairs: u32,
    half_select: NodeId,
) -> Result<NodeId, TensorError> {
    if let RopePairing::SplitHalf { pairs: carried } = pairing
        && carried != pairs
    {
        return Err(TensorError::ExtentMismatch {
            node: source,
            dim: 0,
            left: u64::from(carried),
            right: u64::from(pairs),
        });
    }
    let (cos_new, sin_new) = cos_sin;
    let (first_offset, second_offset) = pairing.offsets_sized(pairs);
    let out_axes = alloc::format!("s{head_letter}pi");
    let out_identity = alloc::format!("{out_axes}->{out_axes}");
    let first_read = alloc::format!("s,{head_letter},{first_offset}->{out_axes}");
    let second_read = alloc::format!("s,{head_letter},{second_offset}->{out_axes}");
    let half_read = alloc::format!("p->{out_axes}");
    let trig_read = alloc::format!("s,i->{out_axes}");

    let same = elementwise_like(
        program,
        source,
        ScalarOp::Select,
        &[
            (half_select, half_read.as_str()),
            (source, first_read.as_str()),
            (source, second_read.as_str()),
        ],
    )?;
    let partner = elementwise_like(
        program,
        source,
        ScalarOp::Select,
        &[
            (half_select, half_read.as_str()),
            (source, second_read.as_str()),
            (source, first_read.as_str()),
        ],
    )?;
    let same_cos = elementwise_like(
        program,
        source,
        ScalarOp::Multiply,
        &[(same, out_identity.as_str()), (cos_new, trig_read.as_str())],
    )?;
    let partner_sin = elementwise_like(
        program,
        source,
        ScalarOp::Multiply,
        &[
            (partner, out_identity.as_str()),
            (sin_new, trig_read.as_str()),
        ],
    )?;
    let negative = scalar_constant_like(program, -1.0, source)?;
    let positive = scalar_constant_like(program, 1.0, source)?;
    let sign = elementwise_like(
        program,
        source,
        ScalarOp::Select,
        &[(half_select, "p->p"), (negative, "->p"), (positive, "->p")],
    )?;
    let signed = elementwise_like(
        program,
        source,
        ScalarOp::Multiply,
        &[
            (partner_sin, out_identity.as_str()),
            (sign, half_read.as_str()),
        ],
    )?;
    elementwise_like(
        program,
        source,
        ScalarOp::Add,
        &[
            (same_cos, out_identity.as_str()),
            (signed, out_identity.as_str()),
        ],
    )
}

/// [`fused_rope_pair`]'s own two output halves with NO rotation: llama.cpp's
/// `has_rope(il) == false` (`llama.hparams.rope_pattern`, GGUF
/// `<arch>.attention.rope_pattern`) means the layer applies no `ggml_rope_ext`
/// to `Q`/`K` at all, so its positional information is a plain pass-through.
///
/// The shapes and offsets are [`fused_rope_pair`]'s own (the score still splits
/// the head axis into two pairs), the body is [`ScalarOp::Identity`] instead of
/// the cos/sin terms, and no trig leaf is read -- so a rope-off layer declares
/// no `rope_cos`/`rope_sin` input at all, which is what makes the absence
/// visible in the bound leaf set rather than a table of ones.
pub fn unrotated_head_pair(
    program: &mut Vec<Op>,
    source: NodeId,
    head_letter: char,
    pairing: RopePairing,
    pairs: u32,
) -> Result<(NodeId, NodeId), TensorError> {
    let out_axes = alloc::format!("s{head_letter}i");
    let (same_offset, partner_offset) = pairing.offsets_sized(pairs);

    let same_pattern = alloc::format!("s,{head_letter},{same_offset}->{out_axes}");
    let partner_pattern = alloc::format!("s,{head_letter},{partner_offset}->{out_axes}");

    let same = elementwise_like(
        program,
        source,
        ScalarOp::Identity,
        &[(source, same_pattern.as_str())],
    )?;
    let partner = elementwise_like(
        program,
        source,
        ScalarOp::Identity,
        &[(source, partner_pattern.as_str())],
    )?;

    Ok((same, partner))
}

/// `[?0]`-shaped bound leaf. `eps` is the only caller left: RMSNorm's
/// epsilon is model metadata (`attention.layer_norm_rms_epsilon` in a GGUF
/// checkpoint), not a value this function's `u32` parameters determine, so
/// it is the one constant here that cannot become an [`Op::Constant`]
/// without `gqa_forward_program` taking it as a parameter.
/// `inv_dim`/`ones`/`group_ones` all could, and did — see [`scalar_constant`].
#[must_use]
pub fn symbolic_leaf(program: &mut Vec<Op>, dtype: DType, name: &str) -> NodeId {
    input_leaf(program, dtype, alloc::vec![Extent::Symbolic(0)], name)
}

/// Appends a bound [`Op::Input`] leaf, the primitive every forward-program
/// builder threads weights and activations through — see
/// [`recurrent_interval_forward_program`] for the worked example of composing leaves
/// like this one into a full program.
#[must_use]
pub fn input_leaf(program: &mut Vec<Op>, dtype: DType, shape: Vec<Extent>, name: &str) -> NodeId {
    op::append(
        program,
        Op::Input {
            dtype,
            shape,
            name: Some(name.into()),
        },
    )
}

/// A rank-0 [`Op::Constant`]: one literal that broadcasts into any consumer
/// through an empty operand side (`"->sd"`, `"->stug"`). This is how every
/// scalar this module needs is spelled — `inv_dim`, `ones`,
/// `inv_sqrt_head_dim` and `neg_infinity` were a bound `Input` or a
/// multi-node `Iota` derivation before the variant existed, and
/// [`Op::Constant`]'s own doc records what each cost.
#[must_use]
pub fn scalar_constant(program: &mut Vec<Op>, value: op::ConstantLiteral) -> NodeId {
    scalar_constant_as(program, value, DType::FLOAT32)
}

/// [`scalar_constant`] at an explicit `dtype`: the form an activation-side
/// scalar takes when the builder carries a non-f32 activation format
/// ([`super::ModelDescriptor::activation`]). [`scalar_constant`] is this at
/// f32, for constants that must stay f32 by contract.
#[must_use]
pub fn scalar_constant_as(
    program: &mut Vec<Op>,
    value: op::ConstantLiteral,
    dtype: DType,
) -> NodeId {
    op::append(
        program,
        Op::Constant {
            dtype,
            shape: Vec::new(),
            value,
        },
    )
}

/// The element count a norm averages over, as an f64 scalar: [`mean_of_squares`]
/// divides by it in double the way ggml's `rms_norm_f32` divides its
/// `ggml_float` sum by `ne00` (`ggml-cpu/ops.cpp:3963`). Every count a model
/// normalizes over is far below 2^24, so the `f32` literal holds it exactly.
pub fn count_constant(program: &mut Vec<Op>, count: u32) -> NodeId {
    op::append(
        program,
        Op::Constant {
            dtype: DType::FLOAT64,
            shape: Vec::new(),
            value: count as f32,
        },
    )
}

/// `sum(x*x)` per row as an f64 node: the f32 squares widened and summed in
/// f64, ggml's `ggml_float` accumulator for both `rms_norm_f32`
/// (`ggml-cpu/ops.cpp:3957-3960`) and `l2_norm_f32` (`ops.cpp:4327-4330`).
pub fn sum_of_squares(
    program: &mut Vec<Op>,
    x: NodeId,
    full: &str,
    reduce_out: &str,
) -> Result<NodeId, TensorError> {
    let squared = elementwise_like(program, x, ScalarOp::Multiply, &[(x, full), (x, full)])?;
    let widened = elementwise(
        program,
        DType::FLOAT64,
        ScalarOp::Identity,
        &[(squared, full)],
    )?;
    reduce(
        program,
        DType::FLOAT64,
        ScalarOp::Add,
        ReduceInit::Zero,
        widened,
        full,
        reduce_out,
    )
}

/// `mean(x*x)` per row with ggml's CPU arithmetic: the f32 squares are summed
/// in f64 (`ggml_float`), divided by the f64 `count` ([`count_constant`]), and
/// only the mean narrows back to f32 (`ggml-cpu/ops.cpp:3957-3963`). `full`
/// walks every element (`"sd->sd"`), `reduce_out` folds the normalized axis
/// away (`"s->sd"`), `row` reads one value per row (`"s->s"`) and `count_map`
/// broadcasts the count (`"->s"`). A backend
/// whose incumbent sums in f32 narrows this island with its own numeric policy.
pub fn mean_of_squares(
    program: &mut Vec<Op>,
    x: NodeId,
    count: NodeId,
    full: &str,
    reduce_out: &str,
    row: &str,
    count_map: &str,
) -> Result<NodeId, TensorError> {
    let count_dtype = program
        .get(count.0 as usize)
        .map_or(DType::FLOAT32, Op::dtype);
    if count_dtype != DType::FLOAT64 {
        return Err(TensorError::NormCountNotFloat64 {
            node: count,
            dtype: count_dtype,
        });
    }
    let sum_squares = sum_of_squares(program, x, full, reduce_out)?;
    let mean = elementwise(
        program,
        DType::FLOAT64,
        ScalarOp::Divide,
        &[(sum_squares, row), (count, count_map)],
    )?;
    elementwise(program, DType::FLOAT32, ScalarOp::Identity, &[(mean, row)])
}

/// `table[ids[s], d]`, the exact pattern `shape.rs`'s
/// `embedding_lookup_program` unit test documents: `ids` selects `table`'s
/// vocab axis, `d` passes through as a plain projection. Every forward
/// program opens with this gather -- see [`recurrent_interval_forward_program`] for the
/// worked example.
#[must_use]
pub fn embedding_lookup(program: &mut Vec<Op>, table: NodeId, ids: NodeId) -> NodeId {
    embedding_lookup_as(program, table, ids, DType::FLOAT32)
}

/// [`embedding_lookup`] whose gathered rows are produced at `activation`: the
/// table stays whatever format it is bound as, the gather's output is the
/// activation format the rest of the layer stack consumes.
pub fn embedding_lookup_as(
    program: &mut Vec<Op>,
    table: NodeId,
    ids: NodeId,
    activation: DType,
) -> NodeId {
    let gathered_map = IndexMap::Computed {
        indices: ids,
        index_map: map::projection(2, &[0]),
        base: IndexPattern {
            iter_rank: 2,
            axes: alloc::vec![
                AxisIndex::default(),
                AxisIndex {
                    terms: core::iter::once(AxisTerm::projection(1)).collect(),
                    offset: 0,
                    len: None,
                },
            ],
        },
        gathered_dim: 0,
    };
    op::append(
        program,
        Op::Elementwise {
            dtype: activation,
            body: ScalarOp::Identity,
            operands: alloc::vec![(table, gathered_map)],
            name: None,
        },
    )
}

/// Gathers a plan-fixed permutation along the middle axis of a rank-three
/// tensor. `indices` is a caller-owned index vector whose length is the
/// output extent; keeping it as an input allows converted checkpoint layouts
/// to express a permutation without inventing affine extent equations.
pub fn gather_computed(
    program: &mut Vec<Op>,
    source: NodeId,
    indices: NodeId,
    index_map: IndexPattern,
    base: IndexPattern,
    gathered_dim: u16,
    dtype: DType,
) -> NodeId {
    let gathered_map = IndexMap::Computed {
        indices,
        index_map,
        base,
        gathered_dim,
    };
    op::append(
        program,
        Op::Elementwise {
            dtype,
            body: ScalarOp::Identity,
            operands: alloc::vec![(source, gathered_map)],
            name: None,
        },
    )
}

pub fn gather_axis_permutation(
    program: &mut Vec<Op>,
    source: NodeId,
    indices: NodeId,
    dtype: DType,
    head_dim: u32,
) -> NodeId {
    gather_computed(
        program,
        source,
        indices,
        map::projection(3, &[1]),
        IndexPattern {
            iter_rank: 3,
            axes: alloc::vec![
                AxisIndex {
                    terms: core::iter::once(AxisTerm::projection(0)).collect(),
                    offset: 0,
                    len: None,
                },
                AxisIndex::default(),
                AxisIndex {
                    terms: core::iter::once(AxisTerm::projection(2)).collect(),
                    offset: 0,
                    len: Some(Extent::Static(head_dim)),
                },
            ],
        },
        1,
        dtype,
    )
}

/// Gathers a fixed head permutation from `[s, kv_head, dim]` into
/// `[s, head, dim]`, retaining the Qwen convenience spelling while delegating
/// to the dtype-preserving permutation primitive.
pub fn gather_head_permutation(
    program: &mut Vec<Op>,
    source: NodeId,
    indices: NodeId,
    head_dim: u32,
) -> NodeId {
    gather_axis_permutation(program, source, indices, DType::FLOAT32, head_dim)
}

/// `specs/mistral_layer.toml`'s `attn_norm`/`ffn_norm` node run, node for
/// node: `x` normalized by its own root-mean-square, then scaled by `gamma`
/// (`[embedding]`, broadcast `d->sd`), the checkpoint's learned
/// `*_norm.weight` — RMSNorm without it is a different, un-trained function.
pub fn rmsnorm(
    program: &mut Vec<Op>,
    x: NodeId,
    gamma: NodeId,
    count: NodeId,
    eps: NodeId,
) -> Result<NodeId, TensorError> {
    let mean_square = mean_of_squares(program, x, count, "sd->sd", "s->sd", "s->s", "->s")?;
    let mean_square_eps = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(mean_square, "s->s"), (eps, "->s")],
    )?;
    let rms = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::SquareRoot,
        &[(mean_square_eps, "s->s")],
    )?;
    let inv_rms = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Reciprocal,
        &[(rms, "s->s")],
    )?;
    let normed = elementwise_like(
        program,
        x,
        ScalarOp::Multiply,
        &[(x, "sd->sd"), (inv_rms, "s->sd")],
    )?;
    elementwise_like(
        program,
        normed,
        ScalarOp::Multiply,
        &[(normed, "sd->sd"), (gamma, "d->sd")],
    )
}

/// The greedy token pick over `logits` (`[s, vocab]`, `s` rows) as ordinary
/// ops, so a decode step can end on the device and read back one index per
/// row instead of the whole row. Returns `(token, finite)`: `token` is the
/// lowest index holding the row maximum, and `finite` counts the entries
/// that are neither NaN nor infinite -- `vocab` when the row is clean. A caller
/// that gets any other count owns the row through a host path instead,
/// because a NaN has no defined argmax.
///
/// Composes [`reduce`] (`Maximum`, then `Minimum`), [`elementwise`]
/// (`Equal`, `Select`, `Greater`, `Multiply`) and one [`Op::Iota`]; nothing here is new
/// algebra. Every step is an exact comparison or a min/max, so the result is
/// independent of reduction order: `max` finds the peak value, `Equal` marks
/// every entry holding it (`-0.0` and `0.0` compare equal, as the host scan
/// does), and the minimum over `index-or-vocab` is the first such index --
/// the same tie rule as `proxima_tokenizer::greedy_pick`. Indices ride in
/// `f32`, exact below 2^24.
///
/// # Errors
///
/// [`TensorError`] when a notation or extent fails to build, which only a
/// malformed `logits` node can cause.
pub fn greedy_argmax(
    program: &mut Vec<Op>,
    logits: NodeId,
    vocab: u32,
) -> Result<(NodeId, NodeId), TensorError> {
    let width = blocked_width(vocab);
    let blocks = vocab / width;
    let unit = op::append(
        program,
        Op::Constant {
            dtype: DType::FLOAT32,
            shape: alloc::vec![Extent::Static(blocks), Extent::Static(width)],
            value: 1.0,
        },
    );
    let grid = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[
            (logits, &alloc::format!("s,{width}*g+w->sgw")),
            (unit, "gw->sgw"),
        ],
    )?;
    let peak = reduce_blocked(
        program,
        ScalarOp::Maximum,
        ReduceInit::NegativeInfinity,
        grid,
    )?;
    let at_peak = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Equal,
        &[(grid, "sgw->sgw"), (peak, "s->sgw")],
    )?;
    let index = block_index(program, blocks, width)?;
    let past_the_end = scalar_constant(program, vocab as f32);
    let index_or_end = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Select,
        &[
            (at_peak, "sgw->sgw"),
            (index, "gw->sgw"),
            (past_the_end, "->sgw"),
        ],
    )?;
    let token = reduce_blocked(
        program,
        ScalarOp::Minimum,
        ReduceInit::PositiveInfinity,
        index_or_end,
    )?;
    let floor = scalar_constant(program, f32::MIN);
    let ceiling = scalar_constant(program, f32::MAX);
    let above_floor = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Greater,
        &[(grid, "sgw->sgw"), (floor, "->sgw")],
    )?;
    let below_ceiling = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Greater,
        &[(ceiling, "->sgw"), (grid, "sgw->sgw")],
    )?;
    let in_range = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(above_floor, "sgw->sgw"), (below_ceiling, "sgw->sgw")],
    )?;
    let finite = reduce_blocked(program, ScalarOp::Add, ReduceInit::Zero, in_range)?;
    Ok((token, finite))
}

/// The widest divisor of `vocab` up to 512: the row is read as `vocab /
/// width` blocks of `width`, so each block reduces on its own threadgroup
/// instead of the whole row folding in one. A vocabulary with no divisor of
/// 16 or more reads as a single block.
fn blocked_width(vocab: u32) -> u32 {
    (16..=512)
        .rev()
        .find(|width| vocab.is_multiple_of(*width))
        .unwrap_or(vocab)
}

/// Folds `[s, blocks, width]` to `[s]` in two passes, the per-block partials
/// first: [`greedy_argmax`]'s every reduction, so the cost of one is two
/// dispatches wide enough to fill the device, not one narrow one.
fn reduce_blocked(
    program: &mut Vec<Op>,
    body: ScalarOp,
    init: ReduceInit,
    grid: NodeId,
) -> Result<NodeId, TensorError> {
    let partial = reduce(
        program,
        DType::FLOAT32,
        body,
        init,
        grid,
        "sgw->sgw",
        "sg->sgw",
    )?;
    reduce(
        program,
        DType::FLOAT32,
        body,
        init,
        partial,
        "sg->sg",
        "s->sg",
    )
}

/// `block * width + lane` for every `[block, lane]` cell, as an `f32` index
/// tensor -- the vocabulary position each cell of the blocked row holds.
fn block_index(program: &mut Vec<Op>, blocks: u32, width: u32) -> Result<NodeId, TensorError> {
    let block = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(blocks),
        },
    );
    let lane = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(width),
        },
    );
    let stride = scalar_constant(program, width as f32);
    let block_start = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(block, "g->g"), (stride, "->g")],
    )?;
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(block_start, "g->gw"), (lane, "w->gw")],
    )
}

/// [`rmsnorm`]'s per-head counterpart -- `Lfm2MoeAttention.q_layernorm`/
/// `.k_layernorm`'s own shape (`transformers/models/lfm2_moe/modeling_lfm2_moe.py:317-318,331-332`):
/// normalizes over the head-dim axis only, broadcasting per token AND per
/// head, applied to Q/K right after the head reshape and BEFORE RoPE
/// (`apply_rotary_pos_emb` runs on the ALREADY-normalized `query_states`/
/// `key_states`, `modeling_lfm2_moe.py:331-336`) -- normalizing after RoPE
/// would rotate un-normalized vectors, silently degrading with position the
/// same way the SmolLM2 RoPE-ordering bug did. `head` distinguishes Q's
/// query-head axis (`h`, [`append_attention_mixer`]'s own letter) from K's
/// kv-head axis (`u`) so this one function serves both call sites without
/// two copies of the same six ops. `head` is a format-interpolated string
/// rather than a single letter so the same six ops also serve a head space
/// that is genuinely two axes -- [`append_delta_net_mixer`]'s own `u,g`
/// (kv-head, group) split, which [`repeat_kv_heads`]'s own doc proves this
/// algebra cannot merge into one physical axis -- since every interpolation
/// site here (`s{head}d`, `s{head}`) treats `head` as an opaque run of
/// letters, not a single character.
pub fn rmsnorm_per_head(
    program: &mut Vec<Op>,
    x: NodeId,
    gamma: NodeId,
    head_dim_count: NodeId,
    eps: NodeId,
    head: &str,
) -> Result<NodeId, TensorError> {
    let full = alloc::format!("s{head}d->s{head}d");
    let identity = alloc::format!("s{head}->s{head}");
    let broadcast_over_d = alloc::format!("s{head}->s{head}d");
    let count_map = alloc::format!("->s{head}");
    let eps_map = alloc::format!("s->s{head}");
    let gamma_map = alloc::format!("d->s{head}d");

    let mean_square = mean_of_squares(
        program,
        x,
        head_dim_count,
        &full,
        &broadcast_over_d,
        &identity,
        &count_map,
    )?;
    let mean_square_eps = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(mean_square, identity.as_str()), (eps, eps_map.as_str())],
    )?;
    let rms = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::SquareRoot,
        &[(mean_square_eps, identity.as_str())],
    )?;
    let inv_rms = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Reciprocal,
        &[(rms, identity.as_str())],
    )?;
    let normed = elementwise_like(
        program,
        x,
        ScalarOp::Multiply,
        &[(x, full.as_str()), (inv_rms, broadcast_over_d.as_str())],
    )?;
    elementwise_like(
        program,
        normed,
        ScalarOp::Multiply,
        &[(normed, full.as_str()), (gamma, gamma_map.as_str())],
    )
}

/// [`rmsnorm_per_head`] without the final learned-scale multiply -- Gemma 4's
/// `v_norm` (`Gemma4TextAttention.forward`, `modeling_gemma4.py:1256-1265`):
/// `Gemma4RMSNorm(head_dim, eps, with_scale=False)` has no `gamma` tensor at
/// all (`with_scale=False` skips registering the learned weight), so there is
/// no `attn_v_norm.weight` on disk to bind -- synthesizing an all-ones gamma
/// leaf to reuse [`rmsnorm_per_head`] would invent a tensor the checkpoint
/// never had. Same six-op shape, same per-token-per-head normalization over
/// the head-dim axis, just without the last op.
pub fn rmsnorm_per_head_no_scale(
    program: &mut Vec<Op>,
    x: NodeId,
    head_dim_count: NodeId,
    eps: NodeId,
    head: &str,
) -> Result<NodeId, TensorError> {
    let full = alloc::format!("s{head}d->s{head}d");
    let identity = alloc::format!("s{head}->s{head}");
    let broadcast_over_d = alloc::format!("s{head}->s{head}d");
    let count_map = alloc::format!("->s{head}");
    let eps_map = alloc::format!("s->s{head}");

    let mean_square = mean_of_squares(
        program,
        x,
        head_dim_count,
        &full,
        &broadcast_over_d,
        &identity,
        &count_map,
    )?;
    let mean_square_eps = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(mean_square, identity.as_str()), (eps, eps_map.as_str())],
    )?;
    let rms = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::SquareRoot,
        &[(mean_square_eps, identity.as_str())],
    )?;
    let inv_rms = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Reciprocal,
        &[(rms, identity.as_str())],
    )?;
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(x, full.as_str()), (inv_rms, broadcast_over_d.as_str())],
    )
}

/// The causal mask's data-independent half: `is_future` (a `(query, key)`
/// comparison between two [`Op::Iota`]s) and `neg_infinity`, built once and
/// shared by every layer — position-only, no learned state, exactly like
/// `cos`/`sin`.
///
/// `is_future` is what `Iota` is *for*: its value at `(s, t)` genuinely
/// depends on position, so nothing but an index tensor can produce it.
/// `neg_infinity` is the opposite and used to be spelled the same way —
/// `Subtract(iota, iota)` for `0.0`, `Negate` for `-0.0`, `Reciprocal` for
/// `-inf`, three nodes and a materialized `[?0]` tensor per call to say a
/// number that never varies. It is now one rank-0 [`Op::Constant`], which
/// is also why it broadcasts as `"->stug"` rather than `"s->stug"`.
pub fn causal_mask(program: &mut Vec<Op>) -> Result<(NodeId, NodeId), TensorError> {
    let (query_index, key_index) = causal_index_pair(program);
    let is_future = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Greater,
        &[(key_index, "t->st"), (query_index, "s->st")],
    )?;
    let neg_infinity = scalar_constant(program, f32::NEG_INFINITY);
    Ok((is_future, neg_infinity))
}

/// The two block-local position [`Op::Iota`]s [`causal_mask`] and
/// [`causal_mask_windowed`] both build: `query_index` and `key_index` over
/// the same axis (symbol 0), since a block's key range is exactly its own
/// query range. Factored out so the windowed variant doesn't re-litigate
/// `causal_mask`'s own iota shapes.
fn causal_index_pair(program: &mut Vec<Op>) -> (NodeId, NodeId) {
    let query_index = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Symbolic(0),
        },
    );
    let key_index = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Symbolic(0),
        },
    );
    (query_index, key_index)
}

/// [`causal_mask`]'s sliding-window counterpart — Gemma 3's local-attention
/// layers (25 of its 30) restrict each query to the most recent `window`
/// keys instead of the whole causal prefix. A cell is masked iff
/// `key_index > query_index` (exactly [`causal_mask`]'s own `is_future`) OR
/// `query_index - key_index >= window` (too far in the past). The two
/// `{0.0, 1.0}`-valued booleans are combined with `ScalarOp::Maximum`, which
/// is OR over that domain — no new `ScalarOp` variant needed, the same
/// closed set [`causal_mask`] already uses.
///
/// `window` of `None` or `Some(0)` delegates straight to [`causal_mask`]
/// rather than building an always-false `too_old` and OR-ing it in, so the
/// unwindowed path is byte-for-byte [`causal_mask`]'s own program, not an
/// algebraically-equivalent one.
pub fn causal_mask_windowed(
    program: &mut Vec<Op>,
    window: Option<u32>,
) -> Result<(NodeId, NodeId), TensorError> {
    let Some(window) = window.filter(|&window| window > 0) else {
        return causal_mask(program);
    };
    let (query_index, key_index) = causal_index_pair(program);
    let is_future = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Greater,
        &[(key_index, "t->st"), (query_index, "s->st")],
    )?;
    let distance = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Subtract,
        &[(query_index, "s->st"), (key_index, "t->st")],
    )?;
    let window_ceiling = scalar_constant(program, window as f32 - 1.0);
    let too_old = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Greater,
        &[(distance, "st->st"), (window_ceiling, "->st")],
    )?;
    let is_masked = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Maximum,
        &[(is_future, "st->st"), (too_old, "st->st")],
    )?;
    let neg_infinity = scalar_constant(program, f32::NEG_INFINITY);
    Ok((is_masked, neg_infinity))
}

/// The absolute position of the last new row, derived in-graph: a rank-0
/// max-reduce over the new range's own key [`Op::Iota`] (symbol 0), which is
/// `N - 1` for whatever `N` the bound extent carries. Chosen over a host
/// [`Op::Input`] (the `cached_len` precedent in [`causal_mask_merged`]) because
/// it needs no per-call feed and the binder recovers `N` from the bound key
/// extent either way; the reduce is one structural node the binder can match
/// by shape (`Maximum` reduce, `NegativeInfinity` init, operand an `Iota`).
pub(super) fn last_new_row_index(
    program: &mut Vec<Op>,
    key_index: NodeId,
) -> Result<NodeId, TensorError> {
    reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Maximum,
        ReduceInit::NegativeInfinity,
        key_index,
        "t->t",
        "->t",
    )
}

/// The single end-aligned query's absolute row: a one-element query
/// [`Op::Iota`] (always 0) added to [`last_new_row_index`], so the query axis
/// has extent `Static(1)` yet reads as row `N - 1`. Returns
/// `(query_absolute, key_index)`.
pub(super) fn end_aligned_query_absolute(
    program: &mut Vec<Op>,
) -> Result<(NodeId, NodeId), TensorError> {
    let query_index = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(1),
        },
    );
    let key_index = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Symbolic(0),
        },
    );
    let last_row = last_new_row_index(program, key_index)?;
    let query_absolute = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(query_index, "s->s"), (last_row, "->s")],
    )?;
    Ok((query_absolute, key_index))
}

/// [`causal_mask_windowed`] for one query that stands for the LAST new row
/// `N - 1`: a prefill layer after the last cache-writing layer keeps only the
/// output row (PROXNUM-262), yet still attends over the donor's `N` new keys.
/// The query axis is `Static(1)`; the key axis stays `Symbolic(0)`. Masked iff
/// `key > N - 1` (never) or `(N - 1) - key > window - 1`. Built from the same
/// `Greater`/`Subtract`/`Maximum` set as [`causal_mask_windowed`], so the
/// binder's `CachedAttention` fusion reads it with the bounds shifted by `N - 1`.
/// `window` of `None` or `Some(0)` leaves only the `is_future` comparison.
pub fn causal_mask_end_aligned(
    program: &mut Vec<Op>,
    window: Option<u32>,
) -> Result<(NodeId, NodeId), TensorError> {
    let (query_absolute, key_index) = end_aligned_query_absolute(program)?;
    let is_future = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Greater,
        &[(key_index, "t->st"), (query_absolute, "s->st")],
    )?;
    let neg_infinity = scalar_constant(program, f32::NEG_INFINITY);
    let Some(window) = window.filter(|&window| window > 0) else {
        return Ok((is_future, neg_infinity));
    };
    let distance = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Subtract,
        &[(query_absolute, "s->st"), (key_index, "t->st")],
    )?;
    let window_ceiling = scalar_constant(program, window as f32 - 1.0);
    let too_old = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Greater,
        &[(distance, "st->st"), (window_ceiling, "->st")],
    )?;
    let is_masked = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Maximum,
        &[(is_future, "st->st"), (too_old, "st->st")],
    )?;
    Ok((is_masked, neg_infinity))
}

/// `causal_mask_cached_windowed`'s counterpart for the end-aligned query of
/// [`causal_mask_end_aligned`]: the cache range's padding mask is unchanged
/// (`key >= cached_len`, query-independent), and the window distance is read
/// from the query's absolute row `cached_len + N - 1`. With no window it is
/// the bare padding predicate the binder already recognizes.
pub fn causal_mask_cached_end_aligned(
    program: &mut Vec<Op>,
    cached_len: NodeId,
    key_extent: Extent,
    window: Option<u32>,
) -> Result<(NodeId, NodeId), TensorError> {
    let query_index = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Static(1),
        },
    );
    let key_index = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: key_extent,
        },
    );
    let query_absolute = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(query_index, "s->s"), (cached_len, "->s")],
    )?;
    let cached_len_row = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Subtract,
        &[(query_absolute, "s->s"), (query_index, "s->s")],
    )?;
    let one = scalar_constant(program, 1.0);
    let ceiling_row = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Subtract,
        &[(cached_len_row, "s->s"), (one, "->s")],
    )?;
    let is_padding = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Greater,
        &[(key_index, "t->st"), (ceiling_row, "s->st")],
    )?;
    let neg_infinity = scalar_constant(program, f32::NEG_INFINITY);
    let Some(window) = window.filter(|&window| window > 0) else {
        return Ok((is_padding, neg_infinity));
    };
    let new_key_index = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Symbolic(0),
        },
    );
    let last_row = last_new_row_index(program, new_key_index)?;
    let end_absolute = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(query_absolute, "s->s"), (last_row, "->s")],
    )?;
    let distance = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Subtract,
        &[(end_absolute, "s->st"), (key_index, "t->st")],
    )?;
    let window_ceiling = scalar_constant(program, window as f32 - 1.0);
    let too_old = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Greater,
        &[(distance, "st->st"), (window_ceiling, "->st")],
    )?;
    let is_invalid = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Maximum,
        &[(is_padding, "st->st"), (too_old, "st->st")],
    )?;
    Ok((is_invalid, neg_infinity))
}

/// [`causal_mask`]'s single-range-attention counterpart:
/// [`append_gqa_single_range_cached_layer`]'s key axis (`t`) is no
/// longer this call's own new positions (symbol 0) but the *whole* merged
/// context (symbol 1) -- everything a growing KV cache holds once this
/// call's own freshly rotated keys are folded into it. A query at local
/// position `s` sits at absolute position `cached_len + s`, so causality is
/// `key_index > cached_len + s` rather than the block-local `key_index >
/// query_index` [`causal_mask`] builds. `cached_len` is a rank-0
/// [`Op::Input`], the same precedent `eps`/`rope_cos`/`rope_sin` set: a
/// value the host supplies per call, not a build-time constant, because it
/// grows every decode step without the graph being rebuilt.
pub fn causal_mask_merged(
    program: &mut Vec<Op>,
    cached_len: NodeId,
) -> Result<NodeId, TensorError> {
    let query_index = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Symbolic(0),
        },
    );
    let key_index = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Symbolic(1),
        },
    );
    let query_absolute = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(query_index, "s->s"), (cached_len, "->s")],
    )?;
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Greater,
        &[(key_index, "t->st"), (query_absolute, "s->st")],
    )
}

/// [`causal_mask_merged`]'s sliding-window counterpart -- Gemma 4's SWA
/// layers restrict each query to the most recent `window` keys of the
/// MERGED cache (symbol 1), not the whole merged prefix
/// [`causal_mask_merged`] allows. Composes that function's own
/// `is_future` (`key_index > query_absolute`) with
/// [`causal_mask_windowed`]'s own `too_old` pattern
/// (`distance >= window`), OR-ed by the same `ScalarOp::Maximum`
/// [`causal_mask_windowed`] already uses -- no new `ScalarOp` variant, no
/// new comparison shape, just [`causal_mask_merged`]'s own
/// `query_absolute` (`query_index + cached_len`) standing in for
/// [`causal_mask_windowed`]'s block-local `query_index` on both sides of
/// the distance check, since the merged key axis (`t`) already indexes
/// absolute positions the way [`causal_mask_merged`]'s own `key_index`
/// does.
///
/// `window` of `None`/`Some(0)` delegates straight to
/// [`causal_mask_merged`], so the unwindowed merged case (every
/// full-attention layer) reproduces that function's own program
/// byte-for-byte -- the same precedent [`causal_mask_windowed`] itself
/// set against [`causal_mask`].
pub fn causal_mask_merged_windowed(
    program: &mut Vec<Op>,
    cached_len: NodeId,
    window: Option<u32>,
) -> Result<NodeId, TensorError> {
    let Some(window) = window.filter(|&window| window > 0) else {
        return causal_mask_merged(program, cached_len);
    };
    let query_index = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Symbolic(0),
        },
    );
    let key_index = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent: Extent::Symbolic(1),
        },
    );
    let query_absolute = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(query_index, "s->s"), (cached_len, "->s")],
    )?;
    let is_future = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Greater,
        &[(key_index, "t->st"), (query_absolute, "s->st")],
    )?;
    let distance = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Subtract,
        &[(query_absolute, "s->st"), (key_index, "t->st")],
    )?;
    let window_ceiling = scalar_constant(program, window as f32 - 1.0);
    let too_old = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Greater,
        &[(distance, "st->st"), (window_ceiling, "->st")],
    )?;
    elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Maximum,
        &[(is_future, "st->st"), (too_old, "st->st")],
    )
}

/// Marks the `keep_count` highest `scores` rows with 1.0 and every other row with 0.0, in the
/// five-op algebra: a row's rank is the number of rows scoring higher plus the number of
/// lower-indexed rows scoring equal, and a row is kept when `keep_count > rank`. Equal scores
/// therefore keep the lower index and exactly `keep_count` rows are kept. `keep_rows`, when
/// given, is a rank-1 node holding 1.0 on rows kept regardless of rank. `scores` is rank-1
/// over `Extent::Symbolic(0)`; `keep_count` is a rank-0 input the caller fills with how many
/// rows to keep. Scores must be finite.
///
/// The nodes are appended in a fixed order (the bind-time fusion recognises the expression by
/// rebuilding it with this function and comparing), and the cost is O(rows squared), which is
/// why `omega` lowers it to a selection kernel at `selection.top_fraction_min_rows`.
pub fn top_fraction_mask(
    program: &mut Vec<Op>,
    scores: NodeId,
    keep_count: NodeId,
    keep_rows: Option<NodeId>,
) -> Result<NodeId, TensorError> {
    top_fraction_mask_at(program, scores, keep_count, keep_rows, Extent::Symbolic(0))
}

// The score axis need not be the query axis, e.g. pooled cache selection.
pub(super) fn top_fraction_mask_at(
    program: &mut Vec<Op>,
    scores: NodeId,
    keep_count: NodeId,
    keep_rows: Option<NodeId>,
    extent: Extent,
) -> Result<NodeId, TensorError> {
    let iota = op::append(
        program,
        Op::Iota {
            dtype: DType::FLOAT32,
            extent,
        },
    );
    let greater = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Greater,
        &[(scores, "j->ij"), (scores, "i->ij")],
    )?;
    let equal = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Equal,
        &[(scores, "j->ij"), (scores, "i->ij")],
    )?;
    let lower = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Greater,
        &[(iota, "i->ij"), (iota, "j->ij")],
    )?;
    let tie = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Multiply,
        &[(equal, "ij->ij"), (lower, "ij->ij")],
    )?;
    let hit = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        &[(greater, "ij->ij"), (tie, "ij->ij")],
    )?;
    let rank = reduce(
        program,
        DType::FLOAT32,
        ScalarOp::Add,
        ReduceInit::Zero,
        hit,
        "ij->ij",
        "i->ij",
    )?;
    let selected = elementwise(
        program,
        DType::FLOAT32,
        ScalarOp::Greater,
        &[(keep_count, "->i"), (rank, "i->i")],
    )?;
    match keep_rows {
        Some(keep) => elementwise(
            program,
            DType::FLOAT32,
            ScalarOp::Maximum,
            &[(selected, "i->i"), (keep, "i->i")],
        ),
        None => Ok(selected),
    }
}

/// Every `Reduce Add` in `program` that sums an f32 square `x*x` (one
/// `Multiply` reading the same node through the same map twice) in f32 -- a
/// sum-of-squares norm that did not go through [`mean_of_squares`] and so
/// accumulates in single precision where ggml's CPU norms use `ggml_float`.
#[must_use]
pub fn f32_sums_of_squares(program: &[Op]) -> Vec<NodeId> {
    program
        .iter()
        .enumerate()
        .filter_map(|(position, expr)| {
            let Op::Reduce(fold) = expr else {
                return None;
            };
            let squares_in_f32 = fold.dtype == DType::FLOAT32
                && fold.body == ScalarOp::Add
                && matches!(
                    program.get(fold.operand.0 as usize),
                    Some(Op::Elementwise { body: ScalarOp::Multiply, operands, .. })
                        if operands.len() == 2 && operands[0] == operands[1]
                );
            squares_in_f32.then_some(NodeId(position as u32))
        })
        .collect()
}
