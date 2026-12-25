//! PROXNUM-297 slice B: which weight tables stay on the host for a backend
//! with its own memory.
//!
//! Composes [`proxima_tensor::partition::row_gathers`] (the tables only a row
//! gather reads) and [`proxima_tensor::partition::hoist_row_gather`] (the
//! in-place rewrite), and reads the weights through
//! [`crate::bind::BoundWeights`], the same view
//! `LoadedModel::resident_names` walks. This module only decides; the decode
//! loop runs each [`Hoisted::producer`] on a CPU runtime per step.

use alloc::collections::BTreeMap;
use alloc::collections::btree_map::Entry;
use alloc::vec::Vec;

use proxima_tensor::cpu::QuantizedBlock;
use proxima_tensor::partition::{Hoisted, RowGather, hoist_row_gather, row_gathers};
use proxima_tensor::{DeviceMemory, Executes, Extent, Op};

use crate::bind::BoundWeights;
use crate::error::InteropError;

/// Where a bound weight's bytes live: `(address, byte length)`. Two leaves
/// with one identity are one tensor under two names (a tied head).
type SourceIdentity = (usize, usize);

fn block_source(block: &QuantizedBlock<'_>) -> SourceIdentity {
    match block {
        QuantizedBlock::Float32(data) => (data.as_ptr() as usize, core::mem::size_of_val(*data)),
        QuantizedBlock::Int32(data) => (data.as_ptr() as usize, core::mem::size_of_val(*data)),
        QuantizedBlock::Packed { bytes, .. } | QuantizedBlock::PackedStrided { bytes, .. } => {
            (bytes.as_ptr() as usize, bytes.len())
        }
    }
}

fn weight_source(weights: &BoundWeights<'_>, name: &str) -> Option<SourceIdentity> {
    if let Some((_, data)) = weights.owned.iter().find(|(owned, _)| owned == name) {
        return Some((data.as_ptr() as usize, core::mem::size_of_val(data.as_slice())));
    }
    if let Some((_, block)) = weights.packed.iter().find(|(packed, _)| packed == name) {
        return Some(block_source(block));
    }
    weights
        .packed_owned
        .iter()
        .find(|(packed, _, _)| packed == name)
        .map(|(_, bytes, _)| (bytes.as_ptr() as usize, bytes.len()))
}

/// Exclude a host-only suffix, keeping any page shared with device weights.
#[cfg(any(feature = "gpu", test))]
pub(crate) fn device_prefix(
    mapping: &[u8],
    weights: &BoundWeights<'_>,
    hoisted: &[Hoisted],
    alignment: usize,
) -> usize {
    let sources = hoisted.iter().filter_map(|rows| weight_source(weights, table_name(rows)));
    prefix_before_sources(mapping, sources, alignment)
}

#[cfg(any(feature = "gpu", test))]
fn prefix_before_sources(
    mapping: &[u8],
    sources: impl Iterator<Item = SourceIdentity>,
    alignment: usize,
) -> usize {
    let base = mapping.as_ptr() as usize;
    sources.filter_map(|(address, length)| {
        let start = address.checked_sub(base)?;
        let end = start.checked_add(length)?;
        let page = alignment.max(1);
        if end > mapping.len() || (end != mapping.len() && end.checked_next_multiple_of(page)? != mapping.len()) {
            return None;
        }
        let prefix = start.checked_next_multiple_of(page)?;
        (prefix > 0 && prefix < end).then_some(prefix)
    }).min().unwrap_or(mapping.len())
}

/// Warm only the pages needed by the device. With no request yet, use
/// the largest possible step so a cost-dependent hoist cannot trim a table
/// that a longer request might need. Decode still resolves its actual span.
#[cfg(any(all(feature = "metal-output-placement", target_os = "macos"), test))]
pub(crate) fn warm_prefix(
    mapping: &[u8],
    program: &[Op],
    executes: &Executes,
    weights: &BoundWeights<'_>,
    deferred: Option<&str>,
    alignment: usize,
) -> usize {
    let gathers = host_gathers(program, executes, weights, u64::MAX, deferred);
    let sources = gathers.iter().filter_map(|gather| {
        let name = program.get(gather.table.0 as usize)?.name()?;
        weight_source(weights, name)
    });
    prefix_before_sources(mapping, sources, alignment)
}

/// Bytes of one f32 row of a `[vocab, row...]` table; `None` when a row
/// extent is symbolic (the rule needs a static row to compare against).
fn row_host_bytes(shape: &[Extent]) -> Option<usize> {
    shape.iter().skip(1).try_fold(core::mem::size_of::<f32>(), |bytes, extent| match extent {
        Extent::Static(count) => bytes.checked_mul(*count as usize),
        Extent::Symbolic(_) => None,
    })
}

/// A program rewritten by [`host_rows`]: the device program, its recomputed
/// `program_hash`, and the host producers of the hoisted rows.
pub(crate) type HostRewrite = (Vec<Op>, u64, Vec<Hoisted>);

/// The rewrite of the program whose content hash is `key`, computed by
/// `rewrite` on first sight. The key is a content hash, never an address: two
/// programs with equal content share one rewrite, and a reused address cannot
/// return another program's.
///
/// # Errors
/// Whatever `rewrite` returns.
pub(crate) fn rewrite_cached(
    cache: &mut BTreeMap<u64, Option<HostRewrite>>,
    key: u64,
    rewrite: impl FnOnce() -> Result<Option<HostRewrite>, InteropError>,
) -> Result<Option<&HostRewrite>, InteropError> {
    let entry = match cache.entry(key) {
        Entry::Occupied(occupied) => occupied.into_mut(),
        Entry::Vacant(vacant) => vacant.insert(rewrite()?),
    };
    Ok(entry.as_ref())
}

/// What [`host_rows`] decided: the program the device runs and the producers
/// of the rows it no longer holds.
pub(crate) struct HostRows {
    pub(crate) device_program: Vec<Op>,
    pub(crate) hoisted: Vec<Hoisted>,
}

/// The table name a [`Hoisted`] replaced (its `leaf` is `"{table}@rows"`).
pub(crate) fn table_name(hoisted: &Hoisted) -> &str {
    hoisted.leaf.strip_suffix("@rows").unwrap_or(&hoisted.leaf)
}

/// A bound weight's block, by name: what the host producer reads the table from.
pub(crate) fn weight_block<'weights>(
    weights: &'weights BoundWeights<'_>,
    name: &str,
) -> Result<Option<QuantizedBlock<'weights>>, InteropError> {
    if let Some((_, data)) = weights.owned.iter().find(|(owned, _)| owned == name) {
        return Ok(Some(QuantizedBlock::Float32(data.as_slice())));
    }
    if let Some((_, block)) = weights.packed.iter().find(|(packed, _)| packed == name) {
        return Ok(Some(*block));
    }
    let Some((_, bytes, kind)) = weights.packed_owned.iter().find(|(packed, _, _)| packed == name) else {
        return Ok(None);
    };
    crate::bind::as_block(*kind, bytes)
        .map(Some)
        .ok_or(InteropError::UnsupportedCodec { codec: crate::error::codec_name(*kind) })
}

/// The device program and the host producers for `program` on `executes`.
///
/// A unified target keeps all gathers except those beyond its exact index
/// range. A separate target also moves tables that save transfer bandwidth.
/// A table qualifies when only a row gather reads it
/// ([`row_gathers`]), no other leaf shares its bytes (a tied head keeps it
/// on the device), and either exact indexing requires it or a separate
/// device would transfer fewer bytes by receiving rows.
///
/// # Errors
/// [`InteropError::Tensor`] when a gather the scan found cannot be rewritten.
#[must_use = "the rewritten program is the one the device must run"]
pub(crate) fn host_rows(
    program: &[Op],
    executes: &Executes,
    weights: &BoundWeights<'_>,
    max_new_count: u64,
    deferred: Option<&str>,
) -> Result<Option<HostRows>, InteropError> {
    let gathers = host_gathers(program, executes, weights, max_new_count, deferred);
    if gathers.is_empty() {
        return Ok(None);
    }
    rewrite_gathers(program, &gathers)
}

fn host_gathers(
    program: &[Op],
    executes: &Executes,
    weights: &BoundWeights<'_>,
    max_new_count: u64,
    deferred: Option<&str>,
) -> Vec<RowGather> {
    let separate = executes.memory() == DeviceMemory::Separate;
    let wide = |shape: &[Extent]| matches!(shape.first(), Some(Extent::Static(rows))
        if executes.word_layout.is_some_and(|word| u128::from(*rows) > word.exact_integer_limit()));
    if deferred.is_none() && !separate && !program.iter().any(|op| matches!(op, Op::Input { shape, .. } if wide(shape))) {
        return Vec::new();
    }
    let mut gathers = row_gathers(program);
    // Keep every table ID visible to the alias check until the last
    // candidate. Swapping accepted gathers forward preserves their order
    // and reuses the discovery buffer without a second list of addresses.
    let mut selected = 0;
    for index in 0..gathers.len() {
        let gather = gathers[index];
        let Some(Op::Input { name: Some(name), shape, .. }) = program.get(gather.table.0 as usize) else {
            continue;
        };
        if deferred != Some(name.as_str()) {
            let (Some(source), Some(row_bytes)) = (weight_source(weights, name), row_host_bytes(shape)) else {
                continue;
            };
            let step_bytes = max_new_count.saturating_mul(row_bytes as u64);
            if !wide(shape) && (!separate || step_bytes >= source.1 as u64) {
                continue;
            }
            if program.iter().enumerate().any(|(position, op)| {
                matches!(op, Op::Input { name: Some(other), .. }
                    if gathers.iter().all(|row| row.table.0 as usize != position)
                        && weight_source(weights, other) == Some(source))
            }) {
                continue;
            }
        }
        gathers.swap(selected, index);
        selected += 1;
    }
    gathers.truncate(selected);
    gathers
}

fn rewrite_gathers(program: &[Op], gathers: &[RowGather]) -> Result<Option<HostRows>, InteropError> {
    let mut device_program = program.to_vec();
    let mut hoisted = Vec::with_capacity(gathers.len());
    for gather in gathers {
        hoisted.push(hoist_row_gather(&mut device_program, gather)?);
        // Preserve node IDs for cache roots. A host-only index must no longer
        // require a device input, but another gather may still share it.
        let id = gather.indices;
        let used = device_program.iter().any(|op| match op {
            Op::Elementwise { operands, .. } => operands.iter().any(|(source, map)| {
                *source == id || matches!(map, proxima_tensor::IndexMap::Computed { indices, .. } if *indices == id)
            }),
            Op::Reduce(reduce) => reduce.operand == id,
            _ => false,
        });
        if !used {
            device_program[id.0 as usize] = Op::Constant {
                dtype: device_program[gather.gather.0 as usize].dtype(),
                shape: Vec::new(),
                value: 0.0,
            };
        }
    }
    Ok((!hoisted.is_empty()).then_some(HostRows { device_program, hoisted }))
}

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use alloc::vec;

    use proxima_gguf::quant::q6_k::{BLOCK_BYTES, QK_K, quantize};
    use proxima_numeric::DType;
    use proxima_numeric::codec::Codec;
    use proxima_tensor::cpu::evaluate_quantized_named;
    use proxima_tensor::map::{self, IndexMap};
    use proxima_tensor::spec::{embedding_lookup, input_leaf};
    use proxima_tensor::{NodeId, ScalarOp, append};

    use super::*;

    const VOCAB: u32 = 64;
    const DIM: u32 = 256;
    const SEQ: u32 = 3;
    const PER_LAYER: &str = "per_layer_token_embd.weight";
    const TIED: &str = "token_embd.weight";
    const HEAD: &str = "output.weight";

    fn xorshift_floats(seed: u64, len: usize) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 11) as f64 / (1u64 << 53) as f64) as f32 - 0.5
            })
            .collect()
    }

    fn q6k_table(seed: u64) -> Vec<u8> {
        let floats = xorshift_floats(seed, (VOCAB * DIM) as usize);
        let mut bytes = vec![0u8; floats.len() / QK_K * BLOCK_BYTES];
        quantize(&floats, &mut bytes).expect("whole q6_k rows quantize");
        bytes
    }

    fn table_shape() -> Vec<Extent> {
        vec![Extent::Static(VOCAB), Extent::Static(DIM)]
    }

    fn negate(program: &mut Vec<Op>, operand: NodeId) -> NodeId {
        append(
            program,
            Op::Elementwise {
                dtype: DType::FLOAT32,
                body: ScalarOp::Negate,
                operands: vec![(operand, IndexMap::Affine(map::projection(2, &[0, 1])))],
                name: None,
            },
        )
    }

    /// ids -> gather(per-layer table) and ids -> gather(tied table), with the
    /// head leaf (the tied table's bytes) read whole: the gemma4 shape.
    fn gemma4_shaped_program() -> Vec<Op> {
        let mut program = Vec::new();
        let ids = input_leaf(&mut program, DType::INT32, vec![Extent::Static(SEQ)], "ids");
        let per_layer = input_leaf(&mut program, DType::UINT8, table_shape(), PER_LAYER);
        let tied = input_leaf(&mut program, DType::UINT8, table_shape(), TIED);
        let head = input_leaf(&mut program, DType::UINT8, table_shape(), HEAD);
        let per_layer_rows = embedding_lookup(&mut program, per_layer, ids);
        let tied_rows = embedding_lookup(&mut program, tied, ids);
        negate(&mut program, per_layer_rows);
        negate(&mut program, tied_rows);
        negate(&mut program, head);
        program
    }

    fn packed(bytes: &[u8]) -> QuantizedBlock<'_> {
        QuantizedBlock::Packed { codec: Codec::Q6K, bytes }
    }

    fn bound<'file>(
        per_layer: &'file [u8],
        tied: &'file [u8],
    ) -> BoundWeights<'file> {
        let mut weights = BoundWeights::new(&[]);
        weights.packed.push((String::from(PER_LAYER), packed(per_layer)));
        weights.packed.push((String::from(TIED), packed(tied)));
        weights.packed.push((String::from(HEAD), packed(tied)));
        weights
    }

    fn separate() -> Executes {
        Executes::BASE.with_memory(DeviceMemory::Separate)
    }

    #[test]
    fn device_prefix_keeps_shared_pages_and_ignores_non_suffix_tables() {
        let mapped = [0_u8; 4096];
        let weights = bound(&mapped[33..4093], &mapped[..33]);
        let rows = host_rows(&gemma4_shaped_program(), &separate(), &weights, 1, None)
            .expect("partition").expect("host gather");
        let prefix = |bytes: &[u8]| super::device_prefix(bytes, &weights, &rows.hoisted, 16);
        assert_eq!(prefix(&mapped), 48);
        let program = gemma4_shaped_program();
        let warm = |target: &Executes, deferred| {
            super::warm_prefix(&mapped, &program, target, &weights, deferred, 16)
        };
        assert_eq!(warm(&separate(), None), mapped.len());
        assert_eq!(warm(&Executes::BASE, None), mapped.len());
        assert_eq!(warm(&Executes::BASE, Some(PER_LAYER)), 48);
        assert_eq!(prefix(&mapped[..4093]), 48);
        assert_eq!(prefix(&mapped[..4092]), 4092);
        assert_eq!(prefix(&mapped[33..]), 4063);
        assert_eq!(prefix(&[1_u8; 4096]), 4096);
        assert_eq!(super::device_prefix(&mapped, &weights, &[], 16), mapped.len());
        let interior = bound(&mapped[33..96], &mapped[..33]);
        assert_eq!(super::device_prefix(&mapped, &interior, &rows.hoisted, 16), mapped.len());
    }

    #[test]
    fn unified_memory_returns_none_and_leaves_the_program_alone() {
        let (per_layer, tied) = (q6k_table(0x313_0001), q6k_table(0x313_0002));
        let weights = bound(&per_layer, &tied);

        let outcome = host_rows(&gemma4_shaped_program(), &Executes::BASE, &weights, 1, None)
            .expect("a unified backend needs no rewrite");

        assert!(outcome.is_none());
    }

    #[test]
    fn unified_narrow_word_hoists_even_when_transfer_would_cost_more() {
        use proxima_numeric::float_layout::NAMED_LAYOUTS;
        let (per_layer, tied) = (q6k_table(0x313_0001), q6k_table(0x313_0002));
        let weights = bound(&per_layer, &tied);
        let narrow = NAMED_LAYOUTS.iter().map(|&(layout, _)| layout)
            .find(|layout| layout.width() == u8::BITS as u8 && layout.is_float()).unwrap();
        let target = Executes::BASE.with_word_layout(Some(narrow));
        let rows = host_rows(&gemma4_shaped_program(), &target, &weights, u64::from(VOCAB), None)
            .expect("rewrite succeeds")
            .expect("target cannot index the entire table");
        assert_eq!(rows.hoisted.len(), 1);
        assert_eq!(table_name(&rows.hoisted[0]), PER_LAYER);
        assert_eq!(rows.device_program[0].name(), Some("ids"));

        let mut program = Vec::new();
        let ids = input_leaf(&mut program, DType::integer_word(i32::BITS, true).unwrap(), vec![Extent::Static(SEQ)], "ids");
        let table = input_leaf(&mut program, DType::integer_word(u8::BITS, false).unwrap(), table_shape(), PER_LAYER);
        let gathered = embedding_lookup(&mut program, table, ids);
        let rows = host_rows(&program, &target, &weights, u64::from(VOCAB), None)
            .expect("rewrite succeeds")
            .expect("index input moves with the table");
        assert!(matches!(rows.device_program[ids.0 as usize], Op::Constant { .. }));
        assert_eq!(rows.hoisted[0].producer[0].name(), Some("ids"));
        assert_eq!(rows.device_program[gathered.0 as usize].dtype(), proxima_numeric::NumericFormat::host_element().to_dtype().unwrap());
    }

    #[test]
    fn separate_memory_hoists_the_gather_only_table_and_keeps_the_tied_one() {
        let (per_layer, tied) = (q6k_table(0x313_0001), q6k_table(0x313_0002));
        let weights = bound(&per_layer, &tied);

        let HostRows { device_program, hoisted } =
            host_rows(&gemma4_shaped_program(), &separate(), &weights, u64::from(SEQ), None)
                .expect("the scan succeeds")
                .expect("one table qualifies");

        assert_eq!(hoisted.len(), 1);
        assert_eq!(hoisted[0].leaf, "per_layer_token_embd.weight@rows");
        let leaf_names: Vec<&str> = device_program.iter().filter_map(Op::name).collect();
        assert!(leaf_names.contains(&TIED), "the tied table stays a device leaf");
        assert!(!leaf_names.contains(&PER_LAYER), "the hoisted table is no longer a leaf");
    }

    #[test]
    fn a_step_that_reads_more_than_the_table_holds_stays_on_the_device() {
        let (per_layer, tied) = (q6k_table(0x313_0001), q6k_table(0x313_0002));
        let weights = bound(&per_layer, &tied);

        let outcome = host_rows(&gemma4_shaped_program(), &separate(), &weights, u64::from(VOCAB) * 8, None)
            .expect("the scan succeeds");

        assert!(outcome.is_none());
    }

    fn content_key(program: &[Op]) -> u64 {
        use core::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        format!("{program:?}").hash(&mut hasher);
        hasher.finish()
    }

    #[test]
    fn two_distinct_programs_through_the_cache_each_get_their_own_rewrite() {
        let (per_layer, tied) = (q6k_table(0x313_0001), q6k_table(0x313_0002));
        let weights = bound(&per_layer, &tied);
        let executes = separate();
        let full = gemma4_shaped_program();
        let mut single = Vec::new();
        let ids = input_leaf(&mut single, DType::INT32, vec![Extent::Static(SEQ)], "ids");
        let table = input_leaf(&mut single, DType::UINT8, table_shape(), PER_LAYER);
        let rows = embedding_lookup(&mut single, table, ids);
        negate(&mut single, rows);
        let mut cache = BTreeMap::new();
        let mut computed = 0u32;
        let mut rewrite_of = |program: &[Op], cache: &mut BTreeMap<u64, Option<HostRewrite>>| {
            let rewrite = rewrite_cached(cache, content_key(program), || {
                computed += 1;
                Ok(host_rows(program, &executes, &weights, u64::from(SEQ), None)?
                    .map(|rows| (rows.device_program, 0, rows.hoisted)))
            })
            .expect("the rewrite succeeds")
            .expect("the program has a hoistable table");
            (rewrite.0.len(), rewrite.2.len())
        };

        let (full_len, full_hoisted) = rewrite_of(&full, &mut cache);
        let (single_len, single_hoisted) = rewrite_of(&single, &mut cache);
        let (again_len, _) = rewrite_of(&full, &mut cache);

        assert_eq!((full_len, full_hoisted), (full.len(), 1));
        assert_eq!((single_len, single_hoisted), (single.len(), 1));
        assert_ne!(full_len, single_len, "each program keeps its own device program");
        assert_eq!(again_len, full_len);
        assert_eq!(computed, 2, "an equal-content program is a cache hit, a new one is not");
    }

    #[test]
    fn hoisted_device_program_with_host_rows_equals_the_unhoisted_program() {
        let per_layer = q6k_table(0x313_0001);
        let mut program = Vec::new();
        let ids = input_leaf(&mut program, DType::INT32, vec![Extent::Static(SEQ)], "ids");
        let table = input_leaf(&mut program, DType::UINT8, table_shape(), PER_LAYER);
        let rows = embedding_lookup(&mut program, table, ids);
        let negated = negate(&mut program, rows);
        let mut weights = BoundWeights::new(&[]);
        weights.packed.push((String::from(PER_LAYER), packed(&per_layer)));
        let ids_data = [41.0f32, 0.0, 63.0];
        let ids_block = QuantizedBlock::Float32(ids_data.as_slice());

        let unhoisted = evaluate_quantized_named(
            &program,
            &[],
            &[("ids", ids_block), (PER_LAYER, packed(&per_layer))],
            &[negated],
        )
        .expect("the unhoisted program evaluates");
        let (expected, expected_shape) = unhoisted.get(negated).expect("negated output");
        let HostRows { device_program, hoisted } = host_rows(&program, &separate(), &weights, u64::from(SEQ), None)
            .expect("the scan succeeds")
            .expect("the table qualifies");
        let produced = evaluate_quantized_named(
            &hoisted[0].producer,
            &[],
            &[("ids", ids_block), (PER_LAYER, packed(&per_layer))],
            &[hoisted[0].output],
        )
        .expect("the producer evaluates on the host");
        let (rows_data, _) = produced.get(hoisted[0].output).expect("rows output");
        let rows_data = rows_data.to_vec();
        let hoisted_run = evaluate_quantized_named(
            &device_program,
            &[],
            &[("ids", ids_block), (hoisted[0].leaf.as_str(), QuantizedBlock::Float32(&rows_data))],
            &[negated],
        )
        .expect("the device program evaluates with the rows fed in");
        let (actual, actual_shape) = hoisted_run.get(negated).expect("negated output");

        assert_eq!(actual_shape, expected_shape);
        let actual_bits: Vec<u32> = actual.iter().map(|value| value.to_bits()).collect();
        let expected_bits: Vec<u32> = expected.iter().map(|value| value.to_bits()).collect();
        assert_eq!(actual_bits, expected_bits);
    }
}
