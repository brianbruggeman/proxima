//! Select the physical reader for each requested leaf before ordinary binding.
use super::*;
use proxima_numeric::block_layout::BlockLayout;
use proxima_primitives::pipe::Pipe;

pub(super) const WEIGHT: &[u8] = b".weight";
const SCALES: &[u8] = b".scales";
const BIASES: &[u8] = b".biases";
const FOLDED_SCALES: &[u8] = b".oqh_scales";
const FOLDED_BIASES: &[u8] = b".oqh_biases";
pub(super) const FOLDED_SIGNS: &[u8] = b".oqh_signs";

pub(crate) fn routed_block(shards: &[HfShard<'_>]) -> Result<u32, InteropError> {
    let mut block = None;
    for entry in shards.iter().flat_map(|s| &s.0.tensors) {
        if !entry.name.as_bytes().ends_with(FOLDED_SIGNS) {
            continue;
        }
        let invalid = || InteropError::SafetensorsBindingUnsupported {
            leaf: entry.name.as_str().into(), feature: "inconsistent signed rotation blocks".into(),
        };
        let [_, width] = entry.shape.as_slice() else { return Err(invalid()) };
        let width = u32::try_from(*width).map_err(|_| invalid())?;
        if !width.is_power_of_two() || block.replace(width).is_some_and(|old| old != width) {
            return Err(invalid());
        }
    }
    Ok(block.unwrap_or_default())
}

/// Compare the stored sign planes before sharing the gate's rotation.
/// Missing, ambiguous or different planes keep independent projections.
pub(crate) fn shares_basis(shards: &[HfShard<'_>], binding: &BindingProfile, layers: u32) -> bool {
    let plane = |leaf: &str| {
        let entry = shards.iter().find_map(|s| safetensors_source(&s.0, binding, leaf, &[]).ok())?;
        let base = entry.name.as_bytes().strip_suffix(WEIGHT)?;
        let mut matches = shards.iter().filter_map(|(manifest, file, start)| {
            let signs = alias_entry(manifest, base, FOLDED_SIGNS)?;
            Some((signs, file, start))
        });
        let (signs, file, start) = matches.next()?;
        if matches.next().is_some() { return None; }
        Some((signs.dtype, signs.shape.as_slice(), tensor_bytes(file, *start, signs).ok()?))
    };
    layers != 0 && (0..layers).all(|layer| {
        let gate = plane(&format!("blk.{layer}.ffn_gate_exps.weight"));
        gate.is_some() && gate == plane(&format!("blk.{layer}.ffn_up_exps.weight"))
    })
}

/// The plane reader consumes unsigned machine-independent code words.
pub(super) const fn is_code_word(dtype: DType) -> bool {
    is_unsigned(dtype, u32::BITS)
}

pub(super) const fn is_unsigned(dtype: DType, bits: u32) -> bool {
    dtype.is_integer() && !dtype.is_signed_integer() && dtype.bits() == bits as usize
}

/// Bind each sign vector directly into its projection's resident weight set.
pub(super) fn bind_constants(
    shards: &[HfShard<'_>],
    program: &[Op],
    binding: &BindingProfile,
    weights: &mut BoundWeights<'_>,
) -> Result<(), InteropError> {
    use proxima_tensor::spec::{HadamardFold, HADAMARD_ROTATION_LEAF_PREFIX};
    for op in program {
        let Op::Input { name: Some(name), shape, .. } = op else { continue };
        let Some(leaf) = name.strip_suffix(HadamardFold::SIGN_SUFFIX) else { continue };
        let invalid = |reason: &'static str| InteropError::SafetensorsBindingUnsupported {
            leaf: name.as_str().into(), feature: reason.into(),
        };
        let [Extent::Static(rows), Extent::Static(width)] = shape.as_slice() else {
            return Err(invalid("expected static rotation matrix"));
        };
        let data = if let Some((rotation, _)) = leaf.split_once('@')
            && let Some(size) = rotation.strip_prefix(HADAMARD_ROTATION_LEAF_PREFIX)
        {
            if rows != width || size.parse::<u32>().ok() != Some(*width) || !width.is_power_of_two() {
                return Err(invalid("bad rotation extent"));
            }
            crate::prism_hadamard::sylvester(*width as usize)
        } else {
            let entry = shards.iter().find_map(|s| {
                safetensors_source(&s.0, binding, leaf, &[]).ok()
            }).ok_or_else(|| invalid("missing folded stack"))?;
            let base = entry.name.as_bytes().strip_suffix(WEIGHT)
                .ok_or_else(|| invalid("invalid folded source"))?;
            let mut matches = shards.iter().filter_map(|(manifest, file, offset)| {
                let signs = alias_entry(manifest, base, FOLDED_SIGNS)?;
                Some((manifest, file, offset, signs))
            });
            let Some((manifest, file, offset, signs)) = matches.next() else {
                return Err(invalid("missing folded signs"));
            };
            if matches.next().is_some() || signs.shape.as_slice() != [u64::from(*rows), u64::from(*width)] {
                return Err(invalid("ambiguous or incompatible folded signs"));
            }
            let signs = safetensors_tensor_as_host(manifest, file, *offset, &signs.name)?;
            if signs.len() != *rows as usize * *width as usize || signs.iter().any(|x| x.abs() != 1.0) {
                return Err(invalid("expected unit signs"));
            }
            signs
        };
        weights.resident_bytes += core::mem::size_of_val(data.as_slice());
        weights.owned.push((name.as_str().into(), data));
    }
    Ok(())
}

mod rows;
pub use rows::AffineRows;

/// The binder owns only descriptors until validation of every shard finishes.
/// Borrow each plane, even when the same logical matrix spans several files.
pub(super) struct RowJoin<'a, 'f> {
    leaf: &'a str,
    layout: BlockLayout,
    bytes: usize,
    parts: Vec<(&'f [u8], Groups<'f>)>,
    stripes: usize,
}

impl<'a, 'f> RowJoin<'a, 'f> {
    pub(super) fn read(
        shards: &[HfShard<'f>],
        leaf: &'a str,
        shape: &[Extent],
        role: Role,
        prefix: &str,
        sources: &[String],
        columns: bool,
    ) -> Result<Self, InteropError> {
        let invalid = |reason: &'static str| InteropError::SafetensorsBindingUnsupported {
            leaf: leaf.into(), feature: reason.into(),
        };
        let [Extent::Static(left), Extent::Static(right)] = shape else {
            return Err(invalid("row join requires a static matrix"));
        };
        let (rows, width) = match role {
            Role::InOut => (*right, *left),
            Role::Pointwise | Role::Native => (*left, *right),
            Role::Gathered => return Err(invalid("row join of routed stacks")),
        };
        let mut parts = Vec::with_capacity(sources.len());
        let part_width = if columns {
            let n = u32::try_from(sources.len()).map_err(|_| invalid("too many columns"))?;
            if n == 0 || !width.is_multiple_of(n) || rows == 0 {
                return Err(invalid("incompatible column split"));
            }
            width / n
        } else { width };
        let mut remaining = rows;
        let mut layout = None;
        for source in sources {
            let mut found = shards.iter().filter_map(|(manifest, file_bytes, start)| {
                let entry = alias_entry(manifest, prefix.as_bytes(), source.as_bytes())?;
                Some((ReadGate { manifest, file_bytes, data_start: *start, shards }, entry))
            });
            let Some((gate, entry)) = found.next() else {
                return Err(InteropError::UnknownTensor { name: format!("{prefix}{source}") });
            };
            if found.next().is_some() {
                return Err(invalid("ambiguous row join source"));
            }
            let [height, _] = entry.shape.as_slice() else {
                return Err(invalid("expected matrix row group"));
            };
            let height = u32::try_from(*height).map_err(|_| invalid("oversized row group"))?;
            if columns {
                if rows != height { return Err(invalid("column heights differ")); }
            } else {
                remaining = remaining.checked_sub(height).ok_or_else(|| invalid("too many rows"))?;
            }
            let axes = [Extent::Static(height), Extent::Static(part_width)];
            let view = gate.read(Request { leaf, shape: &axes, role: Role::Native, entry, part: None, folded: false })?;
            let groups = view.affine.ok_or_else(|| invalid("expected grouped affine rows"))?;
            if layout.replace(groups.layout).is_some_and(|prior| prior != groups.layout) {
                return Err(invalid("incompatible row formats"));
            }
            parts.push((view.bytes, groups));
        }
        let layout = layout.ok_or_else(|| invalid("empty row join"))?;
        if !columns && remaining != 0 {
            return Err(invalid("incomplete row join"));
        }
        let bytes = (rows as usize).checked_mul(width as usize / usize::from(layout.elements))
            .and_then(|n| n.checked_mul(usize::from(layout.block_bytes)))
            .ok_or_else(|| invalid("row join size overflow"))?;
        let stripes = if columns { rows as usize } else { 1 };
        Ok(Self { leaf, layout, bytes, parts, stripes })
    }

    pub(super) fn bind(self, weights: &mut BoundWeights<'_>) -> Result<(), InteropError> {
        if weights.precision.iter().any(|rule| rule.matches(self.leaf)) {
            return Err(InteropError::SafetensorsBindingUnsupported {
                leaf: self.leaf.into(), feature: "explicit recode of joined groups".into(),
            });
        }
        let packed = crate::weight_store::PackedBytes::build(self.bytes, |packed| {
            for row in 0..self.stripes {
                for (codes, groups) in &self.parts {
                    let count = groups.scales.len() / groups.width / self.stripes;
                    for index in row * count..(row + 1) * count {
                        for plane in groups.block_parts(codes, index) {
                            packed.extend_from_slice(plane);
                        }
                    }
                }
            }
        });
        weights.resident_bytes += packed.len();
        weights.packed_owned.push((self.leaf.into(), packed, Codec::Block(self.layout)));
        Ok(())
    }
}

pub(super) struct ReadGate<'m, 'f, 's> {
    pub manifest: &'m Manifest,
    pub file_bytes: &'f [u8],
    pub data_start: u64,
    pub shards: &'s [HfShard<'f>],
}

pub(super) struct Request<'m, 's> {
    pub folded: bool,
    pub leaf: &'s str,
    pub shape: &'s [Extent],
    pub role: Role,
    pub entry: &'m TensorEntry,
    pub part: Option<RowGroups>,
}

#[derive(Debug)]
pub(super) struct Groups<'f> {
    layout: BlockLayout,
    scales: &'f [u8],
    biases: &'f [u8],
    width: usize,
}

impl<'m, 'f, 's> Pipe for ReadGate<'m, 'f, 's> {
    type In = Request<'m, 's>;
    type Out = SafetensorsTensorView<'m, 'f>;
    type Err = InteropError;

    fn call(
        &self,
        request: Self::In,
    ) -> impl core::future::Future<Output = Result<Self::Out, Self::Err>> {
        core::future::ready(self.read(request))
    }
}

impl<'m, 'f, 's> ReadGate<'m, 'f, 's> {
    fn read(
        &self,
        request: Request<'m, 's>,
    ) -> Result<SafetensorsTensorView<'m, 'f>, InteropError> {
        let Request {
            folded,
            leaf,
            shape,
            role,
            entry,
            part,
        } = request;
        if !is_code_word(entry.dtype) || !entry.name.as_bytes().ends_with(WEIGHT) {
            return validated_view(
                self.file_bytes,
                self.data_start,
                leaf,
                shape,
                role,
                entry,
                part,
            );
        }
        let invalid = |feature: &'static str| InteropError::SafetensorsBindingUnsupported {
            leaf: leaf.into(),
            feature: feature.into(),
        };
        let base = entry
            .name
            .as_bytes()
            .strip_suffix(WEIGHT)
            .ok_or_else(|| invalid("missing weight suffix"))?;
        // Resolve all three planes in one pass. Keep scanning after a full
        // match so a duplicate in a later shard cannot silently win.
        let files = core::iter::once((self.manifest, self.file_bytes, self.data_start))
            .filter(|_| self.shards.is_empty())
            .chain(self.shards.iter().map(|(m, f, start)| (m, *f, *start)));
        let (mut weight, mut scale, mut bias) = (None, None, None);
        for (manifest, file, start) in files {
            for tensor in &manifest.tensors {
                let slot = match tensor.name.as_bytes().strip_prefix(base) {
                    Some(WEIGHT) => &mut weight,
                    Some(SCALES) if !folded => &mut scale,
                    Some(BIASES) if !folded => &mut bias,
                    Some(FOLDED_SCALES) if folded => &mut scale,
                    Some(FOLDED_BIASES) if folded => &mut bias,
                    _ => continue,
                };
                if slot.replace((tensor, file, start)).is_some() {
                    return Err(invalid("duplicate affine group plane"));
                }
            }
        }
        let (Some((w, wf, ws)), Some((scale, sf, ss)), Some((bias, bf, bs))) =
            (weight, scale, bias)
        else {
            return Err(invalid("incomplete affine group planes"));
        };
        let codes = tensor_bytes(wf, ws, w)?;
        let scales = tensor_bytes(sf, ss, scale)?;
        let biases = tensor_bytes(bf, bs, bias)?;
        let Some((words, outer)) = entry.shape.split_last() else {
            return Err(invalid("missing packed axis"));
        };
        let Some((groups, scale_outer)) = scale.shape.split_last() else {
            return Err(invalid("missing group axis"));
        };
        let rows = outer
            .iter()
            .try_fold(1u64, |n, d| n.checked_mul(*d))
            .ok_or_else(|| invalid("packed row count overflow"))?;
        if outer.is_empty()
            || rows == 0
            || *words == 0
            || *groups == 0
            || outer != scale_outer
            || scale.shape != bias.shape
            || scale.dtype != bias.dtype
        {
            return Err(invalid("inconsistent affine plane geometry"));
        }
        let DType::Layout(float) = scale.dtype else {
            return Err(InteropError::AffineDTypeUnsupported { dtype: scale.dtype });
        };
        let mut axes = Vec::with_capacity(shape.len());
        let mut elements = 1u64;
        for extent in shape {
            let Extent::Static(axis) = extent else {
                return Err(invalid("symbolic packed weight extent"));
            };
            elements = elements
                .checked_mul(u64::from(*axis))
                .ok_or_else(|| invalid("packed matrix size overflow"))?;
            axes.push(u64::from(*axis));
        }
        let selected = match part {
            Some(groups) => part_axes(leaf, entry, groups)?[0],
            None => rows,
        };
        let columns = elements / selected;
        let logical = [selected, columns];
        let ordered = match role {
            // A scalar projection has one physical output row. The graph
            // may squeeze that singleton without changing the column order.
            Role::Native | Role::Pointwise if outer == [1] && part.is_none() && axes.len() == 1 => {
                axes[0] == columns
            }
            Role::InOut => outer.len() == 1 && inout_view_matches(&logical, &axes),
            Role::Gathered if !folded && part.is_none() && axes.len() == 3 =>
                axes.split_last() == Some((&columns, outer))
                    || (outer == [axes[0], axes[2]] && columns == axes[1]),
            // A row-group slice can retain its group axis. Only split at
            // the declared boundaries so codes, scales and biases keep
            // exactly the same row order as the flat projection.
            Role::Native | Role::Pointwise if part.is_some() => {
                axes == logical || part.is_some_and(|slice| {
                    axes == [u64::from(slice.count), rows / u64::from(slice.of), columns]
                })
            }
            Role::Gathered if part.is_some() => axes == logical,
            _ => axes.split_last() == Some((&columns, outer)),
        };
        if columns == 0
            || !elements.is_multiple_of(selected)
            || !columns.is_multiple_of(*groups)
            || !ordered
        {
            return Err(invalid("packed matrix does not match program axes"));
        }
        let row_bits = words
            .checked_mul(u64::from(u32::BITS))
            .ok_or_else(|| invalid("packed row overflow"))?;
        if row_bits % columns != 0 {
            return Err(invalid("non-integral affine width"));
        }
        let bits = u8::try_from(row_bits / columns).map_err(|_| invalid("invalid affine width"))?;
        let group = u16::try_from(columns / groups).map_err(|_| invalid("invalid affine group"))?;
        let layout = BlockLayout::group_affine(bits, group, float)
            .map_err(|_| invalid("unsupported affine layout"))?;
        let width = scale.dtype.size_bytes();
        let size = |n: u64, w: usize| {
            rows.checked_mul(n)
                .and_then(|v| usize::try_from(v).ok())
                .and_then(|v| v.checked_mul(w))
        };
        if size(*words, size_of::<u32>()) != Some(codes.len())
            || size(*groups, width) != Some(scales.len())
            || scales.len() != biases.len()
        {
            return Err(invalid("affine plane length mismatch"));
        }
        let select =
            |bytes: &'f [u8]| part.map_or(bytes, |groups| &bytes[groups.range(bytes.len())]);
        Ok(SafetensorsTensorView {
            leaf: leaf.into(),
            name: &entry.name,
            dtype: entry.dtype,
            shape: &entry.shape,
            bytes: select(codes),
            role,
            program_axes: axes,
            part,
            affine: Some(Groups {
                layout,
                scales: select(scales),
                biases: select(biases),
                width,
            }),
        })
    }
}

/// Dense descriptors already supply the logical matrix axes.
pub(super) fn matrix(
    store: Option<&crate::weight_store::PackedStore>,
    (manifest, file_bytes, data_start): (&Manifest, &[u8], u64),
    (name, leaf): (&str, &str),
    [rows, columns]: [usize; 2],
    interleave: Option<usize>,
    weights: &mut BoundWeights<'_>,
) -> Result<bool, InteropError> {
    let entry = find_entry(manifest, name)?;
    if !is_code_word(entry.dtype) {
        return Ok(false);
    }
    let axis = |n| {
        u32::try_from(n).map(Extent::Static).map_err(|_| {
            InteropError::SafetensorsBindingUnsupported {
                leaf: leaf.into(),
                feature: "packed extent exceeds u32".into(),
            }
        })
    };
    let shape = [axis(rows)?, axis(columns)?];
    let gate = ReadGate {
        manifest,
        file_bytes,
        data_start,
        shards: &[],
    };
    let request = Request {
        folded: false,
        leaf,
        shape: &shape,
        role: Role::Native,
        entry,
        part: None,
    };
    let view = proxima_primitives::driver::block_on(gate.call(request))?;
    let Some(groups) = &view.affine else {
        return Ok(false);
    };
    let read = store.and_then(|store| groups.prepare(&view, interleave, store, false));
    groups.bind(&view, weights, interleave, read)?;
    Ok(true)
}

pub(super) struct Read<'a> {
    store: &'a crate::weight_store::PackedStore<'a>,
    key: u128,
    capacity: usize,
    pending: Option<std::sync::mpsc::Receiver<Option<crate::weight_store::PackedBytes>>>,
}

impl Groups<'_> {
    // Hash the exact selected planes and every decision that changes their
    // byte order. Logical interpretation always comes from the live graph.
    fn packing_hash(&self, rows: usize, interleave: Option<usize>) -> xxhash_rust::xxh3::Xxh3 {
        const PACKING_VERSION: &[u8] = b"affine-plane-interleave-v1";
        let mut hash = xxhash_rust::xxh3::Xxh3::new();
        hash.update(PACKING_VERSION);
        hash.update(&self.layout.elements.to_le_bytes());
        hash.update(&self.layout.block_bytes.to_le_bytes());
        for field in [self.width, rows, interleave.unwrap_or_default()] {
            hash.update(&(field as u64).to_le_bytes());
        }
        hash
    }

    fn store_key(&self, codes: &[u8], rows: usize, interleave: Option<usize>) -> u128 {
        let mut hash = self.packing_hash(rows, interleave);
        for plane in [self.scales, self.biases, codes] {
            hash.update(&(plane.len() as u64).to_le_bytes());
            hash.update(plane);
        }
        hash.digest128()
    }

    // Streaming the flat order avoids indexing three planes for each group.
    // Fixed-width headers let the compiler inline both small copies. Payload
    // width still comes from the numeric layout, including sub-byte codes.
    fn append_ordered<const WIDTH: usize>(&self, codes: &[u8], out: &mut Vec<u8>) {
        let payload = usize::from(self.layout.block_bytes) - WIDTH * 2;
        let (scales, scale_tail) = self.scales.as_chunks::<WIDTH>();
        let (biases, bias_tail) = self.biases.as_chunks::<WIDTH>();
        debug_assert!(scale_tail.is_empty() && bias_tail.is_empty());
        debug_assert_eq!(scales.len(), biases.len());
        debug_assert_eq!(scales.len() * payload, codes.len());
        for ((scale, bias), code) in scales.iter().zip(biases).zip(codes.chunks_exact(payload)) {
            out.extend_from_slice(scale);
            out.extend_from_slice(bias);
            out.extend_from_slice(code);
        }
    }

    fn block_parts<'a>(&'a self, codes: &'a [u8], index: usize) -> [&'a [u8]; 3] {
        let payload = usize::from(self.layout.block_bytes) - self.width * 2;
        let header = index * self.width;
        let code = index * payload;
        [
            &self.scales[header..header + self.width],
            &self.biases[header..header + self.width],
            &codes[code..code + payload],
        ]
    }

    pub(super) fn prepare<'a>(
        &self,
        view: &SafetensorsTensorView<'_, '_>,
        interleave: Option<usize>,
        store: &'a crate::weight_store::PackedStore<'a>,
        overlap: bool,
    ) -> Option<Read<'a>> {
        let rows = view.shape.first().copied().unwrap_or_default() as usize;
        let len = view.bytes.len() + self.scales.len() + self.biases.len();
        let capacity = store.admit(len)?;
        let key = store.resolve(
            self.packing_hash(rows, interleave),
            [self.scales, self.biases, view.bytes],
            || self.store_key(view.bytes, rows, interleave),
        );
        let pending = if overlap { store.start_read(key, len) } else { None };
        Some(Read { store, key, capacity, pending })
    }

    pub(super) fn bind(
        &self,
        view: &SafetensorsTensorView<'_, '_>,
        weights: &mut BoundWeights<'_>,
        interleave: Option<usize>,
        read: Option<Read<'_>>,
    ) -> Result<(), InteropError> {
        let invalid = |feature: &'static str| InteropError::SafetensorsBindingUnsupported {
            leaf: view.leaf.as_str().into(),
            feature: feature.into(),
        };
        if weights
            .precision
            .iter()
            .any(|rule| rule.matches(&view.leaf))
        {
            return Err(invalid("explicit recode of grouped affine weights"));
        }
        let count = self.scales.len() / self.width;
        let rows = view.shape.first().copied().unwrap_or_default() as usize;
        if let Some(dim) = interleave
            && (dim == 0 || !dim.is_multiple_of(2) || rows == 0 || !rows.is_multiple_of(dim)
                || !count.is_multiple_of(rows))
        {
            return Err(invalid("invalid rotary head geometry"));
        }
        let len = view.bytes.len() + self.scales.len() + self.biases.len();
        let codec = Codec::Block(self.layout);
        if let Some(Read { store, key, pending, .. }) = &read {
            let hit = if let Some(job) = pending {
                let hit = job.recv().ok().flatten();
                if hit.is_some() {
                    crate::weight_store::emit_weight_store_hit(*key, len);
                }
                hit
            } else {
                let Ok(hit) = proxima_primitives::driver::block_on(store.call((*key, len)));
                hit
            };
            if let Some(bytes) = hit {
                weights.resident_bytes += len;
                weights.packed_owned.push((view.leaf.as_str().into(), bytes, codec));
                return Ok(());
            }
        }
        let fill = |packed: &mut Vec<u8>| {
            let mut append = |index: usize| {
                for bytes in self.block_parts(view.bytes, index) {
                    packed.extend_from_slice(bytes);
                }
            };
            if let Some(dim) = interleave {
                let per_row = count / rows;
                for head in (0..rows).step_by(dim) {
                    for pair in 0..dim / 2 {
                        for row in [head + pair, head + pair + dim / 2] {
                            (row * per_row..(row + 1) * per_row).for_each(&mut append);
                        }
                    }
                }
            } else if self.width == size_of::<u16>() {
                self.append_ordered::<{ size_of::<u16>() }>(view.bytes, packed);
            } else if self.width == size_of::<u32>() {
                self.append_ordered::<{ size_of::<u32>() }>(view.bytes, packed);
            } else {
                (0..count).for_each(append);
            }
        };
        weights.resident_bytes += len;
        let packed = match read {
            Some(Read { store, key, capacity, .. }) => {
                let mut packed = Vec::with_capacity(capacity);
                fill(&mut packed);
                store.publish(key, packed)
            }
            None => crate::weight_store::PackedBytes::build(len, fill),
        };
        weights
            .packed_owned
            .push((view.leaf.as_str().into(), packed, codec));
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use proxima_primitives::pipe::sans_io::Outcome;
    use proxima_safetensors::{SafetensorsModel, SafetensorsParser, TensorPayload, write_complete};

    pub(crate) const UNIT_SCALE: [u8; 2] = [0, 60];
    const UNIT_PREFIX: [u8; 2] = [128, 63];

    // Choose fixture layouts from the wire representation of a unit scale.
    pub(crate) fn scale_dtype(unit: [u8; 2]) -> DType {
        let mut matching = proxima_numeric::float_layout::NAMED_LAYOUTS.iter()
            .map(|&(layout, _)| DType::Layout(layout))
            .filter(|dtype| dtype.is_float() && dtype.size_bytes() == unit.len())
            .filter(|dtype| matches!(proxima_numeric::decode_scalar(&dtype.numeric_format(), &unit), Ok(1.0)));
        let dtype = matching.next().expect("unit scale layout");
        assert!(matching.all(|other| other == dtype));
        dtype
    }

    pub(crate) fn unsigned_dtype(bits: u32) -> DType {
        proxima_numeric::float_layout::NAMED_LAYOUTS.iter()
            .map(|&(layout, _)| DType::Layout(layout))
            .find(|&dtype| is_unsigned(dtype, bits))
            .expect("code word")
    }

    #[test]
    fn ordered_planes_match_indexed_blocks() {
        fn check<const WIDTH: usize>(dtype: DType) {
            let DType::Layout(float) = dtype else { panic!() };
            let scales = core::array::from_fn::<_, 24, _>(|i| i as u8);
            let biases = scales.map(|v| !v);
            for bits in [4, 6, 8] {
                let layout = BlockLayout::group_affine(bits, 32, float).unwrap();
                let groups = Groups { layout, scales: &scales, biases: &biases, width: WIDTH };
                let count = scales.len() / WIDTH;
                let len = count * (usize::from(layout.block_bytes) - WIDTH * 2);
                let codes = (0..len).map(|i| i as u8).collect::<Vec<_>>();
                let mut packed = Vec::new();
                groups.append_ordered::<WIDTH>(&codes, &mut packed);
                assert!(packed.iter().eq((0..count)
                    .flat_map(|i| groups.block_parts(&codes, i)).flatten()));
            }
        }
        check::<{ size_of::<u16>() }>(scale_dtype(UNIT_SCALE));
        check::<{ size_of::<u32>() }>(Codec::host_element().to_dtype().unwrap());
    }

    fn shard(bytes: &[u8]) -> HfShard<'_> {
        let start = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let mut parser = SafetensorsParser::new();
        parser.feed(&bytes[..start as usize]);
        let Outcome::Event(manifest) = parser.poll().unwrap() else {
            panic!("complete header")
        };
        (manifest.clone(), bytes, start)
    }

    fn file(name: &str, dtype: DType, width: u64, data: &[u8]) -> Vec<u8> {
        write_complete(&SafetensorsModel {
            tensors: vec![TensorPayload {
                name: name.into(),
                dtype,
                shape: vec![2, width],
                data,
            }],
            metadata: Default::default(),
        })
        .unwrap()
    }

    #[test]
    fn packed_join_follows_profile_order_across_shards() {
        let planes = [
            file("a.weight", unsigned_dtype(u32::BITS), 6, &[0; 48]),
            file("b.weight", unsigned_dtype(u32::BITS), 6, &[0; 48]),
            file("a.scales", scale_dtype(UNIT_SCALE), 1, &[0, 60, 0, 60]),
            file("b.scales", scale_dtype(UNIT_SCALE), 1, &[0, 60, 0, 60]),
            file("a.biases", scale_dtype(UNIT_SCALE), 1, &[0, 60, 0, 64]),
            file("b.biases", scale_dtype(UNIT_SCALE), 1, &[0, 66, 0, 68]),
        ];
        let files = planes.each_ref().map(|p| shard(p));
        let mut binding = BindingProfile::default();
        binding.aliases.push(TensorAlias::Join {
            leaf: "joined.weight".into(), from: vec!["b.weight".into(), "a.weight".into()],
        });
        let bind = |files, rows| {
            let program = [Op::Input {
                dtype: Codec::host_element().to_dtype().unwrap(), name: Some("joined.weight".into()),
                shape: vec![Extent::Static(rows), Extent::Static(32)],
            }];
            bind_safetensors_shards(files, &program, &binding)
        };
        let weights = bind(&files[..], 4).unwrap();
        let [(name, packed, codec)] = weights.packed_owned() else { panic!("one join") };
        assert_eq!(name, "joined.weight");
        let mut decoded = [0.; 128];
        proxima_numeric::decode::decode_blocks(codec, packed, &mut decoded).unwrap();
        for (row, expected) in decoded.chunks_exact(32).zip([3., 4., 1., 2.]) {
            assert_eq!(row, [expected; 32]);
        }
        assert!(bind(&files[..5], 4).is_err());
        assert!(bind(&files[..], 3).is_err());
        assert!(bind(&files[..], 5).is_err());
        let mut columns = BindingProfile::default();
        columns.aliases.push(TensorAlias::Columns {
            leaf: "joined.weight".into(), from: vec!["b.weight".into(), "a.weight".into()],
        });
        let input = |n| Op::Input {
            dtype: Codec::host_element().to_dtype().unwrap(), name: Some("joined.weight".into()),
            shape: vec![Extent::Static(2), Extent::Static(n)],
        };
        let weights = bind_safetensors_shards(&files, &[input(64)], &columns).unwrap();
        let [(_, packed, codec)] = weights.packed_owned() else { panic!("one column join") };
        proxima_numeric::decode::decode_blocks(codec, packed, &mut decoded).unwrap();
        for (group, expected) in decoded.chunks_exact(32).zip([3., 1., 4., 2.]) {
            assert_eq!(group, [expected; 32]);
        }
        assert!(bind_safetensors_shards(&files, &[input(63)], &columns).is_err());
    }

    #[test]
    fn directory_parameter_transforms_apply_once_to_selected_sources() {
        let scale = file("source.scale", scale_dtype(UNIT_PREFIX), 1, &[128, 63, 0, 64]);
        let log = file("source.log", scale_dtype(UNIT_SCALE), 1, &[0, 0, 0, 60]);
        let input = |leaf: &str| Op::Input {
            dtype: Codec::host_element().to_dtype().unwrap(), name: Some(leaf.into()),
            shape: vec![Extent::Static(2), Extent::Static(1)],
        };
        let program = [input("scale.weight"), input("decay.weight")];
        let mut binding = BindingProfile::default();
        binding.aliases.push(TensorAlias::UnitOffset {
            leaf: "scale.weight".into(), from: "source.scale".into(),
        });
        binding.aliases.push(TensorAlias::NegativeExp {
            leaf: "decay.weight".into(), from: "source.log".into(),
        });
        let weights = bind_safetensors_shards(&[shard(&scale), shard(&log)], &program, &binding).unwrap();
        assert_eq!(weights.owned()[0].1, [2., 3.]);
        assert_eq!(weights.owned()[1].1, [-1., -proxima_tensor::op::ConstantLiteral::exp(1.)]);
    }

    #[test]
    fn numbered_parts_preserve_row_order_and_reject_invalid_requests_before_writing() {
        use proxima_primitives::driver::block_on;
        let files = [
            file("x.shards.1.weight", unsigned_dtype(u32::BITS), 6, &[255; 48]),
            file("x.shards.0.weight", unsigned_dtype(u32::BITS), 6, &[0; 48]),
            file("x.shards.0.scales", scale_dtype(UNIT_SCALE), 1, &[0, 60, 0, 64]),
            file("x.shards.1.scales", scale_dtype(UNIT_SCALE), 1, &[0, 60, 0, 64]),
            file("x.shards.0.biases", scale_dtype(UNIT_SCALE), 1, &[0, 60, 0, 64]),
            file("x.shards.1.biases", scale_dtype(UNIT_SCALE), 1, &[0; 4]),
        ];
        let parts = files.each_ref().map(|bytes| shard(bytes));
        assert!(block_on(AffineRows::bind(&parts, b"x", 5, 32)).is_err());
        assert!(block_on(AffineRows::bind(&parts[..5], b"x", 4, 32)).is_err());
        let table = block_on(AffineRows::bind(&parts, b"x", 4, 32)).unwrap();
        let separate = file("x.shards.1.weight", unsigned_dtype(u32::BITS), 6, &[255; 48]);
        let mut descriptors = Vec::from(files.each_ref().map(|bytes| shard(bytes)));
        descriptors.push(shard(&separate));
        let (device, host) = table.partition_shards(&mut descriptors);
        assert_eq!(host.len(), files.len());
        assert_eq!(device.len(), 1);
        assert!(core::ptr::eq(device[0].1, separate.as_slice()));
        let mut scratch = [0; 4 * 28];
        for invalid in [[1, 0, 3, 4], [1, -1, 3, 2]] {
            assert!(block_on(table.gather().call((&invalid, &mut scratch))).is_err());
            assert_eq!(scratch, [0; 4 * 28]);
        }
        let block = block_on(table.gather().call((&[3, 1, 2, 1], &mut scratch))).unwrap();
        let mut decoded = [0.; 4 * 32];
        block.dequantize(block.packed_bytes().unwrap(), &mut decoded).unwrap().unwrap();
        for (row, expected) in decoded.chunks_exact(32).zip([126., 2., 63., 2.]) {
            assert_eq!(row, [expected; 32]);
        }
    }

    #[test]
    #[ignore = "requires a sharded affine table and its logical dimensions"]
    fn mapped_affine_rows_match_every_physical_part_boundary() {
        use proxima_primitives::driver::block_on;
        let mappings = std::fs::read_dir(std::env::var_os("PROXIMA_MLX_DIRECTORY").unwrap()).unwrap()
            .map(|f| f.unwrap().path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "safetensors"))
            .map(|path| crate::CheckpointMapping::open_file(&path).unwrap())
            .collect::<Vec<_>>();
        let mut shards = mappings.iter().map(|m| shard(m.bytes())).collect::<Vec<_>>();
        let name = std::env::var("PROXIMA_TABLE_SOURCE").unwrap();
        let height = std::env::var("PROXIMA_TABLE_ROWS").unwrap().parse::<u32>().unwrap();
        let width = std::env::var("PROXIMA_TABLE_WIDTH").unwrap().parse::<u32>().unwrap();
        let table = block_on(AffineRows::bind(&shards, name.as_bytes(), height, width)).unwrap();
        let mut scratch = vec![0; table.row_bytes()];
        let mut start = 0;
        let mut index = 0;
        while start < height {
            let plane = |suffix| {
                let key = format!("{name}.shards.{index}.{suffix}");
                let (m, file, offset) = shards.iter().find(|(m, ..)| m.tensor(&key).is_some()).unwrap();
                let entry = m.tensor(&key).unwrap();
                (entry.shape[0] as u32, tensor_bytes(file, *offset, entry).unwrap())
            };
            let (count, codes) = plane("weight");
            let (_, scales) = plane("scales");
            let (_, biases) = plane("biases");
            for local in [0, count - 1] {
                let ids = [(start + local) as i32];
                let block = block_on(table.gather().call((&ids, &mut scratch))).unwrap();
                let (bytes, elements) = block.block_layout().unwrap();
                let groups = width as usize / elements;
                for (g, packed) in block.packed_bytes().unwrap().chunks_exact(bytes).enumerate() {
                    let mut rest = packed;
                    for data in [scales, biases, codes] {
                        let size = data.len() / count as usize / groups;
                        let pos = (local as usize * groups + g) * size;
                        assert_eq!(&rest[..size], &data[pos..pos + size]);
                        rest = &rest[size..];
                    }
                    assert!(rest.is_empty());
                }
            }
            start += count;
            index += 1;
        }
        assert_eq!(start, height);
        let total: usize = shards.iter().map(|s| s.1.len()).sum();
        let (device, host) = table.partition_shards(&mut shards);
        let device_bytes: usize = device.iter().map(|s| s.1.len()).sum();
        assert_eq!(device_bytes + host.iter().map(|s| s.1.len()).sum::<usize>(), total);
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let facts = omega::metal::system_memory_facts().unwrap();
            let limit = crate::memory_fit::HostMemoryLimit {
                limit_bytes: facts.recommended_max_working_set_size.min(facts.physical_memory_bytes),
                os_headroom_bytes: omega::sized::LOAD_TIME_FIT_OS_HEADROOM_BYTES,
            };
            crate::memory_fit::fit_mapping_bytes(device_bytes as u64, limit).unwrap();
        }
        assert!(block_on(table.gather().call((&[0], &mut scratch))).is_ok());
        eprintln!("device_bytes={device_bytes} total={total} host_files={}", host.len());
        eprintln!("VERIFY-PASS: {index} affine parts, {height} rows, both boundaries matched, {} scratch bytes", scratch.len());
    }

    #[test]
    fn packed_stacks_keep_all_leading_axes() {
        let codes = file("stack.weight", unsigned_dtype(u32::BITS), 6, &[255; 48]);
        let scales = file("stack.scales", scale_dtype(UNIT_SCALE), 1, &[0, 60, 0, 64]);
        let biases = file("stack.biases", scale_dtype(UNIT_SCALE), 1, &[0; 4]);
        let mut files = [shard(&codes), shard(&scales), shard(&biases)];
        for (manifest, _, _) in &mut files {
            manifest.tensors[0].shape.insert(1, 1);
        }
        let bind = |axes: [u32; 3]| {
            let input = Op::Input {
                dtype: Codec::host_element().to_dtype().unwrap(),
                name: Some("stack.weight".into()),
                shape: axes.map(Extent::Static).into(),
            };
            bind_safetensors_shards(&files, &[input], &BindingProfile::default())
        };
        let weights = bind([2, 1, 32]).unwrap();
        let (_, packed, codec) = &weights.packed_owned()[0];
        let mut decoded = [0.; 64];
        proxima_numeric::decode::decode_blocks(codec, packed, &mut decoded).unwrap();
        assert_eq!(decoded[..32], [63.; 32]);
        assert_eq!(decoded[32..], [126.; 32]);
        assert!(bind([1, 2, 32]).is_err());
    }

    fn check_projection_split(shards: &[HfShard<'_>], source: &str, columns: u32, heads: u32, width: u32) {
        let groups = heads + 1;
        let input = |name: &str, rows| Op::Input {
            dtype: Codec::host_element().to_dtype().unwrap(),
            name: Some(name.into()),
            shape: vec![Extent::Static(rows), Extent::Static(columns)],
        };
        let part = |leaf: &str, first, count| TensorAlias::Parts {
            leaf: leaf.into(), from: source.into(), first, count, of: groups,
        };
        let profile = BindingProfile {
            aliases: vec![part("left.weight", 0, heads), part("right.weight", heads, 1)],
            ..BindingProfile::default()
        };
        let program = [
            input(source, groups * width),
            input("left.weight", heads * width),
            input("right.weight", width),
        ];
        let bound = bind_safetensors_shards(shards, &program, &profile).unwrap();
        let [(_, whole, codec), (_, left, a), (_, right, b)] = bound.packed_owned() else {
            panic!("expected one complete projection and two packed parts")
        };
        assert_eq!(a, codec);
        assert_eq!(b, codec);
        assert_eq!(left.len(), right.len() * heads as usize);
        assert_eq!(&whole[..left.len()], &left[..]);
        assert_eq!(&whole[left.len()..], &right[..]);

        // The same packed rows must bind directly to the query projection's
        // [head, channel, input] view without transposing any plane.
        let grouped = |count, channels| Op::Input {
            dtype: Codec::host_element().to_dtype().unwrap(),
            name: Some("left.weight".into()),
            shape: [count, channels, columns].map(Extent::Static).into(),
        };
        let heads_view = bind_safetensors_shards(shards, &[grouped(heads, width)], &profile).unwrap();
        let [(_, split, layout)] = heads_view.packed_owned() else {
            panic!("expected one grouped projection")
        };
        assert_eq!(layout, codec);
        assert_eq!(split, left);
        if heads != width {
            assert!(bind_safetensors_shards(shards, &[grouped(width, heads)], &profile).is_err());
        }
    }

    #[test]
    fn unequal_groups_keep_packed_codes_scales_and_biases_in_row_order() {
        let codes = core::array::from_fn::<_, 120, _>(|i| i as u8);
        let scales = [128, 63, 0, 64, 64, 64, 128, 64, 160, 64];
        let biases = [0, 64, 64, 64, 128, 64, 160, 64, 192, 64];
        let plane = |name: &str, dtype, columns, data| TensorPayload {
            name: name.into(), dtype, shape: vec![5, columns], data,
        };
        let bytes = write_complete(&SafetensorsModel {
            tensors: vec![
                plane("projection.weight", unsigned_dtype(u32::BITS), 6, &codes),
                plane("projection.scales", scale_dtype(UNIT_PREFIX), 1, &scales),
                plane("projection.biases", scale_dtype(UNIT_PREFIX), 1, &biases),
            ],
            metadata: Default::default(),
        }).unwrap();
        check_projection_split(&[shard(&bytes)], "projection.weight", 32, 4, 1);
    }

    #[cfg(feature = "std")]
    #[test]
    #[ignore = "requires a local fused-indexer directory in PROXIMA_MLX_DIRECTORY"]
    fn mapped_indexer_groups_match_each_unsplit_projection() {
        let directory = std::path::PathBuf::from(std::env::var_os("PROXIMA_MLX_DIRECTORY").unwrap());
        let config: serde_json::Value = serde_json::from_slice(
            &std::fs::read(directory.join("config.json")).unwrap()
        ).unwrap();
        let dimension = |name: &str| u32::try_from(config["text_config"][name].as_u64().unwrap()).unwrap();
        let files: Vec<_> = std::fs::read_dir(directory).unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "safetensors"))
            .map(|path| crate::CheckpointMapping::open_file(&path).unwrap())
            .collect();
        let shards: Vec<_> = files.iter().map(|file| shard(file.bytes())).collect();
        let mut checked = 0;
        for entry in shards.iter().flat_map(|file| &file.0.tensors)
            .filter(|entry| entry.name.as_bytes().ends_with(b".indexer.index_qk_proj.weight"))
        {
            check_projection_split(&shards, &entry.name, dimension("hidden_size"),
                dimension("indexer_n_heads"), dimension("indexer_head_dim"));
            checked += 1;
        }
        assert!(checked > 0);
        eprintln!("checked {checked} complete mapped projections and their grouped views");
    }

    #[test]
    fn dense_gate_interleaves_six_bit_rotary_rows_without_unpacking() {
        let codes = [0xff; 4 * 24];
        let scales = [0u8; 8];
        let biases = [128, 63, 0, 64, 64, 64, 128, 64];
        let plane = |name: &str, dtype, columns, data| TensorPayload {
            name: name.into(),
            dtype,
            shape: vec![4, columns],
            data,
        };
        let bytes = write_complete(&SafetensorsModel {
            tensors: vec![
                plane("q.weight", unsigned_dtype(u32::BITS), 6, &codes),
                plane("q.scales", scale_dtype(UNIT_PREFIX), 1, &scales),
                plane("q.biases", scale_dtype(UNIT_PREFIX), 1, &biases),
            ],
            metadata: Default::default(),
        })
        .unwrap();
        let (manifest, file, start) = shard(&bytes);
        let mut weights = BoundWeights::new(&[]);
        hf_bind_rope_weight(
            None,
            &manifest,
            file,
            start,
            "q.weight".into(),
            "query".into(),
            1,
            4,
            32,
            true,
            &mut weights,
        )
        .unwrap();
        let [(name, packed, codec)] = weights.packed_owned() else {
            panic!("one packed projection")
        };
        assert_eq!(name, "query");
        assert_eq!(packed.len(), codes.len() + scales.len() + biases.len());
        let mut decoded = [0.; 128];
        proxima_numeric::decode::decode_blocks(codec, packed, &mut decoded).unwrap();
        for (row, expected) in decoded.chunks_exact(32).zip([1., 3., 2., 4.]) {
            assert_eq!(row, [expected; 32]);
        }
    }

    #[test]
    fn directory_gate_streams_split_affine_groups_and_plain_leaves() {
        let codes = file("projection.weight", unsigned_dtype(u32::BITS), 8, &[0x21; 64]);
        let scale = file(
            "projection.scales",
            scale_dtype(UNIT_SCALE),
            2,
            &[0, 60, 0, 64, 0, 66, 0, 68],
        );
        let bias = file(
            "projection.biases",
            scale_dtype(UNIT_SCALE),
            2,
            &[0, 188, 0, 0, 0, 60, 0, 64],
        );
        let plain = file("norm.weight", scale_dtype(UNIT_PREFIX), 1, &[128, 63, 0, 64]);
        let shards = [shard(&bias), shard(&plain), shard(&codes), shard(&scale)];
        let input = |name: &str, columns| Op::Input {
            dtype: Codec::host_element().to_dtype().unwrap(),
            name: Some(name.into()),
            shape: vec![Extent::Static(2), Extent::Static(columns)],
        };
        let program = [input("projection.weight", 64), input("norm.weight", 1)];
        let bind = |files| bind_safetensors_shards(files, &program, &BindingProfile::default());
        let weights = bind(&shards).unwrap();
        assert_eq!(weights.owned()[0].1, [1., 2.]);
        let [(name, bytes, codec)] = weights.packed_owned() else {
            panic!("one packed matrix")
        };
        assert_eq!(name, "projection.weight");
        assert_eq!(bytes.len(), 80);
        let mut decoded = [0.; 128];
        proxima_numeric::decode::decode_blocks(codec, bytes, &mut decoded).unwrap();
        for (group, expected) in
            decoded
                .chunks_exact(32)
                .zip([[0., 1.], [2., 4.], [4., 7.], [6., 10.]])
        {
            assert!(group.chunks_exact(2).all(|pair| pair == expected));
        }
        assert!(bind(&shards[..3]).is_err());
        let shards = [
            shard(&bias),
            shard(&plain),
            shard(&codes),
            shard(&scale),
            shard(&scale),
        ];
        assert!(matches!(
            bind(&shards),
            Err(InteropError::SafetensorsBindingUnsupported { feature, .. })
                if feature == "duplicate affine group plane"
        ));
    }
}
