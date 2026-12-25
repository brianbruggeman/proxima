//! The decode matvec for a block layout whose codes are whole bytes under one scale, rendered from
//! the [`BlockLayout`] and a launch geometry and from nothing else.
//!
//! Teaching pointer: `sub_block_matvec_msl` renders the layouts whose sub-blocks carry their own
//! scale codes; this is the same walk for a layout with no sub-blocks, which is one sub-block of
//! unit scale. Its facts come from `BlockLayout::contiguous_byte_codes` (proxima-numeric): the
//! address of code `j` is `base_byte + j * code_bytes`, so the kernel carries constants and no
//! per-format table. Selection is by those layout properties; a layout this does not cover is
//! refused with the property named and stays on the caller's other bodies.
//!
//! Geometry: one lane owns one whole block, lane `l` takes real blocks `l + lanes * iteration`.
//! Fold: the scale multiplies every term (`d * code * act`) and a block's terms are summed in
//! element order before joining the row total, the order the policy `bit_exact` admits.

use alloc::format;
use alloc::string::String;

use proxima_numeric::block_layout::{BlockLayout, ByteCodes, Coded};
use proxima_numeric::float_layout::{FloatLayout, SignEncoding};
use proxima_numeric::lane_run::LaneRun;
use proxima_numeric::row_block::{one_byte_codes, plane_read_admitted};

use super::layout_render::{coded_assembly, hardware_type};
use super::sub_block_matvec::{SubBlockMatvecRefusal, require, typed_field_read};

/// The local this body names its code bytes by, unique to the flat-block matvec's emitted source;
/// `PACKED_ROW_BODY_MARKERS` holds it so the profiler classifies this body as packed-row-blocked.
pub(super) const FLAT_BLOCK_LEVELS_MARKER: &str = "flat_block_levels";

/// The block-count line every flat-block matvec opens with, whichever `CodeRead` it renders; the
/// plane read names no levels local, so this is its profiler marker.
pub(super) const FLAT_BLOCK_COUNT_MARKER: &str = "int blocks = (int)";

/// Where the scale enters the sum, and what the per-row statement is when it is not the plain
/// product.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Fold {
    /// `d * code * act` per term, the block's terms summed in element order.
    ScaleEachTerm,
    /// `value * act` per term, a run's terms summed in element order: a scalar float has no scale
    /// to hoist.
    Plain,
}

/// The launch the matvec is rendered for: rows per simdgroup, lanes per simdgroup, the
/// simdgroups of one threadgroup that split the reduction between them, and which operands are
/// the weight and the activations. `simdgroups > 1` renders `ib_first` from the kernel-scope
/// `sgitg` (the simdgroup's index in its threadgroup, a `uint`), which the preamble must declare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FlatLaunch {
    pub(super) rows: usize,
    pub(super) lanes: usize,
    pub(super) simdgroups: usize,
    pub(super) weight: usize,
    pub(super) other: usize,
    pub(super) other_stride_is_one: bool,
    /// `Some` renders the lane-run body under `Fold::ScaleEachTerm`: `sumq += code * act` over a
    /// lane's run, then `sumf += sumq * d` once per run. That reassociates the scale and the block
    /// sum, so the numeric policy gate belongs to the selecting slice. `None` is the
    /// one-block-per-lane body every existing identity is keyed on.
    pub(super) lane_run: Option<LaneRun>,
}

/// How a block's codes are read: the whole-byte run Q8_0 stores, or the bit planes any other
/// unit-scale layout stores them in (Q4_1, Q5_0, Q5_1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum CodeRead {
    /// Codes are `code_bytes == 1` bytes laid end to end; the value is `d * code`.
    ByteRun { codes: ByteCodes, signed: bool },
    /// Codes are assembled per element by `layout_render::coded_assembly` from the layout's planes;
    /// the value is `((multiplier * code) - bias) * d`, plus `min_multiplier * min` when the layout
    /// has a min, the arithmetic `element_msl` renders with `d` and `min` read once per block.
    Planes { element: Coded, multiplier: i16, min_multiplier: i8 },
    /// A scalar float weight read in lane-owned runs as the Metal hardware type of its layout
    /// (`layout_render::hardware_type`: `half`, `bfloat`). The run pointer is cast from the bound
    /// buffer, so a `uchar` payload (`BFloat16`) and a native `half` one (`Float16`) read alike.
    Scalar { element: &'static str },
}

/// The `ib_first`/`ib_step` pair a lane's block walk starts from. One simdgroup is the lane
/// index and the lane count; several interleave their lanes through the same blocks, offset by
/// the `sgitg` the preamble declares.
fn block_walk_start(lanes: usize, simdgroups: usize) -> String {
    if simdgroups > 1 {
        let step = lanes * simdgroups;
        return format!("    int ib_first = (int)(lane + sgitg * {lanes}u);\n    int ib_step = {step};\n");
    }
    format!("    int ib_first = (int)lane;\n    int ib_step = {lanes};\n")
}

/// A layout the flat-block matvec covers, with every fact the renderer reads.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct FlatBlockForm {
    elements: usize,
    block_bytes: usize,
    read: CodeRead,
    scale_read: String,
    min_read: Option<String>,
}

impl FlatBlockForm {
    /// The `ByteRun` form: whole-byte codes that are the value before the scale, no min.
    ///
    /// # Errors
    /// The property of `layout` the byte-run form does not cover.
    pub(super) fn plan(layout: &BlockLayout) -> Result<Self, SubBlockMatvecRefusal> {
        let codes = one_byte_codes(layout).map_err(SubBlockMatvecRefusal)?;
        Ok(Self {
            elements: usize::from(layout.elements),
            block_bytes: usize::from(layout.block_bytes),
            read: CodeRead::ByteRun { codes, signed: layout.element.code.sign == SignEncoding::TwosComplement },
            scale_read: typed_field_read(&layout.scale)?,
            min_read: None,
        })
    }

    /// The `Planes` form: one unit-scale block whose codes are read through the layout's planes.
    ///
    /// # Errors
    /// The property of `layout` the plane read does not cover.
    pub(super) fn plan_planes(layout: &BlockLayout) -> Result<Self, SubBlockMatvecRefusal> {
        plane_read_admitted(layout).map_err(SubBlockMatvecRefusal)?;
        Ok(Self {
            elements: usize::from(layout.elements),
            block_bytes: usize::from(layout.block_bytes),
            read: CodeRead::Planes { element: layout.element, multiplier: layout.multiplier, min_multiplier: layout.min_multiplier },
            scale_read: typed_field_read(&layout.scale)?,
            min_read: layout.min.as_ref().map(typed_field_read).transpose()?,
        })
    }

    /// The `Scalar` form: one lane owns `run_elements` consecutive weights of one float format, no
    /// scale.
    ///
    /// # Errors
    /// A run that is not whole bytes, or a layout with no Metal hardware type to load it as.
    pub(super) fn plan_scalar(layout: FloatLayout, run_elements: usize) -> Result<Self, SubBlockMatvecRefusal> {
        let width = usize::from(layout.width());
        require(run_elements > 0 && (run_elements * width).is_multiple_of(8), "a scalar run is whole bytes")?;
        let element = hardware_type(&layout).ok_or(SubBlockMatvecRefusal("a scalar float with a hardware type"))?;
        Ok(Self {
            elements: run_elements,
            block_bytes: run_elements * width / 8,
            read: CodeRead::Scalar { element },
            scale_read: String::new(),
            min_read: None,
        })
    }

    /// Renders the body between the preamble that declares `lane`, `weight_base`, `other_base`,
    /// `other_stride` and `sumf` and the shared combine and write tail.
    ///
    /// # Errors
    /// A fold the form's read has no meaning under: a scalar read has no scale to apply, and a
    /// scaled read has no plain product.
    pub(super) fn matvec_msl(&self, launch: &FlatLaunch, reduction_bound: &str, element_type: &str, fold: Fold) -> Result<String, SubBlockMatvecRefusal> {
        match (fold, self.read) {
            (Fold::Plain, CodeRead::Scalar { element }) => Ok(self.scalar_run_msl(launch, reduction_bound, element_type, element)),
            (Fold::Plain, _) => Err(SubBlockMatvecRefusal("a plain fold needs an unscaled scalar read")),
            (Fold::ScaleEachTerm, CodeRead::ByteRun { codes, signed }) if launch.lane_run.is_some() => {
                self.run_msl(launch, reduction_bound, element_type, codes, signed)
            }
            (Fold::ScaleEachTerm, _) if launch.lane_run.is_some() => Err(SubBlockMatvecRefusal("a lane run needs a whole-byte code read")),
            (Fold::ScaleEachTerm, _) => self.block_msl(launch, reduction_bound, element_type, fold),
        }
    }

    /// One lane reads consecutive codes from a block. Each decoded run serves
    /// all activation rows, and each activation run serves all output features.
    pub(super) fn multi_run_msl(
        &self,
        launch: &FlatLaunch,
        cap: usize,
        bound: &str,
    ) -> Result<String, SubBlockMatvecRefusal> {
        let CodeRead::ByteRun { codes, signed } = self.read else {
            return Err(SubBlockMatvecRefusal("a run requires whole-byte codes"));
        };
        let run = launch
            .lane_run
            .ok_or(SubBlockMatvecRefusal("missing lane run"))?;
        let per = run.lanes_per_block;
        let n = run.elements;
        let width = self.elements;
        require(
            per > 0
                && launch.lanes.is_multiple_of(per)
                && n * per == width
                && run.lane_stride == n
                && run.run_bytes == n
                && launch.simdgroups > 0,
            "consecutive lane runs covering a flat block",
        )?;
        let sweep = launch.lanes / per;
        let step = sweep * launch.simdgroups;
        let start = if launch.simdgroups > 1 {
            format!(" + sgitg * {sweep}u")
        } else {
            String::new()
        };
        let rows = launch.rows;
        let w = launch.weight;
        let x = launch.other;
        let stride = if launch.other_stride_is_one {
            ""
        } else {
            " * other_stride"
        };
        let cast = if signed { "char" } else { "uchar" };
        let bytes = self.block_bytes;
        let offset = codes.base_byte;
        let scale = &self.scale_read;
        let scalar = super::layout_render::accumulation_word();
        let mut source = format!("    int il = (int)(lane % {per}u) * {n};\n");
        // Compute the block-aligned bases once. Keep the original long
        // offsets even when the row starts beyond the 32-bit address range.
        for q in 0..rows {
            source.push_str(&format!(
                "    device const uchar *blocks{q} = in{w} + weight_base[{q}] / {width}L * {bytes}L;\n"
            ));
        }
        for s in 0..cap {
            source.push_str(&format!(
                "    device const {scalar} *acts{s} = in{x} + other_base[{s}] + (long)il{stride};\n"
            ));
        }
        // Each split visits the same sequence of blocks for every row.
        // Advance offsets instead of pointers so the final increment never
        // constructs a device pointer beyond the backing allocation.
        source.push_str(&format!(
            "    long first_block = long(lane / {per}u{start});\n\
             long weight_offset = first_block * {bytes}L;\n\
             long activation_offset = first_block * {width}L{stride};\n\
             long activation_step = {step}L * {width}L{stride};\n\
             for (long ib = first_block; ib < long({bound}) / {width}L; ib += {step}L) {{\n"
        ));
        // Literal row indices keep the accumulator and the reused activations
        // in registers. A dynamically indexed array can spill to private memory.
        // Packed vectors require only scalar alignment. In particular the
        // code plane may follow a two-byte scale in a 34-byte block.
        let vectors = launch.other_stride_is_one && n.is_multiple_of(4);
        for s in 0..cap {
            if vectors {
                for j in (0..n).step_by(4) {
                    source.push_str(&format!(
                        "        {scalar}4 a{s}_{j} = {scalar}4(*(device const packed_{scalar}4 *)(acts{s} + activation_offset + {j}));\n"
                    ));
                }
                continue;
            }
            for j in 0..n {
                source.push_str(&format!(
                    "        {scalar} a{s}_{j} = acts{s}[activation_offset + {j}L{stride}];\n"
                ));
            }
        }
        for q in 0..rows {
            source.push_str(&format!(
                "        {{\n            device const uchar *blk = blocks{q} + weight_offset;\n            {scalar} d = {scale};\n"
            ));
            for j in (0..n).step_by(if vectors { 4 } else { 1 }) {
                if vectors {
                    source.push_str(&format!(
                        "            {scalar}4 v{j} = {scalar}4(*(device const packed_{cast}4 *)(blk + {offset} + il + {j}));\n"
                    ));
                    continue;
                }
                source.push_str(&format!(
                    "            {scalar} v{j} = ({scalar})(({cast})blk[{offset} + il + {j}]);\n"
                ));
            }
            for s in 0..cap {
                source.push_str("            {\n                ");
                source.push_str(scalar);
                source.push_str(" sumq = 0.0f;\n");
                for j in (0..n).step_by(if vectors { 4 } else { 1 }) {
                    if vectors {
                        source.push_str(&format!("                sumq += dot(v{j}, a{s}_{j});\n"));
                    } else {
                        source.push_str(&format!("                sumq += v{j} * a{s}_{j};\n"));
                    }
                }
                source.push_str(&format!(
                    "                sumf[{s}][{q}] += sumq * d;\n            }}\n"
                ));
            }
            source.push_str("        }\n");
        }
        source.push_str(&format!(
            "        weight_offset += {step}L * {bytes}L;\n\
                     activation_offset += activation_step;\n    }}\n"
        ));
        Ok(source)
    }

    fn run_msl(&self, launch: &FlatLaunch, reduction_bound: &str, element_type: &str, codes: ByteCodes, signed: bool) -> Result<String, SubBlockMatvecRefusal> {
        let FlatLaunch { rows, lanes, simdgroups, weight, other, other_stride_is_one, lane_run } = *launch;
        let run = lane_run.ok_or(SubBlockMatvecRefusal("a run fold needs a lane run"))?;
        let (elements, block_bytes) = (self.elements, self.block_bytes);
        require(run.elements * run.lanes_per_block == elements && run.lane_stride == run.elements, "a lane run of consecutive elements")?;
        require(run.run_bytes == run.elements && lanes.is_multiple_of(run.lanes_per_block), "one byte per code and whole lanes per block")?;
        let (per_block, run_elements) = (run.lanes_per_block, run.elements);
        let sweep = lanes / per_block;
        let step = sweep * simdgroups;
        let cast = if signed { "char" } else { "uchar" };
        let acts_stride = if other_stride_is_one { String::new() } else { String::from(" * other_stride") };
        let first = if simdgroups > 1 { format!("(int)(lane / {per_block}u + sgitg * {sweep}u)") } else { format!("(int)(lane / {per_block}u)") };
        let mut source = String::new();
        source.push_str(&format!("    int blocks = (int){reduction_bound} / {elements};\n"));
        source.push_str(&format!("    int ib_first = {first};\n    int il = (int)(lane % {per_block}u);\n    int ib_step = {step};\n"));
        source.push_str(&format!("    long blk_step = (long)ib_step * {block_bytes};\n"));
        source.push_str(&format!("    device const uchar *blk_ptr[{rows}];\n"));
        source.push_str(&format!(
            "    for (int q = 0; q < {rows}; ++q) {{\n        blk_ptr[q] = in{weight} + ((long)((int)weight_base[q] / {elements}) + (long)ib_first) * {block_bytes};\n    }}\n"
        ));
        source.push_str(&format!("    {element_type} acts[{run_elements}];\n"));
        source.push_str(&format!("    long acts_step = (long)ib_step * {elements}{acts_stride};\n"));
        source.push_str(&format!(
            "    device const {element_type} *acts_row = in{other} + other_base[0] + ((long)ib_first * {elements} + (long)il * {run_elements}){acts_stride};\n"
        ));
        source.push_str("    for (int ib = ib_first; ib < blocks; ib += ib_step) {\n");
        source.push_str(&format!("        for (int j = 0; j < {run_elements}; ++j) {{\n"));
        source.push_str(if other_stride_is_one { "            acts[j] = acts_row[j];\n" } else { "            acts[j] = acts_row[(long)j * other_stride];\n" });
        source.push_str("        }\n");
        source.push_str(&format!("        for (int q = 0; q < {rows}; ++q) {{\n            device const uchar *blk = blk_ptr[q];\n"));
        source.push_str(&format!(
            "            float d = {};\n            device const uchar *{levels} = blk + {base} + il * {run_elements};\n            float sumq = 0.0f;\n            for (uint j = 0u; j < {run_elements}u; ++j) {{\n                sumq += (float)(({cast}){levels}[j]) * acts[j];\n            }}\n            sumf[q] = sumf[q] + sumq * d;\n        }}\n",
            self.scale_read,
            levels = FLAT_BLOCK_LEVELS_MARKER,
            base = codes.base_byte,
        ));
        source.push_str(&format!("        for (int q = 0; q < {rows}; ++q) {{ blk_ptr[q] += blk_step; }}\n"));
        source.push_str("        acts_row += acts_step;\n    }\n");
        Ok(source)
    }

    fn scalar_run_msl(&self, launch: &FlatLaunch, reduction_bound: &str, element_type: &str, pointer_type: &str) -> String {
        let FlatLaunch { rows, lanes, simdgroups, weight, other, other_stride_is_one, .. } = *launch;
        let run = self.elements;
        let mut source = String::new();
        source.push_str(&format!("    int blocks = (int){reduction_bound} / {run};\n"));
        source.push_str(&block_walk_start(lanes, simdgroups));
        source.push_str(&format!("    long blk_step = (long)ib_step * {run};\n"));
        source.push_str(&format!("    device const {pointer_type} *blk_ptr[{rows}];\n"));
        source.push_str(&format!(
            "    for (int q = 0; q < {rows}; ++q) {{\n        blk_ptr[q] = (device const {pointer_type} *)in{weight} + (long)weight_base[q] + (long)ib_first * {run};\n    }}\n"
        ));
        source.push_str(&format!("    {element_type} acts[{run}];\n"));
        let acts_stride = if other_stride_is_one { String::new() } else { String::from(" * other_stride") };
        source.push_str(&format!("    long acts_step = (long)ib_step * {run}{acts_stride};\n"));
        source.push_str(&format!("    device const {element_type} *acts_row = in{other} + other_base[0] + (long)ib_first * {run}{acts_stride};\n"));
        source.push_str("    for (int ib = ib_first; ib < blocks; ib += ib_step) {\n");
        source.push_str(&format!("        for (int j = 0; j < {run}; ++j) {{\n"));
        source.push_str(if other_stride_is_one { "            acts[j] = acts_row[j];\n" } else { "            acts[j] = acts_row[(long)j * other_stride];\n" });
        source.push_str("        }\n");
        source.push_str(&format!("        for (int q = 0; q < {rows}; ++q) {{\n            device const {pointer_type} *blk = blk_ptr[q];\n"));
        source.push_str(&format!(
            "            float result = 0.0f;\n            for (uint j = 0u; j < {run}u; ++j) {{\n                result += (float)blk[j] * acts[j];\n            }}\n            sumf[q] = sumf[q] + result;\n        }}\n"
        ));
        source.push_str(&format!("        for (int q = 0; q < {rows}; ++q) {{ blk_ptr[q] += blk_step; }}\n"));
        source.push_str("        acts_row += acts_step;\n    }\n");
        source
    }

    fn block_msl(&self, launch: &FlatLaunch, reduction_bound: &str, element_type: &str, fold: Fold) -> Result<String, SubBlockMatvecRefusal> {
        let FlatLaunch { rows, lanes, simdgroups, weight, other, other_stride_is_one, .. } = *launch;
        let (elements, block_bytes) = (self.elements, self.block_bytes);
        let mut source = String::new();
        source.push_str(&format!("    int blocks = (int){reduction_bound} / {elements};\n"));
        source.push_str(&block_walk_start(lanes, simdgroups));
        source.push_str(&format!("    long blk_step = (long)ib_step * {block_bytes};\n"));
        source.push_str(&format!("    device const uchar *blk_ptr[{rows}];\n"));
        source.push_str(&format!("    for (int q = 0; q < {rows}; ++q) {{\n"));
        source.push_str(&format!(
            "        blk_ptr[q] = in{weight} + ((long)((int)weight_base[q] / {elements}) + (long)ib_first) * {block_bytes};\n"
        ));
        source.push_str("    }\n");
        source.push_str(&format!("    {element_type} acts[{elements}];\n"));
        if other_stride_is_one {
            source.push_str(&format!("    long acts_step = (long)ib_step * {elements};\n"));
            source.push_str(&format!(
                "    device const {element_type} *acts_row = in{other} + other_base[0] + (long)ib_first * {elements};\n"
            ));
        } else {
            source.push_str(&format!("    long acts_step = (long)ib_step * {elements} * other_stride;\n"));
            source.push_str(&format!(
                "    device const {element_type} *acts_row = in{other} + other_base[0] + (long)ib_first * {elements} * other_stride;\n"
            ));
        }
        source.push_str("    for (int ib = ib_first; ib < blocks; ib += ib_step) {\n");
        source.push_str(&format!("        for (int j = 0; j < {elements}; ++j) {{\n"));
        if other_stride_is_one {
            source.push_str("            acts[j] = acts_row[j];\n");
        } else {
            source.push_str("            acts[j] = acts_row[(long)j * other_stride];\n");
        }
        source.push_str("        }\n");
        source.push_str(&format!("        for (int q = 0; q < {rows}; ++q) {{\n"));
        source.push_str("            device const uchar *blk = blk_ptr[q];\n");
        match fold {
            Fold::ScaleEachTerm => source.push_str(&self.scale_each_term()?),
            Fold::Plain => return Err(SubBlockMatvecRefusal("a plain fold has no scaled block body")),
        }
        source.push_str("        }\n");
        source.push_str(&format!("        for (int q = 0; q < {rows}; ++q) {{ blk_ptr[q] += blk_step; }}\n"));
        source.push_str("        acts_row += acts_step;\n    }\n");
        Ok(source)
    }

    fn scale_each_term(&self) -> Result<String, SubBlockMatvecRefusal> {
        match self.read {
            CodeRead::ByteRun { codes, signed } => Ok(self.byte_run_terms(codes, signed)),
            CodeRead::Planes { element, multiplier, min_multiplier } => Ok(self.plane_terms(&element, multiplier, min_multiplier)),
            CodeRead::Scalar { .. } => Err(SubBlockMatvecRefusal("a scalar read has no scale to apply")),
        }
    }

    fn plane_terms(&self, element: &Coded, multiplier: i16, min_multiplier: i8) -> String {
        let elements = self.elements;
        let (assembly, code) = coded_assembly(element, "j", "raw");
        let mut source = format!("            float d = {};\n", self.scale_read);
        if let Some(min_read) = &self.min_read {
            source.push_str(&format!("            float minimum = {min_read};\n"));
        }
        source.push_str(&format!(
            "            device const uchar *block = blk;\n            float result = 0.0f;\n            for (uint j = 0u; j < {elements}u; ++j) {{\n{assembly}"
        ));
        source.push_str(&format!("                float value = (({multiplier}.0f * (float){code}) - {}.0f) * d;\n", element.bias));
        if self.min_read.is_some() {
            source.push_str(&format!("                value = value + ({min_multiplier}.0f * minimum);\n"));
        }
        source.push_str("                result += value * acts[j];\n            }\n            sumf[q] = sumf[q] + result;\n");
        source
    }

    fn byte_run_terms(&self, codes: ByteCodes, signed: bool) -> String {
        let cast = if signed { "char" } else { "uchar" };
        let (elements, base) = (self.elements, codes.base_byte);
        format!(
            "            float d = {};\n\
             \x20           device const uchar *{levels} = blk + {base};\n\
             \x20           float result = 0.0f;\n\
             \x20           for (uint j = 0u; j < {elements}u; ++j) {{\n\
             \x20               result += d * (float)(({cast}){levels}[j]) * acts[j];\n\
             \x20           }}\n\
             \x20           sumf[q] = sumf[q] + result;\n",
            self.scale_read,
            levels = FLAT_BLOCK_LEVELS_MARKER,
        )
    }
}

#[cfg(test)]
mod tests {
    use proxima_numeric::block_layout::BlockLayout;
    use proxima_numeric::decode::decode_blocks;
    use proxima_numeric::float_layout::FloatLayout;
    use proxima_numeric::format::NumericFormat;

    use proxima_numeric::lane_run::LaneRun;

    use super::{FlatBlockForm, FlatLaunch, Fold};
    use crate::msl::EmitKnobs;

    fn render(layout: &BlockLayout) -> String {
        FlatBlockForm::plan(layout)
            .expect("the layout has a flat-block form")
            .matvec_msl(
                &FlatLaunch { rows: 4, lanes: 32, simdgroups: 1, weight: 0, other: 1, other_stride_is_one: true, lane_run: None },
                "u.reduction_total",
                "float",
                Fold::ScaleEachTerm,
            )
            .expect("a scaled byte-run form renders under the scale fold")
    }

    #[test]
    fn q8_0_renders_from_its_layout_one_block_per_lane() {
        let source = render(&BlockLayout::Q8_0);
        assert!(source.contains("(long)ib_first) * 34;"), "{source}");
        assert!(source.contains("blk + 2;") && source.contains("(char)flat_block_levels[j]"), "{source}");
        assert!(source.contains("int ib_step = 32;"), "{source}");
    }

    const Q8_0_BODY: &str = "    int blocks = (int)u.reduction_total / 32;
    int ib_first = (int)lane;
    int ib_step = 32;
    long blk_step = (long)ib_step * 34;
    device const uchar *blk_ptr[4];
    for (int q = 0; q < 4; ++q) {
        blk_ptr[q] = in0 + ((long)((int)weight_base[q] / 32) + (long)ib_first) * 34;
    }
    float acts[32];
    long acts_step = (long)ib_step * 32;
    device const float *acts_row = in1 + other_base[0] + (long)ib_first * 32;
    for (int ib = ib_first; ib < blocks; ib += ib_step) {
        for (int j = 0; j < 32; ++j) {
            acts[j] = acts_row[j];
        }
        for (int q = 0; q < 4; ++q) {
            device const uchar *blk = blk_ptr[q];
            float d = (float)(*(device const half *)(blk + 0u));
            device const uchar *flat_block_levels = blk + 2;
            float result = 0.0f;
            for (uint j = 0u; j < 32u; ++j) {
                result += d * (float)((char)flat_block_levels[j]) * acts[j];
            }
            sumf[q] = sumf[q] + result;
        }
        for (int q = 0; q < 4; ++q) { blk_ptr[q] += blk_step; }
        acts_row += acts_step;
    }
";

    #[test]
    fn q8_0_text_is_the_text_rendered_before_code_read_existed() {
        assert_eq!(render(&BlockLayout::Q8_0), Q8_0_BODY);
    }

    fn render_planes(layout: &BlockLayout) -> String {
        FlatBlockForm::plan_planes(layout)
            .expect("the layout has a plane-read form")
            .matvec_msl(
                &FlatLaunch { rows: 4, lanes: 32, simdgroups: 1, weight: 0, other: 1, other_stride_is_one: true, lane_run: None },
                "u.reduction_total",
                "float",
                Fold::ScaleEachTerm,
            )
            .expect("a plane-read form renders under the scale fold")
    }

    fn position(source: &str, needle: &str) -> usize {
        source.find(needle).unwrap_or_else(|| panic!("`{needle}` missing from\n{source}"))
    }

    const F16_BYTES: &str = "(float)(*(device const half *)(blk + ";

    #[test]
    fn q5_0_hoists_scale_and_reads_both_planes_with_the_bias() {
        let source = render_planes(&BlockLayout::Q5_0);
        let scale = position(&source, &format!("float d = {F16_BYTES}0u));"));
        assert!(scale < position(&source, "for (uint j = 0u; j < 32u; ++j)"), "{source}");
        assert!(source.contains("uint raw_low_address = 48u;") && source.contains("uint raw_high_address = 16u;"), "{source}");
        assert!(source.contains("(raw_low | (raw_high << 4u))"), "{source}");
        assert!(source.contains("- 16.0f) * d;") && !source.contains("minimum"), "{source}");
        assert!(source.contains("* 22;"), "{source}");
    }

    #[test]
    fn q5_1_hoists_scale_and_min_and_reads_both_planes() {
        let source = render_planes(&BlockLayout::Q5_1);
        let loop_start = position(&source, "for (uint j = 0u; j < 32u; ++j)");
        assert!(position(&source, &format!("float d = {F16_BYTES}0u));")) < loop_start, "{source}");
        assert!(position(&source, &format!("float minimum = {F16_BYTES}2u));")) < loop_start, "{source}");
        assert!(source.contains("uint raw_low_address = 64u;") && source.contains("uint raw_high_address = 32u;"), "{source}");
        assert!(source.contains("value = value + (1.0f * minimum);"), "{source}");
        assert!(source.contains("- 0.0f) * d;") && source.contains("* 24;"), "{source}");
    }

    #[test]
    fn q4_1_hoists_scale_and_min_and_reads_one_plane() {
        let source = render_planes(&BlockLayout::Q4_1);
        let loop_start = position(&source, "for (uint j = 0u; j < 32u; ++j)");
        assert!(position(&source, &format!("float d = {F16_BYTES}0u));")) < loop_start, "{source}");
        assert!(position(&source, &format!("float minimum = {F16_BYTES}2u));")) < loop_start, "{source}");
        assert!(source.contains("uint raw_low_address = 32u;") && !source.contains("raw_high"), "{source}");
        assert!(source.contains("value = value + (1.0f * minimum);") && source.contains("* 20;"), "{source}");
    }

    #[test]
    fn plane_read_refuses_what_has_its_own_body() {
        for layout in [BlockLayout::Q4_K, BlockLayout::Q6_K, BlockLayout::Q8_0] {
            assert!(FlatBlockForm::plan_planes(&layout).is_err(), "{layout:?} is not a plane-read layout");
        }
    }

    fn f16_bytes(bits: u16) -> [u8; 2] {
        bits.to_le_bytes()
    }

    fn qh_bytes() -> [u8; 4] {
        0x8009_8019u32.to_le_bytes()
    }

    fn qs_bytes() -> [u8; 16] {
        core::array::from_fn(|index| ((index as u8) << 4) | (15 - index as u8))
    }

    fn decode(format: &NumericFormat, block: &[u8]) -> Vec<f32> {
        let mut values = vec![0.0f32; 32];
        decode_blocks(format, block, &mut values).expect("the block decodes");
        values
    }

    /// No host evaluator of MSL exists in this tree, so the arithmetic the body emits is asserted
    /// through proxima-numeric's decoder: the body renders `element_msl`'s expression over the same
    /// `BlockLayout`, and the decoder is the oracle for that expression.
    #[test]
    fn q5_0_design_worked_example_block_decodes_to_the_32_hand_derived_values() {
        let block: Vec<u8> = [&f16_bytes(0x2C00)[..], &qh_bytes()[..], &qs_bytes()[..]].concat();
        assert_eq!(block.iter().map(|byte| format!("{byte:02X}")).collect::<Vec<_>>().join(" "), "00 2C 19 80 09 80 0F 1E 2D 3C 4B 5A 69 78 87 96 A5 B4 C3 D2 E1 F0");
        let expected = [
            0.9375, -0.125, -0.1875, 0.75, 0.6875, -0.375, -0.4375, -0.5, -0.5625, -0.625, -0.6875, -0.75, -0.8125, -0.875, -0.9375, 0.0, 0.0, -0.9375, -0.875, 0.1875,
            -0.75, -0.6875, -0.625, -0.5625, -0.5, -0.4375, -0.375, -0.3125, -0.25, -0.1875, -0.125, 0.9375,
        ];
        assert_eq!(decode(&NumericFormat::Block(BlockLayout::Q5_0), &block), expected);
    }

    #[test]
    fn q5_1_block_decodes_to_code_times_scale_plus_min() {
        let block: Vec<u8> = [&f16_bytes(0x2C00)[..], &f16_bytes(0xB800)[..], &qh_bytes()[..], &qs_bytes()[..]].concat();
        let high_bits = 0x8009_8019u32;
        let expected: Vec<f32> = (0..32u32)
            .map(|index| {
                let low = if index < 16 { 15 - index } else { index - 16 };
                let code = low | (((high_bits >> index) & 1) << 4);
                code as f32 * 0.0625 - 0.5
            })
            .collect();
        assert_eq!(decode(&NumericFormat::Block(BlockLayout::Q5_1), &block), expected);
    }

    #[test]
    fn q4_1_block_decodes_to_code_times_scale_plus_min() {
        let block: Vec<u8> = [&f16_bytes(0x2C00)[..], &f16_bytes(0xB800)[..], &qs_bytes()[..]].concat();
        let expected: Vec<f32> = (0..32u32).map(|index| (if index < 16 { 15 - index } else { index - 16 }) as f32 * 0.0625 - 0.5).collect();
        assert_eq!(decode(&NumericFormat::Block(BlockLayout::Q4_1), &block), expected);
    }

    #[test]
    fn layouts_with_sub_blocks_or_narrow_codes_are_refused_by_property() {
        for layout in [BlockLayout::Q4_0, BlockLayout::Q5_0, BlockLayout::Q4_1, BlockLayout::Q4_K, BlockLayout::Q6_K] {
            assert!(FlatBlockForm::plan(&layout).is_err(), "{layout:?} has no flat-block form");
        }
    }

    #[test]
    fn moving_the_first_code_one_byte_changes_the_rendered_kernel() {
        let mut moved = BlockLayout::Q8_0;
        moved.element.low.base_bits += 8;
        assert_ne!(render(&BlockLayout::Q8_0), render(&moved));
    }

    fn render_scalar(layout: FloatLayout) -> String {
        FlatBlockForm::plan_scalar(layout, 8)
            .expect("an eight-element run of a 16-bit float is whole bytes")
            .matvec_msl(
                &FlatLaunch { rows: 4, lanes: 32, simdgroups: 1, weight: 0, other: 1, other_stride_is_one: true, lane_run: None },
                "u.reduction_total",
                "float",
                Fold::Plain,
            )
            .expect("an unscaled scalar form renders under the plain fold")
    }

    #[test]
    fn f16_run_body_reads_eight_native_halves_per_lane_with_no_scale() {
        let source = render_scalar(FloatLayout::F16);
        assert!(source.contains("int blocks = (int)u.reduction_total / 8;"), "{source}");
        assert!(source.contains("device const half *blk_ptr[4];"), "{source}");
        assert!(source.contains("blk_ptr[q] = (device const half *)in0 + (long)weight_base[q] + (long)ib_first * 8;"), "{source}");
        assert!(source.contains("result += (float)blk[j] * acts[j];"), "{source}");
        assert!(source.contains("long blk_step = (long)ib_step * 8;"), "{source}");
        assert!(!source.contains("float d = "), "{source}");
    }

    #[test]
    fn bf16_run_body_reads_eight_native_bfloats_per_lane_through_a_cast_run_pointer() {
        let source = render_scalar(FloatLayout::BF16);
        assert!(source.contains("device const bfloat *blk_ptr[4];"), "{source}");
        assert!(source.contains("blk_ptr[q] = (device const bfloat *)in0 + (long)weight_base[q] + (long)ib_first * 8;"), "{source}");
        assert!(source.contains("long blk_step = (long)ib_step * 8;"), "{source}");
        assert!(source.contains("result += (float)blk[j] * acts[j];"), "{source}");
        assert!(!source.contains("bf16_element"), "{source}");
        assert!(!source.contains("uchar"), "{source}");
        assert!(!source.contains("<< 8"), "{source}");
    }

    fn split_launch(simdgroups: usize) -> FlatLaunch {
        FlatLaunch { rows: 2, lanes: 32, simdgroups, weight: 0, other: 1, other_stride_is_one: true, lane_run: None }
    }

    #[test]
    fn two_simdgroups_offset_the_block_walk_by_sgitg_in_the_block_body() {
        let source = FlatBlockForm::plan(&BlockLayout::Q8_0)
            .expect("q8_0 form")
            .matvec_msl(&split_launch(2), "u.reduction_total", "float", Fold::ScaleEachTerm)
            .expect("q8_0 renders under the scale fold");
        assert!(source.contains("    int ib_first = (int)(lane + sgitg * 32u);\n    int ib_step = 64;\n"), "{source}");
        assert!(!source.contains("int ib_first = (int)lane;"), "{source}");
    }

    #[test]
    fn four_simdgroups_offset_the_block_walk_by_sgitg_in_the_scalar_run_body() {
        let source = FlatBlockForm::plan_scalar(FloatLayout::F16, 8)
            .expect("f16 run")
            .matvec_msl(&split_launch(4), "u.reduction_total", "float", Fold::Plain)
            .expect("f16 renders under the plain fold");
        assert!(source.contains("    int ib_first = (int)(lane + sgitg * 32u);\n    int ib_step = 128;\n"), "{source}");
        assert!(source.contains("long blk_step = (long)ib_step * 8;"), "{source}");
    }

    #[test]
    fn one_simdgroup_emits_the_unsplit_block_walk_in_both_bodies() {
        let block = FlatBlockForm::plan(&BlockLayout::Q8_0)
            .expect("q8_0 form")
            .matvec_msl(&split_launch(1), "u.reduction_total", "float", Fold::ScaleEachTerm)
            .expect("q8_0 renders under the scale fold");
        let scalar = FlatBlockForm::plan_scalar(FloatLayout::BF16, 8)
            .expect("bf16 run")
            .matvec_msl(&split_launch(1), "u.reduction_total", "float", Fold::Plain)
            .expect("bf16 renders under the plain fold");
        for source in [block, scalar] {
            assert!(source.contains("    int ib_first = (int)lane;\n    int ib_step = 32;\n"), "{source}");
            assert!(!source.contains("sgitg"), "{source}");
        }
    }

    #[test]
    fn a_fold_the_read_has_no_meaning_under_is_refused() {
        let launch = FlatLaunch { rows: 4, lanes: 32, simdgroups: 1, weight: 0, other: 1, other_stride_is_one: true, lane_run: None };
        let scalar = FlatBlockForm::plan_scalar(FloatLayout::F16, 8).expect("f16 run");
        assert!(scalar.matvec_msl(&launch, "u.reduction_total", "float", Fold::ScaleEachTerm).is_err());
        let scaled = FlatBlockForm::plan(&BlockLayout::Q8_0).expect("q8_0 form");
        assert!(scaled.matvec_msl(&launch, "u.reduction_total", "float", Fold::Plain).is_err());
    }

    #[test]
    fn a_run_that_is_not_whole_bytes_is_refused() {
        assert!(FlatBlockForm::plan_scalar(FloatLayout::E2M1, 3).is_err());
        assert!(FlatBlockForm::plan_scalar(FloatLayout::F16, 0).is_err());
    }

    /// design 9.4: eight consecutive weights, little-endian, decoded by the host and compared to the
    /// hand-derived values bitwise; the body reads the same two bytes as `half`, so the host decode
    /// is the oracle for what a lane loads.
    #[test]
    fn f16_design_worked_example_run_decodes_to_the_eight_hand_derived_values() {
        let bytes: [u8; 16] = [0x00, 0x3C, 0x00, 0xBC, 0x00, 0x38, 0x01, 0x00, 0xFF, 0x7B, 0x00, 0xC4, 0x55, 0x35, 0x00, 0x04];
        let mut values = [0.0f32; 8];
        proxima_gguf::quant::f16::dequantize(&bytes, &mut values).expect("eight whole f16 elements");
        let expected = [1.0f32, -1.0, 0.5, 1.0 / 16_777_216.0, 65504.0, -4.0, (1.0 + 341.0 / 1024.0) * 0.25, 1.0 / 16_384.0];
        let bits = |row: &[f32]| row.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&values), bits(&expected));
    }

    #[test]
    fn bf16_design_worked_example_row_decodes_to_the_three_hand_derived_values() {
        let bytes: [u8; 6] = [0x80, 0x3F, 0x00, 0xC0, 0xAB, 0x3E];
        let mut values = [0.0f32; 3];
        proxima_gguf::quant::bf16::dequantize(&bytes, &mut values).expect("three whole bf16 elements");
        let expected = [1.0f32, -2.0, (1.0 + 43.0 / 128.0) * 0.25];
        let bits = |row: &[f32]| row.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&values), bits(&expected));
    }

    fn run_launch(simdgroups: usize, run: Option<LaneRun>) -> FlatLaunch {
        FlatLaunch { rows: 4, lanes: 32, simdgroups, weight: 0, other: 1, other_stride_is_one: true, lane_run: run }
    }

    fn render_run(simdgroups: usize) -> String {
        let knobs = EmitKnobs::default().with_packed_lane_run_bytes(8);
        let run = LaneRun::derive(&BlockLayout::Q8_0, knobs.packed_lane_run_bytes);
        FlatBlockForm::plan(&BlockLayout::Q8_0)
            .expect("q8_0 form")
            .matvec_msl(&run_launch(simdgroups, run), "u.reduction_total", "float", Fold::ScaleEachTerm)
            .expect("a byte-code lane run renders under the run fold")
    }

    #[test]
    fn q8_0_run_body_loads_eight_activations_and_scales_once_per_run() {
        let source = render_run(1);
        for needle in [
            "int ib_first = (int)(lane / 4u);",
            "int il = (int)(lane % 4u);",
            "int ib_step = 8;",
            "float acts[8];",
            "long acts_step = (long)ib_step * 32;",
            "((long)ib_first * 32 + (long)il * 8)",
            "device const uchar *flat_block_levels = blk + 2 + il * 8;",
            "sumq += (float)((char)flat_block_levels[j]) * acts[j];",
            "sumf[q] = sumf[q] + sumq * d;",
        ] {
            assert!(source.contains(needle), "`{needle}` missing from\n{source}");
        }
        assert!(!source.contains("float acts[32]") && !source.contains("result += d *"), "{source}");
    }

    #[test]
    fn multi_run_advances_by_a_complete_split_wave() {
        let run = LaneRun::derive(&BlockLayout::Q8_0, 8);
        let form = FlatBlockForm::plan(&BlockLayout::Q8_0).expect("byte layout");
        let mut launch = run_launch(2, run);
        for contiguous in [true, false] {
            launch.other_stride_is_one = contiguous;
            let source = form.multi_run_msl(&launch, 3, "u.reduction_total").expect("multi-row run");
            assert!(source.contains("first_block = long(lane / 4u + sgitg * 8u)"));
            assert!(source.contains("weight_offset += 16L * 34L"));
            assert!(source.contains("activation_offset += activation_step"));
            let stride = if contiguous { "" } else { " * other_stride" };
            assert!(source.contains(&format!("activation_step = 16L * 32L{stride};")));
            assert!(!source.contains("ib * 34L"));
        }
    }

    #[test]
    fn q8_0_run_body_offsets_the_walk_by_sgitg_per_simdgroup() {
        let source = render_run(2);
        assert!(source.contains("int ib_first = (int)(lane / 4u + sgitg * 8u);"), "{source}");
        assert!(source.contains("int ib_step = 16;"), "{source}");
    }

    #[test]
    fn a_lane_run_on_a_plane_read_or_a_run_that_is_not_consecutive_is_refused() {
        let run = LaneRun::derive(&BlockLayout::Q8_0, 8);
        let planes = FlatBlockForm::plan_planes(&BlockLayout::Q5_0).expect("q5_0 plane form");
        assert!(planes.matvec_msl(&run_launch(1, run), "u.reduction_total", "float", Fold::ScaleEachTerm).is_err());
        let nibble_run = LaneRun::derive(&BlockLayout::Q4_0, 8);
        let bytes = FlatBlockForm::plan(&BlockLayout::Q8_0).expect("q8_0 form");
        assert!(bytes.matvec_msl(&run_launch(1, nibble_run), "u.reduction_total", "float", Fold::ScaleEachTerm).is_err());
    }

    #[test]
    fn knob_at_zero_renders_exactly_the_one_block_per_lane_body() {
        let knobs = EmitKnobs::default().with_packed_lane_run_bytes(0);
        let run = LaneRun::derive(&BlockLayout::Q8_0, knobs.packed_lane_run_bytes);
        assert_eq!(run, None, "a zero run is the switch being off");
        let source = FlatBlockForm::plan(&BlockLayout::Q8_0)
            .expect("q8_0 form")
            .matvec_msl(&run_launch(1, run), "u.reduction_total", "float", Fold::ScaleEachTerm)
            .expect("q8_0 renders under the scale fold");
        assert_eq!(source, Q8_0_BODY);
    }

    /// Worked example (algorithm-development, derived by hand before the renderer was written).
    ///
    /// One Q8_0 row, K = 64, two 34-byte blocks. Block 0: d = 0.5, codes q_j = j - 16. Block 1:
    /// d = 0.25, codes q_j = 15 - j. Activations y_k = (k mod 4) - 1, so every run of 8 sees
    /// -1, 0, 1, 2, -1, 0, 1, 2. Everything is a small integer or a dyadic, exact in f32.
    ///
    /// Plain dot product: block 0 = 0.5 * (-40 - 8 + 24 + 56) = 16; block 1 = 0.25 * (36 + 4 - 28 - 60) = -12; total 4.
    ///
    /// Lane l owns block l/4, code bytes 8*(l%4)..+8 (blk + 2 + il*8) and y[32*block + 8*il ..+8]:
    ///
    /// | lane | block | q values | sumq = sum q*y | d | sumf = sumq*d |
    /// |---|---|---|---|---|---|
    /// | 0 | 0 | -16..-9 | 16+0-14-26+12+0-10-18 = -40 | 0.5 | -20 |
    /// | 1 | 0 | -8..-1 | 8+0-6-10+4+0-2-2 = -8 | 0.5 | -4 |
    /// | 2 | 0 | 0..7 | 0+0+2+6-4+0+6+14 = 24 | 0.5 | 12 |
    /// | 3 | 0 | 8..15 | -8+0+10+22-12+0+14+30 = 56 | 0.5 | 28 |
    /// | 4 | 1 | 15..8 | -15+0+13+24-11+0+9+16 = 36 | 0.25 | 9 |
    /// | 5 | 1 | 7..0 | -7+0+5+8-3+0+1+0 = 4 | 0.25 | 1 |
    /// | 6 | 1 | -1..-8 | 1+0-3-8+5+0-7-16 = -28 | 0.25 | -7 |
    /// | 7 | 1 | -9..-16 | 9+0-11-24+13+0-15-32 = -60 | 0.25 | -15 |
    ///
    /// Sum of the 8 lanes: (-20 - 4 + 12 + 28) + (9 + 1 - 7 - 15) = 16 + (-12) = 4, equal to the
    /// dot product. Lanes 8..31 start at block >= 2 and own nothing. No MSL interpreter exists in
    /// this tree, so this simulates the index arithmetic the rendered constants name (`lane / 4`,
    /// `lane % 4`, `blk + 2 + il * 8`, `ib_first * 32 + il * 8`) from the derived `LaneRun`.
    #[test]
    fn q8_0_run_worked_example_eight_lane_partials_sum_to_the_hand_derived_dot_product() {
        let run = LaneRun::derive(&BlockLayout::Q8_0, 8).expect("q8_0 derives a run of 8 bytes");
        let (block_bytes, elements, code_base) = (34usize, 32usize, 2usize);
        let mut row = Vec::new();
        for (scale_bits, code_of) in [(0x3800u16, (|index: i32| index - 16) as fn(i32) -> i32), (0x3400u16, |index: i32| 15 - index)] {
            row.extend_from_slice(&scale_bits.to_le_bytes());
            row.extend((0..32).map(|index| code_of(index) as i8 as u8));
        }
        assert_eq!(row.len(), 2 * block_bytes);
        let acts: Vec<f32> = (0..64).map(|index| (index % 4) as f32 - 1.0).collect();
        let scale_of = |block: usize| if block == 0 { 0.5f32 } else { 0.25f32 };
        let blocks = 2usize;
        let sweep = 32 / run.lanes_per_block;
        let partials: Vec<f32> = (0..32usize)
            .map(|lane| {
                let (first, lane_in_block) = (lane / run.lanes_per_block, lane % run.lanes_per_block);
                (first..blocks).step_by(sweep).map(|block| {
                    let codes = &row[block * block_bytes + code_base + lane_in_block * run.elements..][..run.elements];
                    let window = &acts[block * elements + lane_in_block * run.elements..][..run.elements];
                    let sumq: f32 = codes.iter().zip(window).map(|(&code, &act)| f32::from(code as i8) * act).sum();
                    sumq * scale_of(block)
                }).sum()
            })
            .collect();
        assert_eq!(&partials[..8], &[-20.0, -4.0, 12.0, 28.0, 9.0, 1.0, -7.0, -15.0]);
        assert!(partials[8..].iter().all(|&partial| partial == 0.0), "lanes past the last block own nothing");
        assert_eq!(partials.iter().sum::<f32>(), 4.0);
    }

    #[test]
    fn moving_the_scale_field_changes_the_rendered_kernel() {
        let mut moved = BlockLayout::Q8_0;
        moved.scale.byte_offset = 2;
        assert_ne!(render(&BlockLayout::Q8_0), render(&moved));
    }
}
