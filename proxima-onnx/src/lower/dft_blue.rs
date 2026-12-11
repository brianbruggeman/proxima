//! pocketfft's `fftblue` (pocketfft_hdronly.h:2413-2490): a transform of any length as a
//! convolution with a chirp, run by two packed plans of the padded length. The chirp `bk`, its
//! scaled padded transform `bkf` and every plan are the same pass builder over `Op::Input`
//! leaves; only the pointwise products and the zero pad are built here.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{AxisIndex, AxisTerm, Extent, NodeId, ScalarOp};

use super::dft_pass::{Complex, Operand, Stage, fixed_axis, pattern, plain_axis};
use super::dft_plan;
use super::dft_twiddle::root;
use super::{LowerError, Value, build_elementwise, concat_pair, plain_value};

type Pair = (ConstantLiteral, ConstantLiteral);

/// `bk[m] = exp(+-i pi m^2 / n)` as table roots of `2n`, by the header's running coefficient.
fn chirp_roots(stage: &Stage<'_, '_>, length: usize) -> Result<Vec<Pair>, LowerError> {
    let mut roots = alloc::vec![(ConstantLiteral::from(1u8), ConstantLiteral::from(0u8))];
    let mut coeff = 0;
    for index in 1..length {
        coeff += 2 * index - 1;
        if coeff >= 2 * length {
            coeff -= 2 * length;
        }
        roots.push(root(stage.node, coeff, 2 * length)?);
    }
    Ok(roots)
}

/// `tbkf`: the chirp times `1/n2`, mirrored about the padded length, zero between.
fn padded_chirp(roots: &[Pair], padded: usize) -> Vec<Pair> {
    let norm = ConstantLiteral::from(1u8) / padded as ConstantLiteral;
    let zero = (ConstantLiteral::from(0u8), ConstantLiteral::from(0u8));
    let mut table = alloc::vec![zero; padded];
    for (index, &(real, imag)) in roots.iter().enumerate() {
        let scaled = (real * norm, imag * norm);
        table[index] = scaled;
        table[(padded - index) % padded] = scaled;
    }
    table
}

fn interleave(pairs: &[Pair]) -> Vec<ConstantLiteral> {
    pairs
        .iter()
        .flat_map(|&(real, imag)| [real, imag])
        .collect()
}

impl Stage<'_, '_> {
    /// Point the stage at a new plan: its leaves live under `scope`, its passes over `factors`.
    fn retarget(&mut self, scope: String, factors: Vec<usize>, forward: bool) {
        self.scope = scope;
        self.factors = factors;
        self.forward = forward;
    }

    fn table(&mut self, name: &str, pairs: &[Pair]) -> Result<Value, LowerError> {
        let shape = alloc::vec![pairs.len() as u64, 2];
        let node = self.bind_words(name, &shape, interleave(pairs))?;
        Ok(plain_value(node, shape))
    }

    fn part_read(&self, node: NodeId, rank: usize, part: usize) -> Operand {
        let mut axes: Vec<AxisIndex> = (0..rank - 1).map(plain_axis).collect();
        axes.push(fixed_axis(rank - 1, part));
        (node, pattern(rank, axes))
    }

    fn table_read(&self, table: &Value, rank: usize, part: usize) -> Operand {
        let axes = alloc::vec![plain_axis(self.pre.len()), fixed_axis(rank - 1, part)];
        (table.node, pattern(rank, axes))
    }

    /// `value[m] * table[m]` (conjugated when `forward`), broadcast over the other axes.
    fn pointwise(
        &mut self,
        value: &Value,
        table: &Value,
        forward: bool,
    ) -> Result<Value, LowerError> {
        let rank = value.shape.len();
        let factor: Complex = (
            self.table_read(table, rank, 0),
            self.table_read(table, rank, 1),
        );
        let parts = (
            self.part_read(value.node, rank, 0),
            self.part_read(value.node, rank, 1),
        );
        let kept = self.forward;
        self.forward = forward;
        let product = self.special_mul(&parts, &factor);
        self.forward = kept;
        let mut shape = value.shape.clone();
        shape[rank - 1] = 1;
        let real = plain_value(product.0.0, shape.clone());
        let imag = plain_value(product.1.0, shape);
        concat_pair(self.program, self.node, &real, &imag, rank - 1)
    }

    /// `bkf[m]` for `m < n2`: the first half of the transform, then its mirror (header 2437-2445).
    fn mirrored(&mut self, spectrum: &Value, padded: usize) -> Result<Value, LowerError> {
        let head_rows = padded / 2 + 1;
        let tail_rows = padded - head_rows;
        let head = self.crop(spectrum, 0, head_rows as u64);
        let reversed = AxisIndex {
            terms: [AxisTerm::scaled(0, -1)].into_iter().collect(),
            offset: tail_rows as i32,
            len: Some(Extent::Static(tail_rows as u32)),
        };
        let operands = alloc::vec![(
            spectrum.node,
            pattern(2, alloc::vec![reversed, plain_axis(1)])
        )];
        let node = build_elementwise(self.program, ScalarOp::Identity, operands);
        let tail = plain_value(node, alloc::vec![tail_rows as u64, 2]);
        concat_pair(self.program, self.node, &head, &tail, 0)
    }

    /// `bkf` as a `[n2, 2]` table: the plan of `n2` over the padded chirp leaf.
    fn chirp_spectrum(&mut self, roots: &[Pair], base: &str) -> Result<Value, LowerError> {
        let padded = padded_chirp(roots, roots_padding(roots.len()));
        let count = padded.len();
        let leaf = self.table("Padded", &padded)?;
        let (pre, post) = (
            core::mem::take(&mut self.pre),
            core::mem::take(&mut self.post),
        );
        self.retarget(format!("{base}/bkf"), dft_plan::factorize(count), true);
        let spectrum = self.transform(&leaf)?;
        self.pre = pre;
        self.post = post;
        self.mirrored(&spectrum, count)
    }
}

fn roots_padding(length: usize) -> usize {
    dft_plan::good_size(2 * length - 1)
}

/// The transform of `input` (`[pre.., n, post.., 2]`) by Bluestein's convolution.
pub(super) fn bluestein(
    stage: &mut Stage<'_, '_>,
    input: &Value,
    (axis, length): (usize, usize),
) -> Result<Value, LowerError> {
    let base = stage.scope.clone();
    let (direction, fct) = (stage.forward, stage.fct.take());
    let padded = roots_padding(length);
    let roots = chirp_roots(stage, length)?;
    let spectrum = stage.chirp_spectrum(&roots, &base)?;
    stage.retarget(format!("{base}/chirp"), alloc::vec![length], direction);
    let chirp = stage.table("Chirp", &roots)?;
    let rotated = stage.pointwise(input, &chirp, direction)?;
    let mut shape = rotated.shape.clone();
    shape[axis] = (padded - length) as u64;
    let zeros = stage.zero_leaf("Pad", shape)?;
    let extended = concat_pair(stage.program, stage.node, &rotated, &zeros, axis)?;
    stage.retarget(format!("{base}/fwd"), dft_plan::factorize(padded), true);
    let spread = stage.transform(&extended)?;
    stage.retarget(format!("{base}/conv"), alloc::vec![padded], direction);
    let convolved = stage.pointwise(&spread, &spectrum, !direction)?;
    stage.retarget(format!("{base}/inv"), dft_plan::factorize(padded), false);
    let restored = stage.transform(&convolved)?;
    stage.retarget(format!("{base}/out"), alloc::vec![length], direction);
    let cropped = stage.crop(&restored, axis, length as u64);
    let weighted = stage.pointwise(&cropped, &chirp, direction)?;
    stage.fct = fct;
    Ok(stage.scale(weighted))
}
