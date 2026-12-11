//! The complex DFT as pocketfft's passes (`pass_all`, pocketfft_hdronly.h:1474), built from
//! `Op::Elementwise`, `Concat` and lower-time `Op::Input` leaves only.
//!
//! The signal axis is split into one axis per radix factor, so every pass read is a plain
//! affine read: leg `j` of a pass fixes the leg digit at offset `j` and projects the rest. A
//! pass writes its legs stacked on a new leading digit, which is how `ch(i,k,j)` reorders
//! `cc(i,j,k)`. Every butterfly is a chain of single `Add`, `Subtract`, `Multiply` and `Negate`
//! steps in the header's expression order, which the cpu evaluator runs unfused; a
//! `Reduce(Add)` over a product would fuse into `mul_add`, so none is used.

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::iter::{once, repeat_n};

use proxima_numeric::{DType, FormatCodec};
use proxima_tensor::op::ConstantLiteral;
use proxima_tensor::{AxisIndex, AxisTerm, Extent, IndexMap, IndexPattern, NodeId, Op, ScalarOp};

use super::dft::DftSpec;
use super::dft_plan::{self, Engine};
use super::dft_radix;
use super::dft_twiddle::{StageTwiddles, table_codec};
use super::extra::reject;
use super::{
    FoldState, LowerError, Value, bind_output, build_elementwise, concat_pair, constant_scalar_of,
    dtype_or_error, identity_pattern, lookup_materialized, materialize_merged, plain_value,
    scalar_broadcast_pattern,
};
use crate::messages::NodeProto;

pub(super) type Operand = (NodeId, IndexMap);
pub(super) type Complex = (Operand, Operand);

/// The state of one DFT body being built.
pub(super) struct Stage<'frame, 'node> {
    pub(super) program: &'frame mut Vec<Op>,
    pub(super) fold: &'frame mut FoldState,
    pub(super) node: &'frame NodeProto<'node>,
    pub(super) codec: FormatCodec,
    pub(super) dtype: DType,
    pub(super) forward: bool,
    pub(super) scope: String,
    pub(super) pre: Vec<u64>,
    pub(super) post: Vec<u64>,
    pub(super) factors: Vec<usize>,
}

/// One pass: the index `step` of its radix factor, where that digit sits in `phys` (the factor
/// of every physical digit axis, in order), the twiddle leaves and the node it reads.
pub(super) struct Pass {
    pub(super) step: usize,
    pub(super) pos: usize,
    pub(super) phys: Vec<usize>,
    pub(super) twiddles: Option<StageTwiddles>,
    pub(super) source: NodeId,
}

fn axis_index(axis: usize, offset: usize, len: Option<Extent>) -> AxisIndex {
    AxisIndex {
        terms: once(AxisTerm::projection(axis as u16)).collect(),
        offset: offset as i32,
        len,
    }
}

pub(super) fn plain_axis(axis: usize) -> AxisIndex {
    axis_index(axis, 0, None)
}

fn fixed_axis(axis: usize, offset: usize) -> AxisIndex {
    axis_index(axis, offset, Some(Extent::Static(1)))
}

pub(super) fn pattern(rank: usize, axes: Vec<AxisIndex>) -> IndexMap {
    IndexMap::Affine(IndexPattern {
        iter_rank: rank as u16,
        axes,
    })
}

impl Stage<'_, '_> {
    pub(super) fn rank(&self) -> usize {
        self.pre.len() + self.factors.len() + self.post.len() + 1
    }

    pub(super) fn ident(&self, node: NodeId) -> Operand {
        (node, IndexMap::Affine(identity_pattern(self.rank())))
    }

    pub(super) fn scalar(&mut self, value: ConstantLiteral) -> Operand {
        let node = constant_scalar_of(self.program, self.dtype, value);
        let broadcast = scalar_broadcast_pattern(self.rank());
        (node, IndexMap::Affine(broadcast))
    }

    fn binary(&mut self, body: ScalarOp, lhs: &Operand, rhs: &Operand) -> Operand {
        let operands = alloc::vec![lhs.clone(), rhs.clone()];
        let node = build_elementwise(self.program, body, operands);
        self.ident(node)
    }

    pub(super) fn add(&mut self, lhs: &Operand, rhs: &Operand) -> Operand {
        self.binary(ScalarOp::Add, lhs, rhs)
    }

    pub(super) fn sub(&mut self, lhs: &Operand, rhs: &Operand) -> Operand {
        self.binary(ScalarOp::Subtract, lhs, rhs)
    }

    pub(super) fn mul(&mut self, lhs: &Operand, rhs: &Operand) -> Operand {
        self.binary(ScalarOp::Multiply, lhs, rhs)
    }

    pub(super) fn negate(&mut self, value: &Operand) -> Operand {
        let node = build_elementwise(self.program, ScalarOp::Negate, alloc::vec![value.clone()]);
        self.ident(node)
    }

    /// `special_mul<fwd>` (pocketfft_hdronly.h:285): the conjugation follows the direction.
    pub(super) fn special_mul(&mut self, value: &Complex, factor: &Complex) -> Complex {
        let ((real, imag), (twr, twi)) = (value, factor);
        let real_real = self.mul(real, twr);
        let imag_imag = self.mul(imag, twi);
        let imag_real = self.mul(imag, twr);
        let real_imag = self.mul(real, twi);
        match self.forward {
            true => (
                self.add(&real_real, &imag_imag),
                self.sub(&imag_real, &real_imag),
            ),
            false => (
                self.sub(&real_real, &imag_imag),
                self.add(&real_imag, &imag_real),
            ),
        }
    }

    /// `ROTX90<fwd>` (pocketfft_hdronly.h:293): a quarter turn, signed by direction.
    pub(super) fn quarter_turn(&mut self, value: &Complex) -> Complex {
        let (real, imag) = value;
        match self.forward {
            true => (imag.clone(), self.negate(real)),
            false => (self.negate(imag), real.clone()),
        }
    }

    /// `(fwd ? -1 : 1) * word`: the header's direction sign on an imaginary constant.
    pub(super) fn directed(&self, word: ConstantLiteral) -> ConstantLiteral {
        if self.forward { -word } else { word }
    }

    /// The digit axis of the physical digit at `index` among a leg's iteration axes, which are
    /// the leg axis, then every other digit in physical order.
    fn digit_axis(&self, pass: &Pass, index: usize) -> usize {
        let base = self.pre.len() + 1;
        if index < pass.pos {
            base + index
        } else {
            base + index - 1
        }
    }

    fn leg_read(&self, pass: &Pass, leg: usize, part: usize) -> IndexMap {
        let mut axes: Vec<AxisIndex> = (0..self.pre.len()).map(plain_axis).collect();
        axes.extend((0..pass.phys.len()).map(|index| match index == pass.pos {
            true => fixed_axis(self.pre.len(), leg),
            false => plain_axis(self.digit_axis(pass, index)),
        }));
        let first_post = self.pre.len() + self.factors.len();
        axes.extend((0..self.post.len()).map(|offset| plain_axis(first_post + offset)));
        axes.push(fixed_axis(self.rank() - 1, part));
        pattern(self.rank(), axes)
    }

    /// `CC(.., leg, ..)` of a pass as a complex pair of reads.
    pub(super) fn read(&self, pass: &Pass, leg: usize) -> Complex {
        let part = |index| (pass.source, self.leg_read(pass, leg, index));
        (part(0), part(1))
    }

    fn after_leg(&self, pass: &Pass) -> Vec<usize> {
        ((pass.pos + 1)..pass.phys.len())
            .map(|index| self.digit_axis(pass, index))
            .collect()
    }

    fn twiddle_read(&self, pass: &Pass, leaf: NodeId, leg: usize) -> Operand {
        let mut axes = alloc::vec![fixed_axis(self.pre.len(), leg - 1)];
        axes.extend(self.after_leg(pass).into_iter().map(plain_axis));
        (leaf, pattern(self.rank(), axes))
    }

    fn keep_read(&self, pass: &Pass, leaf: NodeId) -> Operand {
        let axes = self.after_leg(pass).into_iter().map(plain_axis).collect();
        (leaf, pattern(self.rank(), axes))
    }

    fn select(&mut self, keep: &Operand, chosen: &Operand, other: &Operand) -> Operand {
        let operands = alloc::vec![keep.clone(), chosen.clone(), other.clone()];
        let node = build_elementwise(self.program, ScalarOp::Select, operands);
        self.ident(node)
    }

    /// Output leg `leg` times `WA(leg - 1, i)`, except the `i == 0` column, which the header
    /// leaves untouched (917-919): the mask picks the untouched value there.
    pub(super) fn twiddled(&mut self, pass: &Pass, leg: usize, plain: Complex) -> Complex {
        let Some(twiddles) = &pass.twiddles else {
            return plain;
        };
        let factor = (
            self.twiddle_read(pass, twiddles.real_part, leg),
            self.twiddle_read(pass, twiddles.imag_part, leg),
        );
        let keep = self.keep_read(pass, twiddles.keep);
        let rotated = self.special_mul(&plain, &factor);
        (
            self.select(&keep, &rotated.0, &plain.0),
            self.select(&keep, &rotated.1, &plain.1),
        )
    }

    fn leg_shape(&self, pass: &Pass) -> Vec<u64> {
        let mut shape = self.pre.clone();
        shape.push(1);
        let others = pass.phys.iter().enumerate();
        shape.extend(
            others
                .filter(|&(index, _)| index != pass.pos)
                .map(|(_, &digit)| self.factors[digit] as u64),
        );
        shape.extend(self.post.iter());
        shape.push(1);
        shape
    }

    fn stack(
        &mut self,
        nodes: Vec<NodeId>,
        shape: &[u64],
        axis: usize,
    ) -> Result<Value, LowerError> {
        let mut parts = nodes.into_iter();
        let first = parts
            .next()
            .ok_or_else(|| reject(self.node, String::from("DFT pass produced no legs")))?;
        let mut stacked = plain_value(first, shape.to_vec());
        for next in parts {
            let leg = plain_value(next, shape.to_vec());
            stacked = concat_pair(self.program, self.node, &stacked, &leg, axis)?;
        }
        Ok(stacked)
    }

    fn run_pass(
        &mut self,
        current: &Value,
        phys: &[usize],
        step: usize,
    ) -> Result<(Value, Vec<usize>), LowerError> {
        let pos = phys
            .iter()
            .position(|&digit| digit == step)
            .ok_or_else(|| reject(self.node, String::from("DFT pass digit is missing")))?;
        let twiddles = self.twiddle_leaves(step)?;
        let pass = Pass {
            step,
            pos,
            phys: phys.to_vec(),
            twiddles,
            source: current.node,
        };
        let legs = dft_radix::legs(self, &pass)?;
        let shape = self.leg_shape(&pass);
        let axis = self.pre.len();
        let real = self.stack(legs.iter().map(|leg| leg.0.0).collect(), &shape, axis)?;
        let imag = self.stack(legs.iter().map(|leg| leg.1.0).collect(), &shape, axis)?;
        let joined = concat_pair(self.program, self.node, &real, &imag, self.rank() - 1)?;
        let next = once(step)
            .chain(phys.iter().copied().filter(|&digit| digit != step))
            .collect();
        Ok((joined, next))
    }

    fn split_digits(&mut self, input: &Value) -> Value {
        let axis = self.pre.len();
        let (mut node, mut shape) = (input.node, input.shape.clone());
        for step in 0..self.factors.len() - 1 {
            let split_axis = axis + step;
            let rest: u64 = self.factors[step + 1..]
                .iter()
                .map(|&factor| factor as u64)
                .product();
            let mut axes: Vec<AxisIndex> = (0..split_axis).map(plain_axis).collect();
            let terms = [
                AxisTerm::projection((split_axis + 1) as u16),
                AxisTerm::scaled(split_axis as u16, rest as i32),
            ];
            let len = Some(Extent::Static(rest as u32));
            axes.push(AxisIndex {
                terms: terms.into_iter().collect(),
                offset: 0,
                len,
            });
            axes.extend((split_axis + 1..shape.len()).map(|source| plain_axis(source + 1)));
            let read = pattern(shape.len() + 1, axes);
            node = build_elementwise(self.program, ScalarOp::Identity, alloc::vec![(node, read)]);
            let outer = shape[split_axis] / rest;
            shape.splice(split_axis..=split_axis, [outer, rest]);
        }
        plain_value(node, shape)
    }

    fn scale(&mut self, value: Value) -> Value {
        if self.forward {
            return value;
        }
        let count = self.factors.iter().product::<usize>() as ConstantLiteral;
        let factor = self.scalar(1.0 / count);
        let source = self.ident(value.node);
        let node = build_elementwise(
            self.program,
            ScalarOp::Multiply,
            alloc::vec![source, factor],
        );
        plain_value(node, value.shape)
    }

    fn merge_digits(&mut self, value: Value, logical: Vec<u64>) -> Result<Value, LowerError> {
        if self.factors.len() == 1 {
            return Ok(plain_value(value.node, logical));
        }
        let groups: Vec<usize> = repeat_n(1, self.pre.len())
            .chain(once(self.factors.len()))
            .chain(repeat_n(1, self.post.len()))
            .chain(once(1))
            .collect();
        let source = Some((value.shape, groups));
        let merged = Value {
            node: value.node,
            shape: logical,
            view: None,
            flatten_source: source,
        };
        materialize_merged(self.program, self.node, &merged)
    }

    pub(super) fn transform(&mut self, input: &Value) -> Result<Value, LowerError> {
        if self.factors.is_empty() {
            return Ok(input.clone());
        }
        let mut current = self.split_digits(input);
        let mut phys: Vec<usize> = (0..self.factors.len()).collect();
        for step in 0..self.factors.len() {
            (current, phys) = self.run_pass(&current, &phys, step)?;
        }
        let scaled = self.scale(current);
        self.merge_digits(scaled, input.shape.clone())
    }
}

/// The complex, non-onesided DFT through pocketfft's packed plan when every radix factor has a
/// pass built; `false` leaves the node to the matrix lowering.
pub(super) fn lower_complex(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
    spec: &DftSpec<'_>,
) -> Result<bool, LowerError> {
    let length = spec.length as usize;
    let factors = dft_plan::factorize(length);
    let complex = spec.shape.last() == Some(&2);
    let whole = !spec.onesided && spec.length == spec.shape[spec.axis];
    let planned = factors.iter().all(|&factor| dft_radix::has_pass(factor));
    if !(complex && whole && planned && dft_plan::engine(length) == Engine::Packed) {
        return Ok(false);
    }
    let input = lookup_materialized(program, values, node, 0)?;
    let dtype = dtype_or_error(program, input.node, node)?;
    let codec = table_codec(node, dtype)?;
    let (pre, post) = (
        &spec.shape[..spec.axis],
        &spec.shape[spec.axis + 1..spec.shape.len() - 1],
    );
    let mut stage = Stage {
        program,
        fold,
        node,
        codec,
        dtype,
        forward: !spec.inverse,
        scope: spec.output.to_string(),
        pre: pre.to_vec(),
        post: post.to_vec(),
        factors,
    };
    let output = stage.transform(&input)?;
    bind_output(values, node, 0, output.node, output.shape);
    Ok(true)
}
