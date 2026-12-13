//! pocketfft's real plan `rfftp::exec` (pocketfft_hdronly.h:2279), pass by pass over one flat real
//! axis, forward (radf) and backward (radb). A pass is a fixed permutation of real cells plus
//! arithmetic, so each operand is one static-index gather of the pass input, the arithmetic runs
//! on whole lanes in the header's expression order, and the lanes concatenate and gather once into
//! the next flat axis. The forward pass reads `CC(a, k, leg)` and writes `CH(a, leg, k)`; the
//! backward pass reads `CC(a, leg, k)` and writes `CH(a, k, leg)`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::NodeId;
use proxima_tensor::op::ConstantLiteral;

use super::dft_pass::{Complex, Operand, Stage, pattern, plain_axis};
use super::dft_plan;
use super::dft_radb;
use super::dft_radf;
use super::dft_twiddle::root_codes;
use super::extra::reject;
use super::{
    LowerError, Value, as_index, bind_folded_leaf, concat_pair, gather_along, plain_value,
};

/// One pass's dimensions: the radix `ip`, the block count `l1` and the `ido` of the header, and
/// the plan length.
#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub(super) radix: usize,
    pub(super) blocks: usize,
    pub(super) ido: usize,
    pub(super) length: usize,
}

impl Shape {
    /// The `i = 2, 4, ... < ido` loop of every pass: how many `(i - 1, i)` cell pairs it visits.
    pub(super) fn pairs(&self) -> usize {
        (self.ido - 1) / 2
    }
}

struct Piece {
    node: NodeId,
    targets: Vec<usize>,
}

/// The operands and outputs of one pass over the flat input `input`.
pub(super) struct Lanes<'frame, 'stage, 'node> {
    pub(super) stage: &'frame mut Stage<'stage, 'node>,
    pub(super) shape: Shape,
    backward: bool,
    input: &'frame Value,
    tag: String,
    pieces: Vec<Piece>,
    taken: usize,
}

/// A static gather index as an index-tagged leaf named `name` under the stage's scope.
pub(super) fn index_node(stage: &mut Stage<'_, '_>, name: &str, positions: &[usize]) -> NodeId {
    let words: Vec<ConstantLiteral> = positions
        .iter()
        .map(|&position| position as ConstantLiteral)
        .collect();
    let leaf = format!("{}/{name}", stage.scope);
    let shape = [positions.len() as u64];
    let bound = bind_folded_leaf(stage.program, stage.fold, &leaf, &shape, words);
    as_index(stage.program, bound, 1)
}

fn lane_shape(pre: &[u64], post: &[u64], count: usize) -> Vec<u64> {
    let mut shape = pre.to_vec();
    shape.push(count as u64);
    shape.extend(post.iter());
    shape.push(1);
    shape
}

/// The lanes concatenated, then gathered so element `target` of the result is the lane element
/// that names it: every one of `length` cells must be named exactly once.
fn assemble(
    stage: &mut Stage<'_, '_>,
    pieces: Vec<Piece>,
    (length, tag): (usize, &str),
) -> Result<Value, LowerError> {
    let axis = stage.pre.len();
    let mut buffer: Option<Value> = None;
    let mut source = alloc::vec![usize::MAX; length];
    let mut offset = 0;
    for piece in pieces {
        let count = piece.targets.len();
        let part = plain_value(piece.node, lane_shape(&stage.pre, &stage.post, count));
        for (index, &target) in piece.targets.iter().enumerate() {
            source[target] = offset + index;
        }
        offset += count;
        buffer = Some(match buffer {
            None => part,
            Some(whole) => concat_pair(stage.program, stage.node, &whole, &part, axis)?,
        });
    }
    let whole = buffer.ok_or_else(|| reject(stage.node, String::from("DFT pass has no lanes")))?;
    if source.contains(&usize::MAX) {
        let reason = format!("DFT real pass {tag} leaves a cell unwritten");
        return Err(reject(stage.node, reason));
    }
    let index = index_node(stage, &format!("{tag}/Order"), &source);
    Ok(gather_along(
        stage.program,
        &whole,
        axis,
        index,
        length as u64,
    ))
}

impl<'frame, 'stage, 'node> Lanes<'frame, 'stage, 'node> {
    fn new(
        stage: &'frame mut Stage<'stage, 'node>,
        input: &'frame Value,
        (shape, step, backward): (Shape, usize, bool),
    ) -> Self {
        Lanes {
            stage,
            shape,
            backward,
            input,
            tag: format!("Real{}{step}", if backward { "B" } else { "F" }),
            pieces: Vec::new(),
            taken: 0,
        }
    }

    /// The input cells at `positions`, one lane element each.
    fn lane(&mut self, role: &str, positions: Vec<usize>) -> Operand {
        let name = format!("{}/{role}", self.tag);
        let index = index_node(self.stage, &name, &positions);
        let axis = self.stage.pre.len();
        let length = positions.len() as u64;
        let gathered = gather_along(self.stage.program, self.input, axis, index, length);
        self.stage.ident(gathered.node)
    }

    /// Where the pass reads cell `cell` of `leg` in block `block`.
    fn read_position(&self, cell: usize, (leg, block): (usize, usize)) -> usize {
        let Shape {
            radix, blocks, ido, ..
        } = self.shape;
        match self.backward {
            true => cell + ido * (leg + radix * block),
            false => cell + ido * (block + blocks * leg),
        }
    }

    /// Where the pass writes cell `cell` of `leg` in block `block`.
    fn write_position(&self, cell: usize, (leg, block): (usize, usize)) -> usize {
        let Shape {
            radix, blocks, ido, ..
        } = self.shape;
        match self.backward {
            true => cell + ido * (block + blocks * leg),
            false => cell + ido * (leg + radix * block),
        }
    }

    fn cell_positions(&self, offset: usize, leg: usize) -> Vec<usize> {
        (0..self.shape.blocks)
            .map(|block| self.read_position(offset, (leg, block)))
            .collect()
    }

    /// The `(block, pair)` cells in lane order: blocks outermost.
    fn cells(&self) -> Vec<(usize, usize)> {
        let pairs = self.shape.pairs();
        (0..self.shape.blocks)
            .flat_map(|block| (0..pairs).map(move |pair| (block, pair)))
            .collect()
    }

    fn pair_positions(&self, (leg, part, mirrored): (usize, usize, bool)) -> Vec<usize> {
        let ido = self.shape.ido;
        let slot = |pair: usize| match mirrored {
            true => ido - 2 * pair - 3 + part,
            false => 2 * pair + 1 + part,
        };
        let cells = self.cells();
        cells
            .into_iter()
            .map(|(block, pair)| self.read_position(slot(pair), (leg, block)))
            .collect()
    }

    /// `CC(0, ., leg)`.
    pub(super) fn head(&mut self, leg: usize) -> Operand {
        let positions = self.cell_positions(0, leg);
        self.lane(&format!("H{leg}"), positions)
    }

    /// `CC(ido - 1, ., leg)`.
    pub(super) fn tail(&mut self, leg: usize) -> Operand {
        let positions = self.cell_positions(self.shape.ido - 1, leg);
        self.lane(&format!("T{leg}"), positions)
    }

    /// `(CC(i - 1, ., leg), CC(i, ., leg))` for every `i = 2, 4, ... < ido`.
    pub(super) fn pair(&mut self, leg: usize) -> Complex {
        self.pair_of(leg, false)
    }

    /// `(CC(ic - 1, ., leg), CC(ic, ., leg))` with `ic = ido - i`: the mirrored cells.
    pub(super) fn mirrored_pair(&mut self, leg: usize) -> Complex {
        self.pair_of(leg, true)
    }

    fn pair_of(&mut self, leg: usize, mirrored: bool) -> Complex {
        let real_positions = self.pair_positions((leg, 0, mirrored));
        let imag_positions = self.pair_positions((leg, 1, mirrored));
        let tag = if mirrored { "M" } else { "" };
        let real = self.lane(&format!("R{tag}{leg}"), real_positions);
        let imag = self.lane(&format!("I{tag}{leg}"), imag_positions);
        (real, imag)
    }

    /// Every cell of `leg`, `CC(ik, leg)` of the generic passes, in `ik = a + ido * block` order.
    pub(super) fn leg_lane(&mut self, leg: usize) -> Operand {
        let ido = self.shape.ido;
        let positions = (0..self.shape.blocks)
            .flat_map(|block| (0..ido).map(move |cell| (cell, block)))
            .map(|(cell, block)| self.read_position(cell, (leg, block)))
            .collect();
        self.lane(&format!("F{leg}"), positions)
    }

    /// `WA(leg - 1, i - 2)` and `WA(leg - 1, i - 1)`: the table roots `leg * l1 * (i / 2)`,
    /// with `l1` the block count.
    pub(super) fn twiddle(&mut self, leg: usize) -> Result<Complex, LowerError> {
        let Shape { blocks, length, .. } = self.shape;
        let mut roots = Vec::new();
        for _ in 0..blocks {
            for pair in 1..=self.shape.pairs() {
                roots.push(root_codes(self.stage, leg * blocks * pair, length)?);
            }
        }
        let count = [roots.len() as u64];
        let (real_words, imag_words): (Vec<_>, Vec<_>) = roots.into_iter().unzip();
        let (real_name, imag_name) = (
            format!("{}/Wr{leg}", self.tag),
            format!("{}/Wi{leg}", self.tag),
        );
        let real = self.stage.bind_codes(&real_name, &count, &real_words)?;
        let imag = self.stage.bind_codes(&imag_name, &count, &imag_words)?;
        let axes = alloc::vec![plain_axis(self.stage.pre.len())];
        let read = |node| (node, pattern(self.stage.rank(), axes.clone()));
        Ok((read(real), read(imag)))
    }

    /// The elements of a computed `lane` of `count` cells at `positions`.
    pub(super) fn sub_lane(
        &mut self,
        lane: &Operand,
        count: usize,
        positions: Vec<usize>,
    ) -> Operand {
        self.taken += 1;
        let name = format!("{}/S{}", self.tag, self.taken);
        let index = index_node(self.stage, &name, &positions);
        let source = plain_value(lane.0, lane_shape(&self.stage.pre, &self.stage.post, count));
        let axis = self.stage.pre.len();
        let length = positions.len() as u64;
        let gathered = gather_along(self.stage.program, &source, axis, index, length);
        self.stage.ident(gathered.node)
    }

    /// One lane of `idl1` cells assembled from `(lane, ik targets)` parts.
    pub(super) fn assemble_leg(
        &mut self,
        parts: Vec<(Operand, Vec<usize>)>,
        name: &str,
    ) -> Result<Operand, LowerError> {
        let count = self.shape.ido * self.shape.blocks;
        let pieces = parts
            .into_iter()
            .map(|(lane, targets)| Piece {
                node: lane.0,
                targets,
            })
            .collect();
        let tag = format!("{}/{name}", self.tag);
        let whole = assemble(self.stage, pieces, (count, &tag))?;
        Ok(self.stage.ident(whole.node))
    }

    /// `CH(offset, leg, .)` for a one-cell-per-block lane.
    pub(super) fn put_cell(&mut self, (leg, offset): (usize, usize), lane: &Operand) {
        let targets = (0..self.shape.blocks)
            .map(|block| self.write_position(offset, (leg, block)))
            .collect();
        self.pieces.push(Piece {
            node: lane.0,
            targets,
        });
    }

    /// A lane written at explicit flat `targets`.
    pub(super) fn put_targets(&mut self, targets: Vec<usize>, lane: &Operand) {
        self.pieces.push(Piece {
            node: lane.0,
            targets,
        });
    }

    /// `CH(a, leg, .)` for a pair lane: at `2 pair + 1`, or mirrored at `ido - 2 pair - 3`; the
    /// imaginary lane sits one cell above its real one.
    pub(super) fn put_pair(&mut self, leg: usize, lane: &Operand, (mirrored, imag): (bool, bool)) {
        let ido = self.shape.ido;
        let part = usize::from(imag);
        let slot = |pair: usize| match mirrored {
            true => ido - 2 * pair - 3 + part,
            false => 2 * pair + 1 + part,
        };
        let targets = self
            .cells()
            .into_iter()
            .map(|(block, pair)| self.write_position(slot(pair), (leg, block)))
            .collect();
        self.pieces.push(Piece {
            node: lane.0,
            targets,
        });
    }

    /// The pass output: every lane concatenated, then gathered into flat `CH` order.
    fn finish(self) -> Result<Value, LowerError> {
        let Lanes {
            stage,
            shape,
            pieces,
            tag,
            ..
        } = self;
        assemble(stage, pieces, (shape.length, &tag))
    }
}

/// The halfcomplex transform of the real signal `input` (`[pre.., n, post.., 1]`), unnormalized.
/// The stage's `factors` is `[n]`: the flat iteration space of a lane.
pub(super) fn halfcomplex(stage: &mut Stage<'_, '_>, input: &Value) -> Result<Value, LowerError> {
    let length = stage.factors[0];
    let factors = dft_plan::real_factorize(length);
    let mut current = input.clone();
    let mut blocks = length;
    for step in (0..factors.len()).rev() {
        let radix = factors[step];
        let ido = length / blocks;
        blocks /= radix;
        let shape = Shape {
            radix,
            blocks,
            ido,
            length,
        };
        let mut lanes = Lanes::new(stage, &current, (shape, step, false));
        dft_radf::radf(&mut lanes)?;
        current = lanes.finish()?;
    }
    Ok(current)
}

/// `rfftp::exec(c, fct, false)`: the halfcomplex array back to the real signal, then
/// `copy_and_norm` multiplies by the stage's `fct`.
pub(super) fn real_signal(stage: &mut Stage<'_, '_>, input: &Value) -> Result<Value, LowerError> {
    let length = stage.factors[0];
    let factors = dft_plan::real_factorize(length);
    let mut current = input.clone();
    let mut blocks = 1;
    for (step, &radix) in factors.iter().enumerate() {
        let ido = length / (radix * blocks);
        let shape = Shape {
            radix,
            blocks,
            ido,
            length,
        };
        let mut lanes = Lanes::new(stage, &current, (shape, step, true));
        dft_radb::radb(&mut lanes)?;
        current = lanes.finish()?;
        blocks *= radix;
    }
    stage.scale(current)
}
