//! The fused softmax-normalization kernel of [`BoundOpKind::CachedSoftmaxWeights`]: one workgroup
//! per attention row, `width` lanes cooperating, the same fold order
//! `proxima_tensor::cpu::run_cached_softmax_weights` runs. Operand addressing bakes each
//! operand's layout (base and strides) as literals, since the op's operands are collapsed to
//! exactly the axes it reads.
//!
//! Teaching pointer: the two cross-lane folds are [`super::group_fold`], the sibling of
//! [`super::lane_fold`] for an op that is not a reduce; every other token is a [`Dialect`] method,
//! so a backend that spells them gets this kernel.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use proxima_tensor::{BoundOp, BoundOpKind, Layout, ReduceInit, ScalarOp};

use super::dialect::Dialect;
use super::group_fold::{LOCAL, group_fold, lane_accumulate};
use super::refusal::Refusal;

type Operands<'a> = (&'a Layout, &'a Layout, &'a Layout);

/// The kernel for `resolved` named `entry`, with `width` lanes per group of `wave`-lane waves.
/// `runtime_rows` reads the cached key count off the uniforms instead of baking it. The module
/// preamble is the caller's.
///
/// # Errors
/// [`Refusal::NotACachedSoftmaxWeights`] for another op, else [`Refusal::NoSpelling`] when the
/// operands are not the collapsed layouts this kernel addresses, an operand carries a format or
/// a lookup, or the dialect spells a token the kernel needs.
pub fn cached_softmax_weights<D: Dialect>(
    dialect: &D,
    resolved: &BoundOp,
    entry: &str,
    (width, wave): (u64, u64),
    runtime_rows: bool,
) -> Result<String, Refusal> {
    let BoundOpKind::CachedSoftmaxWeights { query_rows, .. } = &resolved.kind else {
        return Err(Refusal::NotACachedSoftmaxWeights);
    };
    let kernel = Kernel::new(dialect, resolved, (width, wave), runtime_rows)?;
    match *query_rows {
        1 => kernel.single_row(resolved, entry),
        _ => kernel.rows(resolved, entry),
    }
}

struct Kernel<'a, D: Dialect> {
    dialect: &'a D,
    resolved: &'a BoundOp,
    element_type: String,
    index: String,
    shape: (u64, u64),
    runtime_rows: bool,
    bound: String,
}

fn unsupported() -> Refusal {
    Refusal::NoSpelling("cached softmax weights layout")
}

fn bare<A, B, C>(operand: &(A, Layout, Option<B>, Option<C>)) -> Option<&Layout> {
    (operand.2.is_none() && operand.3.is_none()).then_some(&operand.1)
}

fn axes(layout: &Layout) -> Result<(i64, [i64; 3]), Refusal> {
    let strides = <[i64; 3]>::try_from(&layout.strides[..]).map_err(|_| unsupported())?;
    Ok((layout.base, strides))
}

fn need(token: Option<String>, name: &'static str) -> Result<String, Refusal> {
    token.ok_or(Refusal::NoSpelling(name))
}

impl<'a, D: Dialect> Kernel<'a, D> {
    fn new(
        dialect: &'a D,
        resolved: &'a BoundOp,
        shape: (u64, u64),
        runtime_rows: bool,
    ) -> Result<Self, Refusal> {
        let BoundOpKind::CachedSoftmaxWeights {
            cached_key_rows, ..
        } = &resolved.kind
        else {
            return Err(Refusal::NotACachedSoftmaxWeights);
        };
        let row = super::accumulator_row(dialect, resolved.dtype)
            .ok_or(Refusal::NoSpelling("accumulator row"))?;
        let element_type = need(dialect.scalar(row).map(String::from), "element type")?;
        let index = need(dialect.index().map(String::from), "index type")?;
        let bound = match runtime_rows {
            true => String::from("cached_key_rows"),
            false => cached_key_rows.to_string(),
        };
        Ok(Self {
            dialect,
            resolved,
            element_type,
            index,
            shape,
            runtime_rows,
            bound,
        })
    }

    fn operands(&self) -> Result<Operands<'a>, Refusal> {
        let BoundOpKind::CachedSoftmaxWeights { operands, .. } = &self.resolved.kind else {
            return Err(Refusal::NotACachedSoftmaxWeights);
        };
        let [first, second, third] = operands.as_slice() else {
            return Err(unsupported());
        };
        match (bare(first), bare(second), bare(third)) {
            (Some(cached), Some(new), Some(value)) => Ok((cached, new, value)),
            _ => Err(unsupported()),
        }
    }

    fn zero(&self) -> String {
        format!("0{}", self.dialect.unsigned_suffix())
    }

    fn lane_is_zero(&self) -> String {
        format!("{LOCAL} == {}", self.zero())
    }

    fn head(&self, entry: &str, prelude: &[String]) -> Result<String, Refusal> {
        let dialect = self.dialect;
        let long = &self.index;
        let mut fields = Vec::new();
        let mut field = |name: &str| -> Result<(), Refusal> {
            fields.push(need(dialect.array(long, name, &[]), "uniform field")?);
            Ok(())
        };
        field("total_elements")?;
        if self.runtime_rows {
            field("cached_key_rows")?;
        }
        let mut source = need(dialect.uniforms_inline(&fields), "inline uniforms")?;
        let buffer = |constant, name, slot| {
            need(
                dialect.buffer_parameter(constant, &self.element_type, name, slot),
                "buffer parameter",
            )
        };
        let unsigned = need(dialect.unsigned(4).map(String::from), "unsigned type")?;
        let parameters = [
            buffer(true, "cached_scores", 0)?,
            buffer(true, "new_scores", 1)?,
            buffer(true, "new_value", 2)?,
            buffer(false, "out", 3)?,
            need(dialect.uniforms_parameter("u", 4), "uniforms parameter")?,
            buffer(false, "cached_weight_sum", 5)?,
            buffer(false, "new_weight_sum", 6)?,
            buffer(false, "new_attended", 7)?,
            need(dialect.local_position(&unsigned, LOCAL), "local position")?,
            need(dialect.group_position(&unsigned, "tg"), "group position")?,
        ];
        source.push_str(&format!(
            "{}{entry}(\n\t{})\n{{\n",
            dialect.kernel_keyword(),
            parameters.join(",\n\t")
        ));
        let used = match self.runtime_rows {
            true => dialect.declare(long, "cached_key_rows", "u.cached_key_rows"),
            false => need(dialect.discard("u"), "discard")?,
        };
        source.push_str(&format!("\t{used}\n"));
        source.push_str(&format!(
            "\t{}\n",
            dialect.declare(long, "row", &dialect.as_index("tg"))
        ));
        for line in prelude {
            source.push_str(&format!("\t{line}\n"));
        }
        source.push('\n');
        Ok(source)
    }

    fn strided(&self, counter: &str, bound: &str) -> Result<String, Refusal> {
        let width = self.shape.0;
        let start = self.dialect.as_index(LOCAL);
        need(
            self.dialect.for_loop(
                &self.index,
                counter,
                &start,
                bound,
                &format!("{counter} += {width}"),
            ),
            "for loop",
        )
    }

    fn max_over_cached(&self, source: &mut String, offset: &str) -> Result<(), Refusal> {
        let dialect = self.dialect;
        let reads = [
            dialect.declare(&self.index, "offset", offset),
            dialect.declare(&self.element_type, "value", "cached_scores[offset]"),
        ];
        let head = self.strided("key", &self.bound)?;
        let fold = (ScalarOp::Maximum, ReduceInit::NegativeInfinity);
        lane_accumulate(dialect, source, fold, 0, self.resolved.dtype, &head, &reads)?;
        group_fold(
            dialect,
            source,
            ScalarOp::Maximum,
            0,
            self.resolved.dtype,
            self.shape,
        )?;
        self.share_group_max(source)
    }

    fn share_group_max(&self, source: &mut String) -> Result<(), Refusal> {
        let dialect = self.dialect;
        let element = &self.element_type;
        if self.shape.0 != self.shape.1 {
            let line = dialect.variable(element, "group_max", "reduced0");
            source.push_str(&format!("\t{line}\n\n"));
            return Ok(());
        }
        let shared = need(
            dialect.shared_array(element, "group_max_shared", &[]),
            "shared array",
        )?;
        let branch = dialect.branch(&self.lane_is_zero());
        source.push_str(&format!(
            "\t{shared}\n\t{branch} group_max_shared = reduced0; }}\n"
        ));
        let line = dialect.variable(element, "group_max", "group_max_shared");
        source.push_str(&format!("\t{}\n\t{line}\n\n", dialect.barrier()));
        Ok(())
    }

    fn exp_of(&self, difference: &str) -> Result<String, Refusal> {
        need(
            self.dialect.scalar_op(ScalarOp::Exponential, &[difference]),
            "exponential",
        )
    }

    fn shifted_weights(
        &self,
        source: &mut String,
        offset: &str,
        output: &str,
    ) -> Result<(), Refusal> {
        let dialect = self.dialect;
        let subtract = need(
            dialect.scalar_op(ScalarOp::Subtract, &["cached_scores[offset]", "group_max"]),
            "subtract",
        )?;
        let weight = self.exp_of("step0")?;
        let barrier = need(dialect.device_barrier(), "device barrier")?;
        let head = self.strided("key", &self.bound)?;
        source.push_str(&format!("\t{head}\n"));
        source.push_str(&format!(
            "\t\t{}\n",
            dialect.declare(&self.index, "offset", offset)
        ));
        source.push_str(&format!(
            "\t\t{}\n",
            dialect.declare(&self.element_type, "step0", &subtract)
        ));
        source.push_str(&format!(
            "\t\tout[{output}] = {weight};\n\t}}\n\t{barrier}\n\n"
        ));
        Ok(())
    }

    fn sum_of_weights(&self, source: &mut String, output: &str) -> Result<(), Refusal> {
        let dialect = self.dialect;
        let reads = [dialect.declare(&self.element_type, "value", &format!("out[{output}]"))];
        let head = self.strided("key", &self.bound)?;
        let fold = (ScalarOp::Add, ReduceInit::Zero);
        lane_accumulate(dialect, source, fold, 1, self.resolved.dtype, &head, &reads)?;
        group_fold(
            dialect,
            source,
            ScalarOp::Add,
            1,
            self.resolved.dtype,
            self.shape,
        )
    }

    fn dim_loop(&self, head_dim: u64) -> Result<String, Refusal> {
        self.strided("dim", &head_dim.to_string())
    }

    fn counted(&self, bound: u64) -> Result<String, Refusal> {
        need(
            self.dialect
                .for_loop(&self.index, "new_key", "0", &bound.to_string(), "new_key++"),
            "for loop",
        )
    }

    fn single_row(&self, resolved: &BoundOp, entry: &str) -> Result<String, Refusal> {
        let BoundOpKind::CachedSoftmaxWeights {
            new_key_rows,
            attention_rows,
            head_dim,
            ..
        } = &resolved.kind
        else {
            return Err(Refusal::NotACachedSoftmaxWeights);
        };
        let (cached, new, value) = self.operands()?;
        if *new_key_rows != 1
            || cached.strides.len() != 2
            || new.strides.len() != 1
            || value.strides.len() != 2
        {
            return Err(unsupported());
        }
        let dialect = self.dialect;
        let (long, element) = (&self.index, &self.element_type);
        let cached_offset = format!(
            "{} + key * {} + row * {}",
            cached.base, cached.strides[0], cached.strides[1]
        );
        let new_offset = format!("{} + row * {}", new.base, new.strides[0]);
        let output = format!("key * {attention_rows} + row");
        let mut source = self.head(entry, &[])?;
        self.max_over_cached(&mut source, &cached_offset)?;
        let group_max = need(
            dialect.scalar_op(ScalarOp::Maximum, &["group_max", "new_scores[new_offset]"]),
            "maximum",
        )?;
        source.push_str(&format!(
            "\t{}\n",
            dialect.declare(long, "new_offset", &new_offset)
        ));
        source.push_str(&format!("\tgroup_max = {group_max};\n\n"));
        self.shifted_weights(&mut source, &cached_offset, &output)?;
        let shifted = self.exp_of("new_scores[new_offset] - group_max")?;
        source.push_str(&format!(
            "\t{}\n\n",
            dialect.declare(element, "new_shifted", &shifted)
        ));
        self.sum_of_weights(&mut source, &output)?;
        let branch = dialect.branch(&self.lane_is_zero());
        source.push_str(&format!(
            "\t{branch}\n\t\tcached_weight_sum[row] = reduced1;\n\t\tnew_weight_sum[row] = new_shifted;\n\t}}\n\n"
        ));
        let voffset = format!(
            "{} + row * {} + dim * {}",
            value.base, value.strides[0], value.strides[1]
        );
        source.push_str(&format!("\t{}\n", self.dim_loop(*head_dim)?));
        source.push_str(&format!(
            "\t\t{}\n",
            dialect.declare(long, "voffset", &voffset)
        ));
        source.push_str(&format!(
            "\t\tnew_attended[row * {head_dim} + dim] = new_shifted * new_value[voffset];\n\t}}\n"
        ));
        source.push_str(&need(dialect.end(), "kernel end")?);
        Ok(source)
    }

    fn rows(&self, resolved: &BoundOp, entry: &str) -> Result<String, Refusal> {
        let BoundOpKind::CachedSoftmaxWeights {
            new_key_rows,
            query_rows,
            attention_rows,
            head_dim,
            ..
        } = &resolved.kind
        else {
            return Err(Refusal::NotACachedSoftmaxWeights);
        };
        let (cached, new, value) = self.operands()?;
        if *new_key_rows != *query_rows
            || *query_rows == 0
            || cached.strides.len() != 3
            || new.strides.len() != 3
            || value.strides.len() != 3
        {
            return Err(unsupported());
        }
        let rows_per_query = *attention_rows / *query_rows;
        let (cached_base, [cached_query, cached_key, cached_row]) = axes(cached)?;
        let (new_base, [new_query, new_key, new_row]) = axes(new)?;
        let (value_base, [value_key, value_row, value_dim]) = axes(value)?;
        let bound = &self.bound;
        let cached_offset = format!(
            "{cached_base} + query * {cached_query} + key * {cached_key} + group * {cached_row}"
        );
        let output = format!("(query * {bound} + key) * {rows_per_query} + group");
        let new_offset =
            format!("{new_base} + query * {new_query} + new_key * {new_key} + group * {new_row}");
        let dialect = self.dialect;
        let long = &self.index;
        let prelude = [
            dialect.declare(long, "query", &format!("row / {rows_per_query}")),
            dialect.declare(long, "group", &format!("row % {rows_per_query}")),
        ];
        let mut source = self.head(entry, &prelude)?;
        self.max_over_cached(&mut source, &cached_offset)?;
        let group_max = need(
            dialect.scalar_op(
                ScalarOp::Maximum,
                &["group_max", &format!("new_scores[{new_offset}]")],
            ),
            "maximum",
        )?;
        let counted = self.counted(*new_key_rows)?;
        source.push_str(&format!(
            "\t{counted}\n\t\tgroup_max = {group_max};\n\t}}\n\n"
        ));
        self.shifted_weights(&mut source, &cached_offset, &output)?;
        self.sum_of_weights(&mut source, &output)?;
        let branch = dialect.branch(&self.lane_is_zero());
        source.push_str(&format!(
            "\t{branch} cached_weight_sum[row] = reduced1; }}\n\n"
        ));
        let weight = self.exp_of(&format!("new_scores[{new_offset}] - group_max"))?;
        self.push_new_weight_sum(&mut source, &counted, &weight)?;
        let voffset = format!(
            "{value_base} + new_key * {value_key} + group * {value_row} + dim * {value_dim}"
        );
        self.push_attended(&mut source, (&counted, &weight, &voffset), *head_dim)?;
        source.push_str(&need(dialect.end(), "kernel end")?);
        Ok(source)
    }

    fn push_new_weight_sum(
        &self,
        source: &mut String,
        counted: &str,
        weight: &str,
    ) -> Result<(), Refusal> {
        let dialect = self.dialect;
        let element = &self.element_type;
        let sum = need(
            dialect.scalar_op(ScalarOp::Add, &["accumulator2", "weight"]),
            "add",
        )?;
        let chosen = dialect.select("seeded2", &sum, "weight");
        let branch = dialect.branch(&self.lane_is_zero());
        source.push_str(&format!("\t{branch}\n"));
        source.push_str(&format!(
            "\t\t{}\n",
            dialect.variable(element, "accumulator2", &self.fold_zero()?)
        ));
        source.push_str(&format!(
            "\t\t{}\n",
            dialect.variable("bool", "seeded2", "false")
        ));
        source.push_str(&format!("\t\t{counted}\n"));
        source.push_str(&format!(
            "\t\t\t{}\n",
            dialect.declare(element, "weight", weight)
        ));
        source.push_str(&format!(
            "\t\t\taccumulator2 = {chosen};\n\t\t\tseeded2 = true;\n\t\t}}\n"
        ));
        source.push_str("\t\tnew_weight_sum[row] = accumulator2;\n\t}\n\n");
        Ok(())
    }

    fn push_attended(
        &self,
        source: &mut String,
        (counted, weight, voffset): (&str, &str, &str),
        head_dim: u64,
    ) -> Result<(), Refusal> {
        let dialect = self.dialect;
        let element = &self.element_type;
        let product = need(
            dialect.scalar_op(
                ScalarOp::Multiply,
                &["weight", &format!("new_value[{voffset}]")],
            ),
            "multiply",
        )?;
        let sum = need(
            dialect.scalar_op(ScalarOp::Add, &["accumulator3", "step1"]),
            "add",
        )?;
        let chosen = dialect.select("seeded3", &sum, "step1");
        source.push_str(&format!("\t{}\n", self.dim_loop(head_dim)?));
        source.push_str(&format!(
            "\t\t{}\n",
            dialect.variable(element, "accumulator3", &self.fold_zero()?)
        ));
        source.push_str(&format!(
            "\t\t{}\n",
            dialect.variable("bool", "seeded3", "false")
        ));
        source.push_str(&format!("\t\t{counted}\n"));
        source.push_str(&format!(
            "\t\t\t{}\n",
            dialect.declare(element, "weight", weight)
        ));
        source.push_str(&format!(
            "\t\t\t{}\n",
            dialect.declare(element, "step1", &product)
        ));
        source.push_str(&format!(
            "\t\t\taccumulator3 = {chosen};\n\t\t\tseeded3 = true;\n\t\t}}\n"
        ));
        source.push_str(&format!(
            "\t\tnew_attended[row * {head_dim} + dim] = accumulator3;\n\t}}\n"
        ));
        Ok(())
    }

    fn fold_zero(&self) -> Result<String, Refusal> {
        need(
            self.dialect
                .fold_init(ReduceInit::Zero, self.resolved.dtype),
            "fold start",
        )
    }
}

#[cfg(test)]
pub(crate) fn sample_op(attention_rows: u64, cached_key_rows: u64, head_dim: u64) -> BoundOp {
    use alloc::vec;
    use proxima_numeric::DType;
    use proxima_tensor::NodeId;

    let operand = |node: u32, strides: &[i64]| {
        (
            NodeId(node),
            Layout {
                base: 0,
                strides: strides.into(),
            },
            None,
            None,
        )
    };
    BoundOp::new(
        NodeId(3),
        DType::Layout(crate::msl::dialect::Msl.word().layout()),
        vec![cached_key_rows, attention_rows],
        BoundOpKind::CachedSoftmaxWeights {
            operands: vec![
                operand(0, &[attention_rows as i64, 1]),
                operand(1, &[1]),
                operand(2, &[head_dim as i64, 1]),
            ],
            cached_weight_sum: NodeId(4),
            new_weight_sum: NodeId(5),
            new_attended: NodeId(6),
            cached_key_rows,
            new_key_rows: 1,
            query_rows: 1,
            attention_rows,
            head_dim,
        },
    )
}

#[cfg(test)]
mod tests {
    use proxima_numeric::{DType, NumericFormat};

    use super::*;
    use crate::msl::dialect::Msl;

    #[test]
    fn an_operand_carrying_a_format_is_refused_not_read_as_a_plain_score() {
        let mut op = sample_op(8, 32, 256);
        let BoundOpKind::CachedSoftmaxWeights { operands, .. } = &mut op.kind else {
            unreachable!("sample_op builds a CachedSoftmaxWeights kind");
        };
        let DType::Layout(layout) = op.dtype else {
            unreachable!("the op computes in a layout");
        };
        operands[0].3 = Some(NumericFormat::Scalar(layout));
        let refusal = cached_softmax_weights(&Msl, &op, "entry", (32, 32), false)
            .expect_err("a formatted operand is not a plain score");
        assert_eq!(
            refusal,
            Refusal::NoSpelling("cached softmax weights layout")
        );
    }

    #[test]
    fn a_wave_that_does_not_divide_the_group_is_malformed() {
        let op = sample_op(8, 512, 256);
        let refusal = cached_softmax_weights(&Msl, &op, "entry", (48, 32), false)
            .expect_err("48 lanes are not whole 32-lane waves");
        assert!(matches!(refusal, Refusal::Malformed(_)), "{refusal:?}");
    }

    #[test]
    fn the_wide_group_derives_its_wave_split_from_the_wave_parameter() {
        let op = sample_op(8, 512, 256);
        let text =
            cached_softmax_weights(&Msl, &op, "entry", (128, 32), false).expect("wide renders");
        assert!(text.contains("if (local % 32u == 0u) { partials0[local / 32u] = partial0; }"));
        let other =
            cached_softmax_weights(&Msl, &op, "entry", (128, 64), false).expect("wave 64 renders");
        assert!(other.contains("partials0[local / 64u]"), "{other}");
        let element = Msl.scalar(Msl.word()).expect("msl spells its word row");
        assert!(other.contains(&format!("threadgroup {element} partials0[2];")));
    }
}
