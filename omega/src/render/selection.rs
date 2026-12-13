//! The top-fraction select of [`BoundOpKind::TopFractionSelect`]: one workgroup of `width`
//! threads ranks the scores by a radix select over their order-preserving integer keys, then walks
//! the ties in row order so exactly the requested count is marked.
//!
//! Teaching pointer: the cross-lane tie count is the wave fold [`Dialect::lane_reduce`] and the
//! exclusive prefix [`Dialect::lane_prefix`]; every other token is a [`Dialect`] method, so a
//! backend that spells them gets this kernel. The module preamble is the caller's.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::{BoundOp, BoundOpKind, ScalarOp};

use super::dialect::{Dialect, Intrinsic};
use super::hardware::HardwareScalar;
use super::refusal::Refusal;

const RADIX_BITS: u32 = 8;
const WAVES_PER_GROUP: u32 = 32;

fn need(token: Option<String>, name: &'static str) -> Result<String, Refusal> {
    token.ok_or(Refusal::NoSpelling(name))
}

struct Tokens<'a, D: Dialect> {
    dialect: &'a D,
    row: HardwareScalar,
    element: String,
    word: String,
    wide: String,
    barrier: String,
}

impl<D: Dialect> Tokens<'_, D> {
    fn word_literal(&self, value: u64) -> String {
        format!("{value}{}", self.dialect.unsigned_suffix())
    }

    fn float_literal(&self, digits: &str) -> String {
        self.dialect.literal(self.row, digits)
    }

    fn constant(&self, ty: &str, name: &str, value: &str) -> Result<String, Refusal> {
        need(self.dialect.constant(ty, name, value), "constant")
    }

    fn row_loop(&self, counter: &str, start: &str, bound: &str, step: &str) -> Result<String, Refusal> {
        need(
            self.dialect.for_loop(&self.word, counter, start, bound, step),
            "for loop",
        )
    }

    fn radix_pass(&self, pass: u32) -> Result<String, Refusal> {
        let dialect = self.dialect;
        let shift = u32::BITS - RADIX_BITS * (pass + 1);
        let high = self.word_literal(u64::from(shift + RADIX_BITS));
        let shift_literal = self.word_literal(u64::from(shift));
        let (barrier, word, wide) = (&self.barrier, &self.word, &self.wide);
        let (zero, one) = (self.word_literal(0), self.word_literal(1));
        let clear = need(dialect.atomic_store("histogram[tid]", &zero), "atomic store")?;
        let digit_slot = format!(
            "histogram[(key >> {shift_literal}) & 0xFF{}]",
            dialect.unsigned_suffix()
        );
        let add = need(dialect.atomic_add(&digit_slot, &one), "atomic add")?;
        let load = need(dialect.atomic_load("histogram[digit]"), "atomic load")?;
        let walk = self.row_loop("row", "tid", "ROWS", "row += THREADS")?;
        let key_line = self.constant(word, "key", "order_key(scores[row])")?;
        Ok(format!(
            "    // pass {pass}\n\
             \tif (tid < {tid_bound}) {{ {clear} }}\n\
             \t{barrier}\n\
             \t{walk}\n\
             \t\t{key_line}\n\
             \t\tif (({wide}(key) >> {high}) == ({wide}(shared_prefix) >> {high})) {{ {add} }}\n\
             \t}}\n\
             \t{barrier}\n\
             \tif (tid == {zero}) {{\n\
             \t\t{word} need = shared_remaining;\n\
             \t\t{word} digit = {last};\n\
             \t\twhile (need > {load}) {{\n\
             \t\t\tneed -= {load};\n\
             \t\t\tdigit -= {one};\n\
             \t\t}}\n\
             \t\tshared_prefix |= digit << {shift_literal};\n\
             \t\tshared_remaining = need;\n\
             \t}}\n\
             \t{barrier}\n",
            tid_bound = self.word_literal(256),
            last = self.word_literal(255),
        ))
    }

    fn tie_walk(&self, has_keep_rows: bool) -> Result<String, Refusal> {
        let dialect = self.dialect;
        let (word, barrier) = (&self.word, &self.barrier);
        let zero = self.word_literal(0);
        let selected = format!(
            "selected ? {} : {}",
            self.float_literal("1.0"),
            self.float_literal("0.0")
        );
        let store = if has_keep_rows {
            let merged = need(
                dialect.scalar_op(ScalarOp::Maximum, &[&selected, "keep_rows[row]"]),
                "maximum",
            )?;
            format!("out[row] = {merged};")
        } else {
            format!("out[row] = {selected};")
        };
        let start = dialect.intrinsic(Intrinsic::Min, &["tid * CHUNK", "ROWS"]);
        let end = dialect.intrinsic(Intrinsic::Min, &["start + CHUNK", "ROWS"]);
        let count_walk = self.row_loop("row", "start", "end", "row++")?;
        let slot_bound = self.word_literal(u64::from(WAVES_PER_GROUP));
        let slot_walk = self.row_loop("index", &zero, &slot_bound, "index++")?;
        let within = need(dialect.lane_prefix(ScalarOp::Add, "equal_count"), "lane prefix")?;
        let simd_total = need(dialect.lane_reduce(ScalarOp::Add, "equal_count"), "lane reduce")?;
        let threshold = self.constant(word, "threshold", "shared_prefix")?;
        let ties_to_take = self.constant(word, "ties_to_take", "shared_remaining")?;
        let start_line = self.constant(word, "start", &start)?;
        let end_line = self.constant(word, "end", &end)?;
        let within_line = self.constant(word, "within", &within)?;
        let total_line = self.constant(word, "simd_total", &simd_total)?;
        let before_line = self.constant(word, "ties_before", "partials[sg_id] + within")?;
        let key_line = self.constant(word, "key", "order_key(scores[row])")?;
        let total_slot = self.constant(word, "total", "partials[index]")?;
        let tied_line = self.constant("bool", "tied", "key == threshold")?;
        let selected_line = self.constant(
            "bool",
            "selected",
            "key > threshold || (tied && ties_before + seen < ties_to_take)",
        )?;
        Ok(format!(
            "    {threshold}\n\
             \t{ties_to_take}\n\
             \t{start_line}\n\
             \t{end_line}\n\
             \t{word} equal_count = {zero};\n\
             \t{count_walk} if (order_key(scores[row]) == threshold) {{ equal_count++; }} }}\n\
             \t{within_line}\n\
             \t{total_line}\n\
             \tif (sg_lane == {zero}) {{ partials[sg_id] = simd_total; }}\n\
             \t{barrier}\n\
             \tif (tid == {zero}) {{\n\
             \t\t{word} running = {zero};\n\
             \t\t{slot_walk} {total_slot} partials[index] = running; running += total; }}\n\
             \t}}\n\
             \t{barrier}\n\
             \t{word} seen = {zero};\n\
             \t{before_line}\n\
             \t{count_walk}\n\
             \t\t{key_line}\n\
             \t\t{tied_line}\n\
             \t\t{selected_line}\n\
             \t\tif (tied) {{ seen++; }}\n\
             \t\t{store}\n\
             \t}}\n"
        ))
    }
}

/// The kernel for `resolved` named `entry`, launched `width` threads wide.
///
/// # Errors
/// [`Refusal::NotATopFractionSelect`] for another op, else [`Refusal::NoSpelling`] when an operand
/// carries a format or a lookup, the score row is not four bytes wide, or the dialect spells a
/// token the kernel needs.
pub fn top_fraction_select<D: Dialect>(
    dialect: &D,
    resolved: &BoundOp,
    entry: &str,
    width: u64,
) -> Result<String, Refusal> {
    let BoundOpKind::TopFractionSelect {
        operands,
        rows,
        has_keep_rows,
    } = &resolved.kind
    else {
        return Err(Refusal::NotATopFractionSelect);
    };
    if operands
        .iter()
        .any(|operand| operand.2.is_some() || operand.3.is_some())
    {
        return Err(Refusal::NoSpelling("top fraction select operand format"));
    }
    let row = super::accumulator_row(dialect, resolved.dtype)
        .ok_or(Refusal::NoSpelling("accumulator row"))?;
    if row.bytes() != 4 {
        return Err(Refusal::NoSpelling("top fraction select row width"));
    }
    let tokens = Tokens {
        dialect,
        row,
        element: need(dialect.scalar(row).map(String::from), "element type")?,
        word: need(dialect.unsigned(4).map(String::from), "unsigned type")?,
        wide: need(dialect.unsigned(8).map(String::from), "wide unsigned type")?,
        barrier: dialect.barrier(),
    };
    let chunk = rows.div_ceil(width);
    let mut source = head(&tokens)?;
    source.push_str(&signature(&tokens, entry, operands.len(), *has_keep_rows)?);
    source.push_str(&prelude(&tokens, (*rows, width, chunk))?);
    for pass in 0..u32::BITS / RADIX_BITS {
        source.push_str(&tokens.radix_pass(pass)?);
    }
    source.push_str(&tokens.tie_walk(*has_keep_rows)?);
    source.push_str("}\n");
    Ok(source)
}

fn head<D: Dialect>(tokens: &Tokens<'_, D>) -> Result<String, Refusal> {
    let dialect = tokens.dialect;
    let index = need(dialect.index().map(String::from), "index type")?;
    let unused = need(dialect.array(&index, "unused", &[]), "uniform field")?;
    let mut source = need(dialect.uniforms_inline(&[unused]), "inline uniforms")?;
    let (word, element) = (&tokens.word, &tokens.element);
    let zero = tokens.float_literal("0.0");
    let bits = need(dialect.to_bits(tokens.row, "value"), "bit cast")?;
    let suffix = dialect.unsigned_suffix();
    let function = dialect.function(word, "order_key", &dialect.parameter(element, "value"));
    let bits_line = tokens.constant(word, "bits", &bits)?;
    source.push_str(&format!(
        "{function} {{\n\
         \u{20}   value = (value == {zero}) ? {zero} : value;\n\
         \u{20}   {bits_line}\n\
         \u{20}   return bits ^ ((bits >> 31) ? 0xFFFFFFFF{suffix} : 0x80000000{suffix});\n}}\n\n"
    ));
    Ok(source)
}

fn signature<D: Dialect>(
    tokens: &Tokens<'_, D>,
    entry: &str,
    operand_count: usize,
    has_keep_rows: bool,
) -> Result<String, Refusal> {
    let dialect = tokens.dialect;
    let buffer = |constant, name: &str, slot| {
        need(
            dialect.buffer_parameter(constant, &tokens.element, name, slot),
            "buffer parameter",
        )
    };
    let word = &tokens.word;
    let mut source = format!(
        "{}{entry}({}, {},\n",
        dialect.kernel_keyword(),
        buffer(true, "scores", 0)?,
        buffer(true, "keep_count", 1)?
    );
    if has_keep_rows {
        source.push_str(&format!("    {},\n", buffer(true, "keep_rows", 2)?));
    }
    source.push_str(&format!(
        "    {}, {},\n\
         \t{},\n\
         \t{},\n\
         \t{}) {{\n",
        buffer(false, "out", operand_count)?,
        need(
            dialect.uniforms_parameter("u", operand_count + 1),
            "uniforms parameter"
        )?,
        need(dialect.local_position(word, "tid"), "local position")?,
        need(dialect.subgroup_position(word, "sg_id"), "subgroup position")?,
        need(dialect.lane_position(word, "sg_lane"), "lane position")?
    ));
    Ok(source)
}

fn prelude<D: Dialect>(
    tokens: &Tokens<'_, D>,
    (rows, width, chunk): (u64, u64, u64),
) -> Result<String, Refusal> {
    let dialect = tokens.dialect;
    let word = &tokens.word;
    let constants = [("ROWS", rows), ("THREADS", width), ("CHUNK", chunk)]
        .into_iter()
        .map(|(name, value)| {
            need(
                dialect.constant_expression(word, name, &tokens.word_literal(value)),
                "constant expression",
            )
        })
        .collect::<Result<Vec<_>, _>>()?
        .join(" ");
    let atomic = need(dialect.atomic_type(4), "atomic type")?;
    let shared = |ty: &str, name: &str, dims: &[usize]| {
        need(dialect.shared_array(ty, name, dims), "shared array")
    };
    let keep_value = dialect.intrinsic(
        Intrinsic::Min,
        &[&format!("{word}(keep_count[0])"), "ROWS"],
    );
    let keep = tokens.constant(word, "keep", &keep_value)?;
    let (barrier, zero) = (&tokens.barrier, tokens.word_literal(0));
    Ok(format!(
        "    {constants}\n\
         \t{}\n\
         \t{keep}\n\
         \u{20}   {}\n\
         \t{}\n\
         \t{}\n\
         \t{}\n\
         \tif (tid == {zero}) {{ shared_prefix = {zero}; shared_remaining = keep; }}\n\
         \t{barrier}\n",
        need(dialect.discard("u"), "discard")?,
        shared(&atomic, "histogram", &[256])?,
        shared(word, "partials", &[WAVES_PER_GROUP as usize])?,
        shared(word, "shared_prefix", &[])?,
        shared(word, "shared_remaining", &[])?,
    ))
}
