//! The cross-lane fold of an op that is not a [`proxima_tensor::BoundOpKind::Reduce`].
//!
//! [`super::lane_fold`] refuses every kind but a reduce and reads its operands through runtime
//! uniforms; a kernel that folds its own private accumulators (a softmax's row max and weight sum)
//! gets the same two halves here: [`lane_accumulate`] is the lane-strided seeded accumulate and
//! [`group_fold`] the combine across the wave and, past one wave, the merge across the waves of
//! the group. Both are generic over [`Dialect`], so a backend spells tokens and gets the form.
//!
//! Teaching pointer: [`super::lane_fold`] is the same shape for a reduce; the kernel using this is
//! [`super::cached_softmax_weights`].

use alloc::format;
use alloc::string::{String, ToString};

use proxima_tensor::{ReduceInit, ScalarOp};

use super::dialect::Dialect;
use super::refusal::Refusal;
use proxima_numeric::DType;

/// The name the group fold reads the lane's index in its group by.
pub const LOCAL: &str = "local";

/// Append the seeded accumulate of lane-strided `reads` under `fold` into `accumulator{index}`:
/// the accumulator starts at `fold.1`, the first value seeds it, and each later value merges
/// under `fold.0`. `loop_head` opens the lane-strided loop and `reads` declare the `value` it
/// merges, each already a statement.
///
/// # Errors
/// [`Refusal::NoSpelling`] when the dialect spells no fold start, merge or declaration.
pub fn lane_accumulate<D: Dialect>(
    dialect: &D,
    source: &mut String,
    fold: (ScalarOp, ReduceInit),
    index: u32,
    accumulator: DType,
    loop_head: &str,
    reads: &[String],
) -> Result<(), Refusal> {
    let element_type = element_type(dialect, accumulator)?;
    let (op, init) = fold;
    let name = format!("accumulator{index}");
    let seeded = format!("seeded{index}");
    let start = dialect
        .fold_init(init, accumulator)
        .ok_or(Refusal::NoSpelling("fold start"))?;
    let merged = dialect
        .scalar_op(op, &[&name, "value"])
        .ok_or(Refusal::NoSpelling("fold merge"))?;
    source.push_str(&format!(
        "\t{}\n",
        dialect.variable(&element_type, &name, &start)
    ));
    source.push_str(&format!(
        "\t{}\n",
        dialect.variable("bool", &seeded, "false")
    ));
    source.push_str(&format!("\t{loop_head}\n"));
    for read in reads {
        source.push_str(&format!("\t\t{read}\n"));
    }
    let chosen = dialect.select(&seeded, &merged, "value");
    source.push_str(&format!(
        "\t\t{name} = {chosen};\n\t\t{seeded} = true;\n\t}}\n"
    ));
    Ok(())
}

/// Append the fold of `accumulator{index}` across the `width` lanes of a group of `wave`-lane
/// waves, leaving `reduced{index}` declared and equal in every lane.
///
/// One wave (`width == wave`) is the dialect's lane reduce. More than one is each wave's partial
/// stored by its first lane, a barrier, lane 0's serial fold of the partials into a shared scalar,
/// a second barrier, and every lane reading that scalar back.
///
/// # Errors
/// [`Refusal::Malformed`] when `wave` does not divide `width`, else [`Refusal::NoSpelling`] when
/// the dialect spells a token the fold needs.
pub fn group_fold<D: Dialect>(
    dialect: &D,
    source: &mut String,
    op: ScalarOp,
    index: u32,
    accumulator: DType,
    (width, wave): (u64, u64),
) -> Result<(), Refusal> {
    if wave == 0 || width % wave != 0 {
        return Err(Refusal::Malformed(
            "the wave width does not divide the group width",
        ));
    }
    let element_type = element_type(dialect, accumulator)?;
    let reduced = format!("reduced{index}");
    let combined = dialect
        .lane_reduce(op, &format!("accumulator{index}"))
        .ok_or(Refusal::NoSpelling("lane reduce"))?;
    if width == wave {
        source.push_str(&format!(
            "\t{}\n",
            dialect.declare(&element_type, &reduced, &combined)
        ));
        return Ok(());
    }
    push_wave_merge(
        dialect,
        source,
        (op, index),
        &element_type,
        (&combined, width / wave, wave),
    )
}

fn element_type<D: Dialect>(dialect: &D, accumulator: DType) -> Result<String, Refusal> {
    let row = super::accumulator_row(dialect, accumulator)
        .ok_or(Refusal::NoSpelling("accumulator row"))?;
    dialect
        .scalar(row)
        .map(String::from)
        .ok_or(Refusal::NoSpelling("accumulator type"))
}

fn push_wave_merge<D: Dialect>(
    dialect: &D,
    source: &mut String,
    (op, index): (ScalarOp, u32),
    element_type: &str,
    (combined, waves, wave): (&str, u64, u64),
) -> Result<(), Refusal> {
    let missing = Refusal::NoSpelling("wave merge");
    let suffix = dialect.unsigned_suffix();
    let word = dialect.unsigned(4).ok_or(missing)?;
    let reduced = format!("reduced{index}");
    let shared = format!("{reduced}_shared");
    let partials = format!("partials{index}");
    let partial = format!("partial{index}");
    let waves_text = waves.to_string();
    let merge = dialect
        .scalar_op(op, &[&reduced, &format!("{partials}[fold_index]")])
        .ok_or(missing)?;
    let partial_array = dialect
        .shared_array(element_type, &partials, &[waves as usize])
        .ok_or(missing)?;
    let shared_scalar = dialect
        .shared_array(element_type, &shared, &[])
        .ok_or(missing)?;
    let fold_loop = dialect
        .for_loop(
            &word,
            "fold_index",
            &format!("1{suffix}"),
            &format!("{waves_text}{suffix}"),
            "++fold_index",
        )
        .ok_or(missing)?;
    let lane = format!("{} % {wave}{suffix} == 0{suffix}", LOCAL);
    source.push_str(&format!("\t{partial_array}\n"));
    source.push_str(&format!(
        "\t{}\n",
        dialect.declare(element_type, &partial, combined)
    ));
    source.push_str(&format!(
        "\t{} {partials}[{} / {wave}{suffix}] = {partial}; }}\n",
        dialect.branch(&lane),
        LOCAL
    ));
    source.push_str(&format!("\t{}\n\t{shared_scalar}\n", dialect.barrier()));
    source.push_str(&format!(
        "\t{}\n",
        dialect.branch(&format!("{} == 0{suffix}", LOCAL))
    ));
    source.push_str(&format!(
        "\t\t{}\n",
        dialect.declare(element_type, &reduced, &format!("{partials}[0]"))
    ));
    source.push_str(&format!(
        "\t\t{fold_loop}\n\t\t\t{reduced} = {merge};\n\t\t}}\n"
    ));
    source.push_str(&format!(
        "\t\t{shared} = {reduced};\n\t}}\n\t{}\n",
        dialect.barrier()
    ));
    source.push_str(&format!(
        "\t{}\n",
        dialect.declare(element_type, &reduced, &shared)
    ));
    Ok(())
}
