use super::typed_eval::{ELEMENT_ROWS, Element, layout_row_check};
use crate::op::ConstantLiteral;
use crate::{BoundOp, Op};
use proxima_numeric::DType;

/// Which element a node computes in, chosen once from its [`DType`] so the
/// evaluator names a path instead of comparing the dtype per node.
///
/// `Word` is the evaluator's word, the dtype of [`ConstantLiteral`], that every
/// word kernel runs. `Exact` is a typed element with its own row in
/// `ELEMENT_ROWS` (the index it holds): its word kernel runs as `Word` does, then
/// [`super::exact_store`] converts each word into the row (rounding a float row,
/// refusing a word an integer or Bool row cannot hold) and rewrites the word slot
/// with the row's own values.
///
/// `Layout` is the one row of every scalar layout with no `ELEMENT_ROWS` entry of its own,
/// read at run time from the dtype it holds; it stores through
/// [`super::typed_eval::store_layout_words`] the way `Exact` stores through its row.
///
/// A dtype with neither takes `Word`: a layout the codec cannot narrow to stays refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ComputeElement {
    Word,
    Exact(u8),
    Layout(DType),
}

const WORD: DType = <ConstantLiteral as Element>::DTYPE;

// every `Exact` index fits its u8, so the `as u8` below cannot truncate
const _: () = assert!(ELEMENT_ROWS.len() <= u8::MAX as usize);

/// The width of the widest float row the evaluator carries, scanned from the table
/// by property, never by position.
const WIDEST_FLOAT_BITS: usize = widest_float_bits();

const fn widest_float_bits() -> usize {
    let mut widest = 0;
    let mut index = 0;
    while index < ELEMENT_ROWS.len() {
        let dtype = ELEMENT_ROWS[index].dtype;
        if dtype.is_float() && dtype.bits() > widest {
            widest = dtype.bits();
        }
        index += 1;
    }
    widest
}

/// The widest float row, the one the f64 island runs.
fn is_widest_float(dtype: DType) -> bool {
    dtype.is_float() && dtype.bits() == WIDEST_FLOAT_BITS
}

impl ComputeElement {
    /// The word is tried first; a table scan runs only on a miss. No allocation.
    pub(super) fn of(dtype: DType) -> Self {
        if dtype == WORD {
            return Self::Word;
        }
        match ELEMENT_ROWS.iter().position(|row| row.dtype == dtype) {
            Some(row) => Self::Exact(row as u8),
            None if layout_row_check(dtype).is_ok() => Self::Layout(dtype),
            None => Self::Word,
        }
    }

    /// One element per bound op, indexed like the bound ops.
    pub(super) fn plan(ops: &[BoundOp]) -> Box<[Self]> {
        ops.iter().map(|op| Self::of(op.dtype)).collect()
    }

    /// One element per program node, indexed like the program: unlike [`ComputeElement::plan`] it
    /// covers the input leaves no bound op stands for, so a reader of any node (a bitcast
    /// reading its source) finds that node's row from the program's own dtype.
    pub(super) fn plan_nodes(program: &[Op]) -> Box<[Self]> {
        program.iter().map(|node| Self::of(node.dtype())).collect()
    }

    /// Whether this is the widest float row, the one the f64 island runs; read
    /// from the row's own dtype, never its position.
    pub(super) fn is_wide(self) -> bool {
        let Self::Exact(row) = self else {
            return false;
        };
        is_widest_float(ELEMENT_ROWS[usize::from(row)].dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proxima_numeric::DType::*;

    fn row_where(property: impl Fn(DType) -> bool) -> DType {
        ELEMENT_ROWS
            .iter()
            .map(|row| row.dtype)
            .find(|dtype| property(*dtype))
            .expect("the table has a row with the property")
    }

    #[test]
    fn the_wide_row_is_the_one_float_row_at_the_widest_width() {
        let wide = row_where(is_widest_float);
        let wide_rows = ELEMENT_ROWS
            .iter()
            .filter(|row| is_widest_float(row.dtype))
            .count();
        assert_eq!(wide_rows, 1);
        assert!(ComputeElement::of(wide).is_wide());
        assert!(!ComputeElement::of(WORD).is_wide());
    }

    #[test]
    fn a_dtype_picks_the_word_or_a_row_and_bool_has_a_row() {
        let integer = row_where(DType::is_integer);
        let wide = row_where(is_widest_float);
        assert_eq!(ComputeElement::of(WORD), ComputeElement::Word);
        assert!(matches!(ComputeElement::of(Bool), ComputeElement::Exact(_)));
        assert!(matches!(ComputeElement::of(wide), ComputeElement::Exact(_)));
        assert!(!ComputeElement::of(integer).is_wide());
        assert!(matches!(
            ComputeElement::of(integer),
            ComputeElement::Exact(_)
        ));
    }
}

#[cfg(test)]
mod allocation_tests {
    use super::*;
    use crate::Extent;
    use crate::ScalarOp;
    use crate::cpu::typed_eval::TypedBuffer;
    use crate::cpu::{
        build_static_arena, evaluate, run_resolved_nodes_in_arena, take_or_allocate_element,
    };
    use crate::op::NodeId;
    use crate::spec::{count_constant, elementwise, input_leaf, rmsnorm, scalar_constant};
    use proxima_numeric::DType::*;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::collections::BTreeMap;

    thread_local! {
        static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    }

    struct CountingAllocator;

    // SAFETY: every call forwards to `System` unchanged; the counter only observes.
    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
            unsafe { System.alloc(layout) }
        }
        unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
            unsafe { System.dealloc(pointer, layout) }
        }
    }

    #[global_allocator]
    static ALLOCATOR: CountingAllocator = CountingAllocator;

    fn allocations() -> usize {
        ALLOCATIONS.with(Cell::get)
    }

    #[test]
    fn a_one_shot_evaluate_allocates_the_same_on_its_hundred_thousandth_call_as_its_first() {
        let word = WORD;
        let (rows, width) = (4usize, 16usize);
        let mut program = Vec::new();
        let x = input_leaf(
            &mut program,
            word,
            vec![Extent::Static(rows as u32), Extent::Static(width as u32)],
            "x",
        );
        let gamma = input_leaf(
            &mut program,
            word,
            vec![Extent::Static(width as u32)],
            "gamma",
        );
        let eps = scalar_constant(&mut program, 1e-6);
        let count = count_constant(&mut program, width as u32);
        let normed = rmsnorm(&mut program, x, gamma, count, eps).expect("rms norm builds");
        let data = (0..rows * width)
            .map(|index| index as _)
            .collect::<Vec<_>>();
        let weights = vec![1.5; width];
        let run = || evaluate(&program, &[], &[&data, &weights], &[normed]).expect("evaluates");

        drop(run());
        let before = allocations();
        drop(run());
        let first_call = allocations() - before;
        let mut last_call = 0;
        for _ in 0..100_000 {
            let before = allocations();
            drop(run());
            last_call = allocations() - before;
        }
        println!(
            "allocations per one-shot evaluate: first={first_call} last={last_call} over 100000 calls"
        );
        assert!(
            first_call > 0,
            "evaluate allocates its output; zero means the counter saw nothing"
        );
        assert_eq!(first_call, last_call);
    }

    #[test]
    fn a_steady_state_store_allocates_nothing_over_a_hundred_thousand_calls() {
        let below_word = ELEMENT_ROWS
            .iter()
            .map(|candidate| candidate.dtype)
            .find(|dtype| dtype.is_float() && dtype.bits() < WORD.bits())
            .expect("the table has a row narrower than the word");
        for dtype in [Bool, below_word] {
            let row = ELEMENT_ROWS
                .iter()
                .find(|candidate| candidate.dtype == dtype)
                .expect("the dtype has a row");
            let mut words = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0];
            let mut slot = None;

            let before = allocations();
            (row.store)(NodeId(0), &mut words, &mut slot).expect("the first store holds the words");
            let first_call = allocations() - before;
            let before = allocations();
            for _ in 0..100_000 {
                (row.store)(NodeId(0), &mut words, &mut slot)
                    .expect("a steady-state store holds the words");
            }
            let steady = allocations() - before;

            println!("{dtype:?} store allocations: first={first_call} steady={steady}");
            assert!(
                first_call > 0,
                "the first store allocates its row; zero means the counter saw nothing"
            );
            assert_eq!(steady, 0);
            assert_eq!(slot.as_ref().map(TypedBuffer::len), Some(words.len()));
        }
    }

    /// The island draws its widened accumulation buffer from the typed free
    /// list (the widest float row, narrowed to the word here); a steady-state
    /// arena call must not allocate one.
    #[test]
    fn an_island_arena_call_allocates_zero_in_steady_state() {
        let mut program = Vec::new();
        let count = count_constant(&mut program, 4);
        let narrowed = elementwise(&mut program, WORD, ScalarOp::Identity, &[(count, "->")])
            .expect("the scalar narrow builds");
        let mut arena = build_static_arena(&program, &[], &[narrowed]).expect("arena builds");
        let mut run = || run_resolved_nodes_in_arena(&mut arena, &BTreeMap::new()).expect("runs");
        run();
        let before = allocations();
        for _ in 0..100_000 {
            run();
        }
        let after = allocations();
        assert_eq!(
            after, before,
            "a steady-state island call must reuse the typed pool, not allocate"
        );
    }

    /// The exact table's Int32 index node draws from and returns to the same
    /// typed free list; this measures the draw itself (the `data.to_vec()` this
    /// card replaces with a pooled draw in `bind_step_blocks`).
    #[test]
    fn an_exact_int32_index_buffer_draw_allocates_zero_in_steady_state() {
        let mut pool: Vec<TypedBuffer> = Vec::new();
        pool.push(Element::wrap(vec![0i32; 4]));
        let before = allocations();
        for _ in 0..100_000 {
            let buffer = take_or_allocate_element::<i32>(&mut pool, 4);
            pool.push(Element::wrap(buffer));
        }
        let after = allocations();
        assert_eq!(
            after, before,
            "a warm typed pool's i32 draw must reuse its buffer, not allocate"
        );
    }
}
