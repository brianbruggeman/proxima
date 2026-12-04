use proxima_numeric::{DType, Numerics};
use proxima_tensor::cpu::Evaluated;
use proxima_tensor::{
    Extent, IndexMap, Keep, NodeId, Op, Reduce, ReduceInit, ScalarOp, append, projection,
};

pub fn scan_program(
    numerics: &Numerics,
    outer: &[u32],
    width: u32,
    body: ScalarOp,
    init: ReduceInit,
    name: Option<&str>,
) -> Result<(Vec<Op>, NodeId), String> {
    let dtype = scan_dtype(numerics)?;
    let mut program = Vec::new();
    let source = append(&mut program, scan_input(dtype, outer, width, name));
    let scan = append(
        &mut program,
        scan_op(dtype, outer.len() + 1, source, body, init),
    );
    Ok((program, scan))
}

fn scan_dtype(numerics: &Numerics) -> Result<DType, String> {
    let layout = numerics
        .accumulator
        .element_layout()
        .ok_or("the accumulator is not a scalar layout")?;
    Ok(DType::Layout(layout))
}

fn scan_input(dtype: DType, outer: &[u32], width: u32, name: Option<&str>) -> Op {
    let mut shape: Vec<Extent> = outer.iter().map(|extent| Extent::Static(*extent)).collect();
    shape.push(Extent::Static(width));
    Op::Input {
        dtype,
        shape,
        name: name.map(Into::into),
    }
}

fn scan_op(dtype: DType, rank: usize, operand: NodeId, body: ScalarOp, init: ReduceInit) -> Op {
    let dims: Vec<u16> = (0..rank as u16).collect();
    let map = IndexMap::Affine(projection(rank as u16, &dims));
    Op::Reduce(Reduce {
        dtype,
        body,
        init,
        operand,
        in_map: map.clone(),
        out_map: map,
        keep: Keep::Scan,
        name: None,
    })
}

pub fn scan_len(outer: &[u32], width: u32) -> usize {
    let lines = outer.iter().product::<u32>() as usize;
    let columns = width as usize;
    lines * columns
}

pub fn compare(label: &str, actual: &Evaluated, expected: &Evaluated) -> Result<(), String> {
    let (left, right) = (actual.root(), expected.root());
    assert_eq!(
        left.len(),
        right.len(),
        "{label}: the scan must write every element"
    );
    let mut pairs = left.iter().zip(right).enumerate();
    match pairs.find(|(_, (lhs, rhs))| (**lhs - **rhs).abs() > 1e-4) {
        Some((index, (lhs, rhs))) => Err(format!(
            "{label}: first mismatch at {index}: {lhs} vs {rhs}"
        )),
        None => Ok(()),
    }
}
