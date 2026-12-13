//! A straight single-width port of `multiclass_probability` (`op_svm_classifier.py:20-54`), the
//! replay the Platt tests compare the lowered, unrolled program against. It breaks as the reference
//! does and follows the reference's order of operations, including that `Q[t, t+1:]` is one dot
//! product written over the whole slice (`:33`).

use proxima_tensor::op::ConstantLiteral;

const ROUNDS: usize = 100;

fn unit_count(classes: usize) -> ConstantLiteral {
    ConstantLiteral::from(u8::try_from(classes).expect("a class count is small"))
}

fn coupling_matrix(rates: &[Vec<ConstantLiteral>]) -> Vec<Vec<ConstantLiteral>> {
    let classes = rates.len();
    let square = |row: usize, column: usize| rates[row][column] * rates[row][column];
    let mut matrix = vec![vec![0.0; classes]; classes];
    for column in 0..classes {
        let before: ConstantLiteral = (0..column).map(|row| square(row, column)).sum();
        let after: ConstantLiteral = (column + 1..classes).map(|row| square(row, column)).sum();
        matrix[column][column] = before + after;
        for row in 0..column {
            matrix[column][row] = matrix[row][column];
        }
        let dot: ConstantLiteral = (column + 1..classes)
            .map(|row| -rates[row][column] * rates[column][row])
            .sum();
        matrix[column][column + 1..].fill(dot);
    }
    matrix
}

pub fn couple(rates: &[Vec<ConstantLiteral>], tolerance: ConstantLiteral) -> Vec<ConstantLiteral> {
    let classes = rates.len();
    let matrix = coupling_matrix(rates);
    let mut weights = vec![1.0 / unit_count(classes); classes];
    for _ in 0..classes.max(ROUNDS) {
        let mut residuals: Vec<ConstantLiteral> = (0..classes)
            .map(|row| {
                (0..classes)
                    .map(|col| matrix[row][col] * weights[col])
                    .sum()
            })
            .collect();
        let mut energy: ConstantLiteral =
            (0..classes).map(|col| weights[col] * residuals[col]).sum();
        let worst = residuals.iter().fold(0.0, |held: ConstantLiteral, found| {
            held.max((found - energy).abs())
        });
        if worst < tolerance {
            break;
        }
        for class in 0..classes {
            let diff = (energy - residuals[class]) / matrix[class][class];
            let inner = diff * matrix[class][class] + 2.0 * residuals[class];
            weights[class] += diff;
            let divisor = 1.0 + diff;
            energy = (energy + diff * inner) / (divisor * divisor);
            weights.iter_mut().for_each(|weight| *weight /= divisor);
            for (index, residual) in residuals.iter_mut().enumerate() {
                *residual = (*residual + diff * matrix[class][index]) / divisor;
            }
        }
    }
    weights
}
