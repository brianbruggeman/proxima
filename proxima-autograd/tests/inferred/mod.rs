//! The tests' own shape step: infer the program once, then differentiate against it.

// the fixtures are hand-built to infer; an expect failure here IS the test failing.
#![allow(clippy::expect_used)]
// the helper serves several test binaries and each reads only one of its two functions.
#![allow(dead_code)]

use proxima_autograd::AutogradError;
use proxima_autograd::adjoint::differentiate_wanted as differentiate_wanted_over;
use proxima_autograd::adjoint::{Differentiated, differentiate as differentiate_over};
use proxima_tensor::{NodeId, Op, infer};

pub fn differentiate(program: &[Op], loss: NodeId) -> Result<Differentiated, AutogradError> {
    let shapes = infer(program, &[]).expect("the program infers");
    differentiate_over(program, loss, &shapes)
}

pub fn differentiate_wanted(
    program: &[Op],
    loss: NodeId,
    wanted: &[NodeId],
) -> Result<Differentiated, AutogradError> {
    let shapes = infer(program, &[]).expect("the program infers");
    differentiate_wanted_over(program, loss, wanted, &shapes)
}
