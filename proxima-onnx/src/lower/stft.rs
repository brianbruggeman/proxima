//! `STFT` (opset 17): frames cut from the signal by `Slice` every `frame_step`,
//! joined with `Concat`, weighted by the optional `window` with `Mul`, then the
//! DFT plans of [`super::dft_frame`] along the frame axis.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use proxima_tensor::Op;

use super::dft::{DftSpec, constant_scalar};
use super::dft_frame::lower_planned;
use super::extra::reject;
use super::function::{BodyStep, lower_body};
use super::{FoldState, LowerError, Value, attr_int, lookup, optional_input};
use crate::messages::NodeProto;

struct Framing {
    step: u64,
    length: u64,
    frames: u64,
}

/// `STFT(signal, frame_step, window?, frame_length?)` into `output`.
pub(super) fn lower_stft(
    program: &mut Vec<Op>,
    values: &mut BTreeMap<String, Value>,
    fold: &mut FoldState,
    node: &NodeProto<'_>,
) -> Result<(), LowerError> {
    let signal = lookup(values, node, 0)?.shape.clone();
    let window = match optional_input(node, 2) {
        Some(_) => Some(lookup(values, node, 2)?.shape.clone()),
        None => None,
    };
    let framing = framing(node, fold, &signal, window.as_deref())?;
    let output = node.output.first().copied().unwrap_or("");
    let framed = format!("{output}/Windowed");
    let spec = DftSpec {
        input: &framed,
        output,
        shape: alloc::vec![signal[0], framing.frames, framing.length, signal[2]],
        axis: 2,
        length: framing.length,
        onesided: attr_int(node, "onesided").unwrap_or(1) != 0,
        inverse: false,
    };
    let body = frame_steps(node, output, &framing, window.is_some());
    lower_body(program, values, fold, &body)?;
    lower_planned(program, values, fold, node, &spec)
}

fn framing(
    node: &NodeProto<'_>,
    fold: &FoldState,
    signal: &[u64],
    window: Option<&[u64]>,
) -> Result<Framing, LowerError> {
    if signal.len() != 3 {
        let reason = format!(
            "STFT signal must be [batch, length, 1 or 2], found rank {}",
            signal.len()
        );
        return Err(reject(node, reason));
    }
    let step = constant_scalar(node, fold, 1)?
        .filter(|&step| step > 0)
        .ok_or_else(|| {
            reject(
                node,
                String::from("STFT frame_step must be a positive lower-time scalar"),
            )
        })?;
    let given = constant_scalar(node, fold, 3)?;
    let length = given
        .or_else(|| window.map(|shape| shape[0] as i64))
        .unwrap_or(signal[1] as i64);
    if length < 1
        || length as u64 > signal[1]
        || window.is_some_and(|shape| shape[0] as i64 != length)
    {
        let reason = format!(
            "STFT frame_length {length} must be positive, fit the signal and match the window"
        );
        return Err(reject(node, reason));
    }
    let frames = 1 + (signal[1] - length as u64) / step as u64;
    Ok(Framing {
        step: step as u64,
        length: length as u64,
        frames,
    })
}

fn frame_steps(
    node: &NodeProto<'_>,
    output: &str,
    framing: &Framing,
    windowed: bool,
) -> Vec<BodyStep> {
    let name = |local: &str| format!("{output}/{local}");
    let signal = node.input.first().copied().unwrap_or("");
    let mut steps = alloc::vec![BodyStep::ints_constant(&name("FrameAxes"), &[1])];
    let mut slots = Vec::new();
    for frame in 0..framing.frames {
        let begin = (frame * framing.step) as i64;
        let slot = |local: &str| format!("{output}/{local}{frame}");
        steps.extend([
            BodyStep::ints_constant(&slot("FrameBegin"), &[begin]),
            BodyStep::ints_constant(&slot("FrameEnd"), &[begin + framing.length as i64]),
            BodyStep::new(
                "Slice",
                &[
                    signal,
                    &slot("FrameBegin"),
                    &slot("FrameEnd"),
                    &name("FrameAxes"),
                ],
                &[&slot("FrameCut")],
            ),
            BodyStep::new(
                "Unsqueeze",
                &[&slot("FrameCut"), &name("FrameAxes")],
                &[&slot("FrameRow")],
            ),
        ]);
        slots.push(slot("FrameRow"));
    }
    let rows: Vec<&str> = slots.iter().map(String::as_str).collect();
    steps.push(BodyStep::new("Concat", &rows, &[&name("Frames")]).int("axis", 1));
    steps.extend(window_steps(node, output, windowed));
    steps
}

fn window_steps(node: &NodeProto<'_>, output: &str, windowed: bool) -> Vec<BodyStep> {
    let name = |local: &str| format!("{output}/{local}");
    let Some(window) = optional_input(node, 2).filter(|_| windowed) else {
        return alloc::vec![BodyStep::new(
            "Identity",
            &[&name("Frames")],
            &[&name("Windowed")]
        )];
    };
    alloc::vec![
        BodyStep::new(
            "Unsqueeze",
            &[window, &name("FrameAxes")],
            &[&name("WindowCol")]
        ),
        BodyStep::new(
            "Mul",
            &[&name("Frames"), &name("WindowCol")],
            &[&name("Windowed")]
        ),
    ]
}
