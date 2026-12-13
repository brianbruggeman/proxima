use core::fmt;
use std::any::Any;
use std::panic::{self, AssertUnwindSafe};

/// The pipeline stage an [`Outcome::Error`] was raised at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Read,
    Parse,
    Lower,
    Decode,
    Plan,
    Evaluate,
    Compare,
}

impl Stage {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Parse => "parse",
            Self::Lower => "lower",
            Self::Decode => "decode",
            Self::Plan => "plan",
            Self::Evaluate => "evaluate",
            Self::Compare => "compare",
        }
    }
}

/// What running one node test directory produced.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Pass,
    Fail {
        output: usize,
        index: usize,
        got: String,
        want: String,
    },
    ShapeFail {
        output: usize,
        got: Vec<u64>,
        want: Vec<i64>,
    },
    Unsupported {
        op_type: String,
    },
    Error {
        stage: Stage,
        message: String,
    },
    Panic {
        stage: Stage,
        message: String,
    },
}

impl fmt::Display for Outcome {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pass => write!(formatter, "pass"),
            Self::Fail {
                output,
                index,
                got,
                want,
            } => write!(
                formatter,
                "fail output={output} index={index} got={got} want={want}"
            ),
            Self::ShapeFail { output, got, want } => write!(
                formatter,
                "fail output={output} shape got={got:?} want={want:?}"
            ),
            Self::Unsupported { op_type } => write!(formatter, "unsupported op_type={op_type}"),
            Self::Error { stage, message } => {
                let line = message.replace('\n', " ");
                write!(formatter, "error stage={} message={line}", stage.name())
            }
            Self::Panic { stage, message } => {
                let line = message.replace('\n', " ");
                write!(formatter, "error stage={} panic={line}", stage.name())
            }
        }
    }
}

pub(super) fn panicked(stage: Stage, message: String) -> Outcome {
    Outcome::Panic { stage, message }
}

pub(super) fn error(stage: Stage, message: impl fmt::Display) -> Outcome {
    Outcome::Error {
        stage,
        message: message.to_string(),
    }
}

// a panic inside the evaluator must cost one test, not the whole suite run
pub(super) fn guarded<T>(work: impl FnOnce() -> T) -> Result<T, String> {
    panic::catch_unwind(AssertUnwindSafe(work)).map_err(|payload| panic_message(payload.as_ref()))
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|message| (*message).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string payload".to_owned())
}
