//! Runs the conformance runner's own unit tests under `cargo test`/`cargo val`:
//! the runner lives in `support/` so the example and any future ratchet test
//! share one copy, and its `#[cfg(test)] mod tests` compile into this binary.

#[path = "support/conformance.rs"]
mod conformance;
