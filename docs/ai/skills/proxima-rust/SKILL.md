---
name: proxima-rust
description: Apply the production Rust baseline before implementing or reviewing Proxima code, Omega compiler or backend changes, and ragd integrations that use Proxima. Covers borrowed byte streams, allocation-free pipes, stable Rust, shared lowering and numeric formats. Skip unrelated Rust work and model evaluation prompts.
---

# Proxima production Rust

Apply these defaults before writing code and again when reviewing the diff. Keep them in the engineering workflow. Never inject them into model prompts, benchmarks or generated user content.

## Build from existing primitives

- Trace the normal caller and look for an existing primitive, pipe, configuration setting and test. Extend the shared implementation. Use stable Rust and the workspace minimum supported version.
- Express state transitions as a sans-I/O finite state machine. Compose Proxima primitives with async `Pipe`. Synchronous stages should finish on first poll without spawning, boxing a future, allocating, blocking or starting an executor per item.
- Use static dispatch, generics and return-position `impl Trait` in traits (RPITIT). Use type alias `impl Trait` (TAIT) only when stable on the supported compiler. Otherwise use a concrete type or RPITIT.
- For independent work use Proxima's parallel iterator and existing pool. Check the current exports and callers for `par_iter` (see `prime/src/os/par.rs`). Keep small or ordered work sequential. Avoid direct Rayon dependencies and private thread pools.

## Keep the hot path bounded

- Target zero overhead, zero heap allocation, zero copies, zero locks and `no_std`. Prefer `core`, borrowed `&[u8]`, typed IDs and borrowed views. Stream into caller-owned destinations with backpressure. Avoid `str`, `String`, UTF conversion, cloning, collecting and formatting inside the data path.
- Use bounded stack scratch for small fixed limits. For larger state reuse caller-owned storage or a preallocated arena. Check capacity and overflow. Avoid unbounded stack growth, hidden spills, per-item synchronization and repeated initialization.
- Derive sizes from input layouts, capabilities or named constants. Use `conflaguration` and generated build-time sizing when possible. Resolve runtime settings once at the boundary. Avoid magic numbers and strings.
- Isolate necessary I/O, text, shader source generation and allocation at the boundary. Document any unavoidable cost and its frequency. Test fixtures may own reference data. Never infer production allocation behavior from fixtures.

## Lower once across targets

- Keep model, file format, numeric layout and hardware independent. Detect and read the source into a config, validate separately, then gate the owned streaming pipe. Share load, operation selection and lowering. Reuse cached lowering only when its inputs and capabilities match.
- Carry `proxima-numeric` formats, layouts, scales, strides and precision policy through the IR. Let layout facts determine packing. Preserve independent key and value formats, accumulator semantics and tail handling. Never choose a format by model name or assume a fixed width.
- Put policy and optimization in shared lowering before target selection. Backends supply capabilities and render the selected operations. Avoid bespoke model paths, hardware forks and benchmark-only shortcuts.

## Verify before landing

Check the changed production path for allocation, copies, locks, strings, duplicated policies and repeated work. Exercise the normal entry point, boundaries and an adverse control. For lowering, compare real target outputs with the numeric reference. For speed or resource claims, use matched release runs and distinguish first request, warm, cache state and system energy. Check supported feature tiers with `--no-default-features` where applicable. That check alone cannot prove zero allocations. Report any remaining cost or unverified claim.
