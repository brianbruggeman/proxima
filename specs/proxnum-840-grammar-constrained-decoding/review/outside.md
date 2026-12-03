# outside-diff rows (card candidates, not absorbed)

- omega/src/render/block.rs:1268-1276; omega/src/bind_plan.rs:212-217: `reads_format` admits any non-CPU executor's format through `render::lowers`, which probes only the Msl dialect, so a WGSL or CUDA executor passes admission for a format its own dialect may refuse (for example a Q1_0 gathered operand). New card: make `reads_format` probe the executor's own dialect so admission states what each backend renders. Does not block PROXNUM-840..844.
