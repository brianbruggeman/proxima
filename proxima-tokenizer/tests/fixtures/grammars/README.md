# Vendored GBNF grammars

Source: llama.cpp (https://github.com/ggml-org/llama.cpp), `grammars/`.
Commit: `f1ea206218210afb913ae2f5d2c51faed35915da` (tag `b11236`).
License: MIT (llama.cpp `LICENSE`); the files are copied unmodified.

Files: `json.gbnf`, `arithmetic.gbnf`, `list.gbnf`, `chess.gbnf`.

The spec pins llama.cpp `b11671` for the later oracle test. That tag was not
available in the local clone when these were vendored, so they come from
`b11236`; re-vendor from `b11671` when it is fetched.
