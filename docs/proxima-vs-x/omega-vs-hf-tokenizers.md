# omega vs Hugging Face tokenizers

Counterpart of Hugging Face `tokenizers`: `proxima-tokenizer` is a sans-IO byte-level BPE encoder over a caller-supplied `Vocab`, or one parsed from GGUF metadata or a `tokenizer.json`. It covers byte-level BPE, char-level BPE and SentencePiece-style greedy merging. It does not implement WordPiece, a normalizer pipeline or literature Unigram Viterbi: `proxima-onnx/examples/bge_eval.rs:22-29` hand-builds BGE's token ids because BGE declares `BertNormalizer`, `BertPreTokenizer` and WordPiece. This page carries no measured number. Every value cell in Measured reads `rerun pending`; the rerun named under the table fills each one with a fresh run at a known commit.

## Answer table

Incumbent: Hugging Face `tokenizers`. No checkout of it is used here, so every incumbent cell is "upstream docs, not verified here". Proxima cells cite files opened for this page.

| question | proxima-tokenizer | HF `tokenizers` |
|---|---|---|
| what it is | sans-IO byte-level BPE; encode and decode over a `Vocab`, `proxima-tokenizer/src/lib.rs:16-17` | a tokenizer library with a normalizer, pre-tokenizer, model, post-processor, decoder pipeline; upstream docs, not verified here |
| BPE | byte-level over the GPT-2 alphabet, `src/lib.rs:26-30`; char-level BPE, merges keyed on UTF-8 chars with `▁`, `src/lib.rs:32-36` | upstream docs, not verified here |
| SentencePiece | greedy highest-score pair merge matching llama.cpp's SPM path, `src/unigram.rs:1-16`; picked by `Vocab::is_unigram`, never a caller flag, `proxima-tokenizer/src/pipe.rs:68-70` | upstream docs, not verified here |
| Unigram (Viterbi lattice) | not implemented; the module doc says the lattice form is llama.cpp's `t5` family, "a different checkpoint family this crate does not target", `src/unigram.rs:13-15` | upstream docs, not verified here |
| WordPiece | not implemented, `proxima-onnx/examples/bge_eval.rs:22-29` | upstream docs, not verified here |
| pre-tokenizers | 9 `PreType` rules mirroring llama.cpp's pre-type names: `src/pretokenize.rs:31-70`; selected by GGUF `tokenizer.ggml.pre`, `src/lib.rs:26-29` | upstream docs, not verified here |
| `tokenizer.json` pre-tokenizer | maps only `ByteLevel` with `use_regex`, or `Digits` then `ByteLevel`; anything else is a typed error, never a silent fallback, `src/tokenizer_json.rs:17-21` | reads every pre-tokenizer type; upstream docs, not verified here |
| normalizers | no normalizer stage; SPM input gets `unigram::escape` only, `proxima-tokenizer/src/pipe.rs:68-70`. `tokenizer.json` normalizer blocks are written on export (`src/hf_write.rs:10`) and not read | upstream docs, not verified here |
| special tokens | `TokenType` has 7 kinds, `src/vocab.rs:20-28` | upstream docs, not verified here |
| end-of-generation set | inferred from the checkpoint alone, no built-in token list, `src/eog.rs:1-3` | upstream docs, not verified here |
| chat templates | Jinja through `minijinja` with `pycompat`, `render_chat` at `src/chat_template.rs:83`; feature `chat-template`, std-only, `src/chat_template.rs:9-14` | upstream docs, not verified here |
| `no_std` | core is `no_std + alloc` and never opens a file, `proxima-tokenizer/src/lib.rs:4-6`; `hf`, `gguf`, `chat-template` features all pull `std`, `proxima-tokenizer/Cargo.toml:24,29,34` | upstream docs, not verified here |
| vocab sources | `gguf::vocab_from_metadata`, `src/gguf.rs:81`; `hf::vocab_from_tokenizer_json`, `src/hf.rs:53` | `tokenizer.json`; upstream docs, not verified here |
| bos, eos, unk ids | not read from `tokenizer.json`; the caller passes them, `src/hf.rs:20-24` | read from the tokenizer config files; upstream docs, not verified here |
| bindings | none; Rust crate | Python and Node bindings; upstream docs, not verified here |
| id parity and encode speed | Measured | Measured |

## Measured

Model: the MiniCPM5-2B tokenizer, `openbmb/MiniCPM5-2B`'s `tokenizer.json`, sha256 `3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81` (`proxima-tokenizer/tests/minicpm5_hf_ids.rs:2-3`), encoded with no special tokens added. Numeric is integer token ids, so there is no weight format; backend is CPU. The only head-to-head arm that exists today is id parity: the test encodes 7 inputs and compares against ids that Hugging Face `tokenizers` produced for the same file, baked into the test as `HF_CASES` (`minicpm5_hf_ids.rs:24,58-60`). Every value cell, and date, machine, commit and runs, reads `rerun pending`. The rerun fills them all: date, machine, proxima commit hash plus the HF `tokenizers` version that produced the baked ids, and run count. Ratio is not defined for a parity row. A row is qualified by `{numeric, backend, model}` (`AGENTS.md`, "Long runs").

### MiniCPM5-2B tokenizer, integer ids, CPU

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| parity: ids for 7 inputs equal HF `tokenizers` ids, `PreType::MiniCpm5` (`proxima-tokenizer/tests/minicpm5_hf_ids.rs:58-60`; vocab from `vocab_from_tokenizer_json`, `proxima-tokenizer/src/hf.rs:53`) | integer ids | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |

## Run it

The test is CPU-only and loads no model weights, only `tokenizer.json`. It still goes through `scripts/guard-run.sh SECONDS -- COMMAND [ARG...]` (`scripts/guard-run.sh:2,4`).

Prerequisites, all outside this repo:

- `tokenizer.json` of `openbmb/MiniCPM5-2B` (https://huggingface.co/openbmb/MiniCPM5-2B); the file is not vendored (`minicpm5_hf_ids.rs:7-9`). Check its sha256 by hand against `3e065a55...fed81` (`:2-3`); the test does not hash it.
- Feature `hf` (`proxima-tokenizer/Cargo.toml:29`); the test is `#![cfg(feature = "hf")]` (`minicpm5_hf_ids.rs:11`) and `#[ignore]`d (`:57`). The test target has no `[[test]]` entry, so it is auto-discovered with no required-features.
- The incumbent is not run here: the expected ids were produced by Hugging Face `tokenizers` (fancy-regex) and live in the test (`:1-2`). Reproducing them needs the Python or Rust `tokenizers` package from https://github.com/huggingface/tokenizers.

```sh
cargo test -p proxima-tokenizer --features hf --test minicpm5_hf_ids --no-run
MINICPM5_TOKENIZER_JSON=PATH/tokenizer.json \
  scripts/guard-run.sh 600 -- cargo test -p proxima-tokenizer --features hf --test minicpm5_hf_ids -- --ignored
```

The test name is `minicpm5_pre_split_tokenizes_hf_reference_ids_exactly` (`proxima-tokenizer/tests/minicpm5_hf_ids.rs:58`). It panics naming the path if `MINICPM5_TOKENIZER_JSON` is unset (`:7-9`).

## Gaps

Only arms, harness flags and installs that do not exist yet:

| missing | what closes it |
|---|---|
| encode throughput arm | a bench in `proxima-tokenizer/benches/` (the crate has `src`, `tests`, `examples` only) and an HF `tokenizers` arm on the same text and vocab; neither exists, and no HF install is available |
| parity beyond 7 cases | HF `tokenizers` output for a larger corpus on the same `tokenizer.json`, committed as a fixture |
| other models against HF | a second `tokenizer.json` (a Llama-3 or Qwen2 file) with HF reference ids; only MiniCPM5 has any |
| a live HF arm for parity | the expected ids are baked in; a harness that calls HF `tokenizers` on the same `tokenizer.json` at run time does not exist |
| WordPiece, BertNormalizer | an encoder and a normalizer stage; BGE currently uses hand-built ids, `bge_eval.rs:22-29` |
| Unigram Viterbi | an encoder for the lattice form; `src/unigram.rs:13-15` records it as a different family |
| reading every `tokenizer.json` pre-tokenizer | the importer returns a typed error today for anything beyond `ByteLevel` and `Digits`, `src/tokenizer_json.rs:17-21` |
| HF source | a checkout of `tokenizers` to cite incumbent facts |

## Where the designs differ

| aspect | proxima-tokenizer | HF `tokenizers` |
|---|---|---|
| pre-split rule | a named `PreType` per llama.cpp pre-type, hand-written scanners over generated Unicode tables, `src/pretokenize.rs:31-70`, `src/unicode_tables.rs` | per-file regex pipeline; upstream docs, not verified here |
| oracle | llama.cpp is the oracle for the other fixtures, never a runtime dependency, `tests/versailles_gemma4_oracle.rs:3-4` | the library is itself the reference for HF `tokenizer.json` models |
| encoder choice | probed from the vocab: `is_unigram`, then `is_char_level_bpe`, else GPT-2 byte-level, `proxima-tokenizer/src/pipe.rs:68-72` | declared by `model.type` in the file; upstream docs, not verified here |
| IO | none in the core; the caller reads files, `proxima-tokenizer/src/lib.rs:4-6` | file loading is part of the API; upstream docs, not verified here |
| correctness rule | where llama.cpp and the literature disagree, the incumbent's actual dispatch wins, `src/unigram.rs:15-16` | not applicable |
