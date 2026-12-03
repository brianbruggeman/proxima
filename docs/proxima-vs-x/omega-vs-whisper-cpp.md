# omega vs whisper.cpp

Counterpart of whisper.cpp: omega transcribes jfk.wav through generic graphs
(log-mel, conv encoder, cross-KV decoder) lowered per backend, where
whisper.cpp runs fixed ggml graphs. This page carries no measured number. Every
value cell in Measured reads `rerun pending`; the rerun named under the tables
fills each one with a fresh run at a known commit.

## Answer table

Incumbent: whisper.cpp tag v1.9.5, commit `d1be6fde`, the pin recorded in
`scripts/whisper_reference/README.md` (section "External checkout").

| question | omega | whisper.cpp v1.9.5 |
|---|---|---|
| what it is | `Model::load` (`proxima-model-interop/src/families/encoder_decoder_host.rs:808`) and `Model::transcribe` (`:1135`) run mel, encoder, cross-KV cache and token loop from the checkpoint's tensors and `config.json`; no per-model profile, `proxima-model-interop/specs/whisper/SPEC.md:27` | C/C++ on ggml, upstream docs, not verified here |
| log-mel | `stft_log_mel`, `proxima-tensor/src/spec/generic_lowering.rs:1296`, a DFT lowered against precomputed tables, `docs/omega/05-speech-whisper.md:15` | built in, not opened here |
| who is faster, per call, by stage | Measured, one table per model; per-stage timers are `mel_us`, `encode_us`, `decode_us` (`proxima-model-interop/examples/whisper.rs:110`) | `mel time`, `encode time`, `decode time` parsed from the CLI log (`scripts/whisper_reference/run.sh:91-93`) |
| who is faster, one-shot process | Measured, wall row of each table | one `whisper-cli` process |
| CPU | omega at `--gpu-layers 0` (`proxima-model-interop/examples/whisper.rs:37-43`); the forward then runs the `proxima-tensor` evaluator, not an omega backend (`whisper_encoder_op_timed.rs:15-18`) | ggml CPU, `-ng` |
| devices | CPU, Metal, CUDA through the `metal` and `cuda` features (`proxima-model-interop/Cargo.toml:139,191`) | the same builds |
| decoding compared | greedy (`proxima-model-interop/examples/whisper.rs:1-6`) | `-bs 1 -bo 1 -tp 0 -tpi 0 -nf` (`scripts/whisper_reference/run.sh:80`); the CLI's defaults do more decode work, so a run without these flags is not the comparison |
| output parity | first row of every table: token ids equal | the reference ids |

## Measured

Every value cell, and date, machine, commit and runs, reads `rerun pending`.
The rerun fills them all: date, machine, omega commit hash plus whisper.cpp
commit, and run count. Ratio is omega over whisper.cpp. A row is qualified by
`{numeric, backend, model}` (`AGENTS.md`, "Long runs"). Input is jfk.wav in
every row. The parity row of each backend comes first and gates its timing
rows. Cite format: `file:line` of the harness code that produces the cell;
`whisper.rs` is `proxima-model-interop/examples/whisper.rs`, `run.sh` is
`scripts/whisper_reference/run.sh`.

### whisper tiny

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| parity: omega ids equal whisper.cpp ids (`proxima-model-interop/examples/whisper.rs:102-103`; reference `scripts/whisper_reference/run.sh:80`) | f16 weights | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| mel ms, per call (`proxima-model-interop/examples/whisper.rs:110` `mel_us`; `scripts/whisper_reference/run.sh:91`) | f16 weights | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| encode ms, per call (`proxima-model-interop/examples/whisper.rs:110` `encode_us`; `scripts/whisper_reference/run.sh:92`) | f16 weights | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| decode ms, per call (`proxima-model-interop/examples/whisper.rs:110` `decode_us`; `scripts/whisper_reference/run.sh:93`) | f16 weights | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| time to last token ms, per call (`proxima-model-interop/examples/whisper.rs:110` `ttlt_us`) | f16 weights | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| one-shot process wall (`proxima-model-interop/examples/whisper.rs:24` `process_start`; whisper-cli under `/usr/bin/time`) | f16 weights | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| peak footprint (`/usr/bin/time -l` on both processes) | f16 weights | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| parity: omega ids equal whisper.cpp ids (`proxima-model-interop/examples/whisper.rs:102-103`; reference `scripts/whisper_reference/run.sh:80`) | f16 weights | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| mel ms, per call (`proxima-model-interop/examples/whisper.rs:110` `mel_us`; `scripts/whisper_reference/run.sh:91`) | f16 weights | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| encode ms, per call (`proxima-model-interop/examples/whisper.rs:110` `encode_us`; `scripts/whisper_reference/run.sh:92`) | f16 weights | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| decode ms, per call (`proxima-model-interop/examples/whisper.rs:110` `decode_us`; `scripts/whisper_reference/run.sh:93`) | f16 weights | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| time to last token ms, per call (`proxima-model-interop/examples/whisper.rs:110` `ttlt_us`) | f16 weights | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| one-shot process wall (`proxima-model-interop/examples/whisper.rs:24` `process_start`; whisper-cli under `/usr/bin/time`) | f16 weights | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| peak footprint (`/usr/bin/time -l` on both processes) | f16 weights | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| parity: omega ids equal whisper.cpp ids (`proxima-model-interop/examples/whisper.rs:102-103`; reference `scripts/whisper_reference/run.sh:80`) | f16 weights | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| mel ms, per call (`proxima-model-interop/examples/whisper.rs:110` `mel_us`; `scripts/whisper_reference/run.sh:91`) | f16 weights | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| encode ms, per call (`proxima-model-interop/examples/whisper.rs:110` `encode_us`; `scripts/whisper_reference/run.sh:92`) | f16 weights | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| decode ms, per call (`proxima-model-interop/examples/whisper.rs:110` `decode_us`; `scripts/whisper_reference/run.sh:93`) | f16 weights | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| time to last token ms, per call (`proxima-model-interop/examples/whisper.rs:110` `ttlt_us`) | f16 weights | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| one-shot process wall (`proxima-model-interop/examples/whisper.rs:24` `process_start`; whisper-cli under `/usr/bin/time`) | f16 weights | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| peak footprint (`/usr/bin/time -l` on both processes) | f16 weights | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |

### whisper large-v3-turbo

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| parity: omega ids equal whisper.cpp ids (`proxima-model-interop/examples/whisper.rs:102-103`; reference `scripts/whisper_reference/run.sh:80`) | f16 weights | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| mel ms, per call (`proxima-model-interop/examples/whisper.rs:110` `mel_us`; `scripts/whisper_reference/run.sh:91`) | f16 weights | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| encode ms, per call (`proxima-model-interop/examples/whisper.rs:110` `encode_us`; `scripts/whisper_reference/run.sh:92`) | f16 weights | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| decode ms, per call (`proxima-model-interop/examples/whisper.rs:110` `decode_us`; `scripts/whisper_reference/run.sh:93`) | f16 weights | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| time to last token ms, per call (`proxima-model-interop/examples/whisper.rs:110` `ttlt_us`) | f16 weights | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| one-shot process wall (`proxima-model-interop/examples/whisper.rs:24` `process_start`; whisper-cli under `/usr/bin/time`) | f16 weights | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| peak footprint (`/usr/bin/time -l` on both processes) | f16 weights | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| parity: omega ids equal whisper.cpp ids (`proxima-model-interop/examples/whisper.rs:102-103`; reference `scripts/whisper_reference/run.sh:80`) | f16 weights | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| mel ms, per call (`proxima-model-interop/examples/whisper.rs:110` `mel_us`; `scripts/whisper_reference/run.sh:91`) | f16 weights | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| encode ms, per call (`proxima-model-interop/examples/whisper.rs:110` `encode_us`; `scripts/whisper_reference/run.sh:92`) | f16 weights | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| decode ms, per call (`proxima-model-interop/examples/whisper.rs:110` `decode_us`; `scripts/whisper_reference/run.sh:93`) | f16 weights | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| time to last token ms, per call (`proxima-model-interop/examples/whisper.rs:110` `ttlt_us`) | f16 weights | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| one-shot process wall (`proxima-model-interop/examples/whisper.rs:24` `process_start`; whisper-cli under `/usr/bin/time`) | f16 weights | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| peak footprint (`/usr/bin/time -l` on both processes) | f16 weights | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| parity: omega ids equal whisper.cpp ids (`proxima-model-interop/examples/whisper.rs:102-103`; reference `scripts/whisper_reference/run.sh:80`) | f16 weights | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| mel ms, per call (`proxima-model-interop/examples/whisper.rs:110` `mel_us`; `scripts/whisper_reference/run.sh:91`) | f16 weights | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| encode ms, per call (`proxima-model-interop/examples/whisper.rs:110` `encode_us`; `scripts/whisper_reference/run.sh:92`) | f16 weights | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| decode ms, per call (`proxima-model-interop/examples/whisper.rs:110` `decode_us`; `scripts/whisper_reference/run.sh:93`) | f16 weights | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| time to last token ms, per call (`proxima-model-interop/examples/whisper.rs:110` `ttlt_us`) | f16 weights | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| one-shot process wall (`proxima-model-interop/examples/whisper.rs:24` `process_start`; whisper-cli under `/usr/bin/time`) | f16 weights | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| peak footprint (`/usr/bin/time -l` on both processes) | f16 weights | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |

## Run it

Model runs go through `scripts/guard-run.sh SECONDS -- COMMAND [ARG...]`
(`scripts/guard-run.sh:2,4`). Build first, with no model loaded.

Prerequisites, all outside this repo:

- whisper.cpp at tag v1.9.5 (`d1be6fde`), built with `-DGGML_METAL=ON` for the Metal rows (build command in `scripts/whisper_reference/README.md`, section "Build"). The README documents no CUDA build line; see Gaps. Source: https://github.com/ggml-org/whisper.cpp.
- ggml weights `ggml-tiny.bin` and `ggml-large-v3-turbo.bin` from https://huggingface.co/ggerganov/whisper.cpp (`scripts/whisper_reference/README.md`, section "Model and audio"). The published files are F16.
- Omega checkpoints, Hugging Face safetensors directories: `openai/whisper-tiny` (`proxima-model-interop/specs/whisper/SPEC.md:15`). The large-v3-turbo safetensors repository id is not recorded in `proxima-model-interop/specs/whisper/SPEC.md:43`; see Gaps.
- jfk.wav, 16 kHz mono, `samples/jfk.wav` in the whisper.cpp checkout (`scripts/whisper_reference/README.md`, "Model and audio").

`whisper` example: required-features `std`, `proxima-autograd`
(`proxima-model-interop/Cargo.toml:815-816`). Arguments `--wav`, `--model`,
`--lang`, `--gpu-layers`, `--repeat`, `--noise` (`proxima-model-interop/examples/whisper.rs:34-52`). It prints
`ids=` and, per repeat, `mel_us encode_us decode_us ttft_us ttlt_us` (`:102,110`)
and never reads the oracle (`:1-6`). Add `metal` or `cuda` for a GPU build
(`proxima-model-interop/Cargo.toml:139,191`).

```sh
cargo build --release -p proxima-model-interop --example whisper --features std,proxima-autograd,metal
scripts/guard-run.sh 600 -- target/release/examples/whisper \
  --wav JFK_WAV --model CHECKPOINT_DIR --repeat 3 --gpu-layers 0
```

Repeat the second command without `--gpu-layers 0` for the Metal or CUDA row
(build with `cuda` for CUDA). Run it once per model; the one-shot wall and
footprint rows come from the same command under `/usr/bin/time -l`
(`/usr/bin/time -v` on Linux).

Incumbent arm, `scripts/whisper_reference/run.sh` (`scripts/whisper_reference/run.sh:2` describes it as
the committed incumbent arm). Environment: `WHISPER_CPP_CHECKOUT`,
`WHISPER_CLI`, `MODEL_PATH`, `AUDIO`, `WHISPER_REF_OUT` and `TRIALS`
(`scripts/whisper_reference/run.sh:10-16`). It runs `whisper-cli -l en -nt -bo 1 -bs 1 -tp 0 -tpi 0 -nf -ojf`
`TRIALS` times, default 3 (`scripts/whisper_reference/run.sh:16,28,77-81`); a trial whose transcript differs
from trial 1 is a failure (`scripts/whisper_reference/run.sh:95-100`). It prints `metal`, `transcript`,
`mel_ms`, `encode_ms` and `decode_ms`, each the median across trials, plus the
per-trial values (`scripts/whisper_reference/run.sh:113-120`), and writes the same lines to
`$WHISPER_REF_OUT/results.md` under a provenance block that fills the date,
machine and commit cells (`scripts/whisper_reference/run.sh:18-20,103-122`); its `runs` cell is `TRIALS`.
It needs `jq` (`scripts/whisper_reference/run.sh:54-55`).

```sh
MODEL_PATH=ggml-tiny.bin AUDIO=JFK_WAV WHISPER_CPP_CHECKOUT=WHISPER_CPP \
  scripts/guard-run.sh 300 -- scripts/whisper_reference/run.sh
MODEL_PATH=ggml-large-v3-turbo.bin AUDIO=JFK_WAV WHISPER_CPP_CHECKOUT=WHISPER_CPP \
  scripts/guard-run.sh 600 -- scripts/whisper_reference/run.sh
```

The two engines are run back to back by hand; no script alternates them.

`whisper_encoder_op_timed` gives the per-op breakdown behind the mel and
encode rows, required-features `std`, `proxima-autograd`, `instrument`
(`proxima-model-interop/Cargo.toml:819-820`). Same `--wav` and `--model`, plus `--passes N` (alias
`--repeat`, default 5) and `--cpu-policy`
(`proxima-model-interop/examples/whisper_encoder_op_timed.rs:22-24,58-70`).
CPU runs need `PROXIMA_ARENA_PER_NODE=1` and `PROXIMA_SERVING_GPU_LAYERS=0`
(`:7-8,15-18`); `PROXIMA_SERVING_WEIGHT_PRECISION` sets the weight rule (`:3-5`).

```sh
cargo build --release -p proxima-model-interop --example whisper_encoder_op_timed --features std,proxima-autograd,instrument,metal
scripts/guard-run.sh 600 -- target/release/examples/whisper_encoder_op_timed \
  --wav JFK_WAV --model CHECKPOINT_DIR --passes 5
```

## Gaps

Only arms, harness flags and installs that do not exist yet:

| missing | what closes it |
|---|---|
| one driver that alternates omega and whisper.cpp | no script in `scripts/` runs both engines in one window; `run.sh` is the incumbent arm only, `whisper` the omega arm only |
| CPU flag on the incumbent arm | `scripts/whisper_reference/run.sh:80` fixes the `whisper-cli` flags and has no `-ng`; add an env knob for extra flags to run the CPU rows |
| incumbent CUDA build line | `scripts/whisper_reference/README.md` documents only `-DGGML_METAL=ON`; add the CUDA cmake line |
| incumbent footprint and process-wall capture | `run.sh` prints mel, encode and decode medians and no footprint or process wall (`scripts/whisper_reference/run.sh:115-117`); wrap it in `/usr/bin/time` or add the fields |
| incumbent token ids on stdout | `run.sh` prints the transcript text; the ids are in the `-ojf` JSON written under `WHISPER_REF_OUT`; parity needs a reader of that file |
| large-v3-turbo omega checkpoint id | `proxima-model-interop/specs/whisper/SPEC.md:43` names "the HF large-v3-turbo safetensors" without a repository id |
| `run.sh` writes absolute paths into its results file | `scripts/whisper_reference/run.sh:110-112,121` print `checkout=`, `model=`, `audio=` and `logs=` from the resolved paths, which defaults put under the user's home (`scripts/whisper_reference/run.sh:29,31,33`), while the other results files carry no host name, user name or home path; print the base names only |

## Where the designs differ

- omega's mel is a lowered matmul against precomputed DFT tables (`docs/omega/05-speech-whisper.md:15`, `proxima-tensor/src/spec/generic_lowering.rs:1296`).
- A weight store and weights bound in their stored format exist as serving settings (`proxima-model-interop/src/serving_settings.rs`, `weight_precision_rules`); the rerun records which are on.
