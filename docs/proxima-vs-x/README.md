# proxima vs x

One page per incumbent. Each page answers, for one library or engine, what the
proxima (or omega) counterpart is, how the two differ in code, what has been
measured, and the exact command that measures it again.

These pages are for fast comparison by agents and people. They are not
marketing: a number that hurts is reported first, and a comparison nobody ran
says so.

## Index

<!-- index:start -->
Every number on these pages comes from a fresh run at a recorded commit.
Numbers from older bench logs, results files and discipline logs are not
carried; each comparison is being rerun. Until a page's run lands, its
`fresh run` cell reads `rerun pending`. When it lands, the cell holds the
worst row for proxima with its date, machine and commit.

`head-to-head arm` says whether a bench in the tree runs proxima and the
incumbent on the same workload today. `none` means the page's Gaps section
names the arm that would close it.

### Runtime, HTTP, transport

| page | incumbent | proxima counterpart | head-to-head arm | fresh run | rerun with |
|---|---|---|---|---|---|
| [proxima-vs-tokio](proxima-vs-tokio.md) | tokio | `prime`, `proxima-runtime` | exists | rerun pending | `scripts/bench-tokio-compat.sh`, `scripts/bench-proxima-runtimes.sh`; the other rows are single bench commands on the page |
| [proxima-vs-rayon](proxima-vs-rayon.md) | rayon | prime background pool, `par.rs` | exists; the arm named `rayon` is proxima's `RayonBackgroundPool`, not raw rayon | rerun pending | `scripts/bench-vs-rayon.sh` |
| [proxima-vs-hyper](proxima-vs-hyper.md) | hyper | `proxima-http` native h1/h2 | exists | rerun pending | `scripts/bench-vs-hyper.sh` |
| [proxima-vs-pingora](proxima-vs-pingora.md) | pingora-core | `proxima-http` native h2 | exists; the pingora arm is a fixed-200 `HttpSession`, not a proxy | rerun pending | `scripts/bench-vs-pingora.sh` |
| [proxima-vs-httparse](proxima-vs-httparse.md) | httparse | `proxima-protocols` h1 codec | the h1 codec wraps httparse; see the page | rerun pending | `cargo bench -p proxima-protocols --bench bench_http1_codec_trait` |
| [proxima-vs-h2](proxima-vs-h2.md) | h2 | native h2 framing and HPACK | exists | rerun pending | `h2_native_vs_h2_crate*` benches |
| [proxima-vs-h3-quinn](proxima-vs-h3-quinn.md) | h3, h3-quinn, quinn | `proxima-quic`, native h3/QUIC codecs | exists, h3 client and QUIC codec (varint, packet header, NewReno) | rerun pending | `h3_native_vs_quinn`, `quic_bench_c1/c2/c15` |
| [proxima-vs-tracing-opentelemetry](proxima-vs-tracing-opentelemetry.md) | tracing, opentelemetry SDK, metrics | `proxima-telemetry` | exists; the OTel metric arms use the no-op meter and the `metrics` arms have no recorder | rerun pending | `scripts/bench-proxima-telemetry.sh` for five head-to-head benches; the rest are per-bench lines on the page |
| [proxima-vs-flume-crossbeam](proxima-vs-flume-crossbeam.md) | flume, crossbeam, std and tokio mpsc | prime SPSC inbox, proxima rings, `proxima::sync::mpsc` | exists | rerun pending | `bench_inbox`, `bench_ring`, `bench_sync_compat`, `bench_sync_tail` |
| [proxima-vs-axum](proxima-vs-axum.md) | axum | `proxima-listen`, `proxima-http` server | h1 only: routes, path and query parameters, JSON and shared state per job, plus throughput; no h2, h3 or websocket arm | rerun pending | `tools/rekt/scripts/bench_h1_matrix.sh`, `bench_axum_jobs` |
| [proxima-vs-wrk-oha](proxima-vs-wrk-oha.md) | wrk, oha, h2load, hey | `tools/rekt` load tester | throughput: wrk and hey only, no oha or h2load arm; staged-run start: wrk and oha | rerun pending | `tools/rekt/scripts/bench_vs_wrk.sh`, `bench_wrk_oha_jobs` |
| [proxima-vs-reqwest](proxima-vs-reqwest.md) | reqwest | `proxima-http` clients, registered upstreams | h1 client GET only: `bench_h1_client_compare` has prime, hyper-util and reqwest (`reqwest_Client`) arms; no ws or h3 arm | rerun pending | `bench_h1_client_compare` |
| [proxima-vs-tower](proxima-vs-tower.md) | tower | the `Pipe` trait and its combinators | exists: `pipe_vs_tower_dispatch` (proxima `AndThen` against tower `ServiceBuilder`: chain x1, x4, x16, timeout plus map_request, error path); static dispatch only, no boxed arm | rerun pending | `pipe_vs_tower_dispatch` |

### Protocol clients and servers

Every head-to-head arm in this group is a codec comparison; no page has a
client-against-client bench. A hand-rolled parity parser is a parser written
inside the bench file, not the incumbent crate; each page labels which kind
every row uses.

| page | incumbent | proxima counterpart | head-to-head arm | fresh run | rerun with |
|---|---|---|---|---|---|
| [proxima-vs-redis-rs](proxima-vs-redis-rs.md) | redis-rs (absent); `redis-protocol` as codec baseline | `proxima-redis` over the RESP2/RESP3 codec | codec: `redis-protocol` crate and a hand-rolled parity parser | rerun pending | `cargo bench -p proxima-protocols --bench bench_redis --features redis` |
| [proxima-vs-memcache](proxima-vs-memcache.md) | memcache client crates (none in tree) | `proxima-memcached` | codec: hand-rolled parity parser only; no memcache crate arm | rerun pending | `bench_memcached --features memcached`, `bench_memcached_frame_ownership --features memcached-codec-trait` |
| [proxima-vs-tokio-postgres](proxima-vs-tokio-postgres.md) | tokio-postgres (test oracle only) | `proxima-pgwire`, mostly a server | codec: the `pgwire` crate; no tokio-postgres arm | rerun pending | `bench_pgwire_codec --features pgwire_codec` |
| [proxima-vs-rdkafka](proxima-vs-rdkafka.md) | rdkafka (absent); `kafka-protocol` as codec baseline | `proxima-kafka`, v0 APIs only | codec: hand-rolled parity parser; header parse against `kafka-protocol` | rerun pending | `cargo bench -p proxima-protocols --bench bench_kafka --features kafka` |
| [proxima-vs-lapin](proxima-vs-lapin.md) | lapin (absent); `amq-protocol` as codec baseline | `proxima-amqp` | codec: `amq-protocol` crate and a hand-rolled parity parser | rerun pending | `bench_amqp --features amqp` |
| [proxima-vs-rumqttc](proxima-vs-rumqttc.md) | rumqttc (absent); `mqttbytes` as codec baseline | `proxima-mqtt`, v3.1.1 | codec: `mqttbytes` crate and a hand-rolled parity parser | rerun pending | `bench_mqtt --features mqtt` |
| [proxima-vs-hickory-dns](proxima-vs-hickory-dns.md) | hickory (absent); `hickory-proto` as codec baseline | `proxima-dns` | codec: `hickory-proto` crate and a hand-rolled parity parser | rerun pending | `bench_dns --features dns` |

### Tensor, model, compiler

| page | incumbent | proxima counterpart | head-to-head arm | fresh run | rerun with |
|---|---|---|---|---|---|
| [omega-vs-llama-cpp](omega-vs-llama-cpp.md) | llama.cpp, ggml | omega via `proxima-model-interop`; `kv_scoreboard`, `tools/llama-arm` | exists | rerun pending | `kv_scoreboard`, `scripts/bench-vs-ggml.sh` |
| [omega-vs-whisper-cpp](omega-vs-whisper-cpp.md) | whisper.cpp | omega whisper path | exists; incumbent arm `scripts/whisper_reference/run.sh` | rerun pending | `whisper` example, `scripts/whisper_reference/run.sh` |
| [omega-vs-stable-diffusion-cpp](omega-vs-stable-diffusion-cpp.md) | stable-diffusion.cpp | omega FLUX.2 klein path | exists | rerun pending | `scripts/flux2_klein_ab.sh` |
| [omega-vs-onnxruntime](omega-vs-onnxruntime.md) | onnxruntime | `proxima-onnx` into the CPU evaluator; `tools/ort-arm` | exists | rerun pending | `proxima-onnx` bge examples |
| [omega-vs-hf-tokenizers](omega-vs-hf-tokenizers.md) | HF tokenizers | `proxima-tokenizer` | id parity test against ids baked into the test; no live HF arm, no throughput arm | rerun pending | `minicpm5_hf_ids` test |
| [omega-vs-pytorch](omega-vs-pytorch.md) | PyTorch | `proxima-tensor`, `proxima-autograd`, omega | proxima half only (`train_step_lane`); the torch harness is not in the tree | rerun pending | `cargo bench -p proxima-autograd --bench train_step_lane --features train-step-bench` |
| [omega-vs-burn](omega-vs-burn.md) | burn | `proxima-onnx` into the `proxima-tensor` CPU evaluator | exists, ONNX MNIST inference (accuracy, per-image time) | rerun pending | `scripts/burn_reference` `mnist_bench`, `mnist_f32_lane` |
| [omega-vs-candle](omega-vs-candle.md) | candle | `proxima-tensor`, omega | none; no bench to rerun | n/a | Gaps names the bench |
| [omega-vs-mlx](omega-vs-mlx.md) | MLX | omega's one MLX call: the gated-delta-net prefill scan | parity test against omega's CPU reference only; no timing arm | rerun pending | `mlx_matches_cpu_on_multi_position_scan` test, `--features mlx-gdn` |
| [omega-vs-sglang](omega-vs-sglang.md) | SGLang | prefix cache, speculative decode, KV handling in `proxima-model-interop` | none; omega-only benches exist | rerun pending | `speculative_bench`, `prompt_cache_bench` |
| [omega-vs-vllm](omega-vs-vllm.md) | vLLM | same serving pieces, KV layout and paging | none; omega-only benches exist | rerun pending | `speculative_bench`, `prompt_cache_bench`, `prompt_cache_lookup_cost` |
| [omega-vs-tensor-compilers](omega-vs-tensor-compilers.md) | TVM, Triton, IREE, XLA, tinygrad, MLIR | omega IR and lowering; `proxima-mlir` | none; the MLIR bridge is unbuilt | n/a | n/a |
| [omega-vs-coreml](omega-vs-coreml.md) | Core ML, coremltools | `proxima-mil`, `omega/src/coreml` | Core ML compiler as validator (operator multiset parity); no same-op timing arm | rerun pending | `cargo test -p proxima-omega --features onnx-door,coreml-lane --test mil_compile` |
| [omega-vs-llvmlite](omega-vs-llvmlite.md) | llvmlite | omega IR and per-dialect lowering | none; no bench to rerun | n/a | Gaps names the artifact |
<!-- index:end -->

## How to read a page

Every page has the same five sections, in this order.

1. **Answer table.** One row per question an agent asks first (what it is,
   runtime, `no_std`, transport, formats, backends). Each proxima cell cites
   `file:line`. Each incumbent cell names the version compared and where that
   fact comes from: a local checkout, the cargo registry copy, or "upstream
   docs, not verified here".
2. **Measured.** A fresh-run table: one row per head-to-head arm that exists
   in the tree, with the arm's `file:line`, the proxima and incumbent values,
   the ratio, which direction is better, and the date, machine, commit and
   run count of the run that produced them. Until the run lands, every value
   cell reads `rerun pending`. Numbers from older logs are not copied in.
3. **Run it.** The exact command for every bench or harness arm that exists
   in the tree today, with its features, prerequisites, and where its output
   lands. Model and GPU runs go through `scripts/guard-run.sh`.
4. **Gaps.** Each missing comparison names the artifact that would close it:
   a bench arm, an incumbent install, a harness flag.
5. **Where the designs differ.** Mechanism, not adjectives, each with
   `file:line`.

## Conventions

- **Every number carries date, machine and commit hash.** Each measured row
  has a `date`, `machine` and `commit` column, plus the run count. The bench
  scripts stamp all three, with the load average at start and the rustc
  version, into every results file they write (`provenance_block` in
  `scripts/_bench-common.sh`). A row is copied from that results file, never
  filled in by inference.
- A commit marked `+dirty` was measured with tracked files modified; the row
  says so.
- A ratio is proxima over incumbent. Each measured row states whether lower or
  higher is better, because latency and throughput rows sit side by side.
- A single run is a direction, not a result. The run count is in every row.
- The machine cell is the CPU, core count and OS line from the results file's
  provenance block, for example `Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz, 8
  cores, Linux`. Host names, user names and home paths are never recorded:
  this repository is public. A GPU row adds the device name the run printed.
- File names: `proxima-vs-<incumbent>.md` for the networking, runtime and
  protocol stack; `omega-vs-<incumbent>.md` for the tensor, model and
  compiler stack.
- Out of scope: experimental crates are not compared here. Today that is the
  nova rustc backend (`proxima-nova`, `proxima-nova-rustc`). No page, index
  row, measured row or bench run covers it; a page that would cite it names
  it in one line as out of scope and links nothing.

## Adding a page

Copy the five sections from any existing page. Cite before you claim: open
the file, quote the line. If the comparison has no bench, the page is still
worth writing; its Gaps section is the work order for the bench.
