# omega vs llama.cpp

Counterpart of llama.cpp and its ggml kernels: omega lowers a model to one
graph and runs it on Metal, CUDA or CPU, where llama.cpp ships hand-written
per-format kernels. This page carries no measured number. Every value cell in
Measured reads `rerun pending`; the rerun named under the tables fills each
one with a fresh run at a known commit.

## Answer table

For an agent choosing between omega and llama.cpp. Design facts cite source;
outcome questions point at the Measured table that will answer them.

| question | omega | llama.cpp |
|---|---|---|
| what it is | one graph IR lowered per backend; Metal q2_K admission is decided by block geometry, not a format name (`omega/src/lowering.rs:1275-1281`) | per-format hand-written kernels, upstream docs, not verified here |
| backends compared | Metal, CUDA, CPU through the same harness (`proxima-model-interop/examples/kv_scoreboard.rs:11-26`, `-ngl` mapping `:2077-2083`) | the same; CPU is `-ngl 0` |
| packed matvec kernel, CUDA | Measured, Packed matvec kernel | `test-backend-ops perf -o MUL_MAT`, outside this repo |
| packed matvec kernel, Metal | Measured, Packed matvec kernel; omega's `--metal-op-timed` route is the kernel-only quantity (`omega/examples/packed_matvec_timing.rs:343`) | same binary with `-b Metal` |
| MiniCPM prefill, TTFT and decode, Metal | Measured, one table per MiniCPM model | llama-server; decode is the server timer, which includes server overhead (`kv_scoreboard.rs:3291`) |
| flint MoE, Metal | Measured, flint | llama-server |
| gemma4:e2b, granite, Llama-3.2-1B | Measured, one table each | llama-server; in-process arm for like-for-like decode (`kv_scoreboard.rs:35-48`) |
| ggml kernels on CPU | Measured, ggml kernel benches; omega here means the `proxima-tensor` evaluator, not an omega backend (`proxima-tensor/benches/bench_q4k_matmul.rs:1-2`) | `ggml_mul_mat` on the same packed bytes |
| output parity | the first row of every model table; an invalid parity row excludes the model's timing rows (`kv_scoreboard.rs:27-34`) | the reference |

## Use it

Three jobs people use llama.cpp for: generate text from a GGUF, serve a GGUF over HTTP, and choose how many layers go to the GPU. Each job shows the incumbent's side where an in-tree script calls it, then proxima's, then what to know before swapping.

How to read the blocks. Proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation is stripped and `// ...` marks lines left out, nothing else is changed. llama.cpp is not vendored in this repo and has no registry copy, so an incumbent block appears only where an in-tree script or harness builds the llama.cpp command line; where none does, the page says so and shows no llama.cpp code. No cargo ran for this page's commands, so none of them was run here.

### Generate text from a GGUF

llama.cpp: no in-tree script or vendored copy of llama.cpp calls `llama-cli`; upstream docs, not verified here.

proxima: `parse_complete` reads the sans-IO header and tensor directory, `LoadedModel::load_with_serving` binds the weights under a `ServingConfig`, then `generate_streaming` decodes.

```rust
let parsed = match parse_complete(file_bytes) {
    Ok(parsed) => parsed,
    Err(error) => {
        println!("GGUF PARSE FAILED: {error}");
        println!("GGUF PARSE FAILED (debug): {error:?}");
        return;
    }
};
```

Source: `parse_complete` (`examples/gguf_generate.rs:603-610`).

```rust
let load_config =
    supported_serving_config(gguf_path, requested_backend.gpu_layers(), &settings);
let mut model = match LoadedModel::load_with_serving(&parsed, file_bytes, &load_config) {
    Ok(model) => model,
    Err(error) => {
        println!("WEIGHT LOAD FAILED: {error}");
        println!("WEIGHT LOAD FAILED (debug): {error:?}");
        return;
    }
};
```

Source: `load_with_serving` (`examples/gguf_generate.rs:621-630`).

```rust
let outcome =
    model.generate_streaming(&generation_prompt, max_tokens, config, &mut on_token);
```

Source: `generate_streaming` (`examples/gguf_generate.rs:808-809`). Run: `cargo run -p proxima-lib --example gguf_generate -- <gguf-path> <prompt> <max-tokens> cpu` (package `./Cargo.toml:279`; no `required-features`, `./Cargo.toml:2036-2038`; arguments `examples/gguf_generate.rs:31-32`). It needs a GGUF file that is not in this repo.

What proxima adds or lacks for this job:

- Adds: tokens arrive through the `on_token` callback of `generate_streaming`, so a caller sees each token as it is decoded.
- Lacks: llama.cpp's own command-line tool; this is a library call wrapped in an example, and its settings come from `PROXIMA_*` environment variables (`examples/gguf_generate.rs:73-75`).

Microbench: the proxima child in `kv_scoreboard` is `decode_gbps_baseline`, not `gguf_generate`; it times the same `generate_streaming` call.

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `generate_streaming` (`proxima-model-interop/examples/decode_gbps_baseline.rs:547`) / `llama_decode` (`tools/llama-arm/src/decode.rs:234`), in-process arm spawned by `run_inproc` (`proxima-model-interop/examples/kv_scoreboard.rs:2412`) | decode ms per token, greedy, same GGUF, same prompt token ids, token budget, KV types and context size; both reduced by `decode_span_ms_per_token` over per-step records (`proxima-model-interop/examples/kv_scoreboard.rs:693`); the in-process arm offloads every layer (`GPU_LAYERS`, `tools/llama-arm/src/decode.rs:69`) | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |

### Serve a model over HTTP

llama.cpp: the in-tree scoreboard harness starts `llama-server` itself. This is how it builds the command line (model, flash attention, parallel slots, batch sizes, context, KV types, host and port).

```rust
.arg("-m")
.arg(&config.model)
.args(&offload)
.args(&device_args)
.args(["-fa", flash, "-np", "1", "--no-warmup", "--seed", "1"])
.args(["-b", &batch, "-ub", &ubatch])
.args(["-c", &capacity.to_string(), "-ctk", key, "-ctv", value])
.args(["--host", "127.0.0.1", "--port", &port.to_string(), "-lv", "4"])
```

Source: `llama` (`proxima-model-interop/examples/kv_scoreboard.rs:2223-2231`; the `Command::new` line is `:2221` and the binary is `config.llama`, `:2223`). Run: `cargo build --release -p proxima-model-interop --example kv_scoreboard --features std` (`proxima-model-interop/Cargo.toml:569-570`), then the commands in Run it.

proxima: `examples/openai_serve_gguf.rs` serves an OpenAI-compatible `POST /v1/chat/completions` (`CHAT_COMPLETIONS_PATH`, `examples/openai_serve_gguf.rs:85`) from a real GGUF checkpoint. The model is parsed and loaded once at startup into a `ChatCompletions` pipe (a `SendPipe`, `examples/openai_serve_gguf.rs:217-220`); `into_handle` wraps the pipe, a `PrimeRuntime` is built, and `serve_http` binds it.

```rust
let handle_pipe = into_handle(pipe);

let runtime = Arc::new(
    PrimeRuntime::builder()
        .cores(1)
        .background_inline()
        .build()?,
);
let addr = bind_addr.parse()?;
let handle = runtime.serve_http(addr, handle_pipe)?;
```

Source: `into_handle` (`examples/openai_serve_gguf.rs:365-374`). The request handler checks the route first; anything but `POST /v1/chat/completions` is a 404:

```rust
if request.method != "POST" || request.path.as_ref() != CHAT_COMPLETIONS_PATH.as_bytes()
{
    return Ok(Response::not_found());
}
```

Source: `CHAT_COMPLETIONS_PATH` (`examples/openai_serve_gguf.rs:227-230`). The prompt is built by plain concatenation, one `role: content` line per message, then `assistant: `:

```rust
fn render_prompt(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for message in messages {
        let _ = writeln!(prompt, "{}: {}", message.role, message.content);
    }
    prompt.push_str("assistant: ");
    prompt
}
```

Source: `render_prompt` (`examples/openai_serve_gguf.rs:126-133`). The example does not render the checkpoint's chat template; it only logs whether one was present (`examples/openai_serve_gguf.rs:21-28`). Run: `cargo run -p proxima-lib --example openai_serve_gguf --features http1-native,runtime-prime-executor,runtime-prime-inbox-alloc,runtime-prime-reactor,runtime-prime-bgpool -- <gguf-path> [bind-addr] [max-tokens]` (package `./Cargo.toml:279`; the five features are the example's `required-features`, `./Cargo.toml:1567-1573`; arguments `examples/openai_serve_gguf.rs:40-43`). The example's own doc header lists two more features, `serve-prime` and `macros` (`examples/openai_serve_gguf.rs:40-42`); the manifest list is the one cargo enforces. It needs a GGUF file that is not in this repo.

Is `serve_http` the universal `Listener`? No, not the sniffing builder shown next. `PrimeServeExt::serve_http` (`src/runtime.rs:390-405`) does not call `Listener::builder()`. It builds a registry holding only `HttpListenProtocol` (`src/runtime.rs:376-380`) and runs the pipe through the lower-level spec:

```rust
ListenerSpec::http(bind).attach(pipe).run_with_runtime(
    &registry,
    NoopTelemetry::handle(),
    Some(runtime),
    Some(acceptor),
    None,
)
```

Source: `ListenerSpec` (`src/runtime.rs:398-404`). `Listener` is the type that `ListenerSpec::attach` produces, and `Listener::builder()` is the entry point that mirrors `Client::builder()` (`src/listener/handle.rs:21-32`). So the two are two doors onto the same listen-side primitive: `serve_http` fixes the wire to HTTP, while the builder below can also pick the wire from the connection's first bytes. The universal `Listener` and `Client` blocks, with a fixed-reply handler instead of a model:

```rust
let any_server = Listener::builder()
    .bind(any_bind)
    .any()
    .handle(into_handle(ConstantOk))
    .serve()
    .await?;
```

Source: `Listener::builder` (`examples/any_listener.rs:123-128`). Run: `cargo run -p proxima-lib --example any_listener --features http1-native,http2,http-prime-deps` (package `./Cargo.toml:279`; features from `required-features`, `./Cargo.toml:1904`).

```rust
let client = Client::builder()
    .http(format!("http://{bind_1}"))
    .tcp()
    .build()?;
let response = client.call("GET", "/").send().await?;
```

Source: `Client::builder` (`examples/sugar_composition.rs:75-79`). Run: `cargo run -p proxima-lib --example sugar_composition --features http1-native,tls,http3,kafka-listener,dns-listener` (`./Cargo.toml:1948`).

The handler in `any_listener` is `ConstantOk`, a `SendPipe` that returns a fixed `200` (`examples/any_listener.rs:43-58`); `ChatCompletions` in `openai_serve_gguf` is the same shape with a model behind it. The timing client for this job calls the model server with that same `Client` front (`examples/http_timing_client.rs:89`).

What proxima adds or lacks for this job:

- Adds: the handler is a `SendPipe`, so the model server composes with the same pipes as any other handler; the universal `Listener` also serves h1 and h2 on one port by sniffing the first bytes (`examples/any_listener.rs:1-6`).
- Lacks: more than one route. The example answers `POST /v1/chat/completions` and returns 404 for anything else (`examples/openai_serve_gguf.rs:227-230`).
- Lacks: chat-template rendering. Every request is rendered by plain `role: content` concatenation (`examples/openai_serve_gguf.rs:21-28`, `:126-133`).
- Lacks: model switching. One model is loaded at startup and held for the process lifetime (`examples/openai_serve_gguf.rs:30-38`, `:352-357`).
- Not shown here: the incumbent's behaviour on any of these three points; this page has no `llama-server` source to cite for them (upstream docs, not verified here).

Microbench: one completion request per run, from request sent to the fully collected response body, through `openai_serve_gguf` and through `llama-server`, same GGUF, same rendered prompt string, same token budget, all layers offloaded (`scripts/bench-serve-vs-llama.sh:1-7`). One client times both servers: proxima's `Client` in `examples/http_timing_client.rs`, one warm-up request, then the timed runs (`examples/http_timing_client.rs:8-10`, timer `:49-58`).

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| parity: `completion_tokens` per run (`examples/http_timing_client.rs:94`); proxima reads the OpenAI `usage` object, llama-server reads `tokens_predicted` (`:11-13`) | tokens generated per request on each side, which must match the budget before a timing row counts | rerun pending | rerun pending | equal required | rerun pending | rerun pending | rerun pending | rerun pending |
| `summary` mean (`examples/http_timing_client.rs:99`): proxima `POST /v1/chat/completions` / llama-server `POST /completion` | ms per request, mean over the timed runs | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| `summary` p50 (`examples/http_timing_client.rs:99`): proxima / llama-server | ms per request, median over the timed runs | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |

Run: `scripts/bench-serve-vs-llama.sh <model.gguf> <llama-server> 64 10` (usage `scripts/bench-serve-vs-llama.sh:10`). It builds both examples first (`:100-102`), then starts each server and the client under `scripts/guard-run.sh` (`scripts/bench-serve-vs-llama.sh:75`), and prints the model's sha256, the token budget and the `llama-server` version in its header (`:77-79`). The proxima server renders messages without a chat template, so `llama-server` gets the same rendered string on its raw `/completion` route rather than a templated chat request (`:4-7`). Every cell reads `rerun pending` until the script runs on the current commit.

### Choose GPU layers

llama.cpp: the harness turns a layer count into `-ngl`, with `all` for "every layer".

```rust
fn llama_gpu_layers_args(gpu_layers: i32) -> [String; 2] {
    let value = if gpu_layers < 0 { LLAMA_ALL_LAYERS.to_owned() } else { gpu_layers.to_string() };
    ["-ngl".to_owned(), value]
}
```

Source: `llama_gpu_layers_args` (`proxima-model-interop/examples/kv_scoreboard.rs:2085-2088`).

proxima: the same number is `gpu_layers` in the `ServingConfig`. The example's `cpu` argument sets `gpu_layers = 0` and `gpu` sets `GPU_LAYERS_ALL` (`examples/gguf_generate.rs:46-47`):

```rust
let config =
    supported_serving_config(gguf_path, RequestedBackend::Cpu.gpu_layers(), &settings);
```

Source: `supported_serving_config` (`examples/gguf_generate.rs:806-807`). Run as in the first job, with `cpu` or `gpu` as the fourth argument.

What proxima adds or lacks for this job:

- Adds: the harness maps `gpu_layers = 0` to llama's `-ngl 0`, so one `ServingConfig` drives both arms (`proxima-model-interop/examples/kv_scoreboard.rs:2085-2088`).
- Lacks: partial offload on the example's command line; its backend argument is `cpu` or `gpu` only (`examples/gguf_generate.rs:31-32`).

Microbench: the offload is applied on the `llama-server` arm only; the in-process arm always loads with 99 layers (`GPU_LAYERS`, `tools/llama-arm/src/decode.rs:69`), so it has no CPU row here.

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `gpu_layers` (`proxima-model-interop/examples/decode_gbps_baseline.rs:369`) / `llama_gpu_layers_args` (`proxima-model-interop/examples/kv_scoreboard.rs:2218`), `gpu_layers` 0 against `-ngl 0` | decode ms per token on CPU, same GGUF, same prompt token ids, greedy; incumbent is the `llama-server` timer, which includes server overhead, definition at `DECODE_MS` (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| `gpu_layers` (`proxima-model-interop/examples/decode_gbps_baseline.rs:369`) / `llama_gpu_layers_args` (`proxima-model-interop/examples/kv_scoreboard.rs:2218`), `gpu_layers` below 0 against `-ngl all` | decode ms per token with every layer on the GPU (Metal or CUDA), same GGUF, same prompt token ids, greedy; incumbent is the `llama-server` timer, definition at `DECODE_MS` (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |

## Measured

Every value cell, and date, machine, commit and runs, reads `rerun pending`.
The rerun fills them all: date, machine, omega commit hash plus incumbent build,
and run count. Ratio is omega over incumbent. A row is qualified by
`{numeric, backend, model}` (`AGENTS.md`, "Long runs"); each row below is one
such cell. The parity row of each model comes first and gates its timing rows.
Cite format: `file:line` of the harness code that produces the cell.

### Packed matvec kernel, no model, CUDA and Metal

Shape: `[ROWS, DEPTH]` with `ROWS` 4096 (`omega/examples/packed_matvec_timing.rs:60`) and `--k` setting the depth (`:359`, default `DEFAULT_DEPTH` `:61`). Weight bytes are llama.cpp's own blocks from `proxima-numeric/tests/fixtures/llama_dequant` when the format is listed there (`:25-27`), so both arms time identical bytes. Parity for this table is the fixture's expected-values check in `proxima-numeric`, not a row here; no omega-vs-llama output comparison exists for the matvec (see Gaps).

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| matvec q4_0, whole execute and kernel-only (`omega/examples/packed_matvec_timing.rs:13-19`) | q4_0 | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| matvec q8_0, whole execute and kernel-only (`omega/examples/packed_matvec_timing.rs:13-19`) | q8_0 | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| matvec q2_K, whole execute and kernel-only (`omega/examples/packed_matvec_timing.rs:13-19`) | q2_K | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| matvec q4_K, whole execute and kernel-only (`omega/examples/packed_matvec_timing.rs:13-19`) | q4_K | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| matvec q5_K, whole execute and kernel-only (`omega/examples/packed_matvec_timing.rs:13-19`) | q5_K | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| matvec q6_K, whole execute and kernel-only (`omega/examples/packed_matvec_timing.rs:13-19`) | q6_K | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| matvec iq4_xs, whole execute and kernel-only (`omega/examples/packed_matvec_timing.rs:13-19`) | iq4_xs | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| matvec iq3_s, whole execute and kernel-only (`omega/examples/packed_matvec_timing.rs:13-19`) | iq3_s | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| matvec q4_0, whole execute and kernel-only (`omega/examples/packed_matvec_timing.rs:13-19`) | q4_0 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| matvec q8_0, whole execute and kernel-only (`omega/examples/packed_matvec_timing.rs:13-19`) | q8_0 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| matvec q2_K, whole execute and kernel-only (`omega/examples/packed_matvec_timing.rs:13-19`) | q2_K | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| matvec q4_K, whole execute and kernel-only (`omega/examples/packed_matvec_timing.rs:13-19`) | q4_K | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| matvec q5_K, whole execute and kernel-only (`omega/examples/packed_matvec_timing.rs:13-19`) | q5_K | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| matvec q6_K, whole execute and kernel-only (`omega/examples/packed_matvec_timing.rs:13-19`) | q6_K | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |

### flint (MoE), UD-Q4_K_XL, Metal

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| parity: ids equal and I1-I12 valid (`proxima-model-interop/examples/kv_scoreboard.rs:27-34`) | UD-Q4_K_XL weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| cold TTFT, stage prompt 4069 (`proxima-model-interop/examples/kv_scoreboard.rs:3290`) | UD-Q4_K_XL weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| warm TTFT, stage prompt 4069 (`proxima-model-interop/examples/kv_scoreboard.rs:212` `ttft_warm_run2_ms`) | UD-Q4_K_XL weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| prefill ms per prompt token, stage prompt 4069 (`proxima-model-interop/examples/kv_scoreboard.rs:3289`) | UD-Q4_K_XL weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| decode ms per token, stage prompt 4069 (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | UD-Q4_K_XL weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| peak footprint, stage prompt 4069 (`proxima-model-interop/examples/kv_scoreboard.rs:212` `footprint_bytes`) | UD-Q4_K_XL weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |

### MiniCPM-OCR-1.0, Q4_K_M, Metal

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| parity: short cell, ids equal and invariants I1-I12 valid (`proxima-model-interop/examples/kv_scoreboard.rs:27-34`, `:202`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| cold TTFT, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212` `ttft_cold_ms`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| warm TTFT, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212` `ttft_warm_run2_ms`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| decode tok/s, short prompt; incumbent is the server timer (`proxima-model-interop/examples/kv_scoreboard.rs:212` `tok_s_run1`; `:3283`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| peak footprint and omega GPU peak, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212` `footprint_bytes`, `gpu_peak_bytes`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 84: prefill ms per prompt token (`proxima-model-interop/examples/kv_scoreboard.rs:3289`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 84: decode ms per token (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 510: prefill ms per prompt token (`proxima-model-interop/examples/kv_scoreboard.rs:3289`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 510: decode ms per token (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 2024: prefill ms per prompt token (`proxima-model-interop/examples/kv_scoreboard.rs:3289`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 2024: decode ms per token (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 4069: prefill ms per prompt token (`proxima-model-interop/examples/kv_scoreboard.rs:3289`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 4069: decode ms per token (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |

### MiniCPM-V-4.7-35B-A3B, Q4_K_M, Metal

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| parity: short cell, ids equal and invariants I1-I12 valid (`proxima-model-interop/examples/kv_scoreboard.rs:27-34`, `:202`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| cold TTFT, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212` `ttft_cold_ms`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| warm TTFT, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212` `ttft_warm_run2_ms`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| decode tok/s, short prompt; incumbent is the server timer (`proxima-model-interop/examples/kv_scoreboard.rs:212` `tok_s_run1`; `:3283`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| peak footprint and omega GPU peak, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212` `footprint_bytes`, `gpu_peak_bytes`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 84: prefill ms per prompt token (`proxima-model-interop/examples/kv_scoreboard.rs:3289`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 84: decode ms per token (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 510: prefill ms per prompt token (`proxima-model-interop/examples/kv_scoreboard.rs:3289`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 510: decode ms per token (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 2024: prefill ms per prompt token (`proxima-model-interop/examples/kv_scoreboard.rs:3289`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 2024: decode ms per token (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 4069: prefill ms per prompt token (`proxima-model-interop/examples/kv_scoreboard.rs:3289`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 4069: decode ms per token (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |

### MiniCPM-o-4.5, Q4_K_M, Metal

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| parity: short cell, ids equal and invariants I1-I12 valid (`proxima-model-interop/examples/kv_scoreboard.rs:27-34`, `:202`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| cold TTFT, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212` `ttft_cold_ms`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| warm TTFT, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212` `ttft_warm_run2_ms`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| decode tok/s, short prompt; incumbent is the server timer (`proxima-model-interop/examples/kv_scoreboard.rs:212` `tok_s_run1`; `:3283`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| peak footprint and omega GPU peak, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212` `footprint_bytes`, `gpu_peak_bytes`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 84: prefill ms per prompt token (`proxima-model-interop/examples/kv_scoreboard.rs:3289`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 84: decode ms per token (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 510: prefill ms per prompt token (`proxima-model-interop/examples/kv_scoreboard.rs:3289`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 510: decode ms per token (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 2024: prefill ms per prompt token (`proxima-model-interop/examples/kv_scoreboard.rs:3289`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 2024: decode ms per token (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 4069: prefill ms per prompt token (`proxima-model-interop/examples/kv_scoreboard.rs:3289`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 4069: decode ms per token (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |

### MiniCPM5-2B, Q4_K_M, Metal

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| parity: short cell, ids equal and invariants I1-I12 valid (`proxima-model-interop/examples/kv_scoreboard.rs:27-34`, `:202`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| cold TTFT, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212` `ttft_cold_ms`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| warm TTFT, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212` `ttft_warm_run2_ms`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| decode tok/s, short prompt; incumbent is the server timer (`proxima-model-interop/examples/kv_scoreboard.rs:212` `tok_s_run1`; `:3283`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| peak footprint and omega GPU peak, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212` `footprint_bytes`, `gpu_peak_bytes`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 84: prefill ms per prompt token (`proxima-model-interop/examples/kv_scoreboard.rs:3289`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 84: decode ms per token (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 510: prefill ms per prompt token (`proxima-model-interop/examples/kv_scoreboard.rs:3289`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 510: decode ms per token (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 2024: prefill ms per prompt token (`proxima-model-interop/examples/kv_scoreboard.rs:3289`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 2024: decode ms per token (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 4069: prefill ms per prompt token (`proxima-model-interop/examples/kv_scoreboard.rs:3289`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| stage prompt 4069: decode ms per token (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | Q4_K_M weights, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |

### gemma4:e2b-it-qat, Metal

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| parity: short and 2024-token prompt, ids equal and I1-I12 valid (`proxima-model-interop/examples/kv_scoreboard.rs:27-34`) | model's served quant, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| cold TTFT, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212`) | model's served quant, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| warm TTFT, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212`) | model's served quant, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| decode tok/s, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212`) | model's served quant, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| peak footprint, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212`) | model's served quant, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| warm TTFT, stage prompt 2024 (`proxima-model-interop/examples/kv_scoreboard.rs:3289-3291`) | model's served quant, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| decode tok/s, stage prompt 2024 (`proxima-model-interop/examples/kv_scoreboard.rs:3289-3291`) | model's served quant, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| peak footprint, stage prompt 2024 (`proxima-model-interop/examples/kv_scoreboard.rs:3289-3291`) | model's served quant, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |

### granite-4.0-350m Q8_0, Metal

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| parity: short and 2024-token prompt, ids equal and I1-I12 valid (`proxima-model-interop/examples/kv_scoreboard.rs:27-34`) | model's served quant, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| cold TTFT, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212`) | model's served quant, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| warm TTFT, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212`) | model's served quant, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| decode tok/s, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212`) | model's served quant, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| peak footprint, short prompt (`proxima-model-interop/examples/kv_scoreboard.rs:212`) | model's served quant, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| warm TTFT, stage prompt 2024 (`proxima-model-interop/examples/kv_scoreboard.rs:3289-3291`) | model's served quant, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| decode tok/s, stage prompt 2024 (`proxima-model-interop/examples/kv_scoreboard.rs:3289-3291`) | model's served quant, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| peak footprint, stage prompt 2024 (`proxima-model-interop/examples/kv_scoreboard.rs:3289-3291`) | model's served quant, KV F32 | Metal | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |

### Llama-3.2-1B-Instruct, f16, CUDA and CPU

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| parity: ids equal and I1-I12 valid (`proxima-model-interop/examples/kv_scoreboard.rs:27-34`) | f16 weights, KV F32 | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| decode ms per token (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | f16 weights, KV F32 | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| max RSS (`proxima-model-interop/examples/kv_scoreboard.rs:212` `footprint_bytes`; Linux reads GNU time `-v`, `:7-10`) | f16 weights, KV F32 | CUDA | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| parity: ids equal and I1-I12 valid (`proxima-model-interop/examples/kv_scoreboard.rs:27-34`) | f16 weights, KV F32 | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| decode ms per token (`proxima-model-interop/examples/kv_scoreboard.rs:3291`) | f16 weights, KV F32 | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| max RSS (`proxima-model-interop/examples/kv_scoreboard.rs:212` `footprint_bytes`; Linux reads GNU time `-v`, `:7-10`) | f16 weights, KV F32 | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |

### ggml kernel benches, openchat-3.5-1210 tensors, CPU

Omega here is the `proxima-tensor` evaluator. Both arms read the same packed bytes from a real GGUF (`proxima-tensor/benches/bench_q4k_matmul.rs:5-6`).

| workload | numeric | backend | omega | incumbent | ratio (omega/incumbent) | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| bench_q4k_matmul: batch-1 decode GEMM (`proxima-tensor/benches/bench_q4k_matmul.rs:1-9`) | Q4_K | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| bench_q5k_matmul: batch-1 decode GEMM (`proxima-tensor/Cargo.toml:284-286`) | Q5_K, int8 dot | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| bench_q6k_matmul: batch-1 decode GEMM (`proxima-tensor/Cargo.toml:289-291`) | Q6_K, int8 dot | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |
| bench_vs_ggml: packed int8 GEMM, f32 GEMM, gather-reduce (`scripts/bench-vs-ggml.sh:2-4`) | packed int8 and f32 | CPU | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending | rerun pending |

## Run it

Every model run goes through `scripts/guard-run.sh SECONDS -- COMMAND [ARG...]`,
which starts the command in its own process group and kills the group on
timeout (`scripts/guard-run.sh:2,4`). Run built binaries directly: the
harness's quiet gate counts a `cargo` process as a hit
(`proxima-model-interop/examples/kv_scoreboard.rs:30-33`). Run the short cell
before the long cell, and record a long cell that exceeds its budget as not
attempted (`AGENTS.md`, "Long runs").

Prerequisites, all outside this repo:

- Incumbent for the server arm: a `llama-server` whose startup `build NNNNN (commit)` line equals `--llama-commit`; the harness marks the row invalid otherwise (invariant I12, `kv_scoreboard.rs:27-34`). Source: https://github.com/ggml-org/llama.cpp.
- Incumbent for the in-process arm: the official llama.cpp release b11671, commit `ba3c05f71` (`kv_scoreboard.rs:38-48`), with `libllama` beside `--llama`; `tools/llama-arm` sha-pins it (`tools/llama-arm/src/lib.rs:37-38`, gate `:155-157`) and reads the directory from `LLAMA_LIB_DIR`.
- Incumbent for the matvec table: llama.cpp's `test-backend-ops`, built from the same checkout; not in this repo.
- Models: `openbmb/MiniCPM5-2B` is the public MiniCPM5 repository (`proxima-tokenizer/tests/minicpm5_hf_ids.rs:2`). The ggml benches need a Q4_K GGUF of openchat-3.5-1210 (`proxima-tensor/benches/bench_q4k_matmul.rs:1-3`). The other GGUFs have no recorded download source (see Gaps).
- Stage prompts: `DIR/wp_84.txt`, `wp_510.txt`, `wp_2024.txt`, `wp_4069.txt` (`kv_scoreboard.rs:49-50`); not vendored.

Features: `kv_scoreboard` requires `std` (`proxima-model-interop/Cargo.toml:569-570`).
The proxima child is `decode_gbps_baseline`, required-features `std`
(`proxima-model-interop/Cargo.toml:557-558`), plus the backend feature `metal` or `cuda`
(`kv_scoreboard.rs:67-70`); `bench_local` (`std`, `proxima-model-interop/Cargo.toml:457-458`) is the
CPU child. Build, with no model loaded:

```sh
cargo build --release -p proxima-model-interop --example kv_scoreboard --features std
cargo build --release -p proxima-model-interop --example decode_gbps_baseline --features std,metal
```

Server arm, short and long cells (fills the parity, cold and warm TTFT, tok/s
and footprint rows of the flint, MiniCPM, gemma4, granite and Llama-3.2-1B
tables; once per model and backend):

```sh
scripts/guard-run.sh 1500 -- target/release/examples/kv_scoreboard \
  --out DIR --model GGUF --llama PATH/llama-server --llama-commit COMMIT \
  --long-prompt-file FILE --prox new=target/release/examples/decode_gbps_baseline \
  --kvs F32 --rounds 3
```

Stage matrix (fills every `stage prompt N` row; `--stage-kv F32` keeps the
parity-valid KV type; options `kv_scoreboard.rs:49-66`):

```sh
scripts/guard-run.sh 1500 -- target/release/examples/kv_scoreboard \
  --stages DIR --out DIR --model GGUF --llama PATH/llama-server \
  --llama-commit COMMIT --prox new=target/release/examples/decode_gbps_baseline \
  --stage-kv F32 --rounds 3 --fa-off-arm on
```

In-process llama arm for like-for-like decode: build `tools/llama-arm` and add
`--llama-inproc PATH/inproc_arm` to either command
(`kv_scoreboard.rs:35-48`; arm arguments `--model --ids --n-ctx --n-predict
--runs --type-k --type-v`, `tools/llama-arm/src/bin/inproc_arm.rs:50-56`).
CPU rows: pass `--serving-config` with `gpu_layers = 0`, which the harness maps
to llama's `-ngl 0` (`kv_scoreboard.rs:2077-2083`, test `:6556-6562`), and use
the `bench_local` child.

Packed matvec table. `packed_matvec_timing` has an `[[example]]` entry in
`omega/Cargo.toml` that requires only `cpu` (`omega/Cargo.toml:577-578`); the
doc header (`omega/examples/packed_matvec_timing.rs:11`) gives the CUDA feature set, and the kernel-only CUDA column
needs `cuda-driver` and `instrument` (`:17-19`):

```sh
scripts/guard-run.sh 600 -- cargo run -p proxima-omega --release \
  --no-default-features --features std,cpu,cuda-driver,instrument \
  --example packed_matvec_timing -- --driver cuda --k DEPTH \
  --fixtures proxima-numeric/tests/fixtures/llama_dequant q4_0 q8_0 q2_K q4_K q5_K q6_K iq4_xs iq3_s
scripts/guard-run.sh 600 -- cargo run -p proxima-omega --release \
  --no-default-features --features std,cpu,metal,instrument \
  --example packed_matvec_timing -- --driver metal --metal-op-timed --k DEPTH \
  --fixtures proxima-numeric/tests/fixtures/llama_dequant q4_0 q8_0 q2_K q4_K q5_K q6_K
```

Then run `test-backend-ops perf -o MUL_MAT` from the llama.cpp build at the same
shape, under `scripts/guard-run.sh` too (add `-b Metal` for the Metal rows).

ggml kernel benches (fills the ggml table). Feature `ggml-bench`, plus
`q5k-int8-dot` or `q6k-int8-dot` for those two benches
(`proxima-tensor/Cargo.toml:273-291`). The runner fails on zero criterion arms
(`scripts/bench-vs-ggml.sh:122-125`), on an unset `GGML_BUILD_DIR` or one with no
`build/src/libggml.a` (`:66-78`), and on a missing GGUF for the five benches that
read one (`:103-107`). It runs six benches (`:151-157`); `bench_q4k_cold_cache` and
`bench_q4k_superblock_phases` use `q4k-int8-dot` and have no row in this table.
It needs a static ggml build:

```sh
GGML_BUILD_DIR=PATH/ggml PROXIMA_OPENCHAT_GGUF=PATH/model.gguf \
  scripts/guard-run.sh 3000 -- scripts/bench-vs-ggml.sh
```

## Gaps

Only arms, harness flags and installs that do not exist yet:

| missing | what closes it |
|---|---|
| omega-vs-llama matvec parity row | a comparison of omega's matvec output against llama.cpp's on the same fixture bytes; `packed_matvec_timing` prints timings only (`:13-14`) and `test-backend-ops` runs outside the repo |
| one harness for matvec on both engines | `packed_matvec_timing` and `test-backend-ops` are two binaries; a driver that runs both on one shape and one machine does not exist |
| parity check in the ggml benches | `bench_q4k_matmul.rs` asserts at `:99` and `:136`; the q5_K, q6_K and `bench_vs_ggml` files were not read for an equivalent; add or confirm one before any timing row |
| download sources for the models | the repo records no public repo or tag for the MiniCPM Q4_K_M GGUFs, flint UD-Q4_K_XL, gemma4:e2b-it-qat, granite-4.0-350m Q8_0 or Llama-3.2-1B-Instruct f16; a manifest listing them closes it |
| stage prompt files | `wp_84.txt` to `wp_4069.txt` are read from `DIR` (`kv_scoreboard.rs:49-50`) and not vendored; commit a generator or the files |
| incumbent build that loads every MiniCPM GGUF | the harness pins b11671 for the in-process arm only; which llama.cpp commit loads each MiniCPM file is not recorded; the rerun's I12 row records the build used |
| in-process llama arm on CUDA and CPU | `tools/llama-arm` pins a macOS dylib name (`tools/llama-arm/src/lib.rs:35`); a Linux library name and sha are not defined |
| proxima HTTP serve arm | a client that sends the same token-id prompt to `openai_serve_gguf` (started through `serve_http`, `examples/openai_serve_gguf.rs:374`) and records time to first token and decode per token, beside the two `POST /completion` requests `run_llama` sends (`proxima-model-interop/examples/kv_scoreboard.rs:2300`); closes the Microbench of "Serve a model over HTTP" |
| arms on other omega backends | no WGSL or HIP arm against llama.cpp |

## Where the designs differ

- Kernel admission is by geometry. The Metal q2_K path decides by `legacy_super_block_arm`, "never by a format name" (`omega/src/lowering.rs:1275-1281`).
- Metal weights are resident across calls only if the resident names are marked: `execute_plan_named_metal` calls `mark_resident` before dispatch (`omega/src/backend.rs:2854-2861`).
- On CUDA the default omega matvec keeps the activation in f32 unless `--activation-quantization` is passed (`omega/examples/packed_matvec_timing.rs:341`); llama.cpp quantizes an f32 activation to q8_1 for a quantized weight (upstream behaviour, not verified here).
- A gated-delta-net prompt is evaluated one token per evaluation: `single_position_step` is set for any `LayerKind::Gdn` layer (`proxima-model-interop/src/lowering.rs:541-547`) and a multi-position step is refused when it is set (`:84-86`). A one-evaluation prefill exists behind `prefill_one_evaluation` (`proxima-model-interop/src/serving.rs:1038`) and its alternate programs are built only when `recurrent_routed_interval_hparams` is set (`proxima-model-interop/src/generate/decode.rs:3159-3161`).
