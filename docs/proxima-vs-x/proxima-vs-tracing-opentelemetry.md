# proxima vs tracing, opentelemetry, metrics

Counterpart: `proxima-telemetry` (`#[proxima::instrument]`, the `info!`/`debug!`/`warn!`/`error!`/`trace!` macros, `Counter`/`Gauge`/`UpDownCounter`/`Histogram`, exporters to stdout, stderr, file and OTLP over http or grpc). Incumbents, versions from `Cargo.lock`: tracing 0.1.44 (`./Cargo.lock` lines 7117-7118), tracing-subscriber 0.3.23 (lines 7161-7162), opentelemetry 0.32.0 (lines 3444-3445), opentelemetry_sdk 0.32.1 (lines 3474-3475), metrics 0.24.6 (lines 3007-3008). Registry copies are under `<cargo registry src>/index.crates.io-*/`, cited as `<crate>-<ver>/`. The bench incumbents are dev-dependencies of `proxima-telemetry` (`proxima-telemetry/Cargo.toml:65-71`): `opentelemetry`, `opentelemetry_sdk` (features `testing`, `trace` only), `opentelemetry-proto`, `prometheus`, `metrics`, `slog`, `log`.

Status: no fresh run is recorded. 26 bench files in `proxima-telemetry/benches/` plus a root-crate copy of `bench_e2e_composition` carry an incumbent arm (Measured lists each). Several incumbent arms are not the incumbent's real pipeline; the Measured table says which.

## Use it

Five jobs people use tracing and OpenTelemetry for: wrap a function in a span, emit log events, record metrics, install a subscriber so something prints, and export to console, file and a collector. Each job shows the incumbent's idiomatic code, then proxima's, then what to know before swapping.

How to read the blocks. Proxima blocks are copied from the cited lines of files compiled in this repo; leading indentation and `//!` markers are stripped and `// ...` marks lines left out, nothing else is changed. tracing, tracing-subscriber and opentelemetry blocks are the crates' own doc-comment examples in the locked registry copies (`tracing-0.1.44`, `tracing-subscriber-0.3.23`, `opentelemetry-0.32.0`; versions at the top of this page), with the `//!` markers stripped. No cargo ran for this page, so none of the commands below was run here; each is the command the file documents, or its `[[example]]` `required-features` entry.

Two incumbents the job list implies are not in `./Cargo.lock`: `tracing-opentelemetry` and `opentelemetry-otlp` (`grep -n 'name = "tracing-opentelemetry"\|name = "opentelemetry-otlp"' ./Cargo.lock` returns no line). There is no locked source to cite for the `tracing-opentelemetry` layer or for an OTLP exporter setup, so the exporter job below shows proxima's side only.

### Wrap a function in a span

tracing: `#[instrument]` opens a span named after the function and records the arguments as fields.

```rust
use tracing::{Level, event, instrument};

#[instrument]
pub fn my_function(my_arg: usize) {
    // This event will be recorded inside a span named `my_function` with the
    // field `my_arg`.
    event!(Level::INFO, "inside my_function!");
    // ...
}
```

Source: `instrument` (`tracing-0.1.44/src/lib.rs:161-169`).

proxima: the same attribute spelling, `#[proxima::instrument]`. One attribute yields the span, and the log and metric pillars ride the same recorder. It is re-exported from `proxima-macros` (`src/lib.rs:331`). The smallest compiled use is the `hello` handler:

```rust
#[proxima::instrument]
async fn hello(_request: Request<Bytes>) -> Result<Response<Bytes>, ProximaError> {
```

Source: `hello` (`examples/hello/main.rs:39-41`). Run: `cargo run --example hello --features http1-native`.

The span-metric-log trio is shown by the `instrument` example, which names the recorder explicitly instead of looking it up ambiently:

```rust
#[proxima::telemetry::instrument(name = "load_user", recorder = rec)]
fn load_user(rec: &Recorder, user_id: u64) -> u64 {
    // ...
    rec.log()
        .message("loaded user record")
        .tag("user_id", user_id)
        .emit();
    user_id * 2
}
```

Source: `load_user` (`examples/instrument/main.rs:36-48`). Run: `cargo run --example instrument --features instrument-metrics` (`examples/instrument/main.rs:19`; `required-features` are `macros` and `instrument-metrics`, `./Cargo.toml:1713`).

What proxima adds or lacks for this job:

- Adds: a span's duration is folded into a per-name histogram, but only when a consumer has asked for span metrics. The example proves both sides of that gate, metric count 0 and 1 on the identical function (`examples/instrument/main.rs:11-17`). The metric is opt-in at build time through `instrument-metrics`, not automatic.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima_span_start_close_empty, proxima_span_start_close_8attr` (`proxima-telemetry/benches/bench_trace.rs:26,71`) / `tracing_span_start_close_empty, tracing_span_start_close_8attr` (`proxima-telemetry/benches/bench_trace.rs:184,197`) `bench_trace`, empty span then 8-attribute span | start and close one span, what `#[proxima::instrument]` and `#[instrument]` each do around a function body. | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| `proxima_recorder_emit_span` (`proxima-telemetry/benches/bench_recorder.rs:30`) / `tracing_subscriber_emit_span` (`proxima-telemetry/benches/bench_recorder.rs:161`) `bench_recorder` | emit one span into a recorder against a tracing-subscriber registry (the Measured row names what the incumbent arm calls). | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| `proxima_recorder_emit_span` (`proxima-telemetry/benches/bench_recorder.rs:30`) / `opentelemetry_sdk_emit_span` (`proxima-telemetry/benches/bench_recorder.rs:183`) `bench_recorder`; incumbent is the OpenTelemetry SDK with a simple processor, not tracing | emit one span into a recorder against the real SDK. | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |

### Emit log events

tracing: `debug!`, `warn!` and friends take `name = value` fields and a message.

```rust
debug!(excitement = "yay!", "hello! I'm gonna shave a yak.");
if yak == 3 {
    warn!("could not locate yak!");
```

Source: `debug` (`tracing-0.1.44/src/lib.rs:498-500`).

proxima: the same five macros, `trace!`, `debug!`, `info!`, `warn!`, `error!`, from `proxima::telemetry`, with `%value` for `Display` and `?value` for `Debug`. A runtime level filter, the same grammar as `RUST_LOG`, gates each callsite before it reaches the recorder:

```rust
trace!(%peer, "per-datagram noise nobody asked for");
debug!(handle = 7u64, %peer, "worker picked up job");
info!(route = "checkout", jobs_processed = 42u64, "batch complete");
warn!(?err, attempt, "retrying after transient failure");
error!(reason = "max_retries_exceeded", "job abandoned");
```

Source: `trace` (`examples/logs/main.rs:86-90`). Run: `cargo run --example logs` (`examples/logs/main.rs:28`; `required-features` is `macros`, `./Cargo.toml:1597`).

What proxima adds or lacks for this job:

- Adds: a log is a record on a `Recorder` and the sink is a pipe, so one log fans out to console and file with a per-sink level filter (`examples/logs/main.rs:13-18`).
- Lacks: `tracing`'s `event!(Level::INFO, ..)` generic form is not shown in any example on this page; the five level macros are. `grep -n 'event!' examples/logs/main.rs examples/instrument/main.rs examples/init_telemetry.rs` finds nothing.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima_decide_kept, proxima_decide_dropped, proxima_gate_cached_drop` (`proxima-telemetry/benches/bench_emit_vs_tracing.rs:65,69,82`) / `tracing_event_kept, tracing_event_dropped, tracing_event_dropped` (`proxima-telemetry/benches/bench_emit_vs_tracing.rs:94,100,100`) `emit_vs_tracing`, three pairs in that order: kept, dropped, and the cached gate against tracing's dropped event | only the filter decision for a log event, not the emit. Proxima decides at drain, per record (`CompiledEmit::decide`, a bare call); tracing decides at the callsite through `EnvFilter` with cached interest, so its arms include dispatch (the bench's own scope note). The same run also timed `proxima_decide_default` at 10.351 ns, which has no tracing arm. | 11.166 ns / 11.159 ns / 1.2411 ns | 5.1244 ns / 484.08 ps / 484.08 ps | 2.18 / 23.05 / 2.56 | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| `proxima_log_emit_4_attrs` (`proxima-telemetry/benches/bench_log.rs:56`) / `tracing_event_info` (`proxima-telemetry/benches/bench_log.rs:191`) `bench_log`; the incumbent has no subscriber installed | emit one log event with 4 attributes, the `trace!` call the job shows. | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| `proxima_logs` (`proxima-telemetry/benches/bench_e2e_composition.rs:224`) / `tracing_logs` (`proxima-telemetry/benches/bench_e2e_composition.rs:254`) `bench_e2e_composition` logs; incumbent is a real tracing fmt layer to a sink | logs through the whole pipeline, emit to sink. | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |

### Record metrics

OpenTelemetry: get a meter from a provider, build an instrument, add a measurement with attributes.

```rust
use opentelemetry::{global, KeyValue};

// Get a meter from a provider.
let meter = global::meter("my_service");

// Create an instrument (in this case, a Counter).
let counter = meter.u64_counter("request.count").build();

// Record a measurement by passing the value and a set of attributes.
counter.add(1, &[KeyValue::new("http.client_ip", "83.164.160.102")]);
```

Source: `meter` (`opentelemetry-0.32.0/src/lib.rs:116-125`).

proxima: instruments are `static` values and `counter!`, `gauge!`, `histogram!` fold into them.

```rust
static REQUESTS_TOTAL: Counter = Counter::new("requests_total");
static QUEUE_DEPTH: Gauge = Gauge::new("queue_depth");
static REQUEST_LATENCY_MS: Histogram<f64> = Histogram::new("request_latency_ms");
```

```rust
counter!(REQUESTS_TOTAL, 1);
gauge!(QUEUE_DEPTH, queue_depth_after);
```

Source: `REQUESTS_TOTAL` (`examples/metrics/main.rs:13-15`) and `counter` (`examples/metrics/main.rs:21-22`). Run: `cargo run --example metrics` (`examples/metrics/main.rs:8`; `required-features` is `histogram`, `./Cargo.toml:1811`).

The static macros only update the local accumulator, which you read back; they do not reach an exporter. `counter!(INSTRUMENT, delta)` expands to `$instrument.add($value, &[])` (`proxima-telemetry/src/metric/mod.rs:37-39`). The forms that mirror into a recorder are `counter!(INSTRUMENT, delta, recorder = rec)` (`proxima-telemetry/src/metric/mod.rs:40-44`) and the recorder-scoped instruments, which `drain()` routes through the exporters:

```rust
recorder.counter("requests_total").add(3, &[]);
recorder.gauge("queue_depth").set_u64(7, &[]);
```

Source: `recorder` (`examples/export/main.rs:115-116`). Run: see the exporters job below.

What proxima adds or lacks for this job:

- Adds: `Counter`, `Gauge` and `UpDownCounter` are always built; `Histogram` needs the `histogram` feature (`proxima-telemetry/src/metric/mod.rs:5-6,15-18`).
- Lacks: callback (observable) instruments. The OpenTelemetry example registers an `ObservableCounter` with a callback (`opentelemetry-0.32.0/src/lib.rs:127-135`); the instrument set on the proxima side (`proxima-telemetry/src/metric/mod.rs:12-18`) is `Counter`, `Gauge`, `UpDownCounter` and `Histogram`, and `grep -rli observable proxima-telemetry/src` lists only `recorder/mod.rs` and `metric/instrument_config.rs`, whose hits are not an instrument type.
- Doc drift: the comment in `examples/export/main.rs:110-114` says the ambient macros back onto a registry stub in `proxima-telemetry/src/metric/registry.rs`. That file does not exist (`ls proxima-telemetry/src/metric` lists `counter.rs`, `exemplar.rs`, `gauge.rs`, `histogram.rs`, `instrument_config.rs`, `mod.rs`, `sample.rs`, `updown.rs`). The behavior the comment describes matches the macro at `proxima-telemetry/src/metric/mod.rs:37-39`; the file name is stale.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima_counter_add_no_tags` (`proxima-telemetry/benches/bench_counter.rs:22`) / `metrics_counter_increment` (`proxima-telemetry/benches/bench_counter.rs:121`) `bench_counter`; incumbent is the `metrics` crate with no recorder installed, not opentelemetry | one counter add without tags, the `counter` call in the job. | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| `proxima_counter_add_no_tags` (`proxima-telemetry/benches/bench_counter.rs:22`) / `opentelemetry_counter_add` (`proxima-telemetry/benches/bench_counter.rs:137`) `bench_counter`; incumbent is the opentelemetry counter on `NoopMeterProvider`, the page's incumbent for this job | the same one counter add. | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| `proxima_histogram_record_no_tags` (`proxima-telemetry/benches/bench_histogram.rs:21`) / `opentelemetry_histogram_record` (`proxima-telemetry/benches/bench_histogram.rs:92`) `bench_histogram`; incumbent on `NoopMeterProvider` | one histogram record without tags. | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |

### Install a subscriber so something prints

tracing: `tracing_subscriber::fmt::init()` installs a console subscriber that honors `RUST_LOG`.

```rust
use tracing_subscriber;

tracing_subscriber::fmt::init();
```

Source: `init` (`tracing-subscriber-0.3.23/src/fmt/mod.rs:25-27`).

proxima: `proxima::init_telemetry()` is the one call. Zero required arguments and zero required features: console output, `RUST_LOG` honored, the ambient recorder registered and the background drain running.

```rust
proxima::init_telemetry().expect("install console telemetry");

proxima_telemetry::info!("service starting");
proxima_telemetry::error!("this always shows, even with RUST_LOG unset (default floor)");
```

Source: `init_telemetry` (`examples/init_telemetry.rs:15-18`). Run: `RUST_LOG=info cargo run --example init_telemetry` (`examples/init_telemetry.rs:12`). `init_telemetry` and `init_telemetry_with` are re-exported at `src/lib.rs:508`.

With `--features tracing-init`, `tracing::` events from other crates are also bridged into the same recorder, so a dependency that logs through `tracing` shows up next to proxima's own events (`examples/init_telemetry.rs:8-10,20-21`; the feature is `tracing-subscriber` plus `proxima-telemetry/tracing-init`, `./Cargo.toml:563`). That bridge is the closest thing to a `tracing-opentelemetry` layer in this tree: it moves `tracing` events into proxima's recorder, not into an OpenTelemetry SDK.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima_config_default` (`proxima-telemetry/benches/bench_config.rs:38`) / `tracing_subscriber_fmt_finish` (`proxima-telemetry/benches/bench_config.rs:138`) `bench_config`; part of the job: building the configuration object, not printing | constructing the telemetry config against building a tracing-subscriber fmt subscriber. Neither side prints a line. | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |

### Export to console, file and a collector

Console and file are in-process sinks that cost nothing. OTLP is added to them, never substituted for them: a collector that is down or an endpoint that is wrong would otherwise drop every record with it (`examples/export/main.rs:10-16`). The sink is a pipe, `Pipe<In = TelemetryRecord, Out = ()>`, and `fan_exporters` fans one stream to N of them (`examples/export/main.rs:3-8`).

```rust
let console_handle =
    into_telemetry_handle(FormatterPipe::new(std::io::stdout(), LogFormat::Human));
let file_handle = into_telemetry_handle(FormatterPipe::new(
    File::create(&file_path).expect("create file sink"),
    LogFormat::Human,
));
#[cfg_attr(not(feature = "otlp-http"), allow(unused_mut))]
let mut sinks: Vec<TelemetryPipeHandle> = vec![console_handle, file_handle];
```

With the `otlp-http` feature the third sink is added to the same vector:

```rust
#[cfg(feature = "otlp-http")]
let otlp_pipe = Arc::new(OtlpHttpPipe::new("http://otel-collector.internal:4318"));
#[cfg(feature = "otlp-http")]
sinks.push(Arc::clone(&otlp_pipe) as TelemetryPipeHandle);
```

```rust
let fanned = fan_exporters(sinks);
```

```rust
let recorder = Recorder::builder()
    .export(Exporter::pipe(fanned))
    .expect("fanned exporter composes")
    .core_count(1)
    .start()
    .expect("recorder starts");
```

Source: `console_handle` (`examples/export/main.rs:44-51`), `otlp_pipe` (`examples/export/main.rs:61-63`), `fanned` (`examples/export/main.rs:72`) and `recorder` (`examples/export/main.rs:78-83`). Run: `cargo run --example export --features "otlp-http,tracing-init"` (`required-features` are `otlp-http` and `tracing-init`, `./Cargo.toml:1790`).

For a single sink the builders are one-liners on `Exporter`: `stdout()` (`proxima-telemetry/src/export.rs:184`), `stderr()` (`:190`), `std()` for trace/debug/info to stdout and warn/error to stderr (`:197`), `file(path)` (`:203`), `file_rotating(path, max_bytes, max_files)` (`:211`), `writer(w)` (`:220`) and `pipe(handle)` for any custom sink or OTLP client (`:229`). In use:

```rust
let recorder = Recorder::builder()
    .export(Exporter::stdout())
    .expect("stdout exporter composes")
    .core_count(1)
    .install()
    .expect("recorder installs as the process default");
```

Source: `recorder` (`examples/logs/main.rs:74-79`). Run: `cargo run --example logs`. `Exporter::file(path)` has no compiled example in the default-feature examples; the compiled uses are in `proxima-model-interop`, where the recorder is built with `.export(Exporter::file(path))` (`proxima-model-interop/examples/prefill_queueing.rs:61`; `required-features` are `std`, `metal`, `instrument`, `proxima-model-interop/Cargo.toml:669`).

What proxima adds or lacks for this job:

- Adds: console, file and OTLP are one fan-out, and a per-sink level filter is a pipe in front of the sink (`examples/logs/main.rs:102-109`). A file that rolls by size is `Exporter::file_rotating` (`proxima-telemetry/src/export.rs:211`).
- Lacks: an OTLP network client inside the telemetry crate. OTLP is encode-only: proto encode plus gRPC and HTTP framing; it never opens a socket, and a real deployment hangs an HTTP client off the codec's downstream slot (`examples/export/main.rs:54-58`). The collector POST needs a client you wire; `proxima::otlp::OtlpClient` is the one the example names.
- Header and manifest agree: the example's header run line passes `otlp-http` and `tracing-init` (`examples/export/main.rs:18`), and its `[[example]]` entry requires both (`./Cargo.toml:1790`), so the plain `cargo run --example export` skips the example. Use the command with both features.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima_otlp_encode_span_8attr` (`proxima-telemetry/benches/bench_otlp_http.rs:122`) / `opentelemetry_otlp_encode_span_8attr` (`proxima-telemetry/benches/bench_otlp_http.rs:352`) `bench_otlp_http`; part of the job: the OTLP encode step of the collector export, not console or file | encode one 8-attribute span to OTLP/http bytes; the incumbent arm encodes `opentelemetry_proto` structs with prost, not the exporter. | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |

## Answer table

| question | proxima | incumbent |
|---|---|---|
| span model | a span is a `SpanRecord` with inline attrs, pushed to a per-core lock-free ring and drained by a background thread (`proxima-telemetry/src/trace/span.rs:24`, `src/recorder/mod.rs`, ring re-export `src/lib.rs:107`). A child span opens by carrying the parent's traceparent, not by reading an ambient span (`proxima-macros/src/lib.rs:430-434`). A thread-local `Cell` holds the current `(TraceId, SpanId)` so a log or metric inside a span correlates to it; storage is std-only and the stubs return `None` on no_std (`src/current.rs:1-3,19-23,33`) | tracing: `Span::current()` reads an ambient span (`tracing-0.1.44/src/span.rs:550`). opentelemetry_sdk: `Tracer::start` plus a `SpanProcessor`; the batch processor queues and drops when full (`opentelemetry_sdk-0.32.1/src/trace/span_processor.rs:334,633-637`) |
| macro surface | `#[proxima::instrument]` and `#[span]` are one expansion (`proxima-macros/src/lib.rs:470-486`); options `budget`, `err`, `fields(..)`, `parent`, `recorder`, `kind`, `level`, `name` (`:424-442`); `parent` is explicit data, "never an ambient/thread-local current span" (`:430-434`). Log macros `error!`..`trace!` (`proxima-telemetry/src/emit/macros.rs:156-177`). With no recorder installed the body runs span-free (`proxima-macros/src/lib.rs:419`) | tracing `#[instrument]`, `info!` etc.: upstream docs, not verified here |
| metric instruments | `Counter`, `Gauge`, `UpDownCounter` and, behind feature `histogram`, `Histogram`: re-exports at `proxima-telemetry/src/metric/mod.rs:12-18`; `counter!` macro (`src/metric/mod.rs:36`) | metrics 0.24.6: `counter!`, `gauge!`, `histogram!` macros (`metrics-0.24.6/src/macros.rs:281`, `:380`, `:475`) over a `Recorder` trait (`metrics-0.24.6/src/recorder/mod.rs:25`); with none installed the crate uses a no-op recorder (`metrics-0.24.6/src/recorder/mod.rs:14`). opentelemetry: `Meter` instruments; the benches build them from `NoopMeterProvider` (`bench_counter.rs:132`, `bench_histogram.rs:87`), not the SDK |
| span-duration metric | feature `instrument-metrics`: one `#[instrument]` yields a span and a per-name duration histogram (`proxima-telemetry/Cargo.toml:166`) | none in the three crates found; not checked beyond the files above |
| sampling | `Sampler` trait with `AlwaysOn`, `AlwaysOff`, `TraceIdRatioBased`, `ParentBased` (`src/sampler.rs:27,87,97,113,158`); decided before the record is allocated (`src/sampler.rs:18-19`). A build-time level floor folds to nothing (`src/lib.rs:54-75`). The `Sampler` docs say "hot-swap (via `Recorder::swap_sampler`)" (`src/sampler.rs:23-25`) but no `swap_sampler` fn exists anywhere under `proxima-telemetry`, `src`, or `docs` (grep: one hit, the doc comment). The repo history is one squashed commit, so a rename cannot be ruled out; the doc is stale either way | opentelemetry_sdk: `ShouldSample` trait (`opentelemetry_sdk-0.32.1/src/trace/sampler.rs:88`). tracing: `EnvFilter` with per-callsite cached interest (`bench_emit_vs_tracing.rs:18-20`, upstream design) and `max_level_*` features (`tracing-0.1.44/Cargo.toml:72-76`) |
| exporters | `Exporter::stdout()`, `stderr()`, `file(path)`, `file_rotating(..)`, `writer(w)` (`src/export.rs:184,190,203,211,220`); text or JSON (`Formatter`, `proxima-telemetry/src/export.rs:63-72`); native postcard frames, 1500-byte frame size (`src/out/native.rs:20`); OTLP http (`src/out/otlp_http/mod.rs`) and grpc (`src/out/otlp_grpc.rs`) | tracing-subscriber `fmt` layer to any writer (used at `bench_tracing_bridge.rs:73-83`). opentelemetry_sdk exporters: `InMemorySpanExporter` used in the benches; `opentelemetry-otlp` is not in `Cargo.lock` (grep, no match) and not in the registry copy |
| OTLP compatibility | encode via prost; the design note lists a byte-parity test against OTel's messages (`proxima-telemetry/docs/tracing/exporter-composition.md:54`, test not opened). grpc is encode-only: 5-byte frame, no tonic transport, no retries, "caller wires those on top" (`src/out/otlp_grpc.rs:1-4`) | the OTLP bench arms use `opentelemetry_proto` message types plus prost, not the `opentelemetry-otlp` exporter (`bench_otlp_http.rs:348-352`); the grpc arm frames by hand (`bench_otlp_grpc.rs:262-275`) |
| no_std tier | floor (no features): ids, status, kind, error; `alloc`: tag, records, log, metric instruments, sampler, ring, propagation; `std`: recorder, config, exporters (`src/lib.rs:34-38`, `proxima-telemetry/Cargo.toml:83-120`). `alloc` tier builds for thumbv7m and thumbv7em (`proxima-telemetry/Cargo.toml:91-93`) | tracing: `default = [..]` includes std (`tracing-0.1.44/Cargo.toml:67`); no_std support not verified here. opentelemetry_sdk, metrics: not checked |
| allocation on emit | `SpanRecord.attrs` is `TagInline` (`src/trace/span.rs:24`); the bench comment says attrs and events are inline `SmallVec`s with zero heap allocations for 3 tags and 2 events (`bench_record_alloc.rs:24-26`); that bench installs no counting allocator (grep: 0 hits), while `bench_trace_soak.rs:38-46` does and reports heap allocations per span for the incumbents too (`:11-12`) | measured by `bench_trace_soak` for `tracing` (fmt to sink) and the OTel SDK (`bench_trace_soak.rs:11-12,243`); no fresh run |
| bridge from tracing | feature `tracing-init`: `TracingLayer`, a `tracing_subscriber::Layer` that turns `tracing` events and spans into recorder records (`src/tracing_bridge.rs:17-24,43`, `proxima-telemetry/Cargo.toml:183`) | n/a |
| tracing inside proxima | `tracing` is a `std`-tier dep only for the bridge and the comparison benches; the drainer's own failure paths write to stderr, not through `tracing` (`proxima-telemetry/Cargo.toml:147-158`) | n/a |

## Measured

Every number here comes from a fresh run. The emit-filter row is filled from a partial Linux run at commit 930bb0fcb18 (2026-12-04); every other cell reads `rerun pending: telemetry script fix pending` until the script is fixed and rerun. Nothing recorded earlier is repeated here.

One row per arm that exists today. The arm cell gives the proxima arm and the incumbent arm with `file:line` inside `proxima-telemetry/benches/` unless a path is given, and says what the incumbent arm actually calls. "No subscriber installed" and "no recorder installed" mean grep for `set_default`, `set_global_default`, `try_init`, `.init()`, `set_global_recorder`, `set_tracer_provider` finds none in that file, so the incumbent runs its disabled or no-op path. Ratio is proxima over incumbent. Direction: spans, events or ops per second, higher is better; time per op, bytes and allocations per op, drop percent, lower is better; the arm cell names which.

| arm | proxima | incumbent | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| span emit, N=10,000, matched in-memory sinks: `proxima_recorder_span_emit` (`bench_telemetry_vs_otel_sdk.rs:47`) vs `otel_sdk_span_emit` (`:86`, real `SdkTracerProvider` + simple processor + `InMemorySpanExporter`) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| overflow under load, drop % and emit wall: `proxima_run` (`bench_overflow_vs_otel.rs:145`, `OverflowPolicy::Block`) vs `otel_run` (`:77`, real `BatchSpanProcessor`); the proxima arm parks only with feature `lossless-backpressure`, see Run it | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower drop % | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| concurrent span emit, 1/2/4/8 threads: `proxima_throughput` (`bench_concurrent_emit_vs_otel.rs:28`) vs `otel_throughput` (`:62`, real SDK, simple processor, one `Mutex<exporter>`, `opentelemetry_sdk-0.32.1/src/trace/span_processor.rs:157-158`) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | higher spans/s | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| emit filter: `proxima_gate_cached_drop`, `proxima_decide_*` (`bench_emit_vs_tracing.rs:65-82`) vs `tracing_event_kept`, `tracing_event_dropped` (`:94,100`, real `EnvFilter` over a do-nothing subscriber); not like for like by the file's own note (`:14-26`) | 11.166 ns / 11.159 ns / 1.2411 ns | 5.1244 ns / 484.08 ps / 484.08 ps | 2.18 / 23.05 / 2.56 | lower time | 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 |
| crossover, W = 1..32 flat-out for 500 ms, median of 5 (`bench_trace_crossover.rs:38-39`), vs tracing fmt to sink: `proxima_rate` (`:97`) vs `tracing_rate` with `tracing_fmt` (`:145,182`) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | higher spans/s | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| crossover vs bare tracing registry (`tracing_registry`, `bench_trace_crossover.rs:193`) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | higher spans/s | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| crossover vs OTel batch processor (`otel_rate`, `bench_trace_crossover.rs:197`, real SDK, `with_batch_exporter`) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | higher spans/s | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| load, 1/2/4/8 threads x 50,000 spans (`bench_trace_load.rs:32-33`): `bench_proxima` (`:46`) vs `bench_tracing` (`:94`, fmt to sink) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | higher spans/s | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| same, vs `bench_otel` (`bench_trace_load.rs:120`, real SDK, simple processor) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | higher spans/s | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| flat-out load and soak, throughput and heap allocations per span for the incumbents: `proxima_saturation` (`bench_trace_soak.rs:69`) vs `run_flat_out` (`:243`) over `tracing` fmt and the OTel SDK; custom `main` (`:315`) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | higher spans/s; lower allocations | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| tracing events through the bridge: `proxima_tracing_bridge` (`bench_tracing_bridge.rs:40`) vs `tracing_subscriber_fmt` (`:72`, real fmt layer to sink). Not matched: the proxima terminal is `CountingPipe` (`:32,44`), which stores nothing, the mismatch `bench_telemetry_vs_otel_sdk.rs:28-30` withdrew for spans | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | higher events/s | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| tracing spans through the bridge: `proxima_tracing_bridge_span_emit` (`bench_tracing_bridge.rs:125`) vs `tracing_subscriber_span_emit` (`:157`); same `CountingPipe` mismatch | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | higher spans/s | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| OTLP http span encode: `proxima_otlp_encode_span_8attr` (`bench_otlp_http.rs:122`) vs `opentelemetry_otlp_encode_span_8attr` (`:352`; `opentelemetry_proto` structs + prost `encode`, not the exporter) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| OTLP output bytes per span: `BenchmarkId::new("proxima", ..)` vs `("opentelemetry", ..)` (`bench_otlp_http.rs:373-415`) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower bytes | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| OTLP grpc span encode: `proxima_grpc_encode_span_8attr` (`bench_otlp_grpc.rs:80`) vs `opentelemetry_otlp_grpc_encode_span_8attr` (`:262`; proto structs + prost + a hand-built 5-byte frame) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| native frame encode vs OTel proto encode: `proxima_native_encode_span_8attr` (`bench_native.rs:98`) vs `opentelemetry_proto_encode_span_8attr_size` (`:256`, `encode_to_vec`) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| e2e traces: `proxima_traces` (`proxima-telemetry/benches/bench_e2e_composition.rs:65`) vs `opentelemetry_sdk_traces` (`:109`, real SDK); root copy `benches/bench_e2e_composition.rs:54,98` | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| e2e metrics vs prometheus: `proxima_metrics` (`proxima-telemetry/benches/bench_e2e_composition.rs:147`) vs `prometheus_metrics` (`:175`, real `prometheus::IntCounterVec` and `HistogramVec`) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| e2e metrics vs `metrics` crate: `proxima_metrics` (`proxima-telemetry/benches/bench_e2e_composition.rs:147`) vs `metrics_crate` (`:191`; no recorder installed, so the crate's no-op recorder) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| e2e logs vs tracing fmt: `proxima_logs` (`proxima-telemetry/benches/bench_e2e_composition.rs:224`) vs `tracing_logs` (`:254`, real fmt layer to sink) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| e2e logs vs `log` crate: `proxima_logs` (`proxima-telemetry/benches/bench_e2e_composition.rs:224`) vs `log_crate` (`:289`, local `SinkLogger`, `:273`) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| e2e full stack: `proxima_full` (`proxima-telemetry/benches/bench_e2e_composition.rs:337`) vs `four_crate_stack_full` (`:430`; OTel SDK + prometheus + tracing fmt) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| recorder emit span vs tracing fmt registry: `proxima_recorder_emit_span` (`bench_recorder.rs:30`) vs `tracing_subscriber_emit_span` (`:161`) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| recorder emit span vs OTel SDK: `proxima_recorder_emit_span` (`bench_recorder.rs:30`) vs `opentelemetry_sdk_emit_span` (`:183`, real SDK, simple processor) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| span start and close: `proxima_span_start_close_empty` and `proxima_span_start_close_8attr` (`bench_trace.rs:26,71`) vs `tracing_span_start_close_empty` and `tracing_span_start_close_8attr` (`:184,197`; no subscriber installed) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| same vs `opentelemetry_tracer_start_8attr` (`bench_trace.rs:227`; `opentelemetry::global::tracer_provider()` with no SDK installed, `:223`) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| counter add: `proxima_counter_add_no_tags` (`bench_counter.rs:22`) vs `metrics_counter_increment` (`:121`; no recorder installed) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| counter add vs `opentelemetry_counter_add` (`bench_counter.rs:137`; `NoopMeterProvider`, `:132`) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| histogram record: `proxima_histogram_record_no_tags` (`bench_histogram.rs:21`) vs `opentelemetry_histogram_record` (`:92`; `NoopMeterProvider`, `:87`) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| tag construction: `proxima_tag_construct_scalar_i64` (`bench_tag.rs:9`) vs `opentelemetry_keyvalue_construct` (`:75`), `tracing_field_value_construct` (`:85`), `metrics_label_construct` (`:96`); construction only, no emit | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| level compare and parse: `proxima_level_cmp` (`bench_level.rs:10`), `proxima_level_from_str` (`:22`) vs `tracing_level_cmp` (`:34`), `tracing_level_from_str` (`:48`), `opentelemetry_severity_cmp` (`:84`) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| log emit: `proxima_log_emit_4_attrs` (`bench_log.rs:56`) vs `tracing_event_info` (`:191`; no subscriber installed) and `slog_record_info` (`:204`, `slog::Discard`) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| attribute macro: `proxima_span_macro_expansion` (`bench_macros.rs:38`, `#[span]`) vs `tracing_instrument_macro` (`:91`, tracing `#[instrument]` at `:77`, fmt subscriber to sink `:83-87`) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| traceparent parse: `proxima_parse_traceparent` (`bench_id.rs:21`) vs `opentelemetry_parse_traceparent` (`:72`; hand-split plus `TraceId::from_hex`, because OTel has no traceparent parser, `:68-69`) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| construction: `proxima_config_default` (`bench_config.rs:38`) vs `opentelemetry_sdk_tracerprovider` (`:118`), `tracing_subscriber_fmt_finish` (`:138`) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| request context: `proxima_request_context_default` (`bench_request_context.rs:46`) vs `tracing_event_dispatch` (`:63`, real registry + `EnvFilter` + fmt to sink) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| terminal sinks: `proxima_null_pipe` (`bench_terminal_sinks.rs:77`), `proxima_counting_pipe` (`:89`), `proxima_in_memory_pipe` (`:105`) vs `otel_sdk_in_memory` (`:153`, real SDK) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| sampling, 50%: `proxima_random_drop_50pct_to_in_memory` (`bench_filter_view_pipes.rs:214`) vs `otel_sampler_traceid_ratio_50pct` (`:194`, real SDK sampler) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |
| sampling gate: `proxima_sampler_alwaysoff` (`bench_sampler_pre_alloc_gate.rs:99`) vs `otel_sampler_ratio_50pct` (`:143`, real SDK sampler; the two samplers differ) | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | lower time | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending | rerun pending: telemetry script fix pending |

Not an incumbent arm, so not a row: `bench_trace_native_vs_otlp` (native frame vs proxima's own OTLP encoder, `span_to_proto` at `bench_trace_native_vs_otlp.rs:108-114`), `bench_record_alloc`, `bench_emit_coord`, `benches/histogram_record.rs` (proxima `Metrics` only, `benches/histogram_record.rs:16,27-37`).

## Run it

From the repo root. Features are each `[[bench]]`'s `required-features` in `proxima-telemetry/Cargo.toml`, cited per row. None of these were executed for this page. Where the bench has a custom `main` (no criterion), `-- --quick` is ignored. Record `git rev-parse HEAD`, the CPU model and the run count beside each result.

| arm | command |
|---|---|
| span emit vs OTel SDK | `cargo bench -p proxima-telemetry --bench bench_telemetry_vs_otel_sdk -- --quick` (`proxima-telemetry/Cargo.toml:326-328`, no required features; CI `.github/workflows/proxima-telemetry.yml:129`) |
| overflow: park-for-slot vs `BatchSpanProcessor` drops | `cargo bench -p proxima-telemetry --features lossless-backpressure --bench bench_overflow_vs_otel` (`proxima-telemetry/Cargo.toml:330-332` declares no required features, but without `lossless-backpressure` `OverflowPolicy::Block` drops the record, `src/recorder/mod.rs:725-731`, `proxima-telemetry/Cargo.toml:189-195`; CI runs it without the feature, workflow `:130`). Prints a drop count, asserts nothing (`bench_overflow_vs_otel.rs:10`) |
| concurrent emit, 1/2/4/8 threads vs OTel | `cargo bench -p proxima-telemetry --bench bench_concurrent_emit_vs_otel` (`proxima-telemetry/Cargo.toml:334-336`; custom `main`, CI `:131`). Its closing lines print a fixed conclusion whatever the numbers are (`bench_concurrent_emit_vs_otel.rs:115-119`); read the table, not the prose |
| emit filter vs `EnvFilter` | `cargo bench -p proxima-telemetry --features emit --bench bench_emit_vs_tracing` (`proxima-telemetry/Cargo.toml:222-225`) |
| crossover vs tracing and OTel batch, W = 1..32 | `cargo bench -p proxima-telemetry --bench bench_trace_crossover` (`proxima-telemetry/Cargo.toml:398-400`, no required features) |
| load, 1/2/4/8 threads | `cargo bench -p proxima-telemetry --bench bench_trace_load` (`proxima-telemetry/Cargo.toml:338-340`) |
| load and soak, incumbent allocations | `cargo bench -p proxima-telemetry --bench bench_trace_soak` (`proxima-telemetry/Cargo.toml:394-396`) |
| tracing bridge vs `fmt` layer | `cargo bench -p proxima-telemetry --features tracing-init --bench bench_tracing_bridge` (`proxima-telemetry/Cargo.toml:321-324`) |
| OTLP http encode vs `opentelemetry_proto` | `cargo bench -p proxima-telemetry --features otlp-http --bench bench_otlp_http` (`proxima-telemetry/Cargo.toml:260-263`) |
| OTLP grpc encode vs hand-framed prost | `cargo bench -p proxima-telemetry --features otlp-grpc --bench bench_otlp_grpc` (`proxima-telemetry/Cargo.toml:270-273`) |
| native frame vs OTel proto encode | `cargo bench -p proxima-telemetry --bench bench_native` (`proxima-telemetry/Cargo.toml:275-277`) |
| e2e: traces, metrics, logs, full stack | `cargo bench -p proxima-telemetry --features histogram --bench bench_e2e_composition` (`proxima-telemetry/Cargo.toml:375-378`); arms `proxima_traces` (`proxima-telemetry/benches/bench_e2e_composition.rs:65`), `opentelemetry_sdk_traces` (`:109`), `proxima_metrics` (`:147`), `prometheus_metrics` (`:175`), `metrics_crate` (`:191`), `proxima_logs` (`:224`), `tracing_logs` (`:254`), `log_crate` (`:289`), `proxima_full` (`:337`), `four_crate_stack_full` (`:430`) |
| same bench, root copy | `cargo bench --bench bench_e2e_composition --features otlp-http,runtime-prime-full` (root `./Cargo.toml:1532-1535`; arms at `benches/bench_e2e_composition.rs:54-414`) |
| recorder, trace, counter, tag, level, log, id, config, request context, terminal sinks, sampling | `cargo bench -p proxima-telemetry --bench <name>` for `bench_recorder` (`proxima-telemetry/Cargo.toml:252-254`), `bench_trace` (`:235-237`), `bench_counter` (`:239-241`), `bench_tag` (`:231-233`), `bench_level` (`:227-229`), `bench_log` (`:248-250`), `bench_id` (`:208-210`), `bench_config` (`:279-281`), `bench_request_context` (`:309-311`), `bench_terminal_sinks` (`:342-344`), `bench_filter_view_pipes` (`:350-352`), `bench_sampler_pre_alloc_gate` (`:362-364`); none declares required features |
| histogram | `cargo bench -p proxima-telemetry --features histogram --bench bench_histogram` (`proxima-telemetry/Cargo.toml:243-246`) |
| attribute macro | `cargo bench -p proxima-telemetry --features macros --bench bench_macros` (`proxima-telemetry/Cargo.toml:295-298`) |

Wrapper: `scripts/bench-proxima-telemetry.sh` runs five of the benches above through `run_component` (`:159-163`), each with its `[[bench]]` `required-features` (header, `:2-16`): `bench_emit_vs_tracing` with `emit` (`:159`; `proxima-telemetry/Cargo.toml:223-225`), `bench_trace_native_vs_otlp` with `otlp-http` (`:160`; `proxima-telemetry/Cargo.toml:266-268`), `bench_telemetry_vs_otel_sdk` with none (`:161`; `proxima-telemetry/Cargo.toml:327-329`), `bench_overflow_vs_otel` with `lossless-backpressure` (`:162`; the `[[bench]]` entry itself requires nothing, `proxima-telemetry/Cargo.toml:331-333`) and `bench_concurrent_emit_vs_otel` with none (`:163`; `proxima-telemetry/Cargo.toml:335-337`). `bench_trace_native_vs_otlp` is not an incumbent arm (see the note under Measured). The first three are criterion benches, read back from a saved baseline (`:85-111`); the last two are custom-`main` reports run `TRIALS` times, default 3 (`:52`), with every trial's report kept verbatim in the results file and no statistic computed across them (`:54-60,113-128`). It writes `benches/RESULTS_bench-proxima-telemetry_<platform>.md` (`scripts/bench-proxima-telemetry.sh:34`), opening with the provenance block (`:141`), which fills the date, machine and commit cells; `TRIALS` fills the runs cell for the two report benches only. A missing bench file, a cargo failure or a criterion bench with no fresh estimates is recorded as a `MISSING` or `NO RESULT` row and makes the script exit 1 (`:63-64,71-76,105-110,175`). No other bench above has a wrapper.

`bench_emit_vs_tracing` compares different points, by its own note: proxima's decision is paid per record at drain, tracing's `EnvFilter` decides per callsite with cached interest (`bench_emit_vs_tracing.rs:10-26`). The takeaway is each side's cost in its own model, not one "X faster" number.

## Gaps

Benches and arms that do not exist yet.

| missing | closes it |
|---|---|
| `scripts/bench-proxima-telemetry.sh` runs five head-to-head benches only (`:159-163`, listed under Run it); every other incumbent bench in the Measured table (`bench_trace_crossover`, `bench_trace_load`, `bench_trace_soak`, `bench_tracing_bridge`, `bench_otlp_http`, `bench_otlp_grpc`, `bench_native`, `bench_e2e_composition`, `bench_recorder`, `bench_trace`, `bench_counter` and the rest) has no wrapper. The committed `benches/RESULTS_bench-proxima-telemetry_m1.md` is still the stub of the old `bench_c1_ring` .. `bench_c12_native` names that an earlier version of the script wrote; a run overwrites it (`scripts/bench-proxima-telemetry.sh:132`) | add a `run_component` line (`scripts/bench-proxima-telemetry.sh:159-163`) per remaining bench, with that bench's `required-features`; commit the file a real run writes |
| `docs/tracing/discipline.md`, where `bench_trace_native_vs_otlp.rs:12-13` says numbers land | the file is absent from `proxima-telemetry/docs/tracing/` (only `exporter-composition.md`) |
| `opentelemetry-otlp` exporter arm | the OTLP arms use `opentelemetry_proto` types, so exporter transport, batching and retries have no arm |
| OTel SDK metrics arm | every OTel metric arm uses `NoopMeterProvider` (`bench_counter.rs:132`, `bench_histogram.rs:87`) and the SDK dev-dependency enables only `testing` and `trace` (`proxima-telemetry/Cargo.toml:66`); an `SdkMeterProvider` arm needs the SDK's metrics feature |
| `metrics` crate with a recorder installed | no bench installs one, so every `metrics` arm records into the no-op recorder |
| `tracing` and OTel arms with a real subscriber or provider for span start and close | `bench_trace.rs:184-240` and `bench_log.rs:191` install none |
| `#[instrument]` with `err` or `fields` against `tracing::instrument` | `bench_macros.rs` pairs only the bare attribute |
| matched terminal in the bridge bench | `bench_tracing_bridge.rs:32,44` uses `CountingPipe` against a storing fmt sink; swap in `InMemoryPipe` as `bench_telemetry_vs_otel_sdk.rs:28-30` did |

## Where the designs differ

| mechanism | proxima | incumbents |
|---|---|---|
| where filtering happens | at drain (`CompiledEmit::decide`, `src/emit/compiled.rs:94`) plus a per-callsite `CallsiteGate` fast path (`src/emit/mod.rs:25,29`); compile-time floor (`src/lib.rs:54-75`) | tracing: per callsite via cached `Interest` (`bench_emit_vs_tracing.rs:18-20`) |
| overflow | `OverflowPolicy::Block` is the default (`proxima-telemetry/src/config.rs:169-173`); with `lossless-backpressure` a full ring makes the producer drain a batch or park, without it `Block` degrades to drop (`proxima-telemetry/Cargo.toml:189-195`, `src/recorder/mod.rs:725-731`) | OTel `BatchSpanProcessor` drops on a full queue and logs once (`opentelemetry_sdk-0.32.1/src/trace/span_processor.rs:633-637`) |
| export concurrency | per-core rings, N drainers possible (`proxima-telemetry/docs/tracing/exporter-composition.md:168-170`, design note) | the OTel simple processor holds its exporter in one `Mutex` (`opentelemetry_sdk-0.32.1/src/trace/span_processor.rs:157-158`), which is the processor the concurrent benches use (`with_simple_exporter`, `bench_concurrent_emit_vs_otel.rs:64-66`) |
| sampler dispatch | `Box<dyn Sampler>`, a documented exception to the no-`Box<dyn>` rule (`src/sampler.rs:23-26`) | `ShouldSample` with `CloneShouldSample` (`opentelemetry_sdk-0.32.1/src/trace/sampler.rs:88`) |
| tail sampling | feature `elevation`: an error in a sampled trace replays the full trace to a second exporter (`src/lib.rs:19`); `budget = <ns>` on `#[span]` force-keeps slow spans (`proxima-macros/src/lib.rs:442`) | not checked |
| tracing events into proxima | `TracingLayer` is the only tracing `Layer` impl in `src/` (grep `impl.*Layer<`: one hit, `src/tracing_bridge.rs:43`); no code exports proxima records into a `tracing` subscriber | n/a |
