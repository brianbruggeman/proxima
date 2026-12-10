# proxima vs axum

Counterpart: proxima's server surface. `ListenProtocol::serve` per protocol
(`proxima-listen/src/registry.rs:190-206`), a `ListenRegistry`
(`proxima-listen/src/registry.rs:412`), `PrimeServeExt::serve_http` (`src/runtime.rs:344-349`), and
`Router`/`RoutingPipe` in `proxima-primitives/src/pipe/routing.rs:194,264`.
Incumbent: axum 0.8.9, the version in `tools/rekt/Cargo.lock:246-247` and
`./Cargo.lock:436-437`, read from
`<cargo registry src>/index.crates.io-1949cf8c6b5b557f/axum-0.8.9/`. axum is a
dev-dependency of `tools/rekt` (`tools/rekt/Cargo.toml:73`, `axum = "0.8"`,
default features).

Default features give axum h1 only: `default` lists `http1`, `tokio`, not
`http2` (`axum-0.8.9/Cargo.toml:81-91`; `http2` at `:102`). So the one head-to-head
arm is h1. No axum arm exists for h2 or h3: `bench_server_h2` and
`bench_server_h3` serve proxima only (`tools/rekt/Cargo.toml:105-107,113-115`).

## Use it

You know axum. This section does each job you use it for with proxima, axum's own doc example first and proxima's code second. Every proxima block is copied from an in-tree example, test or library file, and the citation under it gives the file and lines. `// ...` marks lines left out. axum's doc examples have their `//!` and `///` prefixes removed and nothing else changed.

Two facts shape every block:

- A proxima handler takes the whole request and returns the whole response: `async fn(Request<Bytes>) -> Result<Response<Bytes>, ProximaError>`. There are no extractors. The first gap below says what that costs.
- The default feature set does not register the `"http"` listener the `App` examples bind. `hello` lists `http1-native` under `required-features` "rather than relying on default" (`./Cargo.toml:1683-1693`), so the `cargo run` lines below pass it.

### 1. Hello world

axum:

```rust
use axum::{
    routing::get,
    Router,
};

#[tokio::main]
async fn main() {
    // build our application with a single route
    let app = Router::new().route("/", get(|| async { "Hello, World!" }));

    // run our app with hyper, listening globally on port 3000
    let listener = tokio::net::TcpListener::bind("0.0.0.0:3000").await.unwrap();
    axum::serve(listener, app).await.unwrap();
}
```

Source: axum `routing::get` (`axum-0.8.9/src/lib.rs:28-41`).

proxima:

```rust
use std::net::{Ipv4Addr, SocketAddr};

use bytes::Bytes;
use proxima::{App, ProximaError, Request, Response, RunConfig};
// ...
#[proxima::instrument]
async fn hello(_request: Request<Bytes>) -> Result<Response<Bytes>, ProximaError> {
    Ok(Response::ok("hello, proxima\n"))
}

#[proxima::main]
async fn main() -> Result<(), ProximaError> {
    let bind = SocketAddr::from((Ipv4Addr::LOCALHOST, 8080));

    let app = App::new()?;
    app.mount("/", hello)?;

    // `serve` spawns the listener and returns once it is actually accepting —
    // no polling, no sleeping, no discovering ECONNREFUSED the hard way.
    let server = app.serve(RunConfig::http(bind)).await?;
    println!("listening on http://{bind}");

    // serve until SIGINT/SIGTERM, then stop accepting and let in-flight
    // requests finish. This is the whole shutdown story — no ceremony.
    server.run_until_signal().await;
    Ok(())
}
```

Source: `SocketAddr` (`examples/hello/main.rs:26-60`). Run: `cargo run --example hello --features http1-native` (`examples/hello/main.rs:6`), then `curl http://127.0.0.1:8080/` from another shell (`examples/hello/main.rs:8`).

`#[proxima::main]` boots the runtime that axum gets from `#[tokio::main]`. `#[proxima::instrument]` is optional: it wraps the handler in a span (`examples/hello/main.rs:34-38`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) / `hyper` (`benches/http/h1_tail_vs_incumbents.rs:303`), concurrency 1, p50; hyper stands in for axum, which serves through hyper (axum has no arm in this run) | one minimal h1 GET over loopback TCP, keep-alive, fixed response, client-observed latency | 7.05 us | 8.40 us | 0.84 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 398437 / 346543, 3 s window |
| `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) / `hyper` (`benches/http/h1_tail_vs_incumbents.rs:303`), concurrency 10, p50; hyper stands in for axum, which serves through hyper (axum has no arm in this run) | one minimal h1 GET over loopback TCP, keep-alive, fixed response, client-observed latency | 35.33 us | 42.53 us | 0.83 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 841589 / 700898, 3 s window |
| `proxima` (`benches/http/h1_tail_vs_incumbents.rs:302`) / `hyper` (`benches/http/h1_tail_vs_incumbents.rs:303`), concurrency 100, p50; hyper stands in for axum, which serves through hyper (axum has no arm in this run) | one minimal h1 GET over loopback TCP, keep-alive, fixed response, client-observed latency | 351.49 us | 414.72 us | 0.85 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | harness count 838099 / 712834, 3 s window |
| `proxima::Connection (duplex transport, async server task)` (`benches/http/h1_vs_hyper.rs:151`) / `hyper::server::conn::http1 (duplex transport)` (`benches/http/h1_vs_hyper.rs:76`); hyper stands in for axum | one warm h1 GET over an in-process duplex pipe, no socket, fixed response | 1.333 µs (1.328 µs to 1.401 µs) | 2.015 µs (1.981 µs to 2.06 µs) | 0.66 (lower is better) | 2026-12-03 to 2026-12-04 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 5 trials, median shown with min to max, 100 criterion samples each |

Both arms answer a fixed response, so they cover the serve path under the handler, not the route table or the handler code. The axum arm of `bench_h1_matrix.sh` (rps, p50, p99) was not run in this data: rerun pending.

### 2. Routes, path parameters and query strings

axum, two routes with a method each (`get(..).post(..)`):

```rust
use axum::{Router, routing::get};

// our router
let app = Router::new()
    .route("/", get(root))
    .route("/foo", get(get_foo).post(post_foo))
    .route("/foo/bar", get(foo_bar));
```

Source: axum `Router` (`axum-0.8.9/src/lib.rs:52-58`).

axum, the extractors that read the path and the query string:

```rust
use axum::extract::{Path, Query, Json};
use std::collections::HashMap;

// `Path` gives you the path parameters and deserializes them.
async fn path(Path(user_id): Path<u32>) {}

// `Query` gives you the query parameters and deserializes them.
async fn query(Query(params): Query<HashMap<String, String>>) {}
```

Source: axum `Path` (`axum-0.8.9/src/lib.rs:82-89`).

proxima routes by pattern and method. The `{id}` in `/items/{id}` lands in `request.context.path_params`, a map of strings you parse yourself:

```rust
fn item_id(request: &Request<Bytes>) -> Option<u64> {
    request
        .context
        .path_params
        .get("id")
        .and_then(|raw| raw.parse().ok())
}
// ...
struct ReadItem {
    store: Store,
}

impl SendPipe for ReadItem {
    type In = Request<Bytes>;
    type Out = Response<Bytes>;
    type Err = ProximaError;

    fn call(
        &self,
        request: Request<Bytes>,
    ) -> impl Future<Output = Result<Response<Bytes>, ProximaError>> + Send {
        let store = self.store.clone();
        async move {
            let Some(resource_id) = item_id(&request) else {
                return Ok(Response::not_found());
            };
            match store.lock_items().get(&resource_id) {
                Some(value) => Ok(Response::ok(value.clone())),
                None => Ok(Response::not_found()),
            }
        }
    }
}
// ...
    let read_item: PipeHandle = into_handle(ReadItem {
        store: store.clone(),
    });
    app.mount_with_methods(
        "/items/{id}",
        read_item,
        MethodFilter::only(["GET".to_string()]),
    )?;
```

Source: `item_id` (`examples/crud/main.rs:56-198`). The handler is `ReadItem` (`examples/crud/main.rs:93-117`) and the route is `read_item` (`examples/crud/main.rs:191-198`). Run: `cargo run --example crud` (`examples/crud/main.rs:11`). It serves on 127.0.0.1:8080, drives all four verbs against itself, then shuts down.

The query string is `request.query`, a header-style list read with `get_str`:

```rust
async fn handle_list(
    plane: DynPipelineControlPlane,
    request: Request<Bytes>,
) -> Result<Response<Bytes>, ProximaError> {
    let filter = ListFilter {
        name: request.query.get_str("name").map(str::to_string),
        spec_hash_hex: request.query.get_str("spec_hash_hex").map(str::to_string),
    };
    let summaries = plane.list(filter).await?;
    json_response(200, &summaries)
}
```

Source: `handle_list` (`src/pipelines/http_routes.rs:141-151`). No example under `examples/` shows query reading on its own, so this is library code, compiled only with feature `tokio` (`src/lib.rs:264-265`). Its test sets a query with `query_param("q", "named")` (`query_param`, `src/pipelines/http_routes.rs:471-473`). Run: `cargo test -p proxima-lib --lib --features tokio resolve_by_name_returns_canonical_id`.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `axum_jobs/params/in_process`: `proxima` (`tools/rekt/benches/bench_axum_jobs.rs:534`) / `axum` (`:537`) | one `GET /items/7?name=widget` (`:108`) through proxima's route table into `read_params` (`:248`) and through axum's `Router` with `Path` and `Query` into `axum_params` (`:355`); no socket, request construction outside the timing (`:2-4`) | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| `axum_jobs/params/loopback`: `proxima` (`tools/rekt/benches/bench_axum_jobs.rs:555`) / `axum` (`:556`) | the same request as fixed bytes over one keep-alive 127.0.0.1 connection per server, written and read by one shared std `TcpStream` client (`:5-7`) | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |

Run: `cargo bench -p proxima-rekt --bench bench_axum_jobs --features tokio-compare -- axum_jobs/params`; the bench needs feature `tokio-compare` (`bench_axum_jobs`, `tools/rekt/Cargo.toml:84-86`). Before timing, each pair must return the same status and body bytes or the bench exits non-zero (`tools/rekt/benches/bench_axum_jobs.rs:31`), and both servers run on one worker thread (`:8-10`). Every cell reads `rerun pending` until the bench runs on the current commit; no number from an earlier run is carried here.

### 3. JSON in, JSON out

axum:

```rust
async fn create_user(
    // this argument tells axum to parse the request body
    // as JSON into a `CreateUser` type
    Json(payload): Json<CreateUser>,
) -> (StatusCode, Json<User>) {
    // insert your application logic here
    let user = User {
        id: 1337,
        username: payload.username,
    };

    // this will be converted into a JSON response
    // with a status code of `201 Created`
    (StatusCode::CREATED, Json(user))
}

// the input to our `create_user` handler
#[derive(Deserialize)]
struct CreateUser {
    username: String,
}

// the output to our `create_user` handler
#[derive(Serialize)]
struct User {
    id: u64,
    username: String,
}
```

Source: axum `create_user` (`axum-0.8.9/README.md:58-85`).

proxima has no `Json<T>`. Read the body, run serde yourself, set the content type yourself:

```rust
    let (_meta, body_bytes) = request.body_bytes().await?;
// ...
    let spec: PipelineSpec = if content_type.contains("application/json") {
        serde_json::from_slice(&body_bytes)
            .map_err(|err| ProximaError::Config(format!("submit body (json): {err}")))?
// ...
    let submission: PipelineSubmission = plane.submit(spec).await?;
    json_response(201, &submission)
// ...
fn json_response<T: Serialize>(status: u16, value: &T) -> Result<Response<Bytes>, ProximaError> {
    let bytes = serde_json::to_vec(value)
        .map_err(|err| ProximaError::Encode(format!("pipeline control plane json: {err}")))?;
    Ok(Response::new(status)
        .with_header("content-type", "application/json")
        .with_body(Bytes::from(bytes)))
}
```

Source: `body_bytes` (`src/pipelines/http_routes.rs:123-307`); the last six lines are `json_response` (`src/pipelines/http_routes.rs:301-307`). Same status as above: library code behind feature `tokio`, no stand-alone example. The runnable shape with a real model behind it is `serde_json::from_slice(&body)` at `examples/openai_serve_gguf.rs:231-233` and `serde_json::to_vec(&body)` at `examples/openai_serve_gguf.rs:285-290`; it needs a GGUF checkpoint as argument (`argv[1]`, `examples/openai_serve_gguf.rs:298`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `axum_jobs/json/in_process`: `proxima` (`tools/rekt/benches/bench_axum_jobs.rs:534`) / `axum` (`:537`) | one `POST /users` with body `{"username":"ada"}` and `content-type: application/json` (`:111-116`), decoded and answered with JSON by `create_user` (`:274`) and by axum's `Json` extractor in `axum_create_user` (`:365`); no socket, request construction outside the timing (`:2-4`) | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| `axum_jobs/json/loopback`: `proxima` (`tools/rekt/benches/bench_axum_jobs.rs:555`) / `axum` (`:556`) | the same request as fixed bytes over one keep-alive 127.0.0.1 connection per server, written and read by one shared std `TcpStream` client (`:5-7`) | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |

Run: `cargo bench -p proxima-rekt --bench bench_axum_jobs --features tokio-compare -- axum_jobs/json`; the bench needs feature `tokio-compare` (`bench_axum_jobs`, `tools/rekt/Cargo.toml:84-86`). Before timing, each pair must return the same status and body bytes or the bench exits non-zero (`tools/rekt/benches/bench_axum_jobs.rs:31`), and both servers run on one worker thread (`:8-10`). Every cell reads `rerun pending` until the bench runs on the current commit; no number from an earlier run is carried here.

### 4. Shared state

axum:

```rust
use axum::{
    extract::State,
    routing::get,
    Router,
};
use std::sync::Arc;

struct AppState {
    // ...
}

let shared_state = Arc::new(AppState { /* ... */ });

let app = Router::new()
    .route("/", get(handler))
    .with_state(shared_state);

async fn handler(
    State(state): State<Arc<AppState>>,
) {
    // ...
}
```

Source: axum `State` (`axum-0.8.9/src/lib.rs:161-182`).

proxima has no state extractor. The state is a field of the handler struct, cloned once per mount, so every clone shares the same `Arc`:

```rust
#[derive(Clone)]
struct Store {
    items: Arc<Mutex<BTreeMap<u64, Bytes>>>,
    next_id: Arc<AtomicU64>,
}
// ...
struct CreateItem {
    store: Store,
}

impl SendPipe for CreateItem {
    type In = Request<Bytes>;
    type Out = Response<Bytes>;
    type Err = ProximaError;

    fn call(
        &self,
        request: Request<Bytes>,
    ) -> impl Future<Output = Result<Response<Bytes>, ProximaError>> + Send {
        let store = self.store.clone();
        async move {
            let (_, body) = request.body_bytes().await?;
            let new_id = store.next_id.fetch_add(1, Ordering::Relaxed);
            store.lock_items().insert(new_id, body.clone());
            Ok(Response::new(201)
                .with_header("location", format!("/items/{new_id}"))
                .with_body(body))
        }
    }
}
```

Source: `Store` (`examples/crud/main.rs:35-89`); the handler that uses it is `CreateItem` (`examples/crud/main.rs:66-89`). Run: `cargo run --example crud`. The comment at `examples/crud/main.rs:32-34` gives the reason: the router clones a pipe once per mount, and `Arc` makes the clones share state.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `axum_jobs/state/in_process`: `proxima` (`tools/rekt/benches/bench_axum_jobs.rs:534`) / `axum` (`:537`) | one `GET /items/1` (`:109`) that reads a seeded map through `ReadItem` (`:298`) and through axum's `State` extractor in `axum_read_item` (`:371`); a read only, no write is timed; no socket, request construction outside the timing (`:2-4`) | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| `axum_jobs/state/loopback`: `proxima` (`tools/rekt/benches/bench_axum_jobs.rs:555`) / `axum` (`:556`) | the same request as fixed bytes over one keep-alive 127.0.0.1 connection per server, written and read by one shared std `TcpStream` client (`:5-7`) | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |

Run: `cargo bench -p proxima-rekt --bench bench_axum_jobs --features tokio-compare -- axum_jobs/state`; the bench needs feature `tokio-compare` (`bench_axum_jobs`, `tools/rekt/Cargo.toml:84-86`). Before timing, each pair must return the same status and body bytes or the bench exits non-zero (`tools/rekt/benches/bench_axum_jobs.rs:31`), and both servers run on one worker thread (`:8-10`). Every cell reads `rerun pending` until the bench runs on the current commit; no number from an earlier run is carried here.

### 5. Middleware

axum, a function middleware applied with `route_layer`:

```rust
async fn auth(
    // run the `HeaderMap` extractor
    headers: HeaderMap,
    // you can also add more extractors here but the last
    // extractor must implement `FromRequest` which
    // `Request` does
    request: Request,
    next: Next,
) -> Result<Response, StatusCode> {
    match get_token(&headers) {
        Some(token) if token_is_valid(token) => {
            let response = next.run(request).await;
            Ok(response)
        }
        _ => {
            Err(StatusCode::UNAUTHORIZED)
        }
    }
}
// ...
let app = Router::new()
    .route("/", get(|| async { /* ... */ }))
    .route_layer(middleware::from_fn(auth));
```

Source: axum `auth` (`axum-0.8.9/src/middleware/from_fn.rs:76-108`).

proxima has no `Layer`. A middleware is a pipe that owns the pipe it wraps, and nesting the structs is the stack. Outside in: `Auth` wraps the router, the router picks a `RateLimit`-wrapped forwarder:

```rust
    let api_client = Client::http(format!("http://{origin_api_bind}"))?;
    let api_forward: PipeHandle = into_handle(RateLimit::with_clock(
        ForwardPipe { client: api_client },
        TokenBucketConfig {
            capacity: RATE_LIMIT_CAPACITY,
            refill_per_sec: 0,
        },
        KeyExtractor::ConstantKey("api-upstream".into()),
        RateLimitCaps::default(),
        clock.clone(),
    ));
// ...
    let routed = RoutingPipe::new("gateway-router")
        .route("/api/{*rest}", api_forward)
        .fallback(web_forward);

    // wraps the router, so a rejected request never reaches routing or the
    // rate limit at all — the same short-circuit `filter` demonstrated.
    let gateway_pipe = Auth {
        inner: into_handle(routed),
        header: "authorization".to_string(),
        allow: BTreeSet::from([VALID_TOKEN.to_string()]),
        realm: Arc::from(b"gateway".as_slice()),
        on_unauthorized_status: 401,
        strip_prefix: Some("Bearer ".to_string()),
    };
// ...
    gateway_app.mount("/{*rest}", into_handle(gateway_pipe))?;
```

Source: `RateLimit` (`examples/gateway/main.rs:77-128`). Run: `cargo run --example gateway --features http1-native`. The example's own header says plain `cargo run --example gateway` (`examples/gateway/main.rs:15`), but its manifest entry requires `http1-native` (`./Cargo.toml:2010-2013`). A request rejected by `Auth` never reaches the router (`examples/gateway/main.rs:107-108`).

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `design-favors:ours/proxima_AndThen/x1` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:953`) / `design-favors:incumbent/tower_ServiceBuilder_ready_call/x1` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:958`); tower stands in for axum's layer machinery, which is tower | one call through a chain of 1 increment stages, no socket, no body | 1.45 ns | 2.07 ns | 0.70 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `design-favors:ours/proxima_AndThen/x4` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:953`) / `design-favors:incumbent/tower_ServiceBuilder_ready_call/x4` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:958`); tower stands in for axum's layer machinery, which is tower | one call through a chain of 4 increment stages, no socket, no body | 9.58 ns | 2.07 ns | 4.62 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `design-favors:ours/proxima_AndThen/x16` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:953`) / `design-favors:incumbent/tower_ServiceBuilder_ready_call/x16` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:958`); tower stands in for axum's layer machinery, which is tower | one call through a chain of 16 increment stages, no socket, no body | 34.8 ns | 2.07 ns | 16.82 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `proxima_Deadline_AndThen/x1` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:1006`) / `tower_timeout_map_request_ready_call/x1` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:1012`); tower stands in for axum's layer machinery | one call through a timeout layer plus a request-mapping layer, no socket | 19.5 ns | 38.4 ns | 0.51 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |
| `proxima_AndThen_reject/x4` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:1026`) / `tower_ServiceBuilder_reject_ready_call/x4` (`proxima-primitives/benches/pipe_vs_tower_dispatch.rs:1032`); tower stands in for axum's layer machinery | one call through 4 stages where the last stage rejects, error path | 9.17 ns | 1.86 ns | 4.92 (lower is better) | 2026-12-03 | i7-9700K 8 cores, Linux 7.3.5-zen1 | 930bb0fcb18 | 100 criterion samples |

These time layer dispatch only. The job's own layers (`Retry`, `RateLimit` against `from_fn` auth) are not timed: no bench runs those.

### 6. Serving on a bound listener

axum binds a socket and hands it over:

```rust
let router = Router::new().route("/", get(|| async { "Hello, World!" }));

let listener = tokio::net::TcpListener::bind("0.0.0.0:3000").await.unwrap();
axum::serve(listener, router).await.unwrap();
```

Source: axum `TcpListener` (`axum-0.8.9/src/serve/mod.rs:41-44`).

proxima has two ways to do the same job. `App::build_listener` binds from an address and returns a handle you shut down later (`build_listener`, `src/app.rs:1135`):

```rust
    let listener = app.build_listener(ListenerSpec::http(bind))?;
```

Source: `build_listener` (`examples/crud/main.rs:231`). Run: `cargo run --example crud`.

The universal `Listener` binds one port and takes the wire from the connection. `.any()` sniffs each connection's first bytes and routes it to h1 or h2; `.accept("h2")` pins a port to one candidate:

```rust
    let any_bind = free_loopback_addr()?;
    let any_server = Listener::builder()
        .bind(any_bind)
        .any()
        .handle(into_handle(ConstantOk))
        .serve()
        .await?;
// ...
    let pinned_server = Listener::builder()
        .bind(pinned_bind)
        .accept("h2")
        .handle(into_handle(ConstantOk))
        .serve()
        .await?;
```

Source: `Listener::builder` (`examples/any_listener.rs:122-154`). Run: `cargo run --example any_listener --features http1-native` (`examples/any_listener.rs:25`). The handler is the same `ConstantOk` pipe on both ports (`examples/any_listener.rs:43-58`). `.accept(name)` is sugar over `.accepts(&[name])` (`accept`, `src/listener/handle.rs:252`).

TLS is a decorator on the same chain. axum 0.8.9 has no TLS feature (`grep -n -i tls axum-0.8.9/Cargo.toml` finds nothing), so axum users add a TLS crate:

```rust
    let server_2 = Listener::builder()
        .bind(bind_2)
        .tcp()
        .tls(TlsConfig::self_signed())
        .handle(into_handle(FixedOk))
        .serve()
        .await?;
```

Source: `Listener::builder` (`examples/sugar_composition.rs:89-95`). Run: `cargo run --example sugar_composition --features "http1-native,tls,http3,kafka-listener,dns-listener"`, as the header of `sugar_composition` gives it (`sugar_composition`, `examples/sugar_composition.rs:21-22`). `TlsConfig::self_signed()` is for tests; `TlsConfig::pem(..)` and `TlsConfig::files(..)` load real certificates (`docs/tutorials/07-sugar-composition.md:114`). The `.tls(..)` method exists only with feature `tls` (`tls`, `src/listener/handle.rs:412-414`) and the feature is defined at `./Cargo.toml:630`.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `axum_jobs/serve`: `proxima` (`tools/rekt/benches/bench_axum_jobs.rs:657`) / `axum` (`:665`) | per iteration, bind a fresh port, connect, and read one full response on a new connection; proxima binds with `App::build_listener(ListenerSpec::http(addr))`, axum with `tokio::net::TcpListener::bind` plus `axum::serve`; the window runs from the bind call to the last response byte, app, router and runtime construction outside it (`:11-16`) | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| per-phase means printed after the group by `report_phases` (`tools/rekt/benches/bench_axum_jobs.rs:672-673`): bind, bind to connect, bind to response | the same iterations split into the three phases; "first accept" is the client-side connect, which completes in the kernel backlog before either server task runs accept (`:15-16`) | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |

Run: `cargo bench -p proxima-rekt --bench bench_axum_jobs --features tokio-compare -- axum_jobs/serve`; the bench needs feature `tokio-compare` (`bench_axum_jobs`, `tools/rekt/Cargo.toml:84-86`). The bench binds through `App::build_listener`, the call `examples/crud/main.rs` makes, not through the `Listener::builder()` chain shown above. Before timing, both arms must return the same status and body bytes or the bench exits non-zero (`tools/rekt/benches/bench_axum_jobs.rs:31`). Every cell reads `rerun pending` until the bench runs on the current commit.

### 7. Graceful shutdown

axum takes any future and stops accepting when it completes:

```rust
let listener = tokio::net::TcpListener::bind("0.0.0.0:3000").await.unwrap();
axum::serve(listener, router)
    .with_graceful_shutdown(shutdown_signal())
    .await
    .unwrap();
// ...
async fn shutdown_signal() {
    // ...
}
```

Source: axum `with_graceful_shutdown` (`axum-0.8.9/src/serve/mod.rs:135-144`).

proxima's `app.serve(..)` returns once the listener is accepting, and `run_until_signal` waits for SIGINT or SIGTERM, then stops accepting and lets in-flight requests finish:

```rust
    let server = app.serve(RunConfig::http(bind)).await?;
    println!("listening on http://{bind}");

    // serve until SIGINT/SIGTERM, then stop accepting and let in-flight
    // requests finish. This is the whole shutdown story — no ceremony.
    server.run_until_signal().await;
```

Source: `RunConfig::http` (`examples/hello/main.rs:53-58`). Run: `cargo run --example hello --features http1-native`, then ctrl-c (`examples/hello/main.rs:9`).

`run_until_signal` takes no future (`src/server.rs:94`). To stop on your own trigger, await your future and call `server.stop()` (`stop`, `src/server.rs:125`). For a full drain that returns a report, use `run_until_signal_with_drain` (`src/server.rs:109`). Without `Server`, stop a listener and drain every core yourself:

```rust
    listener.shutdown();
    let runtime = app
        .runtime()
        .ok_or_else(|| ProximaError::Config("app has no runtime installed".into()))?;
    let report = ShutdownBarrier::new(runtime).broadcast_drop().await;
    println!(
        "drained: cores_acked={} hooks_drained={}",
        report.cores_acked, report.hooks_drained
    );
```

Source: `listener.shutdown` (`examples/crud/main.rs:240-248`). Run: `cargo run --example crud`.

Microbench:

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `axum_jobs/shutdown`: `proxima` (`tools/rekt/benches/bench_axum_jobs.rs:831`) / `axum` (`:832`) | per iteration, one request is held in the handler, then the shutdown signal fires and the handler is released in the same step; the window runs from the signal to the server future completing, and includes closing the request's idle keep-alive connection; proxima drains with `Server::drain`, axum with `with_graceful_shutdown` fed by a oneshot (`:17-24`) | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |

Run: `cargo bench -p proxima-rekt --bench bench_axum_jobs --features tokio-compare -- axum_jobs/shutdown`; the bench needs feature `tokio-compare` (`bench_axum_jobs`, `tools/rekt/Cargo.toml:84-86`). After the window, each arm asserts that the held request was answered, that the listener refuses new connections (`tools/rekt/benches/bench_axum_jobs.rs:21-22`), and that the idle connection was closed (`:26-27`). A fresh app or listener is built per iteration outside the window (`:22`). Every cell reads `rerun pending` until the bench runs on the current commit.

### 8. Call it from Rust (axum has no counterpart)

axum ships no client. proxima's `Client` mirrors `Listener`: `Client::http(url)` is the one-liner (`examples/gateway/main.rs:77`), and the builder takes the same axes:

```rust
    let client = Client::builder()
        .http(format!("http://{bind_1}"))
        .tcp()
        .build()?;
    let response = client.call("GET", "/").send().await?;
    assert_eq!(response.status(), 200);
```

Source: `Client::builder` (`examples/sugar_composition.rs:75-80`). For HTTPS, `Client::builder().https(url).tls().build()?` builds, but that example only builds it and never sends (`examples/sugar_composition.rs:106-122`). Run: `cargo run --example sugar_composition --features "http1-native,tls,http3,kafka-listener,dns-listener"`.

Microbench: axum ships no client, so reqwest stands in as the incumbent: it is the client the proxima-vs-reqwest page compares, and the bench builds proxima's side with the same `Client::builder().http(..)` front as the snippet above (`benches/http/reqwest_jobs.rs:176-179`).

| arm (proxima / incumbent) | what both arms time | proxima | incumbent | ratio | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|
| `reqwest_jobs_post_json/79b/proxima` (`benches/http/reqwest_jobs.rs:195-197`, closure `proxima_post` `:129`) / `reqwest_jobs_post_json/79b/reqwest` (`benches/http/reqwest_jobs.rs:198-202`, closure `reqwest_post` `:145`) | one POST of a 79-byte JSON body through the universal `Client` and through `reqwest::Client` to one loopback echo server, response body read | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |
| `reqwest_jobs_post_json/65521b/proxima` (`benches/http/reqwest_jobs.rs:195-197`) / `reqwest_jobs_post_json/65521b/reqwest` (`benches/http/reqwest_jobs.rs:198-202`) | the same POST with a 65521-byte JSON body | rerun pending | rerun pending | rerun pending (lower is better) | rerun pending | rerun pending | rerun pending | rerun pending |

Run: `cargo bench --bench reqwest_jobs --features tokio,tls -- reqwest_jobs_post_json`; the manifest entry requires `tokio` and `tls` (`reqwest_jobs`, `./Cargo.toml:2263-2266`). Both arms assert the same status, echoed content type and body before timing (`benches/http/reqwest_jobs.rs:191-192`). A proxima `Client` called from a tokio task hops onto the client's prime runtime and back, and that hop is inside the proxima arm (`benches/http/reqwest_jobs.rs:12-16`). Every cell reads `rerun pending` until the bench runs on the current commit; the proxima-vs-reqwest page carries this bench's last recorded run.

### What proxima adds and lacks for these jobs

Lacks, in the order it hurts:

- **No extractors.** `grep -rn FromRequest src proxima-primitives/src proxima-http/src proxima-listen/src` finds 0 hits, and `grep -rnE 'trait IntoResponse|trait Extractor|struct (Json|Path|State)<' src proxima-primitives/src proxima-http/src` finds none. Every handler parses its own path strings, query pairs and body, and builds its own `Response`. axum's `FromRequestParts` and `FromRequest` are at `axum-core-0.5.6/src/extract/mod.rs:53,79`, and `Query` rejects an unparsable query string with a 400 (`axum-0.8.9/src/extract/query.rs:37-38`).
- **No tower ecosystem.** axum takes `tower` and `tower-http` layers (`axum-0.8.9/src/lib.rs:9-16`). proxima pipes are not `tower::Service`: see [proxima-vs-tower.md](proxima-vs-tower.md).
- **No `Router::layer`, `route_layer`, `nest` or `merge`.** `grep -nE 'fn (layer|route_layer|nest|merge)\b' src/app.rs src/app_builder.rs proxima-primitives/src/pipe/routing.rs` finds none. A middleware is a wrapper struct you nest by hand, or a pipe composed with `and_then`. A middleware stack can also be ordered from config: `apply_middleware_stack` applies them outer to inner (`outer-to-inner`, `src/load.rs:1075`).
- **No stand-alone query or JSON example.** The two jobs above use library code. The missing examples are a `query` example and a `json` example under `examples/`.

Adds:

- **One handler, any wire.** `.any()` serves h1 and h2 on one port from the same handler (`examples/any_listener.rs:3-8`). `.quic()` serves h3 from the same builder (`examples/sugar_composition.rs:127-134`), feature `http3` (`./Cargo.toml:622`, in `default` at `./Cargo.toml:546`).
- **No tokio in the default build.** `serve-prime` is the default runtime (`./Cargo.toml:533-546`); `hello` is tokio-free end to end (`examples/hello/main.rs:16-19`). axum's `serve` is gated on feature `tokio` (`axum-0.8.9/src/serve/mod.rs:96`).
- **Built-in TLS on the listener** with `.tls(TlsConfig)` (`tls`, `src/listener/handle.rs:414`), feature `tls` (`./Cargo.toml:630`).
- **Admission at the listener.** A cap on in-flight requests is a spec key: `.spec("max_in_flight_requests", json!(1))` makes the listener shed with a real 503 (`examples/any_listener_client_resilience.rs:170-176`).
- **A per-core drain report** from `ShutdownBarrier::broadcast_drop` (`broadcast_drop`, `proxima-primitives/src/sync/shutdown.rs:173`), with `cores_acked` and `hooks_drained` (`examples/crud/main.rs:245-248`).
- **A client built from the same axes.** See job 8.

What axum does that this page did not show proxima doing: `Router::nest` and `merge` (`axum-0.8.9/src/routing/mod.rs:209,252`) and typed rejections. For websockets and the routing primitives, see the Answer table below.


## Answer table

| question | proxima | axum 0.8.9 |
|---|---|---|
| serve entry | `ListenProtocol::serve(bind, dispatch, spec, context, shutdown)` (`proxima-listen/src/registry.rs:199-206`); `PrimeServeExt::serve_http(bind, pipe)` (`src/runtime.rs:344-349`) | `axum::serve(listener, make_service)`, needs `tokio` and `http1` or `http2` (`axum-0.8.9/src/serve/mod.rs:96-97`) |
| routing | `RoutingPipe::route(pattern, pipe)`, `route_with_methods`, `fallback` (`proxima-primitives/src/pipe/routing.rs:281,287,299`); `Router::route_with_params` scans mounts in order, first match wins (`proxima-primitives/src/pipe/routing.rs:240-249`); `App::mount` (`src/app.rs:729`) | `Router::route(path, MethodRouter)`, `nest`, `fallback` (`axum-0.8.9/src/routing/mod.rs:178,209,345`) |
| extractors | none found: grep for `FromRequest` over `src`, `proxima-primitives/src`, `proxima-http/src` returns 0 hits. A handler gets `Request<Bytes>` (`proxima-primitives/src/pipe/request.rs:265-282`), which holds `method`, `path`, `query`, `metadata`, `payload`; path params come from `PathPattern::matches` as `BTreeMap<String, String>` (`pipe/path_pattern.rs:53`) | typed extractors: traits `FromRequestParts` and `FromRequest` live in `axum-core-0.5.6/src/extract/mod.rs:53,79`; `Path<T>` (`axum-0.8.9/src/extract/path/mod.rs:153`, impl `:157`), `State<S>`, `Query`, `ws` (`axum-0.8.9/src/extract/`) |
| middleware | pipes wrapping a pipe: `Retry` (`proxima-primitives/src/pipe/retry.rs:135`), `RateLimit` (`pipe/rate_limit.rs:115`); both implement `SendPipe` (`proxima-primitives/src/pipe/retry.rs:330`, `rate_limit.rs:441`) and `Pipe` (`proxima-primitives/src/pipe/retry.rs:365`, `rate_limit.rs:477`), the same traits handlers implement (`pipe/primitives.rs:91,114`) | tower layers: `Router::layer`, `route_layer` (`axum-0.8.9/src/routing/mod.rs:303,321`); `middleware::from_fn` (`axum-0.8.9/src/middleware/from_fn.rs:114`) |
| state | no state extractor found; the bench handler is a struct implementing `SendPipe` and owns its fields (`tools/rekt/examples/bench_server.rs:21-34`); per-listener `ServeContext` carries telemetry, runtime, factories (`proxima-listen/src/registry.rs:46-68`) | `State<S>` (`axum-0.8.9/src/extract/state.rs:301`), set with `Router::with_state` (`axum-0.8.9/src/routing/mod.rs:408`) |
| websockets | `WebSocketListener` implementing `StreamListener` (`proxima-http/src/websocket/mod.rs:166,188`); feature `websocket` pulls tokio and `proxima-net/tokio` (`proxima-http/Cargo.toml:207`) | `WebSocketUpgrade` extractor (`axum-0.8.9/src/extract/ws.rs:135`); feature `ws`, off by default (`axum-0.8.9/Cargo.toml:133`) |
| h2 and h3 | h2: `serve_h2_connection`, one `Pipe::call` per stream (`proxima-http/src/http2/server.rs:122-126`); h3: native `H3NativeListenProtocol` (`proxima-http/src/http3/native/listen.rs:186`) | h2 behind feature `http2`, off by default (`axum-0.8.9/Cargo.toml:102`); no h3 mention in `axum-0.8.9/README.md` or `axum-0.8.9/src/lib.rs` (grep for `http3`, `h3`, `quic`: 0 hits) |
| runtime | prime by default, tokio opt-in (`./Cargo.toml:533-545`); h1 bench server uses `PrimeRuntime::new(cores)` (`tools/rekt/examples/bench_server.rs:50`) | tokio only: `serve` is gated on feature `tokio` (`axum-0.8.9/src/serve/mod.rs:96`); bench arm uses `tokio::runtime::Builder::new_multi_thread` (`tools/rekt/examples/bench_server_axum.rs:31-34`) |
| no_std | `proxima-listen` base tier is `no_std` + no alloc: the admission FSM and preface classifier only (`proxima-listen/src/lib.rs:3-10`); the registry and serve surface need `std`. `proxima-http` has no `no_std` attribute (grep of `proxima-http/src/lib.rs`: 0 hits) | no `no_std` attribute in `src/lib.rs` (grep: 0 hits); depends on hyper and tokio |

## Measured

Every number here comes from a fresh run. Every cell below is `rerun pending`
until a fresh run at a known commit fills it. Nothing recorded earlier is
repeated here.

The arm: `tools/rekt/examples/bench_server.rs:36` (proxima h1, prime runtime) against
`tools/rekt/examples/bench_server_axum.rs:13` (axum h1, tokio multi-thread, calls
`axum::serve`, `:40`). Both answer a fixed 200 with body `ok`
(`bench_server_axum.rs:1-3`, `bench_server.rs:32`), so the comparison is the
stack underneath, not routing or extractors. `tools/rekt/scripts/bench_h1_matrix.sh`
drives each server with wrk (`:168-180`) and with rekt's `rekt_load` example
(`:182-190`) at 4 generator threads x 32 connections for 10 s
(`:23,26-27`), for each server core count in `CORES_LIST`, default `1 2 4 8` (`:25`).
Each row below holds one value per core count, in that order. Ratio is proxima
over axum.

| arm | server cores | proxima | axum | ratio | better | date | machine | commit | runs |
|---|---|---|---|---|---|---|---|---|---|
| rps, wrk generator (`bench_h1_matrix.sh:168-180`) | 1 2 4 8 | rerun pending | rerun pending | rerun pending | higher | rerun pending | rerun pending | rerun pending | rerun pending |
| rps, rekt generator (`:182-190`) | 1 2 4 8 | rerun pending | rerun pending | rerun pending | higher | rerun pending | rerun pending | rerun pending | rerun pending |
| p50 ms, wrk `--latency` (`:173`) | 1 2 4 8 | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| p99 ms, wrk `--latency` (`:174`) | 1 2 4 8 | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| ttfb ms, warm single-request curl median of 5 (`:125-130`) | 1 2 4 8 | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |
| server cpu%, sampled during the load window (`:99-123`) | 1 2 4 8 | rerun pending | rerun pending | rerun pending | not a win/loss metric | rerun pending | rerun pending | rerun pending | rerun pending |
| server peak rss MB (`:116-123`) | 1 2 4 8 | rerun pending | rerun pending | rerun pending | lower | rerun pending | rerun pending | rerun pending | rerun pending |

How to read a fresh file: rps, p50, p99, cpu and rss are each the median
across all trials, and errors are summed (`tools/rekt/scripts/bench_h1_matrix.sh:10-11`, `:224-228`). The CoV
column is of rps only (`:224`). The file opens with the provenance block
(`:35`, `:247`), which fills the date, machine and commit cells; the CPU
model comes from that block too.

What this arm does not cover: any route table, extractor, middleware stack,
state, websocket, h2 or h3 on axum.

Other result files that exist and carry no axum arm:
`tools/rekt/benches/RESULTS_tournament_host-b-linux-x86_64.md` runs rekt, wrk,
oha and h2load against proxima's own servers (`:10-11`), and
`docs/bench-campaigns/2026-07-01-incumbent-matrix.md` compares against nginx
(`:7-8`; grep for `axum`: 0 hits).

## Run it

The wrapper builds both servers in release, then drives each with wrk and rekt
across core counts (`tools/rekt/scripts/bench_h1_matrix.sh:2-16`, `:55-58`). It
needs `wrk`, `jq`, `curl` and `lsof` on PATH (`:13`, `:36`, `:53`), refuses a
port that already has a listener (`:67-75`), and writes
`tools/rekt/benches/RESULTS_h1_matrix_<platform>.md` (the script, `tools/rekt/scripts/bench_h1_matrix.sh:40`). The proxima
build line passes `--features scheduler` (`:56-57`), the feature
`bench_server` requires (`tools/rekt/Cargo.toml:101-103`); the axum build line
passes none (`tools/rekt/scripts/bench_h1_matrix.sh:58`).

```sh
cd <repo root>/tools/rekt && scripts/bench_h1_matrix.sh 10 3
```

Args are `duration_secs trials` (`tools/rekt/scripts/bench_h1_matrix.sh:18`, `:23-24`). Env: `CORES_LIST="1 2 4 8"`,
`GEN_THREADS=4`, `CONNS_PER_THREAD=32`, `PORT_BASE=8180` (`:20`). The script's
header says local numbers are harness validation and the bench box is
authoritative (`:15-16`).

Single servers by hand, from `tools/rekt` (build lines from the script, `tools/rekt/scripts/bench_h1_matrix.sh:56-58`):

| target | command | required-features |
|---|---|---|
| `bench_server` (proxima h1) | `cargo run --release --features scheduler --example bench_server -- 127.0.0.1:8080 2` | `tools/rekt/Cargo.toml:101-103` |
| `bench_server_axum` | `cargo run --release --example bench_server_axum -- 127.0.0.1:8080 2` | none; no `[[example]]` entry, axum and tokio are dev-dependencies (`tools/rekt/Cargo.toml:64,73-74`) |
| `bench_server_h2` (proxima h2c, no axum arm) | `cargo run --release --features scheduler --example bench_server_h2 -- 127.0.0.1:8090 2` | `tools/rekt/Cargo.toml:105-107` |
| `bench_server_h3` (proxima h3, no axum arm) | `cargo run --release --features scheduler --example bench_server_h3 -- 127.0.0.1:8094 2` | `tools/rekt/Cargo.toml:113-115` |

The last arg is the core count (`bench_server_axum.rs:25-28`). Commands were not
executed for this page.

## Gaps

Arms that do not exist yet.

| missing arm | closes it |
|---|---|
| axum h2 | enable axum feature `http2` in the dev-dependency `axum`, `tools/rekt/Cargo.toml:73` and add a `bench_server_axum_h2` example beside `bench_server_h2` |
| axum h3 | none within axum (no h3 in axum 0.8.9); needs a different h3 incumbent |
| routing, extractor, middleware or state workload; both servers return a fixed `ok` | an axum and a proxima handler with a path param and a layer, same response |
| websocket | a websocket echo arm on both sides |

## Where the designs differ

| axis | proxima | axum |
|---|---|---|
| handler shape | any `Pipe` or `SendPipe` over `Request<Bytes>`/`Response<Bytes>`; routing, retry and rate limit wrap the same traits (`proxima-primitives/src/pipe/primitives.rs:91,114`, `routing.rs:264`) | a function whose arguments are extractors, via the `Handler` trait (`axum-0.8.9/src/handler/mod.rs:148`) |
| route lookup | ordered scan, first match wins (`proxima-primitives/src/pipe/routing.rs:244-248`) | upstream docs, not verified here |
| listening | `ListenProtocol` objects in a registry, one per protocol; the `serve` future is built on the destination core (`proxima-listen/src/registry.rs:190-206,412`) | one `serve(listener, make_service)` over a tokio `TcpListener` (`tools/rekt/examples/bench_server_axum.rs:38-40`) |
| request body | `Request<Bytes>` buffered, plus optional `stream` for uploads (`proxima-primitives/src/pipe/request.rs:275-280`) | upstream docs, not verified here |
| runtime coupling | prime default, tokio optional (`./Cargo.toml:533-545`) | tokio required for `serve` (`axum-0.8.9/src/serve/mod.rs:96`) |
