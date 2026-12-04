// the proxima-vs-axum page's jobs 1-7, each run as the page's two code paths on the same request.
//   in_process: one request, no socket. axum: tower `oneshot` on a router clone. proxima: `SendPipe::call` on
//               the App's router handle with a `Request<Bytes>`. request construction is excluded from the
//               timing (iter_batched); the timing covers dispatch plus collecting the full response body.
//   loopback:   both servers on 127.0.0.1, one keep-alive connection each, the same raw std TcpStream client
//               writing the same fixed request bytes and reading one full response. the shared client keeps
//               the client cost identical, so the ratio is the servers' difference.
// worker threads: axum's tokio runtime has 1 worker. proxima's App is built with `with_runtime_cores(1)`, and
//   `App::serve` spawns the listener on CoreId(0) only (src/app.rs run_until_signal), so each connection is
//   served on that one core; the single worker keeps the two servers on equal thread budgets.
// serve (job 6): per iteration, bind a fresh port, connect, and read one full response on a new connection. proxima:
//   `App::build_listener(ListenerSpec::http(addr))` (examples/crud/main.rs:231), which returns once every accept lane
//   is ready. axum: `tokio::net::TcpListener::bind` plus `axum::serve` spawned on the runtime. the timed window runs
//   from the bind call to the last response byte; app, router and runtime construction are excluded. the per-phase
//   means (bind, bind to connect, bind to response) print to stderr after the group. "first accept" is the client-side
//   connect, which completes in the kernel backlog before either server task runs accept.
// shutdown (job 7): per iteration, one request is held in the handler (arrived signal, then a release gate), then the
//   shutdown signal fires and the gate opens in the same step. proxima: `Server::drain` (examples/hello/main.rs:53-58
//   waits on the same Shutdown that `run_until_signal` consumes), joined with the release so the stop is sent first.
//   axum: `with_graceful_shutdown` fed by a oneshot, then the release. the timed window runs from the signal to the
//   server future completing; after it, parity asserts the held request was answered and the listener refuses new
//   connections. a fresh app or listener is built per iteration, outside the window, and torn down before the next.
//   the request is sent keep-alive and its connection stays open and idle through the drain, so the window includes
//   closing it: both arms must close it (axum's graceful shutdown does; proxima does since 8677a026a3a, where
//   proxima-http/src/http1/serve.rs:230-254 races the idle read against `drain_signalled`, and 51423a7d474 wakes the drain
//   wait on `requests_idle`, proxima-http/src/any_listener.rs:1244-1260). after the window, each arm asserts the server
//   closed that idle connection; before 8677a026a3a the drain waited out the drain timeout (default 30 s) for it.
//   `iter_custom` runs exactly `iters` real drains with setup outside the timer. each proxima drain schedules a 5 s
//   timeout (proxima-primitives/src/sync/shutdown.rs:223, BROADCAST_DROP_DEADLINE at :162); since 4a810420916 those wakes
//   run on one shared timer thread (proxima-core/src/time/drivers/std_thread.rs:92-100, :148-155), not a thread each.
// before timing, each pair must return the same status and body bytes or the bench exits non-zero.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::future::Future;
use std::hint::black_box;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use axum::Json;
use axum::Router;
use axum::body::{Body, Bytes, to_bytes};
use axum::extract::{Path, Query, Request as AxumRequest, State};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response as AxumResponse};
use axum::routing::{get, post};
use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use futures::channel::oneshot;
use futures::executor::block_on;
use futures::future::join;
use proxima::mount::MethodFilter;
use proxima::server::Server;
use proxima::{App, Auth, ListenerSpec, PipeHandle, ProximaError, Request, Response, RunConfig, SendPipe, into_handle};
use serde::{Deserialize, Serialize};
use tower::ServiceExt;

const HELLO: &str = "Hello, World!";
const TOKEN: &str = "let-me-in";
const NO_HEADERS: &[(&str, &str)] = &[];

type Reply = (u16, Bytes);

#[derive(Clone, Copy)]
struct Spec {
    method: &'static str,
    target: &'static str,
    headers: &'static [(&'static str, &'static str)],
    body: &'static [u8],
}

#[derive(Clone, Copy)]
enum Job {
    Hello,
    Params,
    Json,
    State,
    Middleware,
}

const JOBS: [Job; 5] = [Job::Hello, Job::Params, Job::Json, Job::State, Job::Middleware];

fn get_spec(target: &'static str, headers: &'static [(&'static str, &'static str)]) -> Spec {
    Spec {
        method: "GET",
        target,
        headers,
        body: b"",
    }
}

impl Job {
    fn name(self) -> &'static str {
        match self {
            Job::Hello => "hello",
            Job::Params => "params",
            Job::Json => "json",
            Job::State => "state",
            Job::Middleware => "middleware",
        }
    }

    fn spec(self) -> Spec {
        match self {
            Job::Hello => get_spec("/", NO_HEADERS),
            Job::Params => get_spec("/items/7?name=widget", NO_HEADERS),
            Job::State => get_spec("/items/1", NO_HEADERS),
            Job::Middleware => get_spec("/", &[("authorization", "Bearer let-me-in")]),
            Job::Json => Spec {
                method: "POST",
                target: "/users",
                headers: &[("content-type", "application/json")],
                body: br#"{"username":"ada"}"#,
            },
        }
    }

    fn probes(self) -> Vec<Spec> {
        let mut probes = vec![self.spec()];
        if let Job::Middleware = self {
            probes.push(Spec {
                method: "GET",
                target: "/",
                headers: NO_HEADERS,
                body: b"",
            });
        }
        probes
    }
}

fn fail(message: &str) -> ! {
    eprintln!("bench_axum_jobs: {message}");
    std::process::exit(1)
}

fn or_fail<T, E: std::fmt::Display>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => fail(&error.to_string()),
    }
}

fn raw_bytes(spec: &Spec) -> Vec<u8> {
    let mut raw = format!("{} {} HTTP/1.1\r\nhost: 127.0.0.1\r\n", spec.method, spec.target);
    for (name, value) in spec.headers {
        raw.push_str(&format!("{name}: {value}\r\n"));
    }
    if !spec.body.is_empty() {
        raw.push_str(&format!("content-length: {}\r\n", spec.body.len()));
    }
    raw.push_str("\r\n");
    let mut bytes = raw.into_bytes();
    bytes.extend_from_slice(spec.body);
    bytes
}

fn proxima_request(spec: &Spec) -> Result<Request<Bytes>, String> {
    let (path, query) = spec
        .target
        .split_once('?')
        .unwrap_or((spec.target, ""));
    let mut builder = Request::builder().method(spec.method).path(path);
    for pair in query.split('&').filter(|pair| !pair.is_empty()) {
        let (name, value) = pair.split_once('=').unwrap_or((pair, ""));
        builder = builder.query_param(name, value);
    }
    for (name, value) in spec.headers {
        builder = builder.header(*name, *value);
    }
    builder
        .body(Bytes::from_static(spec.body))
        .build()
        .map_err(|error| format!("{error:?}"))
}

fn axum_request(spec: &Spec) -> Result<AxumRequest, String> {
    let mut builder = axum::http::Request::builder()
        .method(spec.method)
        .uri(spec.target);
    for (name, value) in spec.headers {
        builder = builder.header(*name, *value);
    }
    builder
        .body(Body::from(Bytes::from_static(spec.body)))
        .map_err(|error| error.to_string())
}

fn proxima_call(handle: &PipeHandle, request: Request<Bytes>) -> Result<Reply, String> {
    block_on(async {
        let response = SendPipe::call(handle, request)
            .await
            .map_err(|error| error.to_string())?;
        let status = response.status;
        let body = response
            .collect_body()
            .await
            .map_err(|error| error.to_string())?;
        Ok((status, body))
    })
}

fn axum_call(router: &Router, request: AxumRequest) -> Result<Reply, String> {
    block_on(async {
        let response = router
            .clone()
            .oneshot(request)
            .await
            .unwrap_or_else(|never| match never {});
        let status = response.status().as_u16();
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .map_err(|error| error.to_string())?;
        Ok((status, body))
    })
}

fn hello_reply() -> Result<Response<Bytes>, ProximaError> {
    Ok(Response::ok(HELLO))
}

async fn hello(_request: Request<Bytes>) -> Result<Response<Bytes>, ProximaError> {
    hello_reply()
}

struct Hello;

impl SendPipe for Hello {
    type In = Request<Bytes>;
    type Out = Response<Bytes>;
    type Err = ProximaError;

    async fn call(&self, _request: Request<Bytes>) -> Result<Response<Bytes>, ProximaError> {
        hello_reply()
    }
}

fn item_id(request: &Request<Bytes>) -> Option<u64> {
    request
        .context
        .path_params
        .get("id")
        .and_then(|raw| raw.parse().ok())
}

async fn read_params(request: Request<Bytes>) -> Result<Response<Bytes>, ProximaError> {
    let Some(item) = item_id(&request) else {
        return Ok(Response::not_found());
    };
    let name = request.query.get_str("name").unwrap_or("");
    Ok(Response::ok(format!("{item}:{name}")))
}

#[derive(Deserialize)]
struct CreateUser {
    username: String,
}

#[derive(Serialize)]
struct User {
    id: u64,
    username: String,
}

fn json_response<T: Serialize>(status: u16, value: &T) -> Result<Response<Bytes>, ProximaError> {
    let bytes = serde_json::to_vec(value).map_err(|err| ProximaError::Encode(format!("pipeline control plane json: {err}")))?;
    Ok(Response::new(status)
        .with_header("content-type", "application/json")
        .with_body(Bytes::from(bytes)))
}

async fn create_user(request: Request<Bytes>) -> Result<Response<Bytes>, ProximaError> {
    let (_meta, body_bytes) = request.body_bytes().await?;
    let payload: CreateUser = serde_json::from_slice(&body_bytes).map_err(|err| ProximaError::Config(format!("submit body (json): {err}")))?;
    json_response(201, &User { id: 1337, username: payload.username })
}

#[derive(Clone)]
struct Store {
    items: Arc<Mutex<BTreeMap<u64, Bytes>>>,
}

impl Store {
    fn seeded() -> Self {
        let items = BTreeMap::from([(1, Bytes::from_static(b"banana bread"))]);
        Self { items: Arc::new(Mutex::new(items)) }
    }

    fn lock_items(&self) -> MutexGuard<'_, BTreeMap<u64, Bytes>> {
        self.items
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

struct ReadItem {
    store: Store,
}

impl SendPipe for ReadItem {
    type In = Request<Bytes>;
    type Out = Response<Bytes>;
    type Err = ProximaError;

    fn call(&self, request: Request<Bytes>) -> impl Future<Output = Result<Response<Bytes>, ProximaError>> + Send {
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

fn proxima_auth() -> Auth {
    Auth {
        inner: into_handle(Hello),
        header: "authorization".to_string(),
        allow: BTreeSet::from([TOKEN.to_string()]),
        realm: Arc::from(b"gateway".as_slice()),
        on_unauthorized_status: 401,
        strip_prefix: Some("Bearer ".to_string()),
    }
}

fn proxima_app(job: Job) -> Result<App, ProximaError> {
    let app = App::builder()
        .with_defaults()?
        .with_runtime_cores(1)
        .build()?;
    let get_only = || MethodFilter::only(["GET".to_string()]);
    match job {
        Job::Hello => app.mount("/", hello)?,
        Job::Params => app.mount_with_methods("/items/{id}", read_params, get_only())?,
        Job::Json => app.mount_with_methods("/users", create_user, MethodFilter::only(["POST".to_string()]))?,
        Job::State => {
            let read_item: PipeHandle = into_handle(ReadItem { store: Store::seeded() });
            app.mount_with_methods("/items/{id}", read_item, get_only())?
        }
        Job::Middleware => app.mount("/", into_handle(proxima_auth()))?,
    }
    Ok(app)
}

async fn axum_hello() -> &'static str {
    HELLO
}

async fn axum_params(Path(item): Path<u64>, Query(params): Query<HashMap<String, String>>) -> String {
    format!(
        "{item}:{}",
        params
            .get("name")
            .map(String::as_str)
            .unwrap_or("")
    )
}

async fn axum_create_user(Json(payload): Json<CreateUser>) -> (StatusCode, Json<User>) {
    (StatusCode::CREATED, Json(User { id: 1337, username: payload.username }))
}

type Shared = Arc<Mutex<BTreeMap<u64, Bytes>>>;

async fn axum_read_item(State(items): State<Shared>, Path(item): Path<u64>) -> Result<Bytes, StatusCode> {
    let items = items
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    items
        .get(&item)
        .cloned()
        .ok_or(StatusCode::NOT_FOUND)
}

async fn axum_auth(State(allow): State<Arc<BTreeSet<String>>>, request: AxumRequest, next: Next) -> AxumResponse {
    let token = request
        .headers()
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        .and_then(|raw| raw.strip_prefix("Bearer "));
    match token {
        Some(token) if allow.contains(token) => next.run(request).await,
        _ => (StatusCode::UNAUTHORIZED, "unauthorized").into_response(),
    }
}

fn axum_router(job: Job) -> Router {
    match job {
        Job::Hello => Router::new().route("/", get(axum_hello)),
        Job::Params => Router::new().route("/items/{id}", get(axum_params)),
        Job::Json => Router::new().route("/users", post(axum_create_user)),
        Job::State => {
            let items = Store::seeded().items;
            Router::new()
                .route("/items/{id}", get(axum_read_item))
                .with_state(items)
        }
        Job::Middleware => {
            let allow = Arc::new(BTreeSet::from([TOKEN.to_string()]));
            Router::new()
                .route("/", get(axum_hello))
                .route_layer(middleware::from_fn_with_state(allow, axum_auth))
        }
    }
}

fn assert_same_reply(job: Job, spec: &Spec, proxima: &Reply, axum: &Reply) {
    if proxima != axum {
        let target = spec.target;
        fail(&format!("{} {target}: proxima {proxima:?} != axum {axum:?}", job.name()));
    }
}

fn free_addr() -> SocketAddr {
    let listener = or_fail(TcpListener::bind("127.0.0.1:0"));
    let addr = or_fail(listener.local_addr());
    drop(listener);
    addr
}

struct AxumServer {
    addr: SocketAddr,
    _runtime: tokio::runtime::Runtime,
}

fn serve_axum(router: Router) -> AxumServer {
    let runtime = or_fail(
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build(),
    );
    let listener = or_fail(TcpListener::bind("127.0.0.1:0"));
    or_fail(listener.set_nonblocking(true));
    let addr = or_fail(listener.local_addr());
    runtime.spawn(async move {
        if let Ok(listener) = tokio::net::TcpListener::from_std(listener) {
            let _ = axum::serve(listener, router).await;
        }
    });
    AxumServer { addr, _runtime: runtime }
}

fn serve_proxima(app: &App) -> (SocketAddr, Server) {
    let addr = free_addr();
    let server = or_fail(block_on(app.serve(RunConfig::http(addr))));
    (addr, server)
}

fn connect(addr: SocketAddr) -> TcpStream {
    let stream = or_fail(TcpStream::connect(addr));
    or_fail(stream.set_nodelay(true));
    or_fail(stream.set_read_timeout(Some(Duration::from_secs(5))));
    stream
}

fn content_length(head: &str) -> Result<usize, String> {
    head.lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
        .ok_or_else(|| format!("no content-length in response head: {head:?}"))
        .and_then(|(_, value)| {
            value
                .trim()
                .parse()
                .map_err(|_| format!("bad content-length: {value:?}"))
        })
}

fn fill(stream: &mut TcpStream, buf: &mut Vec<u8>, want: usize) -> Result<(), String> {
    let mut chunk = [0u8; 4096];
    while buf.len() < want {
        let read = stream
            .read(&mut chunk)
            .map_err(|error| error.to_string())?;
        if read == 0 {
            return Err("connection closed mid-response".to_string());
        }
        buf.extend_from_slice(&chunk[..read]);
    }
    Ok(())
}

fn exchange(stream: &mut TcpStream, request: &[u8], buf: &mut Vec<u8>) -> Result<(u16, usize), String> {
    stream
        .write_all(request)
        .map_err(|error| error.to_string())?;
    read_reply(stream, buf)
}

fn read_reply(stream: &mut TcpStream, buf: &mut Vec<u8>) -> Result<(u16, usize), String> {
    buf.clear();
    let mut head_end = None;
    while head_end.is_none() {
        let want = buf.len() + 1;
        fill(stream, buf, want)?;
        head_end = buf
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .map(|at| at + 4);
    }
    let body_start = head_end.unwrap_or(0);
    let head = std::str::from_utf8(&buf[..body_start]).map_err(|error| error.to_string())?;
    let length = content_length(head)?;
    let status = head
        .get(9..12)
        .and_then(|code| code.parse().ok())
        .ok_or("bad status line")?;
    fill(stream, buf, body_start + length)?;
    Ok((status, body_start))
}

fn wire_reply(stream: &mut TcpStream, request: &[u8]) -> Reply {
    let mut buf = Vec::new();
    let (status, body_start) = or_fail(exchange(stream, request, &mut buf));
    (status, Bytes::copy_from_slice(&buf[body_start..]))
}

fn bench_in_process(c: &mut Criterion, job: Job, app: &App, router: &Router) {
    let handle = app.router_handle();
    for spec in job.probes() {
        let proxima = or_fail(proxima_request(&spec).and_then(|request| proxima_call(&handle, request)));
        let axum = or_fail(axum_request(&spec).and_then(|request| axum_call(router, request)));
        assert_same_reply(job, &spec, &proxima, &axum);
    }
    let spec = job.spec();
    let mut group = c.benchmark_group(format!("axum_jobs/{}/in_process", job.name()));
    group.bench_function("proxima", |b| {
        b.iter_batched(|| or_fail(proxima_request(&spec)), |request| black_box(or_fail(proxima_call(&handle, request))), BatchSize::SmallInput)
    });
    group.bench_function("axum", |b| {
        b.iter_batched(|| or_fail(axum_request(&spec)), |request| black_box(or_fail(axum_call(router, request))), BatchSize::SmallInput)
    });
    group.finish();
}

fn bench_loopback(c: &mut Criterion, job: Job, proxima_addr: SocketAddr, axum_addr: SocketAddr) {
    let mut proxima_stream = connect(proxima_addr);
    let mut axum_stream = connect(axum_addr);
    for spec in job.probes() {
        let raw = raw_bytes(&spec);
        let proxima = wire_reply(&mut proxima_stream, &raw);
        let axum = wire_reply(&mut axum_stream, &raw);
        assert_same_reply(job, &spec, &proxima, &axum);
    }
    let raw = raw_bytes(&job.spec());
    let mut buf = Vec::new();
    let mut group = c.benchmark_group(format!("axum_jobs/{}/loopback", job.name()));
    group.bench_function("proxima", |b| b.iter(|| black_box(or_fail(exchange(&mut proxima_stream, &raw, &mut buf)))));
    group.bench_function("axum", |b| b.iter(|| black_box(or_fail(exchange(&mut axum_stream, &raw, &mut buf)))));
    group.finish();
}

fn bench_job(c: &mut Criterion, job: Job) {
    let app = or_fail(proxima_app(job));
    let router = axum_router(job);
    bench_in_process(c, job, &app, &router);
    let (proxima_addr, _server) = serve_proxima(&app);
    let axum_server = serve_axum(router);
    bench_loopback(c, job, proxima_addr, axum_server.addr);
}

#[derive(Default, Clone, Copy)]
struct Phases {
    bound: Duration,
    accepted: Duration,
    replied: Duration,
}

impl Phases {
    fn add(&mut self, other: Phases) {
        self.bound += other.bound;
        self.accepted += other.accepted;
        self.replied += other.replied;
    }
}

fn axum_runtime() -> tokio::runtime::Runtime {
    or_fail(
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build(),
    )
}

fn serve_proxima_once(app: &App, raw: &[u8]) -> (Phases, Reply) {
    let addr = free_addr();
    let started = Instant::now();
    let listener = or_fail(app.build_listener(ListenerSpec::http(addr)));
    let bound = started.elapsed();
    let mut stream = connect(addr);
    let accepted = started.elapsed();
    let reply = wire_reply(&mut stream, raw);
    let replied = started.elapsed();
    drop(stream);
    listener.shutdown();
    (Phases { bound, accepted, replied }, reply)
}

fn serve_axum_once(runtime: &tokio::runtime::Runtime, router: &Router, raw: &[u8]) -> (Phases, Reply) {
    let started = Instant::now();
    let listener = or_fail(runtime.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")));
    let addr = or_fail(listener.local_addr());
    let serving = router.clone();
    let task = runtime.spawn(async move {
        let _ = axum::serve(listener, serving).await;
    });
    let bound = started.elapsed();
    let mut stream = connect(addr);
    let accepted = started.elapsed();
    let reply = wire_reply(&mut stream, raw);
    let replied = started.elapsed();
    drop(stream);
    task.abort();
    (Phases { bound, accepted, replied }, reply)
}

fn time_serves(iters: u64, phases: &mut Phases, mut once: impl FnMut() -> Phases) -> Duration {
    let mut total = Duration::ZERO;
    for _ in 0..iters {
        let sample = once();
        total += sample.replied;
        phases.add(sample);
    }
    total
}

fn report_phases(arm: &str, phases: Phases, iters: u64) {
    let count = u32::try_from(iters.max(1)).unwrap_or(u32::MAX);
    eprintln!(
        "axum_jobs/serve/{arm} phases, mean over {iters}: bind {:?}, bind to connect {:?}, bind to full response {:?}",
        phases.bound / count,
        phases.accepted / count,
        phases.replied / count
    );
}

fn bench_serve(c: &mut Criterion) {
    let job = Job::Hello;
    let raw = raw_bytes(&job.spec());
    let app = or_fail(proxima_app(job));
    let router = axum_router(job);
    let runtime = axum_runtime();
    let (_, proxima) = serve_proxima_once(&app, &raw);
    let (_, axum) = serve_axum_once(&runtime, &router, &raw);
    assert_same_reply(job, &job.spec(), &proxima, &axum);
    let mut group = c.benchmark_group("axum_jobs/serve");
    let mut proxima_phases = Phases::default();
    let mut proxima_iters = 0;
    group.bench_function("proxima", |b| {
        b.iter_custom(|iters| {
            proxima_iters += iters;
            time_serves(iters, &mut proxima_phases, || serve_proxima_once(&app, &raw).0)
        })
    });
    let mut axum_phases = Phases::default();
    let mut axum_iters = 0;
    group.bench_function("axum", |b| {
        b.iter_custom(|iters| {
            axum_iters += iters;
            time_serves(iters, &mut axum_phases, || serve_axum_once(&runtime, &router, &raw).0)
        })
    });
    group.finish();
    report_phases("proxima", proxima_phases, proxima_iters);
    report_phases("axum", axum_phases, axum_iters);
}

struct Held {
    arrived: mpsc::Sender<()>,
    release: Mutex<Option<oneshot::Receiver<()>>>,
}

impl Held {
    async fn hold(&self) {
        let _ = self.arrived.send(());
        let release = self
            .release
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(release) = release {
            let _ = release.await;
        }
    }
}

struct HeldPipe {
    held: Arc<Held>,
}

impl SendPipe for HeldPipe {
    type In = Request<Bytes>;
    type Out = Response<Bytes>;
    type Err = ProximaError;

    fn call(&self, _request: Request<Bytes>) -> impl Future<Output = Result<Response<Bytes>, ProximaError>> + Send {
        let held = self.held.clone();
        async move {
            held.hold().await;
            hello_reply()
        }
    }
}

struct InFlight {
    held: Arc<Held>,
    arrived: mpsc::Receiver<()>,
    release: oneshot::Sender<()>,
}

fn in_flight_gate() -> InFlight {
    let (arrived_tx, arrived) = mpsc::channel();
    let (release, release_rx) = oneshot::channel();
    let held = Arc::new(Held {
        arrived: arrived_tx,
        release: Mutex::new(Some(release_rx)),
    });
    InFlight { held, arrived, release }
}

fn send_and_await_arrival(addr: SocketAddr, raw: &[u8], arrived: &mpsc::Receiver<()>) -> TcpStream {
    let mut stream = connect(addr);
    or_fail(
        stream
            .write_all(raw)
            .map_err(|error| error.to_string()),
    );
    or_fail(
        arrived
            .recv_timeout(Duration::from_secs(5))
            .map_err(|_| "the request never reached the handler".to_string()),
    );
    stream
}

fn assert_refused(addr: SocketAddr, side: &str) {
    if TcpStream::connect(addr).is_ok() {
        fail(&format!("{side}: the listener still accepts after the drain finished"));
    }
}

fn assert_idle_connection_closed(stream: &mut TcpStream, side: &str) {
    or_fail(stream.set_read_timeout(Some(Duration::from_millis(200))));
    let mut rest = [0u8; 1];
    if !matches!(stream.read(&mut rest), Ok(0)) {
        fail(&format!("{side}: the idle keep-alive connection was not closed by the drain"));
    }
}

fn shutdown_proxima_once(raw: &[u8]) -> (Duration, Reply) {
    let gate = in_flight_gate();
    let app = or_fail(
        App::builder()
            .with_defaults()
            .and_then(|builder| builder.with_runtime_cores(1).build()),
    );
    or_fail(app.mount("/", into_handle(HeldPipe { held: gate.held.clone() })));
    let addr = free_addr();
    let config = RunConfig::http(addr);
    let server = or_fail(block_on(app.serve(config)));
    let mut stream = send_and_await_arrival(addr, raw, &gate.arrived);
    let release = gate.release;
    let started = Instant::now();
    block_on(join(server.drain(), async move {
        let _ = release.send(());
    }));
    let drained = started.elapsed();
    let mut buf = Vec::new();
    let (status, body_start) = or_fail(read_reply(&mut stream, &mut buf));
    assert_refused(addr, "proxima");
    assert_idle_connection_closed(&mut stream, "proxima");
    (drained, (status, Bytes::copy_from_slice(&buf[body_start..])))
}

fn shutdown_axum_once(runtime: &tokio::runtime::Runtime, raw: &[u8]) -> (Duration, Reply) {
    let gate = in_flight_gate();
    let held = gate.held.clone();
    let router = Router::new().route(
        "/",
        get(move || {
            let held = held.clone();
            async move {
                held.hold().await;
                HELLO
            }
        }),
    );
    let listener = or_fail(runtime.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")));
    let addr = or_fail(listener.local_addr());
    let (stop, stopped) = oneshot::channel::<()>();
    let task = runtime.spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = stopped.await;
            })
            .await;
    });
    let mut stream = send_and_await_arrival(addr, raw, &gate.arrived);
    let started = Instant::now();
    let _ = stop.send(());
    let _ = gate.release.send(());
    or_fail(runtime.block_on(task));
    let drained = started.elapsed();
    let mut buf = Vec::new();
    let (status, body_start) = or_fail(read_reply(&mut stream, &mut buf));
    assert_refused(addr, "axum");
    assert_idle_connection_closed(&mut stream, "axum");
    (drained, (status, Bytes::copy_from_slice(&buf[body_start..])))
}

fn timed_drains(iters: u64, mut once: impl FnMut() -> Duration) -> Duration {
    (0..iters).map(|_| once()).sum()
}

fn bench_shutdown(c: &mut Criterion) {
    let job = Job::Hello;
    let raw = raw_bytes(&job.spec());
    let runtime = axum_runtime();
    let (_, proxima) = shutdown_proxima_once(&raw);
    let (_, axum) = shutdown_axum_once(&runtime, &raw);
    assert_same_reply(job, &job.spec(), &proxima, &axum);
    let mut group = c.benchmark_group("axum_jobs/shutdown");
    group.bench_function("proxima", |b| b.iter_custom(|iters| timed_drains(iters, || shutdown_proxima_once(&raw).0)));
    group.bench_function("axum", |b| b.iter_custom(|iters| timed_drains(iters, || shutdown_axum_once(&runtime, &raw).0)));
    group.finish();
}

fn bench_jobs(c: &mut Criterion) {
    for job in JOBS {
        bench_job(c, job);
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default().warm_up_time(Duration::from_secs(1)).measurement_time(Duration::from_secs(3));
    targets = bench_jobs, bench_serve, bench_shutdown
}
criterion_main!(benches);
