#![allow(clippy::unwrap_used, clippy::expect_used)]

//! The proxima-vs-reqwest page's client jobs that had no microbench:
//! POST with a JSON body, TLS roots, and timeouts. Each job sends the same
//! request to the same loopback server through `proxima::Client` (or, for
//! timeouts, the h1 client the page cites) and `reqwest::Client` (0.13.5,
//! `json` + `rustls`, `no_proxy()`), and asserts parity before timing.
//!
//! Scope differences that cannot be removed (read the ratios with them):
//!   - reqwest parses a URL string per call and runs a `FollowRedirect` layer
//!     (see `proxima-http/benches/bench_h1_client_compare.rs` header);
//!   - `proxima::Client::send` called from a tokio task is off a prime worker,
//!     so it hops onto the client's shared prime runtime and back over a
//!     oneshot (`src/client/handle.rs` `dispatch` -> `call_on_worker`). That
//!     hop is part of what a tokio caller of proxima's `Client` pays and is
//!     inside every proxima arm of the `Client` jobs.
//!
//! Ids: `reqwest_jobs_post_json/<size>/<proxima|reqwest>`,
//! `reqwest_jobs_tls_roots/<scenario>/<proxima|reqwest>`,
//! `reqwest_jobs_timeout/<limit>/<arm>`. Every arm carries a `design-favors`
//! label in its description below.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use proxima::ClientProtocolExt;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use serde_json::{Value, json};
use proxima_net::tokio::tokio_stream_upstream::TokioTcpUpstream;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

fn build_runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("tokio runtime")
}

async fn bind_loopback() -> (TcpListener, SocketAddr) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    (listener, addr)
}

/// Read one request: the head up to the blank line, then `content-length`
/// body bytes. Returns the head text and the body, or `None` on EOF.
async fn read_request<S: AsyncReadExt + Unpin>(socket: &mut S) -> Option<(String, Vec<u8>)> {
    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    let mut chunk = [0_u8; 8192];
    let head_end = loop {
        if let Some(at) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
            break at + 4;
        }
        let read = socket.read(&mut chunk).await.ok()?;
        if read == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..read]);
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let length = head
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().ok())?
        })
        .unwrap_or(0);
    while buf.len() < head_end + length {
        let read = socket.read(&mut chunk).await.ok()?;
        if read == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..read]);
    }
    Some((head, buf[head_end..head_end + length].to_vec()))
}

fn header_value(head: &str, wanted: &str) -> String {
    head.lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case(wanted).then(|| value.trim().to_string())
        })
        .unwrap_or_default()
}

/// Echo server: replies 200 with the request body as the response body and
/// the request's content-type in `x-seen-content-type`. Keep-alive.
fn spawn_echo_server(runtime: &tokio::runtime::Runtime) -> SocketAddr {
    let (listener, addr) = runtime.block_on(bind_loopback());
    runtime.spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let _ = socket.set_nodelay(true);
            tokio::spawn(async move {
                while let Some((head, body)) = read_request(&mut socket).await {
                    let seen = header_value(&head, "content-type");
                    let reply = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nx-seen-content-type: {seen}\r\ncontent-length: {}\r\n\r\n",
                        body.len()
                    );
                    if socket.write_all(reply.as_bytes()).await.is_err()
                        || socket.write_all(&body).await.is_err()
                    {
                        break;
                    }
                }
            });
        }
    });
    addr
}

/// The page's chat-completion body for the small size; larger sizes pad the
/// user message so the JSON is about `target` bytes.
fn json_body(target: usize) -> Value {
    let mut content = String::from("summarize notes.txt");
    while content.len() + 80 < target {
        content.push_str(" and keep the action items");
    }
    json!({ "model": "gpt-4o", "messages": [{ "role": "user", "content": content }] })
}

async fn proxima_post(client: &proxima::Client, body: &Value) -> (u16, Option<String>, Bytes) {
    let response = client
        .post("/v1/chat/completions")
        .json(body)
        .expect("json body")
        .send()
        .await
        .expect("proxima send");
    let status = response.status();
    let seen = response
        .headers()
        .get_str("x-seen-content-type")
        .map(str::to_owned);
    (status, seen, response.bytes().await.expect("proxima body"))
}

async fn reqwest_post(
    client: &reqwest::Client,
    url: &str,
    body: &Value,
) -> (u16, Option<String>, Bytes) {
    let response = client.post(url).json(body).send().await.expect("reqwest send");
    let status = response.status().as_u16();
    let seen = response
        .headers()
        .get("x-seen-content-type")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    (status, seen, response.bytes().await.expect("reqwest body"))
}

fn assert_post_parity(label: &str, body: &Value, outcome: (u16, Option<String>, Bytes)) {
    let sent = serde_json::to_vec(body).expect("encode");
    assert_eq!(outcome.0, 200, "{label}: status");
    assert_eq!(outcome.1.as_deref(), Some("application/json"), "{label}: content-type seen");
    assert_eq!(outcome.2.as_ref(), sent.as_slice(), "{label}: echoed body bytes");
}

/// One POST with a JSON body, response body read. design-favors: incumbent for
/// `reqwest` (`.json(..)` on a pooled `Client` is its documented path,
/// `reqwest-0.13.5/src/lib.rs:118-126`); ours for `proxima`
/// (`src/client/mod.rs:13-17`, `RequestBuilder::json`).
fn post_json(criterion: &mut Criterion) {
    let runtime = build_runtime();
    let addr = spawn_echo_server(&runtime);
    let base = format!("http://{addr}");
    let url = format!("{base}/v1/chat/completions");
    let proxima_client = proxima::Client::builder()
        .http(base.clone())
        .build()
        .expect("proxima client");
    let reqwest_client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("reqwest client");

    let mut group = criterion.benchmark_group("reqwest_jobs_post_json");
    group.measurement_time(Duration::from_secs(5));
    for target in [0_usize, 1024, 8 * 1024, 64 * 1024] {
        let body = json_body(target);
        let size = serde_json::to_vec(&body).expect("encode").len();
        runtime.block_on(async {
            assert_post_parity("proxima", &body, proxima_post(&proxima_client, &body).await);
            assert_post_parity("reqwest", &body, reqwest_post(&reqwest_client, &url, &body).await);
        });
        group.throughput(Throughput::Bytes(size as u64));
        group.bench_function(BenchmarkId::new(format!("{size}b"), "proxima"), |bencher| {
            bencher.to_async(&runtime).iter(|| proxima_post(&proxima_client, &body));
        });
        group.bench_function(BenchmarkId::new(format!("{size}b"), "reqwest"), |bencher| {
            bencher
                .to_async(&runtime)
                .iter(|| reqwest_post(&reqwest_client, &url, &body));
        });
    }
    group.finish();
}

struct TlsFixture {
    addr: SocketAddr,
    accepted: Arc<AtomicUsize>,
    ca_pem: Vec<u8>,
    ca_path: std::path::PathBuf,
    _directory: tempfile::TempDir,
}

/// A real CA plus a "localhost" leaf signed by it, the shape
/// `proxima-tls/src/connector.rs` `generate_ca_and_leaf` uses for its own
/// trust tests. Returns (ca pem, leaf pem, leaf key pem).
fn generate_ca_and_leaf() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    use rcgen::{
        BasicConstraints, CertificateParams, DistinguishedName, DnType, ExtendedKeyUsagePurpose,
        IsCa, Issuer, KeyPair, KeyUsagePurpose,
    };
    let name = |common: &str| {
        let mut distinguished = DistinguishedName::new();
        distinguished.push(DnType::CommonName, common);
        distinguished
    };
    let mut ca_params = CertificateParams::new(Vec::<String>::new()).expect("CA parameters");
    ca_params.distinguished_name = name("reqwest-jobs bench root CA");
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    ca_params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
    let ca_key = KeyPair::generate().expect("CA key");
    let ca_certificate = ca_params.self_signed(&ca_key).expect("self-sign CA");
    let issuer = Issuer::new(ca_params, ca_key);
    let mut leaf_params =
        CertificateParams::new(vec!["localhost".to_string()]).expect("leaf parameters");
    leaf_params.distinguished_name = name("localhost");
    leaf_params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
    leaf_params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
    let leaf_key = KeyPair::generate().expect("leaf key");
    let leaf = leaf_params.signed_by(&leaf_key, &issuer).expect("sign leaf");
    (
        ca_certificate.pem().into_bytes(),
        leaf.pem().into_bytes(),
        leaf_key.serialize_pem().into_bytes(),
    )
}

const TLS_REPLY_BODY: &[u8] = b"hello over tls";

/// https server, one request per connection (`connection: close`), counting
/// accepted TCP connections so each arm can prove it handshook every time.
fn spawn_tls_server(runtime: &tokio::runtime::Runtime) -> TlsFixture {
    let (ca_pem, leaf_pem, key_pem) = generate_ca_and_leaf();
    let acceptor =
        proxima::tls::build_acceptor(&proxima::tls::TlsConfig::pem(leaf_pem, key_pem)).expect("acceptor");
    let (listener, addr) = runtime.block_on(bind_loopback());
    let accepted = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&accepted);
    runtime.spawn(async move {
        while let Ok((socket, _)) = listener.accept().await {
            counter.fetch_add(1, Ordering::SeqCst);
            let _ = socket.set_nodelay(true);
            let acceptor = acceptor.clone();
            tokio::spawn(async move {
                let Ok(mut stream) = acceptor.accept(socket).await else {
                    return;
                };
                if read_request(&mut stream).await.is_some() {
                    let reply = format!(
                        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        TLS_REPLY_BODY.len()
                    );
                    let _ = stream.write_all(reply.as_bytes()).await;
                    let _ = stream.write_all(TLS_REPLY_BODY).await;
                }
                let _ = stream.shutdown().await;
            });
        }
    });
    let directory = tempfile::tempdir().expect("tempdir");
    let ca_path = directory.path().join("bench-root-ca.pem");
    std::fs::write(&ca_path, &ca_pem).expect("write CA pem");
    TlsFixture { addr, accepted, ca_pem, ca_path, _directory: directory }
}

fn proxima_tls_client(fixture: &TlsFixture) -> proxima::Client {
    let config = proxima::tls::TlsClientConfig::layered()
        .with_root_source(proxima::tls::RootSource::CustomOnly)
        .with_ca_bundle_paths(vec![fixture.ca_path.clone()])
        .build_for_client()
        .expect("TLS client config");
    proxima::Client::builder()
        .https(format!("https://localhost:{}", fixture.addr.port()))
        .tls_client(config)
        .expect("attach TLS client config")
        .build()
        .expect("proxima client")
}

fn reqwest_tls_client(fixture: &TlsFixture) -> reqwest::Client {
    let root = reqwest::Certificate::from_pem(&fixture.ca_pem).expect("CA certificate");
    reqwest::Client::builder()
        .tls_certs_only([root])
        .no_proxy()
        .build()
        .expect("reqwest tls client")
}

async fn proxima_tls_get(client: &proxima::Client) -> (u16, Bytes) {
    let response = client.get("/").send().await.expect("proxima https get");
    (response.status(), response.bytes().await.expect("body"))
}

async fn reqwest_tls_get(client: &reqwest::Client, url: &str) -> (u16, Bytes) {
    let response = client.get(url).send().await.expect("reqwest https get");
    (response.status().as_u16(), response.bytes().await.expect("body"))
}

fn assert_tls_parity(label: &str, outcome: (u16, Bytes)) {
    assert_eq!(outcome.0, 200, "{label}: status");
    assert_eq!(outcome.1.as_ref(), TLS_REPLY_BODY, "{label}: body bytes");
}

/// One https GET against a server whose certificate chains to a generated CA
/// trusted only through the client's custom-root setting. Two scenarios, both
/// handshake included (the server closes after each reply):
///   - `fresh_client_first_get`: build the client (loads the root) and send the
///     first request, as the page's "first https request";
///   - `redial_get`: client already built, every request redials and handshakes.
///
/// design-favors: neutral. Neither side's home turf is a cold handshake; it is
/// the job the page names. The reqwest arm uses `tls_certs_only`
/// (`reqwest-0.13.5/src/async_impl/client.rs:1902`); proxima uses
/// `RootSource::CustomOnly` (`proxima-tls/src/imp.rs:32-39`).
fn tls_roots(criterion: &mut Criterion) {
    let runtime = build_runtime();
    let fixture = spawn_tls_server(&runtime);
    let url = format!("https://localhost:{}/", fixture.addr.port());

    let before = fixture.accepted.load(Ordering::SeqCst);
    runtime.block_on(async {
        assert_tls_parity("proxima", proxima_tls_get(&proxima_tls_client(&fixture)).await);
        assert_tls_parity(
            "reqwest",
            reqwest_tls_get(&reqwest_tls_client(&fixture), &url).await,
        );
        let proxima_redial = proxima_tls_client(&fixture);
        let reqwest_redial = reqwest_tls_client(&fixture);
        for _ in 0..2 {
            assert_tls_parity("proxima redial", proxima_tls_get(&proxima_redial).await);
            assert_tls_parity("reqwest redial", reqwest_tls_get(&reqwest_redial, &url).await);
        }
    });
    assert_eq!(
        fixture.accepted.load(Ordering::SeqCst) - before,
        2 + 2 * 2,
        "every request must have performed its own TCP+TLS connection"
    );

    let mut group = criterion.benchmark_group("reqwest_jobs_tls_roots");
    group.measurement_time(Duration::from_secs(5));
    group.throughput(Throughput::Elements(1));
    group.bench_function(BenchmarkId::new("fresh_client_first_get", "proxima"), |bencher| {
        bencher.to_async(&runtime).iter(|| async {
            proxima_tls_get(&proxima_tls_client(&fixture)).await
        });
    });
    group.bench_function(BenchmarkId::new("fresh_client_first_get", "reqwest"), |bencher| {
        bencher.to_async(&runtime).iter(|| async {
            reqwest_tls_get(&reqwest_tls_client(&fixture), &url).await
        });
    });
    let proxima_client = proxima_tls_client(&fixture);
    let reqwest_client = reqwest_tls_client(&fixture);
    group.bench_function(BenchmarkId::new("redial_get", "proxima"), |bencher| {
        bencher.to_async(&runtime).iter(|| proxima_tls_get(&proxima_client));
    });
    group.bench_function(BenchmarkId::new("redial_get", "reqwest"), |bencher| {
        bencher
            .to_async(&runtime)
            .iter(|| reqwest_tls_get(&reqwest_client, &url));
    });
    group.finish();
}

/// Accepts connections and never answers; each is held until the client
/// closes it, so a timed-out request does not leak a task.
fn spawn_silent_server(runtime: &tokio::runtime::Runtime) -> SocketAddr {
    let (listener, addr) = runtime.block_on(bind_loopback());
    runtime.spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            tokio::spawn(async move {
                let mut sink = [0_u8; 4096];
                while matches!(socket.read(&mut sink).await, Ok(read) if read > 0) {}
            });
        }
    });
    addr
}

async fn proxima_h1_timeout(client: &proxima_http::http1::client::H1ClientUpstream<TokioTcpUpstream>) -> Duration {
    use proxima_primitives::pipe::SendPipe;
    let request = proxima::request::Request::builder()
        .method("GET")
        .path("/")
        .build()
        .expect("request");
    let started = Instant::now();
    let outcome = SendPipe::call(client, request).await;
    let elapsed = started.elapsed();
    assert!(
        matches!(outcome, Err(proxima::ProximaError::Timeout(_))),
        "expected ProximaError::Timeout, got {outcome:?}"
    );
    elapsed
}

async fn proxima_universal_timeout(client: &proxima::Client) -> Duration {
    let started = Instant::now();
    let outcome = client.get("/").send().await;
    let elapsed = started.elapsed();
    assert!(
        matches!(outcome, Err(proxima::ProximaError::Timeout(_))),
        "expected ProximaError::Timeout, got {:?}",
        outcome.map(|response| response.status())
    );
    elapsed
}

async fn reqwest_timeout(client: &reqwest::Client, url: &str) -> Duration {
    let started = Instant::now();
    let outcome = client.get(url).send().await;
    let elapsed = started.elapsed();
    let error = outcome.expect_err("silent server must time out");
    assert!(error.is_timeout(), "expected a timeout error, got {error}");
    elapsed
}

fn report_overshoot(arm: &str, limit: Duration, samples: &mut [Duration]) {
    samples.sort();
    let count = samples.len();
    let mean = samples.iter().sum::<Duration>() / count as u32;
    let p99 = samples[(count * 99 / 100).min(count - 1)];
    eprintln!(
        "timeout_overshoot arm={arm} limit={limit:?} n={count} min={:?} mean={mean:?} p99={p99:?} max={:?} mean_overshoot={:?}",
        samples[0],
        samples[count - 1],
        mean.saturating_sub(limit),
    );
}

fn run_arm<F, Fut>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    runtime: &tokio::runtime::Runtime,
    label: &str,
    arm: &str,
    limit: Duration,
    call: F,
) where
    F: Fn() -> Fut,
    Fut: std::future::Future<Output = Duration>,
{
    let samples = std::sync::Mutex::new(Vec::<Duration>::new());
    group.bench_function(BenchmarkId::new(label, arm), |bencher| {
        bencher.to_async(runtime).iter_custom(|iters| {
            let (call, samples) = (&call, &samples);
            async move {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let elapsed = call().await;
                    samples.lock().expect("samples").push(elapsed);
                    total += elapsed;
                }
                total
            }
        });
    });
    report_overshoot(arm, limit, &mut samples.lock().expect("samples"));
}

/// One request to a server that never answers, from send to the timeout
/// error. Reports criterion's mean per arm and prints the overshoot past the
/// limit (`timeout_overshoot ...` lines on stderr). design-favors: neutral;
/// the only axis is how closely each stack honors the limit.
///   - `proxima_H1ClientUpstream`: the cited client and config
///     (`proxima-http/src/http1/client.rs:1494-1498`), tokio transport;
///   - `proxima_Client_spec_timeout`: the universal `Client` with the
///     `timeout` spec key (`proxima-http/src/http1/http_config.rs:94-97`),
///     prime transport, includes the worker hop;
///   - `reqwest_timeout`: `ClientBuilder::timeout`
///     (`reqwest-0.13.5/src/async_impl/client.rs:1450`).
fn timeouts(criterion: &mut Criterion) {
    let runtime = build_runtime();
    let addr = spawn_silent_server(&runtime);
    let url = format!("http://{addr}/");

    let mut group = criterion.benchmark_group("reqwest_jobs_timeout");
    group.sample_size(20);
    group.measurement_time(Duration::from_secs(5));
    for (label, limit) in [("10ms", Duration::from_millis(10)), ("50ms", Duration::from_millis(50))] {
        let config = proxima_http::http1::http_config::HttpUpstreamConfig {
            timeout: Some(limit),
            ..Default::default()
        };
        let h1 = proxima_http::http1::client::H1ClientUpstream::new(TokioTcpUpstream::new(addr), "example.com", "bench")
            .with_config(config);
        let universal = proxima::Client::builder()
            .http(format!("http://{addr}"))
            .spec("timeout", json!(label))
            .build()
            .expect("proxima client");
        let reqwest_client = reqwest::Client::builder()
            .timeout(limit)
            .no_proxy()
            .build()
            .expect("reqwest client");
        runtime.block_on(async {
            proxima_h1_timeout(&h1).await;
            proxima_universal_timeout(&universal).await;
            reqwest_timeout(&reqwest_client, &url).await;
        });
        run_arm(&mut group, &runtime, label, "proxima_H1ClientUpstream", limit, || proxima_h1_timeout(&h1));
        run_arm(&mut group, &runtime, label, "proxima_Client_spec_timeout", limit, || proxima_universal_timeout(&universal));
        run_arm(&mut group, &runtime, label, "reqwest_timeout", limit, || reqwest_timeout(&reqwest_client, &url));
    }
    group.finish();
}

criterion_group!(benches, post_json, tls_roots, timeouts);
criterion_main!(benches);
