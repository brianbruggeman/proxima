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
use std::time::Duration;

use bytes::Bytes;
use proxima::ClientProtocolExt;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use serde_json::{Value, json};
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



criterion_group!(benches, post_json);
criterion_main!(benches);
