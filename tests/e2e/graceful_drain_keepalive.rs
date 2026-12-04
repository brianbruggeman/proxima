//! Graceful drain closes connections the way hyper's `graceful_shutdown`
//! does: an h1 connection idle between requests closes when drain begins, an
//! h1 request in flight finishes with `connection: close`, and an h2
//! connection gets GOAWAY. None of them wait out `drain_timeout_ms`.

#![allow(clippy::unwrap_used, clippy::expect_used)]
#![cfg(feature = "http1")]

use std::future::Future;
use std::net::SocketAddr;
use std::time::{Duration, Instant};

use bytes::Bytes;
use proxima::{App, ProximaError, Request, Response, RunConfig, Shutdown, Spec, into_handle};
use proxima_primitives::pipe::SendPipe;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const DRAIN_TIMEOUT_MS: u64 = 30_000;
const FRAME_TYPE_GOAWAY: u8 = 0x7;

struct DelayedOk {
    delay: Duration,
}

impl SendPipe for DelayedOk {
    type In = Request<Bytes>;
    type Out = Response<Bytes>;
    type Err = ProximaError;

    fn call(
        &self,
        _request: Request<Bytes>,
    ) -> impl Future<Output = Result<Response<Bytes>, ProximaError>> + Send {
        let delay = self.delay;
        async move {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            Ok(Response::ok(Bytes::from_static(b"ok")))
        }
    }
}

async fn boot(delay: Duration) -> (SocketAddr, Shutdown) {
    let mut app = App::new().expect("app");
    app.pipe("ok", Spec::Handle(into_handle(DelayedOk { delay })))
        .await
        .expect("pipe");
    app.mount("/", "ok").expect("mount");
    let probe = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("probe bind");
    let bind = probe.local_addr().expect("probe addr");
    drop(probe);
    let shutdown = app
        .run_until_signal(RunConfig {
            bind,
            protocol: "http".into(),
            spec: json!({ "drain_timeout_ms": DRAIN_TIMEOUT_MS }),
        })
        .await
        .expect("run");
    (bind, shutdown)
}

async fn connect(bind: SocketAddr) -> TcpStream {
    for _ in 0..200 {
        if let Ok(stream) = TcpStream::connect(bind).await {
            return stream;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("listener never accepted a connection on {bind}");
}

async fn read_until_contains(stream: &mut TcpStream, needle: &[u8]) -> Vec<u8> {
    let mut seen = Vec::new();
    let mut chunk = [0_u8; 1024];
    while !seen.windows(needle.len()).any(|window| window == needle) {
        let count = stream.read(&mut chunk).await.expect("read");
        assert!(count > 0, "eof before {needle:?}; saw {seen:?}");
        seen.extend_from_slice(&chunk[..count]);
    }
    seen
}

#[proxima::test]
async fn drain_closes_an_idle_keep_alive_connection_without_waiting_out_the_timeout() {
    let (bind, shutdown) = boot(Duration::ZERO).await;
    let mut client = connect(bind).await;
    client
        .write_all(b"GET / HTTP/1.1\r\nHost: t\r\n\r\n")
        .await
        .expect("write");
    read_until_contains(&mut client, b"ok").await;

    let started = Instant::now();
    let _report = shutdown.drain().await;
    let elapsed = started.elapsed();

    let mut rest = Vec::new();
    let read = tokio::time::timeout(Duration::from_secs(2), client.read_to_end(&mut rest))
        .await
        .expect("client read must not hang after drain");
    println!("idle keep-alive drain took {elapsed:?}");
    assert!(
        elapsed < Duration::from_millis(250),
        "drain with one idle keep-alive connection took {elapsed:?}, timeout is {DRAIN_TIMEOUT_MS} ms"
    );
    assert_eq!(
        read.expect("read"),
        0,
        "the client must read EOF, got {rest:?}"
    );
}

#[proxima::test]
async fn drain_lets_an_in_flight_request_finish_then_closes_with_connection_close() {
    let (bind, shutdown) = boot(Duration::from_millis(400)).await;
    let mut client = connect(bind).await;
    client
        .write_all(b"GET / HTTP/1.1\r\nHost: t\r\n\r\n")
        .await
        .expect("write");
    tokio::time::sleep(Duration::from_millis(100)).await;

    let started = Instant::now();
    let _report = shutdown.drain().await;
    let elapsed = started.elapsed();

    let mut response = Vec::new();
    tokio::time::timeout(Duration::from_secs(2), client.read_to_end(&mut response))
        .await
        .expect("client read must reach EOF")
        .expect("read");
    let text = String::from_utf8_lossy(&response).to_ascii_lowercase();
    println!("in-flight drain took {elapsed:?}");
    assert!(text.starts_with("http/1.1 200"), "response was {text:?}");
    assert!(text.contains("connection: close"), "response was {text:?}");
    assert!(text.ends_with("ok"), "body must survive drain: {text:?}");
    assert!(
        elapsed < Duration::from_secs(5),
        "drain took {elapsed:?}, timeout is {DRAIN_TIMEOUT_MS} ms"
    );
}

#[proxima::test]
async fn drain_sends_goaway_to_an_idle_h2_connection_and_closes_it() {
    let (bind, shutdown) = boot(Duration::ZERO).await;
    let mut client = connect(bind).await;
    let mut hello = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n".to_vec();
    hello.extend_from_slice(&[0, 0, 0, 4, 0, 0, 0, 0, 0]);
    client.write_all(&hello).await.expect("write preface");
    let mut settings = [0_u8; 9];
    tokio::time::timeout(Duration::from_secs(2), client.read_exact(&mut settings))
        .await
        .expect("server SETTINGS in time")
        .expect("read server SETTINGS");
    assert_eq!(settings[3], 0x4, "first server frame must be SETTINGS");
    let payload_len = (usize::from(settings[0]) << 16)
        | (usize::from(settings[1]) << 8)
        | usize::from(settings[2]);
    let mut payload = vec![0_u8; payload_len];
    client
        .read_exact(&mut payload)
        .await
        .expect("read server SETTINGS payload");

    let started = Instant::now();
    let _report = shutdown.drain().await;
    let elapsed = started.elapsed();

    let mut tail = Vec::new();
    tokio::time::timeout(Duration::from_secs(2), client.read_to_end(&mut tail))
        .await
        .expect("client read must reach EOF")
        .expect("read");
    println!("h2 idle drain took {elapsed:?}");
    assert!(
        frame_types(&tail).contains(&FRAME_TYPE_GOAWAY),
        "server must send GOAWAY on drain; frames were {:?}",
        frame_types(&tail)
    );
    assert!(
        elapsed < Duration::from_millis(250),
        "drain took {elapsed:?}"
    );
}

fn frame_types(mut bytes: &[u8]) -> Vec<u8> {
    let mut types = Vec::new();
    while bytes.len() >= 9 {
        let length =
            (usize::from(bytes[0]) << 16) | (usize::from(bytes[1]) << 8) | usize::from(bytes[2]);
        types.push(bytes[3]);
        if bytes.len() < 9 + length {
            break;
        }
        bytes = &bytes[9 + length..];
    }
    types
}
