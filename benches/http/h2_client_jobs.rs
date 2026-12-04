#![allow(clippy::unwrap_used, clippy::expect_used)]
#![cfg(feature = "http2")]

//! The proxima-vs-h2 page's "An HTTP/2 client" job: one h2 GET to the same
//! server through each client, response body read.
//!
//! Server: proxima's native h2 listener (`serve_h2_connection`) answering a
//! fixed `200 "ok"`, behind a tokio accept loop. Both clients dial the same
//! address. Parity is asserted before timing: status 200 and body `ok` on
//! every arm.
//!
//! Arms (id: `h2_client_get/<arm>`):
//!   - `h2_crate_warm_connection` — design-favors: incumbent. The `h2` crate
//!     client multiplexes on one handshaken connection (its design point;
//!     `h2-0.4.15/examples/client.rs:12-38` handshakes once, then sends).
//!   - `proxima_H2ClientUpstream_connect_per_call` — design-favors: ours.
//!     `H2ClientUpstream::call` runs `drive_unary`
//!     (`proxima-http/src/http2/client.rs:196-204`): connect, preface,
//!     SETTINGS, one stream, read to end. It holds no connection between
//!     calls, so "connection warm" has no proxima counterpart.
//!   - `h2_crate_connect_per_call` — design-favors: neutral. The incumbent
//!     handshaken per request: the like-for-like scope of the proxima arm.

use std::net::SocketAddr;
use std::time::Duration;

use bytes::Bytes;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use proxima::error::ProximaError;
use proxima::h2::client::H2ClientUpstream;
use proxima::h2::serve_h2_connection;
use proxima::pipe::into_handle;
use proxima::request::{Request, Response};
use proxima_net::tokio::tokio_stream_upstream::TokioTcpUpstream;
use proxima_primitives::pipe::SendPipe;
use tokio::net::{TcpListener, TcpStream};
use tokio_util::compat::TokioAsyncReadCompatExt;

const RESPONSE_BODY: &[u8] = b"ok";

struct ConstantOk;

impl SendPipe for ConstantOk {
    type In = Request<Bytes>;
    type Out = Response<Bytes>;
    type Err = ProximaError;

    fn call(
        &self,
        _request: Request<Bytes>,
    ) -> impl std::future::Future<Output = Result<Response<Bytes>, ProximaError>> + Send {
        async move { Ok(Response::ok(Bytes::from_static(RESPONSE_BODY))) }
    }
}

fn build_runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("tokio runtime")
}

fn start_server(runtime: &tokio::runtime::Runtime) -> SocketAddr {
    let dispatch = into_handle(ConstantOk);
    let (addr, listener) = runtime.block_on(async {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        (listener.local_addr().expect("addr"), listener)
    });
    runtime.spawn(async move {
        while let Ok((socket, _)) = listener.accept().await {
            let _ = socket.set_nodelay(true);
            let dispatch = dispatch.clone();
            tokio::spawn(async move {
                let _ = serve_h2_connection(
                    socket.compat(),
                    dispatch,
                    proxima_listen::admission::ConnAdmission::unbounded(),
                    None,
                )
                .await;
            });
        }
    });
    addr
}

async fn handshake(addr: SocketAddr) -> h2::client::SendRequest<Bytes> {
    let socket = TcpStream::connect(addr).await.expect("connect");
    let _ = socket.set_nodelay(true);
    let (send_request, connection) = h2::client::handshake(socket).await.expect("handshake");
    tokio::spawn(async move {
        let _ = connection.await;
    });
    send_request
}

async fn h2_crate_get(send_request: h2::client::SendRequest<Bytes>) -> (u16, Bytes) {
    let request = http::Request::builder()
        .method("GET")
        .uri("http://localhost/")
        .body(())
        .expect("request");
    let (response_future, _) = send_request
        .ready()
        .await
        .expect("ready")
        .send_request(request, true)
        .expect("send_request");
    let response = response_future.await.expect("response");
    let status = response.status().as_u16();
    let mut body = response.into_body();
    let mut collected = Vec::new();
    while let Some(chunk) = body.data().await {
        let chunk = chunk.expect("chunk");
        body.flow_control()
            .release_capacity(chunk.len())
            .expect("flow control");
        collected.extend_from_slice(&chunk);
    }
    (status, Bytes::from(collected))
}

async fn proxima_get(client: &H2ClientUpstream<TokioTcpUpstream>) -> (u16, Bytes) {
    let request = Request::builder()
        .method("GET")
        .path("/")
        .build()
        .expect("request");
    let response = SendPipe::call(client, request).await.expect("proxima h2 get");
    (response.status, response.payload)
}

fn assert_parity(label: &str, outcome: (u16, Bytes)) {
    assert_eq!(outcome.0, 200, "{label}: status");
    assert_eq!(outcome.1.as_ref(), RESPONSE_BODY, "{label}: body bytes");
}

fn h2_client_get(criterion: &mut Criterion) {
    let runtime = build_runtime();
    let addr = start_server(&runtime);
    let warm = runtime.block_on(handshake(addr));
    let proxima = H2ClientUpstream::new(TokioTcpUpstream::new(addr), format!("{addr}"), false, "h2-client-jobs");

    runtime.block_on(async {
        assert_parity("h2_crate_warm", h2_crate_get(warm.clone()).await);
        assert_parity("proxima_connect_per_call", proxima_get(&proxima).await);
        assert_parity("h2_crate_connect_per_call", h2_crate_get(handshake(addr).await).await);
    });

    let mut group = criterion.benchmark_group("h2_client_get");
    group.measurement_time(Duration::from_secs(5));
    group.throughput(Throughput::Elements(1));
    group.bench_function(BenchmarkId::from_parameter("h2_crate_warm_connection"), |bencher| {
        bencher.to_async(&runtime).iter(|| h2_crate_get(warm.clone()));
    });
    group.bench_function(
        BenchmarkId::from_parameter("proxima_H2ClientUpstream_connect_per_call"),
        |bencher| {
            bencher.to_async(&runtime).iter(|| proxima_get(&proxima));
        },
    );
    group.bench_function(BenchmarkId::from_parameter("h2_crate_connect_per_call"), |bencher| {
        bencher
            .to_async(&runtime)
            .iter(|| async move { h2_crate_get(handshake(addr).await).await });
    });
    group.finish();
}

criterion_group!(benches, h2_client_get);
criterion_main!(benches);
