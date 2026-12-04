#![allow(clippy::unwrap_used, clippy::expect_used)]
#![cfg(feature = "http3")]

//! h3 job benches for the proxima-vs-h3-quinn page.
//!
//! Every arm is driven by the SAME client: `h3` + `h3-quinn` + `quinn`,
//! one warm connection (handshake paid once, outside the timer), one GET
//! per iteration. The two servers answer a fixed `200` with body `ok`:
//!
//! - `proxima` — `Listener::builder().quic()` (native sans-IO QUIC + h3).
//! - `h3_quinn` — an `h3` + `h3-quinn` + `quinn` server (the incumbent).
//!
//! design-favors: incumbent. The client is the incumbent's own stack, the
//! warm connection is its design point, and its server is the doc's
//! `h3::server` accept loop. The proxima server is the one being measured.
//!
//! `h3_jobs/server_fixed_200/<server>` times request start to response
//! status (the "fixed 200"); the body is drained after the timer stops.
//!
//! `h3_jobs/quinn_client/<server>` times the whole request from the incumbent
//! client, send to last body byte, against each server.
//!
//! Parity is asserted before timing: same status, same body bytes.

use std::future::Future;
use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::{Buf, Bytes};
use criterion::{Criterion, criterion_group, criterion_main};
use proxima::error::ProximaError;
use proxima::pipe::into_handle;
use proxima::request::{Request, Response};
use proxima::server::Server;
use proxima::{Listener, ListenerBuilderEntry, ListenerTransportExt};
use proxima_primitives::pipe::SendPipe;

#[path = "../common/h3_setup.rs"]
mod h3_setup;

const BODY: &[u8] = b"ok";

struct FixedOk;

impl SendPipe for FixedOk {
    type In = Request<Bytes>;
    type Out = Response<Bytes>;
    type Err = ProximaError;

    fn call(
        &self,
        _request: Request<Bytes>,
    ) -> impl Future<Output = Result<Response<Bytes>, ProximaError>> + Send {
        async move { Ok(Response::ok(Bytes::from_static(BODY))) }
    }
}

fn free_udp_port() -> SocketAddr {
    let probe = std::net::UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let addr = probe.local_addr().unwrap();
    drop(probe);
    addr
}

/// the proxima server, exactly as the page's job 1 builds it.
async fn start_proxima_server() -> (SocketAddr, Server) {
    let bound = free_udp_port();
    let server = Listener::builder()
        .bind(bound)
        .quic()
        .spec("dev_self_signed", serde_json::json!(true))
        .spec("dev_sans", serde_json::json!(["localhost"]))
        .handle(into_handle(FixedOk))
        .serve()
        .await
        .expect("Listener::builder().quic() serve");
    (bound, server)
}

fn incumbent_server_config() -> quinn::ServerConfig {
    let generated =
        rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).expect("rcgen");
    let cert = quinn::rustls::pki_types::CertificateDer::from(generated.cert.der().to_vec());
    let key = quinn::rustls::pki_types::PrivateKeyDer::Pkcs8(
        generated.signing_key.serialize_der().into(),
    );
    let mut tls = quinn::rustls::ServerConfig::builder_with_protocol_versions(&[
        &quinn::rustls::version::TLS13,
    ])
    .with_no_client_auth()
    .with_single_cert(vec![cert], key)
    .expect("server tls");
    tls.alpn_protocols = vec![b"h3".to_vec()];
    let crypto = quinn::crypto::rustls::QuicServerConfig::try_from(tls).expect("quic server cfg");
    quinn::ServerConfig::with_crypto(Arc::new(crypto))
}

/// the incumbent server: the `h3::server` accept loop from the h3 docs over
/// a `quinn::Endpoint`, answering the fixed 200 + `ok`.
async fn start_h3_quinn_server() -> (SocketAddr, quinn::Endpoint) {
    let endpoint = quinn::Endpoint::server(
        incumbent_server_config(),
        (Ipv4Addr::LOCALHOST, 0).into(),
    )
    .expect("quinn server endpoint");
    let addr = endpoint.local_addr().expect("local addr");
    let accept = endpoint.clone();
    tokio::spawn(async move {
        while let Some(incoming) = accept.accept().await {
            tokio::spawn(serve_incumbent_connection(incoming));
        }
    });
    (addr, endpoint)
}

async fn serve_incumbent_connection(incoming: quinn::Incoming) {
    let Ok(connection) = incoming.await else {
        return;
    };
    let Ok(mut h3_conn) = h3::server::builder()
        .build(h3_quinn::Connection::new(connection))
        .await
    else {
        return;
    };
    while let Ok(Some(resolver)) = h3_conn.accept().await {
        tokio::spawn(async move {
            let Ok((_request, mut stream)) = resolver.resolve_request().await else {
                return;
            };
            let response = http::Response::builder()
                .status(http::StatusCode::OK)
                .body(())
                .unwrap();
            if stream.send_response(response).await.is_err() {
                return;
            }
            let _ = stream.send_data(Bytes::from_static(BODY)).await;
            let _ = stream.finish().await;
        });
    }
}

type Client = h3::client::SendRequest<h3_quinn::OpenStreams, Bytes>;

async fn drain_body(stream: &mut h3::client::RequestStream<h3_quinn::BidiStream<Bytes>, Bytes>) -> Vec<u8> {
    let mut body = Vec::new();
    while let Some(mut chunk) = stream.recv_data().await.expect("recv_data") {
        while chunk.has_remaining() {
            let piece = chunk.chunk();
            body.extend_from_slice(piece);
            let advance = piece.len();
            chunk.advance(advance);
        }
    }
    body
}

async fn open_get(
    client: &mut Client,
    uri: &str,
) -> h3::client::RequestStream<h3_quinn::BidiStream<Bytes>, Bytes> {
    let request = http::Request::builder()
        .method("GET")
        .uri(uri)
        .body(())
        .expect("request");
    let mut stream = client.send_request(request).await.expect("send_request");
    stream.finish().await.expect("finish");
    stream
}

/// parity: one real request, same status and same body, asserted before timing.
async fn assert_parity(client: &mut Client, uri: &str, who: &str) {
    let mut stream = open_get(client, uri).await;
    let response = stream.recv_response().await.expect("recv_response");
    assert_eq!(response.status(), 200, "{who}: status");
    assert_eq!(drain_body(&mut stream).await, BODY, "{who}: body");
}

fn connect(
    runtime: &tokio::runtime::Runtime,
    addr: SocketAddr,
) -> (quinn::Endpoint, Client, String) {
    let uri = format!("https://localhost:{}/", addr.port());
    let (endpoint, client) = runtime.block_on(async {
        let endpoint = h3_setup::make_client_endpoint();
        let mut client = h3_setup::warm_h3_client(&endpoint, addr).await;
        assert_parity(&mut client, &uri, "warmup").await;
        (endpoint, client)
    });
    (endpoint, client, uri)
}

fn server_fixed_200(criterion: &mut Criterion) {
    h3_setup::install_crypto_provider();
    let runtime = h3_setup::build_runtime();
    let (proxima_addr, proxima_server) = runtime.block_on(start_proxima_server());
    let (incumbent_addr, incumbent_endpoint) = runtime.block_on(start_h3_quinn_server());

    let mut group = criterion.benchmark_group("h3_jobs/server_fixed_200");
    group.measurement_time(Duration::from_secs(5));
    let arms = [("proxima", proxima_addr), ("h3_quinn", incumbent_addr)];
    let mut endpoints = Vec::new();
    for (name, addr) in arms {
        let (endpoint, client, uri) = connect(&runtime, addr);
        group.bench_function(name, |bencher| {
            bencher.to_async(&runtime).iter_custom(|iters| {
                let mut client = client.clone();
                let uri = uri.clone();
                async move {
                    let mut total = Duration::ZERO;
                    for _ in 0..iters {
                        let start = Instant::now();
                        let mut stream = open_get(&mut client, &uri).await;
                        let response = stream.recv_response().await.expect("recv_response");
                        total += start.elapsed();
                        assert_eq!(response.status(), 200);
                        drain_body(&mut stream).await;
                    }
                    total
                }
            });
        });
        endpoints.push(endpoint);
    }
    group.finish();

    for endpoint in &endpoints {
        endpoint.close(0u32.into(), b"done");
    }
    proxima_server.stop();
    incumbent_endpoint.close(0u32.into(), b"done");
    runtime.shutdown_timeout(Duration::from_millis(200));
}


/// job 3: the incumbent client's whole request, send to last body byte, against each server.
fn quinn_client(criterion: &mut Criterion) {
    h3_setup::install_crypto_provider();
    let runtime = h3_setup::build_runtime();
    let (proxima_addr, proxima_server) = runtime.block_on(start_proxima_server());
    let (incumbent_addr, incumbent_endpoint) = runtime.block_on(start_h3_quinn_server());

    let mut group = criterion.benchmark_group("h3_jobs/quinn_client");
    group.measurement_time(Duration::from_secs(5));
    let arms = [
        ("proxima_server", proxima_addr),
        ("h3_quinn_server", incumbent_addr),
    ];
    let mut endpoints = Vec::new();
    for (name, addr) in arms {
        let (endpoint, client, uri) = connect(&runtime, addr);
        group.bench_function(name, |bencher| {
            bencher.to_async(&runtime).iter(|| {
                let mut client = client.clone();
                let uri = uri.clone();
                async move {
                    let mut stream = open_get(&mut client, &uri).await;
                    let response = stream.recv_response().await.expect("recv_response");
                    assert_eq!(response.status(), 200);
                    assert_eq!(drain_body(&mut stream).await, BODY);
                }
            });
        });
        endpoints.push(endpoint);
    }
    group.finish();

    for endpoint in &endpoints {
        endpoint.close(0u32.into(), b"done");
    }
    proxima_server.stop();
    incumbent_endpoint.close(0u32.into(), b"done");
    runtime.shutdown_timeout(Duration::from_millis(200));
}

criterion_group!(benches, server_fixed_200, quinn_client);
criterion_main!(benches);
