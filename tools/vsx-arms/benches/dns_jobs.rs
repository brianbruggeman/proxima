//! proxima-vs-hickory-dns, job "Serve DNS": one UDP query datagram in, the
//! handler runs, the reply datagram goes out on loopback. Both servers answer
//! the SAME query (`example.test A`) with the SAME answer (203.0.113.42, ttl
//! 60), and both are driven by the same raw tokio `UdpSocket` client, so the
//! wall clock per query is server work plus one UDP round trip.
//! proxima's side is the `.dns(handler)` listener from
//! examples/protocol_fleet.rs:176-182; hickory-server's side is a
//! `ServerFuture` with a hand-written `RequestHandler` (design-favors:
//! incumbent, it is the crate's own server loop).
//!
//! ids: `dns_jobs/serve/<proxima|hickory_server>`.

use std::net::{Ipv4Addr, SocketAddr};

use bytes::Bytes;
use criterion::{Criterion, criterion_group, criterion_main};
use hickory_server::net::runtime::Time;
use hickory_server::proto::op::{Metadata, ResponseCode};
use hickory_server::proto::rr::rdata::A;
use hickory_server::proto::rr::{RData, Record};
use hickory_server::server::{Request, RequestHandler, ResponseHandler, ResponseInfo};
use hickory_server::zone_handler::MessageResponseBuilder;
use hickory_server::Server;
use proxima::pipe::into_handle;
use proxima::prelude::*;
use proxima::request::{Request as HttpRequest, Response};
use proxima::{ProximaError, SendPipe};
use proxima_dns::{
    DnsAnswer, DnsAnswerRecord, DnsPipeReply, DnsPipeRequest, into_dns_handle,
};
use proxima_protocols::dns::encode::ipv4_rdata;
use tokio::net::UdpSocket;

const ANSWER: Ipv4Addr = Ipv4Addr::new(203, 0, 113, 42);

/// `example.test A IN`, id 0x1234, recursion desired.
const QUERY: &[u8] = b"\x12\x34\x01\x00\x00\x01\x00\x00\x00\x00\x00\x00\x07example\x04test\x00\x00\x01\x00\x01";

struct NullHttp;

impl SendPipe for NullHttp {
    type In = HttpRequest<Bytes>;
    type Out = Response<Bytes>;
    type Err = ProximaError;

    async fn call(&self, _request: HttpRequest<Bytes>) -> Result<Response<Bytes>, ProximaError> {
        Ok(Response::new(404))
    }
}

struct StaticA;

impl SendPipe for StaticA {
    type In = DnsPipeRequest;
    type Out = DnsPipeReply;
    type Err = ProximaError;

    async fn call(&self, request: DnsPipeRequest) -> Result<DnsPipeReply, ProximaError> {
        let answer = DnsAnswer::ok(vec![DnsAnswerRecord {
            name: request.payload.name.clone(),
            rtype: 1,
            rclass: 1,
            ttl: 60,
            rdata: ipv4_rdata(ANSWER).to_vec(),
        }]);
        Ok(Response::typed(200, answer))
    }
}

struct HickoryA;

#[async_trait::async_trait]
impl RequestHandler for HickoryA {
    async fn handle_request<R: ResponseHandler, T: Time>(
        &self,
        request: &Request,
        mut response_handle: R,
    ) -> ResponseInfo {
        let builder = MessageResponseBuilder::from_message_request(request);
        let mut metadata = Metadata::response_from_request(&request.metadata);
        metadata.authoritative = true;
        let Ok(info) = request.request_info() else {
            let response = builder.error_msg(&request.metadata, ResponseCode::FormErr);
            return response_handle.send_response(response).await.expect("send error reply");
        };
        let name = info.query.original().name().clone();
        let record = Record::from_rdata(name, 60, RData::A(A(ANSWER)));
        let answers = [record];
        let response = builder.build(metadata, answers.iter(), [], [], []);
        response_handle.send_response(response).await.expect("send reply")
    }
}

fn free_loopback_addr() -> SocketAddr {
    let probe = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("probe bind");
    probe.local_addr().expect("probe addr")
}

async fn ask(socket: &UdpSocket, buffer: &mut [u8; 512]) -> usize {
    socket.send(QUERY).await.expect("send query");
    socket.recv(buffer).await.expect("recv reply")
}

/// id echoed, QR set, rcode 0, one answer record, and the A rdata at the tail.
fn assert_reply(reply: &[u8]) {
    assert_eq!(&reply[..2], &QUERY[..2], "reply must echo the query id");
    assert_eq!(reply[2] & 0x80, 0x80, "QR bit must mark a response");
    assert_eq!(reply[3] & 0x0f, 0, "rcode must be NOERROR");
    assert_eq!(&reply[6..8], &[0, 1], "exactly one answer record");
    assert_eq!(&reply[reply.len() - 4..], &ANSWER.octets(), "A rdata at the tail");
}

async fn client_for(server: SocketAddr) -> UdpSocket {
    let socket = UdpSocket::bind("127.0.0.1:0").await.expect("bind client");
    socket.connect(server).await.expect("connect client");
    socket
}

fn serve(criterion: &mut Criterion) {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("tokio runtime");

    let proxima_addr = free_loopback_addr();
    let _proxima_server = runtime.block_on(async {
        Listener::builder()
            .bind(proxima_addr)
            .handle(into_handle(NullHttp))
            .dns(into_dns_handle(StaticA))
            .serve()
            .await
            .expect("proxima dns listener")
    });

    let hickory_socket = runtime.block_on(UdpSocket::bind("127.0.0.1:0")).expect("bind hickory");
    let hickory_addr = hickory_socket.local_addr().expect("hickory addr");
    let mut hickory = runtime.block_on(async {
        let mut server = Server::new(HickoryA);
        server.register_socket(hickory_socket);
        server
    });

    let proxima_client = runtime.block_on(client_for(proxima_addr));
    let hickory_client = runtime.block_on(client_for(hickory_addr));
    let mut buffer = [0u8; 512];
    let length = runtime.block_on(ask(&proxima_client, &mut buffer));
    assert_reply(&buffer[..length]);
    let length = runtime.block_on(ask(&hickory_client, &mut buffer));
    assert_reply(&buffer[..length]);

    let mut group = criterion.benchmark_group("dns_jobs/serve");
    group.bench_function("proxima", |bencher| {
        let mut buffer = [0u8; 512];
        bencher.iter(|| runtime.block_on(ask(&proxima_client, &mut buffer)));
    });
    group.bench_function("hickory_server", |bencher| {
        let mut buffer = [0u8; 512];
        bencher.iter(|| runtime.block_on(ask(&hickory_client, &mut buffer)));
    });
    group.finish();
    runtime.block_on(async { let _ = hickory.shutdown_gracefully().await; });
}

criterion_group!(benches, serve);
criterion_main!(benches);
