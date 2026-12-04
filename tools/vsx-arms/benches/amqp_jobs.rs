//! proxima-vs-lapin, job "Connection pool and channels": N concurrent
//! publishers, one basic.publish each, against ONE loopback broker, wall clock
//! per batch. The broker is proxima's own `.amqp(handler)` listener for BOTH
//! arms (it speaks the AMQP 0-9-1 connection/channel handshake: PLAIN auth,
//! tune, open, channel.open), and its handler counts the publishes it sees.
//! proxima's `Client` keeps one cached connection on one fixed channel;
//! lapin's design point is one connection with a channel per publisher
//! (design-favors: incumbent). Neither arm waits for a broker ack: lapin
//! publishes without confirm-select, proxima's PUBLISH has no reply. Parity is
//! asserted before timing: the handler counted exactly the publishes sent,
//! each with the body `hello-amqp`.
//!
//! ids: `amqp_jobs/pool/<proxima|lapin>/<n>`.

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use futures::future::join_all;
use lapin::options::BasicPublishOptions;
use lapin::{BasicProperties, Channel, Connection, ConnectionProperties};
use proxima::pipe::into_handle;
use proxima::prelude::*;
use proxima::request::{Request, Response};
use proxima::{ProximaError, SendPipe};
use proxima_amqp::{AmqpPipeReply, AmqpPipeRequest, into_amqp_handle};

const BATCH_SIZES: [usize; 3] = [1, 8, 64];
const BODY: &[u8] = b"hello-amqp";

struct NullHttp;

impl SendPipe for NullHttp {
    type In = Request<Bytes>;
    type Out = Response<Bytes>;
    type Err = ProximaError;

    async fn call(&self, _request: Request<Bytes>) -> Result<Response<Bytes>, ProximaError> {
        Ok(Response::new(404))
    }
}

#[derive(Clone)]
struct CountPublishes {
    seen: Arc<AtomicUsize>,
    wrong_body: Arc<AtomicUsize>,
}

impl SendPipe for CountPublishes {
    type In = AmqpPipeRequest;
    type Out = AmqpPipeReply;
    type Err = ProximaError;

    async fn call(&self, request: AmqpPipeRequest) -> Result<AmqpPipeReply, ProximaError> {
        if request.payload.body != BODY {
            self.wrong_body.fetch_add(1, Ordering::Relaxed);
        }
        self.seen.fetch_add(1, Ordering::Relaxed);
        Ok(Response::typed(200, ()))
    }
}

fn free_loopback_addr() -> SocketAddr {
    let probe = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("probe bind");
    probe.local_addr().expect("probe addr")
}

async fn proxima_batch(client: &Client, batch: usize) -> usize {
    let calls = (0..batch).map(|_| async {
        client
            .call("PUBLISH", "")
            .body("\x00orders\x00hello-amqp")
            .send()
            .await
            .expect("proxima amqp publish");
    });
    join_all(calls).await.len()
}

async fn lapin_batch(channels: &[Channel]) -> usize {
    let calls = channels.iter().map(|channel| async move {
        channel
            .basic_publish(
                "".into(),
                "orders".into(),
                BasicPublishOptions::default(),
                BODY,
                BasicProperties::default(),
            )
            .await
            .expect("lapin publish");
    });
    join_all(calls).await.len()
}

async fn settle(seen: &AtomicUsize, expected: usize) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while seen.load(Ordering::Relaxed) < expected && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(seen.load(Ordering::Relaxed), expected, "broker must see every publish");
}

fn pool(criterion: &mut Criterion) {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("tokio runtime");
    let counter = CountPublishes {
        seen: Arc::new(AtomicUsize::new(0)),
        wrong_body: Arc::new(AtomicUsize::new(0)),
    };
    let bind = free_loopback_addr();
    let _server = runtime.block_on(async {
        Listener::builder()
            .bind(bind)
            .tcp()
            .handle(into_handle(NullHttp))
            .amqp(into_amqp_handle(counter.clone()))
            .serve()
            .await
            .expect("proxima amqp listener")
    });

    let client = Client::builder().amqp(format!("amqp://{bind}")).build().expect("build client");
    let connection = runtime.block_on(async {
        Connection::connect(&format!("amqp://127.0.0.1:{}/%2f", bind.port()), ConnectionProperties::default())
            .await
            .expect("lapin connect")
    });
    let max_batch = BATCH_SIZES.iter().copied().max().unwrap_or(1);
    let channels = runtime.block_on(async {
        let mut channels = Vec::with_capacity(max_batch);
        for _ in 0..max_batch {
            channels.push(connection.create_channel().await.expect("lapin channel"));
        }
        channels
    });

    assert_eq!(futures::executor::block_on(proxima_batch(&client, 4)), 4);
    runtime.block_on(settle(&counter.seen, 4));
    assert_eq!(runtime.block_on(lapin_batch(&channels[..4])), 4);
    runtime.block_on(settle(&counter.seen, 8));
    assert_eq!(counter.wrong_body.load(Ordering::Relaxed), 0, "every publish carries hello-amqp");

    let mut group = criterion.benchmark_group("amqp_jobs/pool");
    for batch in BATCH_SIZES {
        group.bench_with_input(BenchmarkId::new("proxima", batch), &batch, |bencher, &batch| {
            bencher.iter(|| futures::executor::block_on(proxima_batch(&client, batch)));
        });
        group.bench_with_input(BenchmarkId::new("lapin", batch), &batch, |bencher, &batch| {
            bencher.iter(|| runtime.block_on(lapin_batch(&channels[..batch])));
        });
    }
    group.finish();
}

criterion_group!(benches, pool);
criterion_main!(benches);
