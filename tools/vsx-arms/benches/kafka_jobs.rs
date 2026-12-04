//! proxima-vs-rdkafka, job "Share one producer": N concurrent producers, one
//! message each, through ONE client handle (proxima `Client` / rdkafka
//! `FutureProducer`) against ONE loopback broker, wall clock per batch until
//! every ack is back. The broker is proxima's own `.kafka(handler)` listener
//! for BOTH arms; its handler answers Metadata for topic `orders` (one
//! partition) and acks every Produce, counting the messages it sees.
//! proxima's `Client` keeps one cached connection behind a lock (pool of one,
//! proxima-kafka/src/client/pipe.rs:44-48), so N producers serialize on it;
//! rdkafka's design point is one producer handle feeding a background IO
//! thread that batches (design-favors: incumbent, linger.ms=0 so it does not
//! wait to batch). Parity is asserted before timing: the handler counted
//! exactly the messages sent, each carrying the value `hello-kafka`.
//!
//! rdkafka opens with ApiVersions, then Metadata, then Produce. The facade
//! only speaks api version 0 for every key (proxima-kafka/src/wire.rs:70-75)
//! and answers an ApiVersions request of any other version with a v0 body and
//! error code NONE instead of UNSUPPORTED_VERSION (frame_codec.rs:256,
//! wire.rs:517-519). librdkafka sends ApiVersions v3, parses that v0 body as a
//! v3 reply and SEGFAULTS in rd_kafka_ApiVersion_key_cmp (gdb: rdk:broker-1,
//! via rd_kafka_handle_ApiVersion), killing the whole process, so the default
//! handshake cannot be tried in-process and the arm cannot fall back after it.
//! The rdkafka arm therefore runs as a v0 client (`api.version.request=false`,
//! `broker.version.fallback=0.8.2.2`: v0 Metadata and Produce, MessageSet v0),
//! which never sends ApiVersions. If that delivers nothing the arm is skipped
//! with the reason printed; the broker is never faked.
//!
//! ids: `kafka_jobs/connection_share/<proxima|rdkafka>/<n>`.

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use futures::future::join_all;
use proxima::pipe::into_handle;
use proxima::prelude::*;
use proxima::request::{Request, Response};
use proxima::{ProximaError, SendPipe};
use proxima_kafka::wire::{
    MetadataBroker, MetadataPartition, MetadataResponse, MetadataTopic, ProducePartitionData, ProducePartitionResult,
    ProduceRequest, ProduceResponse, ProduceTopicData, ProduceTopicResult, RequestBody, ResponseBody, error_code,
};
use proxima_kafka::into_kafka_handle;
use rdkafka::ClientConfig;
use rdkafka::producer::{FutureProducer, FutureRecord};
use rdkafka::util::Timeout;
use serde_json::json;

const BATCH_SIZES: [usize; 3] = [1, 8, 64];
const TOPIC: &str = "orders";
const VALUE: &[u8] = b"hello-kafka";
const ACK_WAIT: Duration = Duration::from_secs(5);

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
struct CountProduces {
    seen: Arc<AtomicUsize>,
    wrong_value: Arc<AtomicUsize>,
    advertised: SocketAddr,
}

/// messages in a v0 message set: `[offset i64][size i32][crc i32 magic i8 attrs i8 key value]*`,
/// each reported as whether its value is `VALUE`.
fn walk_message_set(set: &[u8]) -> Vec<bool> {
    let mut found = Vec::new();
    let mut cursor = 0;
    while cursor + 12 <= set.len() {
        let size = i32::from_be_bytes([set[cursor + 8], set[cursor + 9], set[cursor + 10], set[cursor + 11]]);
        let start = cursor + 12;
        let Some(end) = usize::try_from(size).ok().and_then(|size| start.checked_add(size)) else { break };
        if end > set.len() || size < 14 {
            break;
        }
        let message = &set[start..end];
        let key_len = i32::from_be_bytes([message[6], message[7], message[8], message[9]]);
        let value_at = 10 + usize::try_from(key_len).unwrap_or(0);
        let value = message.get(value_at + 4..);
        found.push(value == Some(VALUE));
        cursor = end;
    }
    found
}

impl SendPipe for CountProduces {
    type In = RequestBody;
    type Out = ResponseBody;
    type Err = ProximaError;

    async fn call(&self, request: RequestBody) -> Result<ResponseBody, ProximaError> {
        match request {
            RequestBody::Produce(produce) => {
                let mut topics = Vec::new();
                for topic in produce.topics {
                    let mut partitions = Vec::new();
                    for partition in topic.partitions {
                        for matches in walk_message_set(&partition.record_set) {
                            if !matches {
                                self.wrong_value.fetch_add(1, Ordering::Relaxed);
                            }
                            self.seen.fetch_add(1, Ordering::Relaxed);
                        }
                        partitions.push(ProducePartitionResult {
                            partition: partition.partition,
                            error_code: error_code::NONE,
                            base_offset: 0,
                        });
                    }
                    topics.push(ProduceTopicResult { topic: topic.topic, partitions });
                }
                Ok(ResponseBody::Produce(ProduceResponse { topics }))
            }
            RequestBody::Metadata(metadata) => {
                let requested = metadata.topics.unwrap_or_else(|| vec![TOPIC.to_owned()]);
                let topics = requested
                    .into_iter()
                    .map(|topic| MetadataTopic {
                        error_code: error_code::NONE,
                        topic,
                        partitions: vec![MetadataPartition {
                            error_code: error_code::NONE,
                            partition_id: 0,
                            leader: 0,
                            replicas: vec![0],
                            isr: vec![0],
                        }],
                    })
                    .collect();
                let broker = MetadataBroker {
                    node_id: 0,
                    host: self.advertised.ip().to_string(),
                    port: i32::from(self.advertised.port()),
                };
                Ok(ResponseBody::Metadata(MetadataResponse { brokers: vec![broker], topics }))
            }
            other => Err(ProximaError::Upstream(format!("kafka bench broker: unexpected {other:?}"))),
        }
    }
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for byte in bytes {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    !crc
}

/// one v0 message (magic 0, no key) wrapped in a message-set entry at offset 0.
fn message_set() -> Bytes {
    let mut message = vec![0u8, 0u8];
    message.extend_from_slice(&(-1i32).to_be_bytes());
    message.extend_from_slice(&(VALUE.len() as i32).to_be_bytes());
    message.extend_from_slice(VALUE);
    let mut framed = Vec::new();
    framed.extend_from_slice(&0i64.to_be_bytes());
    framed.extend_from_slice(&((message.len() + 4) as i32).to_be_bytes());
    framed.extend_from_slice(&crc32(&message).to_be_bytes());
    framed.extend_from_slice(&message);
    Bytes::from(framed)
}

fn produce_body() -> Bytes {
    let request = ProduceRequest {
        acks: 1,
        timeout_ms: 5000,
        topics: vec![ProduceTopicData {
            topic: TOPIC.to_owned(),
            partitions: vec![ProducePartitionData { partition: 0, record_set: message_set() }],
        }],
    };
    Bytes::from(RequestBody::Produce(request).encode())
}

fn free_loopback_addr() -> SocketAddr {
    let probe = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("probe bind");
    probe.local_addr().expect("probe addr")
}

async fn proxima_batch(client: &Client, body: &Bytes, batch: usize) -> usize {
    let calls = (0..batch).map(|_| async {
        client
            .call("PRODUCE", "/")
            .body(body.clone())
            .send()
            .await
            .expect("proxima kafka produce");
    });
    join_all(calls).await.len()
}

async fn rdkafka_batch(producer: &FutureProducer, batch: usize) -> usize {
    let sends = (0..batch).map(|_| async {
        let record = FutureRecord::<(), [u8]>::to(TOPIC).payload(VALUE);
        producer
            .send(record, Timeout::After(ACK_WAIT))
            .await
            .map_err(|(error, _message)| error)
    });
    join_all(sends).await.into_iter().filter(Result::is_ok).count()
}

fn rdkafka_producer(addr: SocketAddr) -> FutureProducer {
    ClientConfig::new()
        .set("bootstrap.servers", addr.to_string())
        .set("linger.ms", "0")
        .set("acks", "1")
        .set("message.timeout.ms", "4000")
        .set("socket.timeout.ms", "4000")
        .set("api.version.request", "false")
        .set("broker.version.fallback", "0.8.2.2")
        .create()
        .expect("rdkafka producer")
}

async fn settle(seen: &AtomicUsize, expected: usize) {
    let deadline = Instant::now() + ACK_WAIT;
    while seen.load(Ordering::Relaxed) < expected && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(seen.load(Ordering::Relaxed), expected, "broker must see every message");
}

/// the v0 rdkafka producer, when it delivers one message through the broker.
async fn working_rdkafka(addr: SocketAddr) -> Option<(FutureProducer, &'static str)> {
    let producer = rdkafka_producer(addr);
    if rdkafka_batch(&producer, 1).await == 1 {
        return Some((producer, "api.version.request=false v0 handshake"));
    }
    eprintln!("kafka_jobs: rdkafka did not deliver with the v0 handshake");
    None
}

fn connection_share(criterion: &mut Criterion) {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("tokio runtime");
    let advertised = free_loopback_addr();
    let counter = CountProduces {
        seen: Arc::new(AtomicUsize::new(0)),
        wrong_value: Arc::new(AtomicUsize::new(0)),
        advertised,
    };
    let _server = runtime.block_on(async {
        Listener::builder()
            .bind(advertised)
            .tcp()
            .spec(
                "kafka",
                json!({"advertised_host": advertised.ip().to_string(), "advertised_port": advertised.port()}),
            )
            .handle(into_handle(NullHttp))
            .kafka(into_kafka_handle(counter.clone()))
            .serve()
            .await
            .expect("proxima kafka listener")
    });

    let client = Client::builder().kafka(format!("kafka://{advertised}")).build().expect("build client");
    let body = produce_body();
    assert_eq!(futures::executor::block_on(proxima_batch(&client, &body, 4)), 4);
    runtime.block_on(settle(&counter.seen, 4));

    let rdkafka = runtime.block_on(working_rdkafka(advertised));
    match &rdkafka {
        Some((producer, label)) => {
            eprintln!("kafka_jobs: rdkafka delivered through the {label}");
            let expected = counter.seen.load(Ordering::Relaxed) + 4;
            assert_eq!(runtime.block_on(rdkafka_batch(producer, 4)), 4);
            runtime.block_on(settle(&counter.seen, expected));
        }
        None => eprintln!(
            "kafka_jobs: SKIP rdkafka arm: no ack from the proxima broker facade through a v0 client; the \
             default ApiVersions v3 handshake is answered with a v0 body and error NONE \
             (proxima-kafka/src/frame_codec.rs:256, wire.rs:517-519), which crashes librdkafka"
        ),
    }
    assert_eq!(counter.wrong_value.load(Ordering::Relaxed), 0, "every message carries hello-kafka");

    let mut group = criterion.benchmark_group("kafka_jobs/connection_share");
    for batch in BATCH_SIZES {
        group.bench_with_input(BenchmarkId::new("proxima", batch), &batch, |bencher, &batch| {
            bencher.iter(|| futures::executor::block_on(proxima_batch(&client, &body, batch)));
        });
        if let Some((producer, _)) = &rdkafka {
            group.bench_with_input(BenchmarkId::new("rdkafka", batch), &batch, |bencher, &batch| {
                bencher.iter(|| runtime.block_on(rdkafka_batch(producer, batch)));
            });
        }
    }
    group.finish();
}

criterion_group!(benches, connection_share);
criterion_main!(benches);
